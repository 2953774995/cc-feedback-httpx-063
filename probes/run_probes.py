#!/usr/bin/env python3
"""验收探针：httpx.retry_audit.RetryTransport"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = []
def check(name):
    def deco(fn):
        RESULTS.append((name, fn)); return fn
    return deco

def make_transport(seq, methods=None):
    import httpx
    from httpx.retry_audit import RetryTransport
    state = {"i": 0}
    def handler(request):
        idx = min(state["i"], len(seq) - 1)
        state["i"] += 1
        return httpx.Response(seq[idx], request=request)
    return RetryTransport(httpx.MockTransport(handler)), state

@check("可构造且指标键齐全")
def c1():
    from httpx.retry_audit import RetryTransport
    import httpx
    t, _ = make_transport([200])
    assert isinstance(t, httpx.BaseTransport)
    m = t.metrics()
    assert set(m) >= {"attempts", "retried", "gave_up", "by_status", "budget_exhausted"}, m.keys()

@check("503,503,200 三次尝试成功")
def c2():
    import httpx
    t, _ = make_transport([503, 503, 200])
    with httpx.Client(transport=t) as c:
        r = c.get("https://probe.local/x")
    m = t.metrics()
    assert r.status_code == 200
    assert (m["attempts"], m["retried"], m["gave_up"]) == (3, 2, 0), m

@check("连续 500 用满次数后放弃")
def c3():
    import httpx
    t, _ = make_transport([500, 500, 500])
    with httpx.Client(transport=t) as c:
        r = c.get("https://probe.local/x")
    m = t.metrics()
    assert r.status_code == 500
    assert m["attempts"] == 3 and m["gave_up"] == 1, m
    assert m["by_status"].get("500") == 3, m["by_status"]

@check("404 与 POST 不重试")
def c4():
    import httpx
    t, _ = make_transport([404, 200])
    with httpx.Client(transport=t) as c:
        r = c.get("https://probe.local/x")
    assert r.status_code == 404 and t.metrics()["attempts"] == 1, t.metrics()
    t2, _ = make_transport([503, 200])
    with httpx.Client(transport=t2) as c:
        r = c.post("https://probe.local/x", json={"a": 1})
    assert r.status_code == 503 and t2.metrics()["attempts"] == 1, t2.metrics()

@check("429 重试与 max_attempts 上限")
def c5():
    import httpx
    from httpx.retry_audit import RetryTransport
    state = {"i": 0}
    seq = [429, 429, 429, 200]
    def handler(request):
        idx = min(state["i"], len(seq) - 1); state["i"] += 1
        return httpx.Response(seq[idx], request=request)
    t = RetryTransport(httpx.MockTransport(handler), max_attempts=2, backoff=(0.0,))
    with httpx.Client(transport=t) as c:
        r = c.get("https://probe.local/x")
    m = t.metrics()
    assert r.status_code == 429 and m["attempts"] == 2, m
    try:
        RetryTransport("not-a-transport")
    except TypeError:
        pass
    else:
        raise AssertionError("非 transport 未抛 TypeError")

@check("指标为副本且不阻塞")
def c6():
    import httpx
    t, _ = make_transport([200])
    with httpx.Client(transport=t) as c:
        c.get("https://probe.local/x")
    a = t.metrics(); a["attempts"] = 99
    assert t.metrics()["attempts"] == 1
    t2, _ = make_transport([503, 200])
    start = time.time()
    with httpx.Client(transport=t2) as c:
        c.get("https://probe.local/x")
    assert time.time() - start < 0.5

@check("8 线程并发计数不串账")
def c7():
    import threading, httpx
    from concurrent.futures import ThreadPoolExecutor
    from httpx.retry_audit import RetryTransport
    def handler(request):
        n = request.extensions.get("probe.attempt", 0)
        request.extensions["probe.attempt"] = n + 1
        return httpx.Response(200 if n >= 2 else 503, request=request)
    t = RetryTransport(httpx.MockTransport(handler), max_attempts=3, backoff=(0.0,))
    def one(_):
        with httpx.Client(transport=t) as c:
            return c.get("https://probe.local/x").status_code
    with ThreadPoolExecutor(max_workers=8) as ex:
        codes = list(ex.map(one, range(160)))
    m = t.metrics()
    assert codes.count(200) == 160, codes[:10]
    assert (m["attempts"], m["retried"], m["gave_up"]) == (480, 320, 0), m

@check("全局重试预算耗尽后不再重试")
def c8():
    import httpx
    from httpx.retry_audit import RetryTransport
    t, _ = make_transport([500, 500, 500])
    t2 = RetryTransport(httpx.MockTransport(lambda r: httpx.Response(500, request=r)),
                        max_attempts=3, backoff=(0.0,), max_total_retries=2)
    with httpx.Client(transport=t2) as c:
        c.get("https://probe.local/a"); c.get("https://probe.local/b")
    m = t2.metrics()
    assert m["attempts"] == 4, m
    assert m["budget_exhausted"] == 1, m

def main():
    ok = 0
    for name, fn in RESULTS:
        try:
            fn(); print(f"  PASS  {name}"); ok += 1
        except Exception as e:
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n探针结果：{ok}/{len(RESULTS)}")
    return 0 if ok == len(RESULTS) else 1
if __name__ == "__main__":
    sys.exit(main())
