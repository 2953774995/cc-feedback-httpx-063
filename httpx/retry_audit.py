"""
A composable retry transport that keeps an audit trail of every attempt.

`RetryTransport` wraps another transport and retries only requests that are
safe to repeat: idempotent methods (`GET`, `HEAD`, `PUT`, `DELETE`) that came
back with a `5xx` or `429` status. Every attempt is counted so callers can
answer "how many times did we retry, how many did we give up on, and what did
we actually see?" with `metrics()`.

Usage:

    transport = RetryTransport(httpx.HTTPTransport(), max_attempts=3)
    with httpx.Client(transport=transport) as client:
        response = client.get("https://example.com/api")
    print(transport.metrics())

The wrapped transport is not modified: `Client` and `HTTPTransport` behave
exactly as before when this layer is not used.
"""

from __future__ import annotations

import time
import typing

from ._models import Request, Response
from ._transports.base import BaseTransport

__all__ = ["RetryTransport"]

# Methods that may be replayed without changing the intended effect.
RETRYABLE_METHODS = frozenset({"GET", "HEAD", "PUT", "DELETE"})

# Statuses that indicate a transient failure worth another attempt.
RETRYABLE_STATUS_CODES = frozenset({429})


def _is_retryable_status(status_code: int) -> bool:
    return status_code in RETRYABLE_STATUS_CODES or 500 <= status_code <= 599


class RetryTransport(BaseTransport):
    """
    Wrap `inner` and retry transient failures, recording metrics per attempt.

    Arguments:
        inner: The transport to delegate each attempt to.
        max_attempts: Total number of attempts per request (including the
            first one). On exhaustion the last response is returned.
        backoff: Delays in seconds. The n-th retry (starting at 0) sleeps
            `backoff[min(n, len(backoff) - 1)]`.
    """

    def __init__(
        self,
        inner: BaseTransport,
        max_attempts: int = 3,
        backoff: typing.Sequence[float] = (0.0, 0.01),
    ) -> None:
        if isinstance(inner, BaseTransport):
            pass
        elif callable(getattr(inner, "handle_request", None)):
            # Accept transport-like objects, but reject arbitrary values.
            pass
        else:
            raise TypeError(
                "inner must be a BaseTransport instance, "
                f"not {type(inner).__name__!r}"
            )

        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool):
            raise TypeError("max_attempts must be an integer")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        backoff = tuple(backoff)
        if any(not isinstance(delay, (int, float)) or delay < 0 for delay in backoff):
            raise ValueError("backoff delays must be non-negative numbers")

        self._inner = inner
        self._max_attempts = max_attempts
        self._backoff = tuple(float(delay) for delay in backoff)
        self._metrics: dict[str, typing.Any] = {
            "attempts": 0,
            "retried": 0,
            "gave_up": 0,
            "by_status": {},
        }

    def metrics(self) -> dict[str, typing.Any]:
        """
        Return a snapshot of the audit counters.

        The returned mapping is a copy, so mutating it does not affect the
        transport, and repeated calls without new requests compare equal.
        """
        return {
            "attempts": self._metrics["attempts"],
            "retried": self._metrics["retried"],
            "gave_up": self._metrics["gave_up"],
            "by_status": dict(self._metrics["by_status"]),
        }

    def handle_request(self, request: Request) -> Response:
        retryable_method = request.method.upper() in RETRYABLE_METHODS
        if retryable_method:
            # Buffer the body once so that later attempts replay it instead of
            # consuming an already exhausted stream.
            request.read()

        attempt = 0
        while True:
            attempt += 1
            self._metrics["attempts"] += 1
            response = self._inner.handle_request(request)

            status = str(response.status_code)
            by_status = self._metrics["by_status"]
            by_status[status] = by_status.get(status, 0) + 1

            if not (retryable_method and _is_retryable_status(response.status_code)):
                return response

            if attempt >= self._max_attempts:
                self._metrics["gave_up"] += 1
                return response

            self._metrics["retried"] += 1
            self._discard(response)

            delay = self._delay_for_retry(attempt - 1)
            if delay > 0:
                time.sleep(delay)

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()

    def _delay_for_retry(self, retry_index: int) -> float:
        if not self._backoff:
            return 0.0
        return self._backoff[min(retry_index, len(self._backoff) - 1)]

    @staticmethod
    def _discard(response: Response) -> None:
        # Consume and close the response we are about to ignore so the
        # connection can be released back to the pool.
        try:
            response.read()
        except Exception:
            pass
        try:
            response.close()
        except Exception:
            pass
