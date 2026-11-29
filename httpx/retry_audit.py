"""
A composable retry transport that audits every attempt it makes.

Wraps any sync transport and retries only idempotent methods against
transient server responses, so retry policy and accounting live in one
place instead of being scattered across business code.

Example usage...

transport = RetryTransport(httpx.HTTPTransport(), max_attempts=3)
client = httpx.Client(transport=transport)
...
print(transport.metrics())
"""

from __future__ import annotations

import threading
import time
import typing

from ._models import Request, Response
from ._transports.base import BaseTransport

__all__ = ["RetryTransport"]

# Only idempotent methods are safe to replay without an explicit contract.
RETRYABLE_METHODS = frozenset({"GET", "HEAD", "PUT", "DELETE"})

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF = (0.0, 0.01)


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599


class RetryTransport(BaseTransport):
    """
    A transport that retries idempotent requests and keeps per-instance metrics.

    * Only ``GET``, ``HEAD``, ``PUT`` and ``DELETE`` are retried. Any other
      method is sent exactly once and returned as-is.
    * Only ``429`` and ``5xx`` responses are retried. Other responses,
      including the rest of the ``4xx`` range, are returned immediately.
    * ``max_attempts`` bounds the total sends per request, counting the
      initial attempt. When it is exhausted the last response is returned.
    * ``max_total_retries`` optionally caps retries across the whole instance.
      It is shared by all threads and consumed atomically; once it is used up,
      any further would-be retry returns the response instead and is recorded
      in ``budget_exhausted``.

    The ``metrics`` counters are updated under a lock, so an instance may be
    shared between threads without losing or double-counting attempts. Note
    that the transport should only be closed once all users are done with it.
    """

    def __init__(
        self,
        inner: BaseTransport,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff: typing.Sequence[float] = DEFAULT_BACKOFF,
        max_total_retries: int | None = None,
    ) -> None:
        if not isinstance(inner, BaseTransport):
            raise TypeError(
                "RetryTransport requires a BaseTransport instance, "
                f"got {type(inner).__name__!r}."
            )
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if max_total_retries is not None and max_total_retries < 0:
            raise ValueError("max_total_retries must be non-negative.")

        self._inner = inner
        self._max_attempts = max_attempts
        self._backoff = tuple(backoff)
        self._max_total_retries = max_total_retries

        self._lock = threading.Lock()
        self._attempts = 0
        self._retried = 0
        self._gave_up = 0
        self._budget_exhausted = 0
        self._retries_used = 0
        self._by_status: dict[str, int] = {}
        self._closed = False

    def handle_request(self, request: Request) -> Response:
        method_retryable = request.method in RETRYABLE_METHODS

        if method_retryable:
            # Buffer any body up front so the request can be replayed. For
            # non-streaming requests this is already a no-op.
            request.read()

        attempt = 0
        while True:
            attempt += 1
            response = self._inner.handle_request(request)
            self._record_attempt(response.status_code)

            if not method_retryable or not _is_retryable_status(response.status_code):
                return response

            if attempt >= self._max_attempts:
                with self._lock:
                    self._gave_up += 1
                return response

            if not self._consume_retry_budget():
                with self._lock:
                    self._budget_exhausted += 1
                return response

            # Release the connection for the response we are discarding.
            response.close()
            with self._lock:
                self._retried += 1
            self._sleep_before_retry(attempt - 1)
            # The same request is replayed; the loop sends it again.

    def metrics(self) -> dict[str, typing.Any]:
        """
        Return a snapshot of the counters for this transport instance.

        The returned mapping, including ``by_status``, is a copy and may be
        mutated without affecting the transport.
        """
        with self._lock:
            return {
                "attempts": self._attempts,
                "retried": self._retried,
                "gave_up": self._gave_up,
                "budget_exhausted": self._budget_exhausted,
                "by_status": dict(self._by_status),
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._inner.close()

    def _record_attempt(self, status_code: int) -> None:
        key = str(status_code)
        with self._lock:
            self._attempts += 1
            self._by_status[key] = self._by_status.get(key, 0) + 1

    def _consume_retry_budget(self) -> bool:
        with self._lock:
            if self._max_total_retries is None:
                return True
            if self._retries_used >= self._max_total_retries:
                return False
            self._retries_used += 1
            return True

    def _sleep_before_retry(self, retry_index: int) -> None:
        if not self._backoff:
            return
        delay = self._backoff[min(retry_index, len(self._backoff) - 1)]
        if delay > 0:
            time.sleep(delay)
