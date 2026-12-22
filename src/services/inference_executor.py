"""Thread pool executor for blocking inference operations.

This module provides an async-compatible executor for running CPU-bound
inference operations without blocking the event loop.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional, TypeVar

from src.exceptions import InferenceTimeoutError, ServiceOverloadedError

T = TypeVar("T")


class InferenceExecutor:
    """Manages a thread pool for CPU-bound inference operations.

    This executor allows async code to run blocking inference operations
    in a separate thread pool, preventing the event loop from being blocked.
    ONNX runtime releases the GIL during compute, so multiple threads can
    run inference concurrently.

    The number of requests in flight is bounded to `max_workers + max_queue`.
    Anything beyond that is rejected immediately, because `asyncio.wait_for`
    cannot cancel a job that is already running in a thread: without the bound,
    a burst just makes every queued request wait for the full timeout and then
    fail.

    Attributes:
        timeout: Default timeout for inference operations in seconds.
        max_workers: Number of threads in the pool.
        max_queue: Requests allowed to wait for a free thread.

    Example:
        executor = InferenceExecutor(max_workers=4, timeout=30.0, max_queue=16)
        result = await executor.run(model.get_faces, image)
    """

    def __init__(
        self,
        max_workers: int = 4,
        timeout: float = 30.0,
        max_queue: int = 16,
    ) -> None:
        """Initialize the inference executor.

        Args:
            max_workers: Maximum number of concurrent inference threads.
                         Defaults to 4 for typical CPU workloads.
            timeout: Default timeout for inference operations in seconds.
                     Defaults to 30.0 seconds.
            max_queue: Requests allowed to wait for a free thread before
                       new ones are rejected. Defaults to 16.
        """
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="inference",
        )
        self._timeout = timeout
        self._max_workers = max_workers
        self._max_queue = max_queue
        self._is_shutdown = False
        self.submitted = 0
        self.rejected = 0
        self.timed_out = 0
        self.completed = 0
        self._in_flight = 0
        # Slots are taken in the event loop and given back in worker threads.
        self._slots_lock = threading.Lock()

    @property
    def timeout(self) -> float:
        """Return the default timeout for inference operations."""
        return self._timeout

    @property
    def max_workers(self) -> int:
        """Return the number of worker threads."""
        return self._max_workers

    @property
    def max_queue(self) -> int:
        """Return the number of requests allowed to wait for a thread."""
        return self._max_queue

    @property
    def capacity(self) -> int:
        """Return the total number of requests allowed in flight."""
        return self._max_workers + self._max_queue

    @property
    def in_flight(self) -> int:
        """Return the number of jobs queued or still running in a thread."""
        return self._in_flight

    async def run(
        self,
        func: Callable[..., T],
        *args: Any,
        timeout: Optional[float] = None,
        stats: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> T:
        """Run a blocking function in the thread pool with timeout.

        Args:
            func: The blocking function to execute.
            *args: Positional arguments to pass to the function.
            timeout: Override the default timeout (None uses default).
            **kwargs: Keyword arguments to pass to the function.

        Returns:
            The result of the function call.

        Raises:
            ServiceOverloadedError: If no slot is free.
            InferenceTimeoutError: If the operation exceeds the timeout.
        """
        if self._is_shutdown:
            raise RuntimeError("Executor has been shut down")

        if not self._take_slot():
            self.rejected += 1
            raise ServiceOverloadedError(
                f"Server is at capacity ({self.capacity} requests in flight), "
                f"retry shortly"
            )

        effective_timeout = timeout if timeout is not None else self._timeout

        self.submitted += 1
        queued_at = time.perf_counter()

        # The slot belongs to the job, not to the request. A timeout or a client
        # disconnect ends the request, but a running thread keeps its CPU, so
        # its slot stays taken until the function returns. Releasing it here,
        # before the future gets its result, means a caller that has the result
        # always finds the slot free.
        def run_submitted() -> T:
            try:
                if stats is not None:
                    stats["queue_wait_ms"] = (
                        time.perf_counter() - queued_at
                    ) * 1000
                return func(*args, **kwargs)
            finally:
                self._release_slot()

        def on_done(future: Future[T]) -> None:
            # A job cancelled while it was queued never reaches run_submitted.
            if future.cancelled():
                self._release_slot()

        try:
            job = self._executor.submit(run_submitted)
        except BaseException:
            self._release_slot()
            raise

        job.add_done_callback(on_done)

        try:
            result = await asyncio.wait_for(
                asyncio.wrap_future(job), timeout=effective_timeout
            )
        except asyncio.TimeoutError:
            self.timed_out += 1
            raise InferenceTimeoutError(
                f"Inference operation timed out after {effective_timeout}s"
            )
        except Exception:
            self.completed += 1
            raise
        self.completed += 1
        return result

    def _take_slot(self) -> bool:
        """Take one slot, or return False if none is free."""
        with self._slots_lock:
            if self._in_flight >= self.capacity:
                return False
            self._in_flight += 1
            return True

    def _release_slot(self) -> None:
        """Give back one slot. Safe to call from any thread."""
        with self._slots_lock:
            self._in_flight -= 1

    def shutdown(self, wait: bool = True) -> None:
        """Shutdown the thread pool.

        Args:
            wait: If True, wait for all pending tasks to complete.
        """
        self._is_shutdown = True
        self._executor.shutdown(wait=wait)
