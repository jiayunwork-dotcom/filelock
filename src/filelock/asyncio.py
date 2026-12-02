"""An asyncio-based implementation of the file lock."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from inspect import iscoroutinefunction
from threading import local
from typing import TYPE_CHECKING, Any, Callable, NoReturn, cast

from ._api import BaseFileLock, FileLockContext, FileLockMeta
from ._error import Timeout
from ._soft import SoftFileLock
from ._unix import UnixFileLock
from ._windows import WindowsFileLock

if TYPE_CHECKING:
    import sys
    from concurrent import futures
    from types import TracebackType

    if sys.version_info >= (3, 11):  # pragma: no cover (py311+)
        from typing import Self
    else:  # pragma: no cover (<py311)
        from typing_extensions import Self


_LOGGER = logging.getLogger("filelock")

#: Sentinel used as the owner identity when the lock is used outside of an asyncio task.
_NOT_A_TASK = object()


@dataclass(eq=False)
class _TaskWaiter:
    """A task waiting for its turn to attempt to acquire the backend lock."""

    #: The task (or :data:`_NOT_A_TASK`) that is waiting.
    task: object
    #: Signalled whenever the lock state changes and the waiter should re-check.
    event: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class AsyncFileLockContext(FileLockContext):
    """A dataclass which holds the context for a ``BaseAsyncFileLock`` object."""

    #: Whether run in executor
    run_in_executor: bool = True

    #: The executor
    executor: futures.Executor | None = None

    #: The loop
    loop: asyncio.AbstractEventLoop | None = None


class AsyncThreadLocalFileContext(AsyncFileLockContext, local):
    """A thread local version of the ``FileLockContext`` class."""


class AsyncAcquireReturnProxy:
    """A context-aware object that will release the lock file when exiting."""

    def __init__(self, lock: BaseAsyncFileLock) -> None:  # noqa: D107
        self.lock = lock

    async def __aenter__(self) -> BaseAsyncFileLock:  # noqa: D105
        return self.lock

    async def __aexit__(  # noqa: D105
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.lock.release()


class AsyncFileLockMeta(FileLockMeta):
    def __call__(  # type: ignore[override] # noqa: PLR0913
        cls,  # noqa: N805
        lock_file: str | os.PathLike[str],
        timeout: float = -1,
        mode: int = 0o644,
        thread_local: bool = False,  # noqa: FBT001, FBT002
        *,
        blocking: bool = True,
        is_singleton: bool = False,
        loop: asyncio.AbstractEventLoop | None = None,
        run_in_executor: bool = True,
        executor: futures.Executor | None = None,
        task_owned: bool = False,
    ) -> BaseAsyncFileLock:
        if thread_local and run_in_executor:
            msg = "run_in_executor is not supported when thread_local is True"
            raise ValueError(msg)
        if task_owned and thread_local:
            msg = "thread_local is not supported when task_owned is True"
            raise ValueError(msg)
        if task_owned and is_singleton:
            msg = "is_singleton is not supported when task_owned is True"
            raise ValueError(msg)
        instance = super().__call__(
            lock_file=lock_file,
            timeout=timeout,
            mode=mode,
            thread_local=thread_local,
            blocking=blocking,
            is_singleton=is_singleton,
            loop=loop,
            run_in_executor=run_in_executor,
            executor=executor,
            task_owned=task_owned,
        )
        return cast("BaseAsyncFileLock", instance)


class BaseAsyncFileLock(BaseFileLock, metaclass=AsyncFileLockMeta):
    """Base class for asynchronous file locks."""

    def __init__(  # noqa: PLR0913
        self,
        lock_file: str | os.PathLike[str],
        timeout: float = -1,
        mode: int = 0o644,
        thread_local: bool = False,  # noqa: FBT001, FBT002
        *,
        blocking: bool = True,
        is_singleton: bool = False,
        loop: asyncio.AbstractEventLoop | None = None,
        run_in_executor: bool = True,
        executor: futures.Executor | None = None,
        task_owned: bool = False,
    ) -> None:
        """
        Create a new lock object.

        :param lock_file: path to the file
        :param timeout: default timeout when acquiring the lock, in seconds. It will be used as fallback value in \
            the acquire method, if no timeout value (``None``) is given. If you want to disable the timeout, set it \
            to a negative value. A timeout of 0 means that there is exactly one attempt to acquire the file lock.
        :param mode: file permissions for the lockfile
        :param thread_local: Whether this object's internal context should be thread local or not. If this is set to \
            ``False`` then the lock will be reentrant across threads.
        :param blocking: whether the lock should be blocking or not
        :param is_singleton: If this is set to ``True`` then only one instance of this class will be created \
            per lock file. This is useful if you want to use the lock object for reentrant locking without needing \
            to pass the same object around.
        :param loop: The event loop to use. If not specified, the running event loop will be used.
        :param run_in_executor: If this is set to ``True`` then the lock will be acquired in an executor.
        :param executor: The executor to use. If not specified, the default executor will be used.
        :param task_owned: If this is set to ``True`` then the lock is reentrant only within the asyncio task that \
            acquired it, instead of across every user of this instance. Other tasks running on the same event loop \
            have to wait until the owning task releases the lock. Cannot be combined with ``thread_local`` or \
            ``is_singleton``.

        .. versionchanged:: 3.20.0

            Added the ``task_owned`` parameter.
        """
        self._is_thread_local = thread_local
        self._is_singleton = is_singleton
        self._is_task_owned = task_owned

        # Create the context. Note that external code should not work with the context directly and should instead use
        # properties of this class.
        kwargs: dict[str, Any] = {
            "lock_file": os.fspath(lock_file),
            "timeout": timeout,
            "mode": mode,
            "blocking": blocking,
            "loop": loop,
            "run_in_executor": run_in_executor,
            "executor": executor,
        }
        self._context: AsyncFileLockContext = (AsyncThreadLocalFileContext if thread_local else AsyncFileLockContext)(
            **kwargs
        )
        if task_owned:
            self._init_task_owned()

    @property
    def run_in_executor(self) -> bool:
        """::return: whether run in executor."""
        return self._context.run_in_executor

    @property
    def executor(self) -> futures.Executor | None:
        """::return: the executor."""
        return self._context.executor

    @executor.setter
    def executor(self, value: futures.Executor | None) -> None:  # pragma: no cover
        """
        Change the executor.

        :param value: the new executor or ``None``
        :type value: futures.Executor | None

        """
        self._context.executor = value

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        """::return: the event loop."""
        return self._context.loop

    @property
    def task_owned(self) -> bool:
        """::return: whether the lock is reentrant per asyncio task rather than per instance."""
        return self._is_task_owned

    @property
    def is_locked(self) -> bool:
        """:return: whether the lock currently has a holder."""
        if self._is_task_owned:
            return getattr(self, "_owner", None) is not None
        return self._context.lock_file_fd is not None

    @property
    def lock_counter(self) -> int:
        """:return: the number of successful acquisitions made by the current holder."""
        if self._is_task_owned:
            return getattr(self, "_owner_counter", 0) if getattr(self, "_owner", None) is not None else 0
        return self._context.lock_counter

    def _init_task_owned(self) -> None:
        """Set up the per-task ownership state (only used when ``task_owned=True``)."""
        #: The task that currently holds the backend lock, ``None`` when nobody holds it.
        self._owner: object | None = None
        #: Number of successful acquisitions made by :attr:`_owner`.
        self._owner_counter = 0
        #: Tasks queued for their next acquisition attempt, in arrival order.
        self._task_waiters: deque[_TaskWaiter] = deque()
        #: Whether a backend acquisition or release is currently in progress. While set, no other task may take
        #: ownership; this covers e.g. an executor acquire that outlives a cancelled waiter.
        self._busy = False
        #: Strong references to background tasks so they cannot be garbage collected while running.
        self._background: set[asyncio.Task[None]] = set()
        #: The event loop this lock is bound to once first used (task owned locks only support one loop).
        self._bound_loop: asyncio.AbstractEventLoop | None = None

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        """
        Bind the lock to the running event loop on first use and reject use from any other loop.

        :return: the event loop this lock is bound to
        :raises RuntimeError: if the lock is used from a different event loop than it was first used from

        """
        loop = self.loop or asyncio.get_running_loop()
        if self._bound_loop is None:
            self._bound_loop = loop
        elif self._bound_loop is not loop:
            msg = f"The task owned file lock '{self.lock_file}' cannot be used from a different event loop"
            raise RuntimeError(msg)
        return loop

    @staticmethod
    def _current_owner() -> object:
        """::return: the identity of the calling task, or a shared sentinel when not in a task."""
        return asyncio.current_task() or _NOT_A_TASK

    def _notify_task_waiters(self) -> None:
        """Wake every queued task so it can re-check whether it is its turn."""
        for waiter in self._task_waiters:
            waiter.event.set()

    def _discard_waiter(self, waiter: _TaskWaiter) -> None:
        """Remove a waiter from the queue and let the others know the state changed."""
        with contextlib.suppress(ValueError):
            self._task_waiters.remove(waiter)
        self._notify_task_waiters()

    def _track(self, task: asyncio.Task[None]) -> None:
        """Keep a strong reference to a background task until it finishes and consume its exception."""
        self._background.add(task)

        def _done(done: asyncio.Task[None]) -> None:
            self._background.discard(done)
            with contextlib.suppress(BaseException):
                done.exception()

        task.add_done_callback(_done)

    async def _attempt_backend_acquire(self, deadline: float | None) -> bool:
        """
        Attempt to take the backend lock on behalf of the current task.

        :param deadline: when the caller must stop waiting, or ``None`` to wait as long as needed
        :return: whether this attempt actually obtained the backend lock

        """
        self._busy = True
        loop = self._bind_loop()
        if iscoroutinefunction(self._acquire):
            future: asyncio.Future[Any] = asyncio.ensure_future(self._acquire())
        elif self.run_in_executor:
            future = asyncio.wrap_future(loop.run_in_executor(self.executor, self._acquire))
        else:
            # A synchronous call that never suspends, so it cannot be interrupted halfway through.
            try:
                self._acquire()
            finally:
                self._busy = False
                self._notify_task_waiters()
            return self._context.lock_file_fd is not None

        try:
            if deadline is None:
                await asyncio.shield(future)
            else:
                remaining = max(0.0, deadline - time.perf_counter())
                try:
                    await asyncio.wait_for(asyncio.shield(future), remaining)
                except asyncio.TimeoutError:
                    # The acquire is still running; hand back whatever it produces and report failure.
                    self._schedule_late_backend_release(future)
                    return False
        except asyncio.CancelledError:
            # The executor may still take the lock after we were cancelled; make sure it is handed back.
            self._schedule_late_backend_release(future)
            raise
        except BaseException:
            self._busy = False
            self._notify_task_waiters()
            raise
        self._busy = False
        self._notify_task_waiters()
        return self._context.lock_file_fd is not None

    def _schedule_late_backend_release(self, future: asyncio.Future[Any]) -> None:
        """Return a backend lock obtained by an acquire attempt whose requester timed out or was cancelled."""

        async def finish() -> None:
            with contextlib.suppress(BaseException):
                await asyncio.shield(future)
            try:
                if self._context.lock_file_fd is not None:
                    await self._run_internal_method(self._release)
            finally:
                self._busy = False
                self._notify_task_waiters()

        self._track(self._bind_loop().create_task(finish()))

    async def _acquire_task_owned(
        self,
        timeout: float,
        poll_interval: float,
        blocking: bool,  # noqa: FBT001
    ) -> None:
        """Acquisition path used when ``task_owned=True``."""
        owner = self._current_owner()
        self._bind_loop()
        lock_id = id(self)
        lock_filename = self.lock_file
        one_shot = not blocking or timeout == 0
        deadline = time.perf_counter() if one_shot else (None if timeout < 0 else time.perf_counter() + timeout)

        waiter: _TaskWaiter | None = None
        try:
            while True:
                if self._owner is owner:
                    # Reentrant acquisition by the owning task; no backend operation required.
                    if waiter is not None:
                        self._discard_waiter(waiter)
                    _LOGGER.debug("Lock %s re-acquired on %s", lock_id, lock_filename)
                    self._owner_counter += 1
                    return

                if waiter is None:
                    waiter = _TaskWaiter(task=owner)
                    self._task_waiters.append(waiter)

                at_head = self._owner is None and not self._busy and self._task_waiters[0] is waiter
                still_in_time = one_shot or deadline is None or time.perf_counter() < deadline
                if at_head and still_in_time and await self._try_take_backend(owner, waiter, one_shot, deadline):
                    return

                if one_shot:
                    _LOGGER.debug("Failed to immediately acquire lock %s on %s", lock_id, lock_filename)
                    raise Timeout(lock_filename)  # noqa: TRY301
                if deadline is not None and time.perf_counter() >= deadline:
                    _LOGGER.debug("Timeout on acquiring lock %s on %s", lock_id, lock_filename)
                    raise Timeout(lock_filename)  # noqa: TRY301

                msg = "Lock %s not acquired on %s, waiting %s seconds ..."
                _LOGGER.debug(msg, lock_id, lock_filename, poll_interval)
                await self._wait_for_turn(waiter, deadline, poll_interval, lock_filename)
        except BaseException:
            if waiter is not None:
                self._discard_waiter(waiter)
            raise

    async def _try_take_backend(
        self,
        owner: object,
        waiter: _TaskWaiter,
        one_shot: bool,  # noqa: FBT001
        deadline: float | None,
    ) -> bool:
        """
        Attempt to take the backend lock and, if successful, become the owner.

        :return: whether the backend lock was obtained

        """
        _LOGGER.debug("Attempting to acquire lock %s on %s", id(self), self.lock_file)
        # A one-shot request performs exactly one (non-blocking at the backend) attempt and must not be abandoned
        # half-way; timed requests may give up on an in-flight attempt at the deadline.
        if not await self._attempt_backend_acquire(None if one_shot else deadline):
            return False
        self._discard_waiter(waiter)
        self._owner = owner
        self._owner_counter = 1
        self._notify_task_waiters()
        _LOGGER.debug("Lock %s acquired on %s", id(self), self.lock_file)
        return True

    @staticmethod
    async def _wait_for_turn(
        waiter: _TaskWaiter,
        deadline: float | None,
        poll_interval: float,
        lock_filename: str,
    ) -> None:
        """Wait for a queue change, a poll interval, or the deadline to elapse."""
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise Timeout(lock_filename)
            wait_time = min(poll_interval, remaining)
        else:
            wait_time = poll_interval
        waiter.event.clear()
        try:
            await asyncio.wait_for(waiter.event.wait(), wait_time)
        except asyncio.TimeoutError:
            if deadline is not None and time.perf_counter() >= deadline:
                raise Timeout(lock_filename) from None

    async def _release_task_owned(self, force: bool) -> None:  # noqa: FBT001
        """Release path used when ``task_owned=True``."""
        self._bind_loop()
        owner = self._current_owner()
        if self._owner is not owner:
            if self._owner is None:
                # Nothing is held: releasing is a no-op.
                return
            msg = f"The file lock '{self.lock_file}' is held by another task and cannot be released from this one."
            raise RuntimeError(msg)

        if not force:
            self._owner_counter -= 1
            if self._owner_counter > 0:
                return

        # The final level: hand the backend lock back. Once started this must run to completion even if the
        # calling task is cancelled, and the next waiter must keep waiting until it is done.
        self._owner = None
        self._owner_counter = 0
        self._busy = True
        release_task = self._bind_loop().create_task(self._release_backend())
        self._track(release_task)
        await asyncio.shield(release_task)

    async def _release_backend(self) -> None:
        """Release the backend lock and unblock the next waiter."""
        lock_id, lock_filename = id(self), self.lock_file
        try:
            if self._context.lock_file_fd is not None:
                _LOGGER.debug("Attempting to release lock %s on %s", lock_id, lock_filename)
                await self._run_internal_method(self._release)
                _LOGGER.debug("Lock %s released on %s", lock_id, lock_filename)
        finally:
            self._busy = False
            self._notify_task_waiters()

    async def acquire(  # type: ignore[override]
        self,
        timeout: float | None = None,
        poll_interval: float = 0.05,
        *,
        blocking: bool | None = None,
    ) -> AsyncAcquireReturnProxy:
        """
        Try to acquire the file lock.

        :param timeout: maximum wait time for acquiring the lock, ``None`` means use the default
            :attr:`~BaseFileLock.timeout` is and if ``timeout < 0``, there is no timeout and
            this method will block until the lock could be acquired
        :param poll_interval: interval of trying to acquire the lock file
        :param blocking: defaults to True. If False, function will return immediately if it cannot obtain a lock on the
         first attempt. Otherwise, this method will block until the timeout expires or the lock is acquired.
        :raises Timeout: if fails to acquire lock within the timeout period
        :return: a context object that will unlock the file when the context is exited

        .. code-block:: python

            # You can use this method in the context manager (recommended)
            with lock.acquire():
                pass

            # Or use an equivalent try-finally construct:
            lock.acquire()
            try:
                pass
            finally:
                lock.release()

        """
        # Use the default timeout, if no timeout is provided.
        if timeout is None:
            timeout = self._context.timeout

        if blocking is None:
            blocking = self._context.blocking

        if self._is_task_owned:
            await self._acquire_task_owned(timeout, poll_interval, blocking)
            return AsyncAcquireReturnProxy(lock=self)

        # Increment the number right at the beginning. We can still undo it, if something fails.
        self._context.lock_counter += 1

        lock_id = id(self)
        lock_filename = self.lock_file
        start_time = time.perf_counter()
        try:
            while True:
                if not self.is_locked:
                    _LOGGER.debug("Attempting to acquire lock %s on %s", lock_id, lock_filename)
                    await self._run_internal_method(self._acquire)
                if self.is_locked:
                    _LOGGER.debug("Lock %s acquired on %s", lock_id, lock_filename)
                    break
                if blocking is False:
                    _LOGGER.debug("Failed to immediately acquire lock %s on %s", lock_id, lock_filename)
                    raise Timeout(lock_filename)  # noqa: TRY301
                if 0 <= timeout < time.perf_counter() - start_time:
                    _LOGGER.debug("Timeout on acquiring lock %s on %s", lock_id, lock_filename)
                    raise Timeout(lock_filename)  # noqa: TRY301
                msg = "Lock %s not acquired on %s, waiting %s seconds ..."
                _LOGGER.debug(msg, lock_id, lock_filename, poll_interval)
                await asyncio.sleep(poll_interval)
        except BaseException:  # Something did go wrong, so decrement the counter.
            self._context.lock_counter = max(0, self._context.lock_counter - 1)
            raise
        return AsyncAcquireReturnProxy(lock=self)

    async def release(self, force: bool = False) -> None:  # type: ignore[override]  # noqa: FBT001, FBT002
        """
        Releases the file lock. Please note, that the lock is only completely released, if the lock counter is 0.
        Also note, that the lock file itself is not automatically deleted.

        :param force: If true, the lock counter is ignored and the lock is released in every case/

        """
        if self._is_task_owned:
            await self._release_task_owned(force)
            return

        if self.is_locked:
            self._context.lock_counter -= 1

            if self._context.lock_counter == 0 or force:
                lock_id, lock_filename = id(self), self.lock_file

                _LOGGER.debug("Attempting to release lock %s on %s", lock_id, lock_filename)
                await self._run_internal_method(self._release)
                self._context.lock_counter = 0
                _LOGGER.debug("Lock %s released on %s", lock_id, lock_filename)

    async def _run_internal_method(self, method: Callable[[], Any]) -> None:
        if iscoroutinefunction(method):
            await method()
        elif self.run_in_executor:
            loop = self.loop or asyncio.get_running_loop()
            await loop.run_in_executor(self.executor, method)
        else:
            method()

    def __enter__(self) -> NoReturn:
        """
        Replace old __enter__ method to avoid using it.

        NOTE: DO NOT USE `with` FOR ASYNCIO LOCKS, USE `async with` INSTEAD.

        :return: none
        :rtype: NoReturn
        """
        msg = "Do not use `with` for asyncio locks, use `async with` instead."
        raise NotImplementedError(msg)

    async def __aenter__(self) -> Self:
        """
        Acquire the lock.

        :return: the lock object

        """
        await self.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Release the lock.

        :param exc_type: the exception type if raised
        :param exc_value: the exception value if raised
        :param traceback: the exception traceback if raised

        """
        await self.release()

    def __del__(self) -> None:
        """Called when the lock object is deleted."""
        if not hasattr(self, "_context"):
            return
        try:
            loop = self.loop or asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None or not loop.is_running():
            if self._is_task_owned:
                if self._context.lock_file_fd is not None:
                    self._context.lock_file_fd = None
                    with contextlib.suppress(BaseException):
                        self._release()
            elif loop is not None:
                with contextlib.suppress(RuntimeError):
                    loop.run_until_complete(self.release(force=True))
            return
        if self._is_task_owned:
            # The owner may already be gone, so release the backend directly instead of going through the task
            # ownership checks.
            if self._context.lock_file_fd is not None:
                self._track(loop.create_task(self._release_backend()))
        else:
            loop.create_task(self.release(force=True))


class AsyncSoftFileLock(SoftFileLock, BaseAsyncFileLock):
    """Simply watches the existence of the lock file."""


class AsyncUnixFileLock(UnixFileLock, BaseAsyncFileLock):
    """Uses the :func:`fcntl.flock` to hard lock the lock file on unix systems."""


class AsyncWindowsFileLock(WindowsFileLock, BaseAsyncFileLock):
    """Uses the :func:`msvcrt.locking` to hard lock the lock file on windows systems."""


__all__ = [
    "AsyncAcquireReturnProxy",
    "AsyncSoftFileLock",
    "AsyncUnixFileLock",
    "AsyncWindowsFileLock",
    "BaseAsyncFileLock",
]
