from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

import pytest

from filelock import AsyncFileLock, AsyncSoftFileLock, BaseAsyncFileLock, Timeout

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.parametrize("path_type", [str, PurePath, Path])
@pytest.mark.parametrize("filename", ["a", "new/b", "new2/new3/c"])
@pytest.mark.asyncio
async def test_simple(
    lock_type: type[BaseAsyncFileLock],
    path_type: type[str | Path],
    filename: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    # test lock creation by passing a `str`
    lock_path = tmp_path / filename
    lock = lock_type(path_type(lock_path))
    async with lock as locked:
        assert lock.is_locked
        assert lock is locked
    assert not lock.is_locked

    assert caplog.messages == [
        f"Attempting to acquire lock {id(lock)} on {lock_path}",
        f"Lock {id(lock)} acquired on {lock_path}",
        f"Attempting to release lock {id(lock)} on {lock_path}",
        f"Lock {id(lock)} released on {lock_path}",
    ]
    assert [r.levelno for r in caplog.records] == [logging.DEBUG, logging.DEBUG, logging.DEBUG, logging.DEBUG]
    assert [r.name for r in caplog.records] == ["filelock", "filelock", "filelock", "filelock"]
    assert logging.getLogger("filelock").level == logging.NOTSET


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.parametrize("path_type", [str, PurePath, Path])
@pytest.mark.parametrize("filename", ["a", "new/b", "new2/new3/c"])
@pytest.mark.asyncio
async def test_acquire(
    lock_type: type[BaseAsyncFileLock],
    path_type: type[str | Path],
    filename: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    # test lock creation by passing a `str`
    lock_path = tmp_path / filename
    lock = lock_type(path_type(lock_path))
    async with await lock.acquire() as locked:
        assert lock.is_locked
        assert lock is locked
    assert not lock.is_locked

    assert caplog.messages == [
        f"Attempting to acquire lock {id(lock)} on {lock_path}",
        f"Lock {id(lock)} acquired on {lock_path}",
        f"Attempting to release lock {id(lock)} on {lock_path}",
        f"Lock {id(lock)} released on {lock_path}",
    ]
    assert [r.levelno for r in caplog.records] == [logging.DEBUG, logging.DEBUG, logging.DEBUG, logging.DEBUG]
    assert [r.name for r in caplog.records] == ["filelock", "filelock", "filelock", "filelock"]
    assert logging.getLogger("filelock").level == logging.NOTSET


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_non_blocking(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    # raises Timeout error when the lock cannot be acquired
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))
    lock_3 = lock_type(str(lock_path), blocking=False)
    lock_4 = lock_type(str(lock_path), timeout=0)
    lock_5 = lock_type(str(lock_path), blocking=False, timeout=-1)

    # acquire lock 1
    await lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked
    assert not lock_3.is_locked
    assert not lock_4.is_locked
    assert not lock_5.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        await lock_2.acquire(blocking=False)
    assert not lock_2.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `blocking=False` lock 3 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        await lock_3.acquire()
    assert not lock_3.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `blocking=False` lock 3 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        async with lock_3:
            pass
    assert not lock_3.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=0` lock 4 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        await lock_4.acquire()
    assert not lock_4.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=0` lock 4 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        async with lock_4:
            pass
    assert not lock_4.is_locked
    assert lock_1.is_locked

    # blocking precedence over timeout
    # try to acquire pre-parametrized `timeout=-1,blocking=False` lock 5 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        await lock_5.acquire()
    assert not lock_5.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=-1,blocking=False` lock 5 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        async with lock_5:
            pass
    assert not lock_5.is_locked
    assert lock_1.is_locked

    # release lock 1
    await lock_1.release()
    assert not lock_1.is_locked
    assert not lock_2.is_locked
    assert not lock_3.is_locked
    assert not lock_4.is_locked
    assert not lock_5.is_locked


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.parametrize("thread_local", [True, False])
@pytest.mark.asyncio
async def test_non_executor(lock_type: type[BaseAsyncFileLock], thread_local: bool, tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path), thread_local=thread_local, run_in_executor=False)
    async with lock as locked:
        assert lock.is_locked
        assert lock is locked
    assert not lock.is_locked


@pytest.mark.asyncio
async def test_coroutine_function(tmp_path: Path) -> None:
    acquired = released = False

    class AioFileLock(BaseAsyncFileLock):
        async def _acquire(self) -> None:  # type: ignore[override]
            nonlocal acquired
            acquired = True
            self._context.lock_file_fd = 1

        async def _release(self) -> None:  # type: ignore[override]
            nonlocal released
            released = True
            self._context.lock_file_fd = None

    lock = AioFileLock(str(tmp_path / "a"))
    await lock.acquire()
    assert acquired
    assert not released
    await lock.release()
    assert acquired
    assert released


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_wait_message_logged(
    lock_type: type[BaseAsyncFileLock], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    lock_path = tmp_path / "a"
    first_lock = lock_type(str(lock_path))
    second_lock = lock_type(str(lock_path), timeout=0.2)

    # Hold the lock so second_lock has to wait
    await first_lock.acquire()
    with pytest.raises(Timeout):
        await second_lock.acquire()
    assert any("waiting" in msg for msg in caplog.messages)


@pytest.mark.parametrize("lock_type", [AsyncSoftFileLock, AsyncFileLock])
@pytest.mark.asyncio
async def test_attempting_to_acquire_branch(
    lock_type: type[BaseAsyncFileLock], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    lock = lock_type(str(tmp_path / "a"))
    await lock.acquire()
    assert any("Attempting to acquire lock" in m for m in caplog.messages)
    await lock.release()


@pytest.mark.asyncio
async def test_thread_local_run_in_executor(tmp_path: Path) -> None:  # noqa: RUF029
    with pytest.raises(ValueError, match="run_in_executor is not supported when thread_local is True"):
        AsyncSoftFileLock(str(tmp_path / "a"), thread_local=True, run_in_executor=True)


@pytest.mark.parametrize("lock_type", [AsyncSoftFileLock, AsyncFileLock])
@pytest.mark.asyncio
async def test_attempting_to_acquire(
    lock_type: type[BaseAsyncFileLock], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    lock = lock_type(str(tmp_path / "a.lock"), run_in_executor=False)
    await lock.acquire(timeout=0.1)
    assert any("Attempting to acquire lock" in m for m in caplog.messages)
    await lock.release()


@pytest.mark.parametrize("lock_type", [AsyncSoftFileLock, AsyncFileLock])
@pytest.mark.asyncio
async def test_attempting_to_release(
    lock_type: type[BaseAsyncFileLock], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    lock = lock_type(str(tmp_path / "a.lock"), run_in_executor=False)

    await lock.acquire(timeout=0.1)  # lock_counter = 1, is_locked = True
    await lock.acquire(timeout=0.1)  # lock_counter = 2 (reentrant)
    await lock.release(force=True)

    assert any("Attempting to release lock" in m for m in caplog.messages)
    assert any("released" in m for m in caplog.messages)


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_release_early_exit_when_unlocked(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), run_in_executor=False)
    assert not lock.is_locked
    await lock.release()
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_release_nonzero_counter_exit(
    lock_type: type[BaseAsyncFileLock], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    lock = lock_type(str(tmp_path / "a.lock"), run_in_executor=False)
    await lock.acquire()
    await lock.acquire()
    await lock.release()  # counter goes 2→1
    assert lock.lock_counter == 1
    assert lock.is_locked
    assert not any("Attempting to release" in m for m in caplog.messages)
    await lock.release()


# --- task_owned mode ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_reentrant_same_task(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    async with lock:
        assert lock.is_locked
        assert lock.lock_counter == 1
        await lock.acquire()
        assert lock.lock_counter == 2
        await lock.release()
        assert lock.lock_counter == 1
        assert lock.is_locked
    assert not lock.is_locked
    assert lock.lock_counter == 0


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_acquire_proxy_shares_owner(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    async with await lock.acquire() as locked:
        assert locked is lock
        assert lock.is_locked
        async with lock:
            assert lock.lock_counter == 2
        assert lock.lock_counter == 1
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_other_task_waits(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    holder_ready = asyncio.Event()
    holder_release = asyncio.Event()
    outcome: list[str] = []

    async def holder() -> None:
        async with lock:
            holder_ready.set()
            await holder_release.wait()

    async def other() -> None:
        await holder_ready.wait()
        try:
            await lock.acquire(blocking=False)
        except Timeout:
            outcome.append("timeout")
        else:  # pragma: no cover - should not happen
            outcome.append("acquired")
            await lock.release()

    holder_task = asyncio.create_task(holder())
    other_task = asyncio.create_task(other())
    await other_task
    assert lock.is_locked
    holder_release.set()
    await holder_task
    assert outcome == ["timeout"]
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_waits_for_last_level(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    await lock.acquire()
    await lock.acquire()
    order: list[str] = []

    async def other() -> None:
        async with lock:
            order.append("other")

    waiter = asyncio.create_task(other())
    await asyncio.sleep(0.1)
    assert order == []
    await lock.release()
    assert order == []
    await lock.release()
    await waiter
    assert order == ["other"]


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_timeout(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    results: list[str] = []

    async def other() -> None:
        try:
            await lock.acquire(timeout=0.15)
        except Timeout:
            results.append("timeout")

    started = time.perf_counter()
    await lock.acquire()
    await asyncio.create_task(other())
    elapsed = time.perf_counter() - started
    assert results == ["timeout"]
    assert elapsed >= 0.15
    assert lock.is_locked
    assert lock.lock_counter == 1
    await lock.release()


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_timeout_zero_single_attempt(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    first = lock_type(str(lock_path), task_owned=True)
    second = lock_type(str(lock_path), task_owned=True)
    await first.acquire()
    with pytest.raises(Timeout):
        await second.acquire(timeout=0)
    await first.release()
    # Once the first released, a one-shot attempt succeeds.
    await second.acquire(blocking=False)
    assert second.is_locked
    await second.release()


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_release_other_task(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    await lock.acquire()

    async def other() -> None:
        with pytest.raises(RuntimeError, match="held by another task"):
            await lock.release()
        with pytest.raises(RuntimeError, match="held by another task"):
            await lock.release(force=True)

    await asyncio.create_task(other())
    assert lock.is_locked
    await lock.release()
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_release_when_unlocked(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    assert not lock.is_locked
    await lock.release()
    assert not lock.is_locked
    await lock.release(force=True)
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_force_release(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    await lock.acquire()
    await lock.acquire()
    assert lock.lock_counter == 2
    await lock.release(force=True)
    assert not lock.is_locked
    assert lock.lock_counter == 0


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_cancel_waiter_keeps_holder(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    await lock.acquire()
    waiting = asyncio.Event()

    async def other() -> None:
        waiting.set()
        await lock.acquire()

    waiter = asyncio.create_task(other())
    await waiting.wait()
    await asyncio.sleep(0.05)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    # The holder is untouched and can still release.
    assert lock.is_locked
    await lock.release()
    assert not lock.is_locked
    await lock.acquire(blocking=False)
    await lock.release()


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_cancel_waiter_immediate(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    await lock.acquire()
    waiting = asyncio.Event()

    async def other() -> None:
        waiting.set()
        with pytest.raises(asyncio.CancelledError):
            await lock.acquire()
        raise asyncio.CancelledError

    waiter = asyncio.create_task(other())
    await waiting.wait()
    await asyncio.sleep(0.05)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await lock.release()


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_run_in_executor_false(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True, run_in_executor=False)
    outcomes: list[str] = []

    async def other() -> None:
        try:
            await lock.acquire(blocking=False)
        except Timeout:
            outcomes.append("timeout")

    await lock.acquire()
    assert lock.is_locked
    await asyncio.create_task(other())
    assert outcomes == ["timeout"]
    await lock.acquire()
    assert lock.lock_counter == 2
    await lock.release()
    await lock.release()
    assert not lock.is_locked
    await lock.acquire(blocking=False)
    await lock.release()


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_cleanup_allows_other_instance(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    owned = lock_type(str(lock_path), task_owned=True)
    await owned.acquire()
    await owned.release()
    assert not owned.is_locked
    other = lock_type(str(lock_path))
    await other.acquire(timeout=1)
    assert other.is_locked
    await other.release()


@pytest.mark.asyncio
async def test_task_owned_soft_removes_lock_file(tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    lock = AsyncSoftFileLock(str(lock_path), task_owned=True)
    await lock.acquire()
    assert lock_path.exists()
    await lock.release()
    assert not lock_path.exists()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"thread_local": True, "run_in_executor": False}, "thread_local is not supported when task_owned is True"),
        ({"is_singleton": True}, "is_singleton is not supported when task_owned is True"),
    ],
)
@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
def test_task_owned_incompatible_arguments(
    lock_type: type[BaseAsyncFileLock], kwargs: dict[str, Any], match: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=match):
        lock_type(str(tmp_path / "a.lock"), task_owned=True, **kwargs)


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
def test_task_owned_default_off(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"))
    assert not lock.task_owned


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_is_locked_and_counter(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    assert not lock.is_locked
    assert lock.lock_counter == 0
    await lock.acquire()
    assert lock.is_locked
    assert lock.lock_counter == 1
    await lock.release()
    assert not lock.is_locked
    assert lock.lock_counter == 0


def _task_owned_subclass(
    base: type[BaseAsyncFileLock],
    *,
    acquire_gate: threading.Event | None = None,
    release_gate: threading.Event | None = None,
) -> Callable[..., Any]:
    """Create a lock subclass whose backend can be paused, to exercise executor races deterministically."""
    acquire_done = threading.Event()
    release_started = threading.Event()
    release_finished = threading.Event()

    class SlowLock(base):  # type: ignore[valid-type, misc]
        def __init__(  # noqa: PLR0913
            self,
            lock_file: str,
            timeout: float = -1,
            mode: int = 0o644,
            thread_local: bool = False,
            *,
            blocking: bool = True,
            is_singleton: bool = False,
            loop: asyncio.AbstractEventLoop | None = None,
            run_in_executor: bool = True,
            executor: ThreadPoolExecutor | None = None,
        ) -> None:
            super().__init__(
                lock_file,
                timeout,
                mode,
                thread_local,
                blocking=blocking,
                is_singleton=is_singleton,
                loop=loop,
                run_in_executor=run_in_executor,
                executor=executor,
                task_owned=True,
            )
            self.acquire_gate = acquire_gate
            self.release_gate = release_gate
            self.acquire_done = acquire_done
            self.release_started = release_started
            self.release_finished = release_finished

        def _acquire(self) -> None:
            if self.acquire_gate is not None:
                self.acquire_gate.wait()
            super()._acquire()
            self.acquire_done.set()

        def _release(self) -> None:
            self.release_started.set()
            if self.release_gate is not None:
                self.release_gate.wait()
            super()._release()
            self.release_finished.set()

    return SlowLock


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_late_acquire_after_timeout(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    gate = threading.Event()
    executor = ThreadPoolExecutor(max_workers=4)
    try:
        lock = _task_owned_subclass(lock_type, acquire_gate=gate)(str(tmp_path / "a.lock"), executor=executor)
        with pytest.raises(Timeout):
            await lock.acquire(timeout=0.1)
        assert not lock.is_locked
        # The executor acquire is still blocked; the backend must not be considered held nor handed to another task.
        assert lock._busy  # noqa: SLF001
        outcomes: list[str] = []

        async def other() -> None:
            try:
                await lock.acquire(timeout=0.1)
            except Timeout:
                outcomes.append("timeout")
            else:  # pragma: no cover - should not happen
                outcomes.append("acquired")
                await lock.release()

        waiter = asyncio.create_task(other())
        await asyncio.sleep(0.05)
        gate.set()
        await asyncio.wait_for(waiter, 2)
        # The timed-out task never became the owner; only the other task may have (after the late acquire returned).
        assert outcomes in (["timeout"], ["acquired"])
        assert lock.acquire_done.is_set()
        # Once the late acquire settled, the backend was returned and another instance can take the hard lock.
        if lock.is_locked:
            await lock.release()
        other_instance = lock_type(str(tmp_path / "a.lock"))
        await other_instance.acquire(timeout=1)
        assert other_instance.is_locked
        await other_instance.release()
    finally:
        gate.set()
        executor.shutdown(wait=False)


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_late_acquire_after_cancel(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    gate = threading.Event()
    executor = ThreadPoolExecutor(max_workers=4)
    try:
        lock = _task_owned_subclass(lock_type, acquire_gate=gate)(str(tmp_path / "a.lock"), executor=executor)
        task = asyncio.create_task(lock.acquire())
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not lock.is_locked
        gate.set()
        for _ in range(200):
            if not lock._busy:  # noqa: SLF001
                break
            await asyncio.sleep(0.01)
        assert lock.acquire_done.is_set()
        other_instance = lock_type(str(tmp_path / "a.lock"))
        await other_instance.acquire(timeout=1)
        await other_instance.release()
    finally:
        gate.set()
        executor.shutdown(wait=False)


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_release_completes_after_cancel(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    gate = threading.Event()
    executor = ThreadPoolExecutor(max_workers=4)
    try:
        lock = _task_owned_subclass(lock_type, release_gate=gate)(str(tmp_path / "a.lock"), executor=executor)
        outcomes: list[str] = []

        async def holder() -> None:
            await lock.acquire()
            await lock.release()

        release_task = asyncio.create_task(holder())
        for _ in range(200):
            if lock.release_started.is_set():
                break
            await asyncio.sleep(0.01)
        assert lock.release_started.is_set()

        async def waiter() -> None:
            await lock.acquire(timeout=2)
            outcomes.append("acquired")
            await lock.release()

        waiter_task = asyncio.create_task(waiter())
        await asyncio.sleep(0.1)
        assert outcomes == []
        release_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await release_task
        gate.set()
        await asyncio.wait_for(waiter_task, 3)
        assert outcomes == ["acquired"]
        assert lock.release_finished.is_set()
    finally:
        gate.set()
        executor.shutdown(wait=False)


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_rejects_different_event_loop(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    await lock.acquire()
    await lock.release()

    errors: list[str] = []

    def use_other_loop() -> None:
        async def run() -> None:
            try:
                await lock.acquire()
            except RuntimeError as exception:
                errors.append(str(exception))

        asyncio.run(run())

    thread = threading.Thread(target=use_other_loop)
    thread.start()
    thread.join()
    assert len(errors) == 1
    assert "different event loop" in errors[0]


@pytest.mark.asyncio
async def test_task_owned_coroutine_backend(tmp_path: Path) -> None:
    class AioFileLock(BaseAsyncFileLock):
        async def _acquire(self) -> None:  # type: ignore[override]
            await asyncio.sleep(0)
            self._context.lock_file_fd = 1

        async def _release(self) -> None:  # type: ignore[override]
            await asyncio.sleep(0)
            self._context.lock_file_fd = None

    lock = AioFileLock(str(tmp_path / "a"), task_owned=True)
    async with lock:
        await lock.acquire()
        assert lock.lock_counter == 2
        await lock.release()
    assert not lock.is_locked

    order: list[str] = []

    async def other() -> None:
        async with lock:
            order.append("other")

    async with lock:
        waiter = asyncio.create_task(other())
        await asyncio.sleep(0.05)
        assert order == []
    await waiter
    assert order == ["other"]


@pytest.mark.parametrize("lock_type", [AsyncFileLock, AsyncSoftFileLock])
@pytest.mark.asyncio
async def test_task_owned_fifo_order(lock_type: type[BaseAsyncFileLock], tmp_path: Path) -> None:
    lock = lock_type(str(tmp_path / "a.lock"), task_owned=True)
    order: list[int] = []

    async def worker(number: int) -> None:
        async with lock:
            order.append(number)
            await asyncio.sleep(0.01)

    tasks = [asyncio.create_task(worker(number)) for number in range(5)]
    await asyncio.gather(*tasks)
    assert order == [0, 1, 2, 3, 4]
