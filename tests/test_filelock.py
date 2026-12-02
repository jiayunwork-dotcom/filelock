from __future__ import annotations

import inspect
import json
import logging
import os
import signal
import subprocess  # noqa: S404  # used to spawn the repository's own lock-worker scripts
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from errno import ENOSYS
from inspect import getframeinfo, stack
from pathlib import Path, PurePath
from stat import S_IWGRP, S_IWOTH, S_IWUSR, filemode
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, Union
from uuid import uuid4
from weakref import WeakValueDictionary

import pytest

from filelock import BaseFileLock, FileLock, SoftFileLock, Timeout, UnixFileLock, WindowsFileLock
from filelock._soft import (  # tests exercise the record format directly
    _RECORD_MAGIC,  # noqa: PLC2701
    _RECORD_VERSION,  # noqa: PLC2701
    _process_stat,  # noqa: PLC2701
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pytest_mock import MockerFixture


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.parametrize("path_type", [str, PurePath, Path])
@pytest.mark.parametrize("filename", ["a", "new/b", "new2/new3/c"])
def test_simple(
    lock_type: type[BaseFileLock],
    path_type: type[str | Path],
    filename: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    # test lock creation by passing a `str`
    lock_path = tmp_path / filename
    lock = lock_type(path_type(lock_path))
    with lock as locked:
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


@contextmanager
def make_ro(path: Path) -> Iterator[None]:
    write = S_IWUSR | S_IWGRP | S_IWOTH
    path.chmod(path.stat().st_mode & ~write)
    yield
    path.chmod(path.stat().st_mode | write)


@pytest.fixture
def tmp_path_ro(tmp_path: Path) -> Iterator[Path]:
    with make_ro(tmp_path):
        yield tmp_path


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not have read only folders")
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0,
    reason="Cannot make a read only file (that the current user: root can't read)",
)
def test_ro_folder(lock_type: type[BaseFileLock], tmp_path_ro: Path) -> None:
    lock = lock_type(str(tmp_path_ro / "a"))
    with pytest.raises(PermissionError, match="Permission denied"):
        lock.acquire()


@pytest.fixture
def tmp_file_ro(tmp_path: Path) -> Iterator[Path]:
    filename = tmp_path / "a"
    filename.write_text("")
    with make_ro(filename):
        yield filename


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0,
    reason="Cannot make a read only file (that the current user: root can't read)",
)
def test_ro_file(lock_type: type[BaseFileLock], tmp_file_ro: Path) -> None:
    lock = lock_type(str(tmp_file_ro))
    with pytest.raises(PermissionError, match="Permission denied"):
        lock.acquire()


WindowsOnly = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.parametrize(
    ("expected_error", "match", "bad_lock_file"),
    [
        pytest.param(FileNotFoundError, "No such file or directory:", "", id="blank_filename"),
        pytest.param(ValueError, "embedded null (byte|character)", "\0", id="null_byte"),
        # Should be PermissionError on Windows
        (
            pytest.param(PermissionError, "Permission denied:", ".", id="current_directory")
            if sys.platform == "win32"
            # Should be IsADirectoryError on MacOS and Linux
            else (
                pytest.param(IsADirectoryError, "Is a directory", ".", id="current_directory")
                if sys.platform in {"darwin", "linux"}
                # Should be some type of OSError at least on other operating systems
                else pytest.param(OSError, None, ".", id="current_directory")
            )
        ),
    ]
    + [pytest.param(OSError, "Invalid argument", i, id=f"invalid_{i}", marks=WindowsOnly) for i in '<>:"|?*\a']
    + [pytest.param(PermissionError, "Permission denied:", i, id=f"permission_{i}", marks=WindowsOnly) for i in "/\\"],
)
@pytest.mark.timeout(5)  # timeout in case of infinite loop
def test_bad_lock_file(
    lock_type: type[BaseFileLock],
    expected_error: type[Exception],
    match: str,
    bad_lock_file: str,
) -> None:
    lock = lock_type(bad_lock_file)

    with pytest.raises(expected_error, match=match):
        lock.acquire()


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_context_manager(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is not released before the most outer with statement that locked the lock, is left
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with lock as lock_1:
        assert lock.is_locked
        assert lock is lock_1

        with lock as lock_2:
            assert lock.is_locked
            assert lock is lock_2

            with lock as lock_3:
                assert lock.is_locked
                assert lock is lock_3

            assert lock.is_locked
        assert lock.is_locked
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_acquire(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is not released before the most outer with statement that locked the lock, is left
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with lock.acquire() as lock_1:
        assert lock.is_locked
        assert lock is lock_1

        with lock.acquire() as lock_2:
            assert lock.is_locked
            assert lock is lock_2

            with lock.acquire() as lock_3:
                assert lock.is_locked
                assert lock is lock_3

            assert lock.is_locked
        assert lock.is_locked
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_forced_release(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # acquires the lock using a with-statement and releases the lock before leaving the with-statement
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with lock:
        assert lock.is_locked

        lock.acquire()
        assert lock.is_locked

        lock.release(force=True)
        assert not lock.is_locked
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_contruct(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is re-entrant for a given file even if it is constructed multiple times
    lock_path = tmp_path / "a"

    with lock_type(str(lock_path), is_singleton=True, timeout=2) as lock_1:
        assert lock_1.is_locked

        with lock_type(str(lock_path), is_singleton=True, timeout=2) as lock_2:
            assert lock_2 is lock_1
            assert lock_2.is_locked

        assert lock_1.is_locked

    assert not lock_1.is_locked


_ExcInfoType = Union[tuple[type[BaseException], BaseException, TracebackType], tuple[None, None, None]]


class ExThread(threading.Thread):
    def __init__(self, target: Callable[[], None], name: str) -> None:
        super().__init__(target=target, name=name)
        self.ex: _ExcInfoType | None = None

    def run(self) -> None:
        try:
            super().run()
        except Exception:  # noqa: BLE001 # pragma: no cover
            self.ex = sys.exc_info()  # pragma: no cover

    def join(self, timeout: float | None = None) -> None:
        super().join(timeout=timeout)
        if self.ex is not None:
            raise RuntimeError from self.ex[1]  # pragma: no cover


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_threaded_shared_lock_obj(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # Runs 100 threads, which need the filelock. The lock must be acquired if at least one thread required it and
    # released, as soon as all threads stopped.
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    def thread_work() -> None:
        for _ in range(100):
            with lock:
                assert lock.is_locked

    threads = [ExThread(target=thread_work, name=f"t{i}") for i in range(100)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.skipif(hasattr(sys, "pypy_version_info") and sys.platform == "win32", reason="deadlocks randomly")
def test_threaded_lock_different_lock_obj(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # Runs multiple threads, which acquire the same lock file with a different FileLock object. When thread group 1
    # acquired the lock, thread group 2 must not hold their lock.

    def t_1() -> None:
        for _ in range(1000):
            with lock_1:
                assert lock_1.is_locked
                assert not lock_2.is_locked

    def t_2() -> None:
        for _ in range(1000):
            with lock_2:
                assert not lock_1.is_locked
                assert lock_2.is_locked

    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))
    threads = [(ExThread(t_1, f"t1_{i}"), ExThread(t_2, f"t2_{i}")) for i in range(10)]

    for thread_1, thread_2 in threads:
        thread_1.start()
        thread_2.start()
    for thread_1, thread_2 in threads:
        thread_1.join()
        thread_2.join()

    assert not lock_1.is_locked
    assert not lock_2.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_timeout(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # raises Timeout error when the lock cannot be acquired
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire(timeout=0.1)
    assert not lock_2.is_locked
    assert lock_1.is_locked

    # release lock 1
    lock_1.release()
    assert not lock_1.is_locked
    assert not lock_2.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_non_blocking(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # raises Timeout error when the lock cannot be acquired
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))
    lock_3 = lock_type(str(lock_path), blocking=False)
    lock_4 = lock_type(str(lock_path), timeout=0)
    lock_5 = lock_type(str(lock_path), blocking=False, timeout=-1)

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked
    assert not lock_3.is_locked
    assert not lock_4.is_locked
    assert not lock_5.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire(blocking=False)
    assert not lock_2.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `blocking=False` lock 3 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_3.acquire()
    assert not lock_3.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `blocking=False` lock 3 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."), lock_3:
        pass
    assert not lock_3.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=0` lock 4 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_4.acquire()
    assert not lock_4.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=0` lock 4 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."), lock_4:
        pass
    assert not lock_4.is_locked
    assert lock_1.is_locked

    # blocking precedence over timeout
    # try to acquire pre-parametrized `timeout=-1,blocking=False` lock 5 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_5.acquire()
    assert not lock_5.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=-1,blocking=False` lock 5 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."), lock_5:
        pass
    assert not lock_5.is_locked
    assert lock_1.is_locked

    # release lock 1
    lock_1.release()
    assert not lock_1.is_locked
    assert not lock_2.is_locked
    assert not lock_3.is_locked
    assert not lock_4.is_locked
    assert not lock_5.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_default_timeout(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # test if the default timeout parameter works
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path), timeout=0.1)
    assert lock_2.timeout == 0.1

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire()
    assert not lock_2.is_locked
    assert lock_1.is_locked

    lock_2.timeout = 0
    assert lock_2.timeout == 0

    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire()
    assert not lock_2.is_locked
    assert lock_1.is_locked

    # release lock 1
    lock_1.release()
    assert not lock_1.is_locked
    assert not lock_2.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_context_release_on_exc(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is released when an exception is thrown in a with-statement
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    try:
        with lock as lock_1:
            assert lock is lock_1
            assert lock.is_locked
            raise ValueError  # noqa: TRY301
    except ValueError:
        assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_acquire_release_on_exc(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is released when an exception is thrown in a acquire statement
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    try:
        with lock.acquire() as lock_1:
            assert lock is lock_1
            assert lock.is_locked
            raise ValueError  # noqa: TRY301
    except ValueError:
        assert not lock.is_locked


@pytest.mark.skipif(hasattr(sys, "pypy_version_info"), reason="del() does not trigger GC in PyPy")
@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_del(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is released when the object is deleted
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire(timeout=0.1)

    # delete lock 1 and try to acquire lock 2 again
    del lock_1

    lock_2.acquire()
    assert lock_2.is_locked

    lock_2.release()


def test_cleanup_soft_lock(tmp_path: Path) -> None:
    # tests if the lock file is removed after use
    lock_path = tmp_path / "a"

    with SoftFileLock(lock_path):
        assert lock_path.exists()
    assert not lock_path.exists()


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_poll_intervall_deprecated(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with pytest.deprecated_call(match="use poll_interval instead of poll_intervall") as checker:
        lock.acquire(poll_intervall=0.05)  # the deprecation warning will be captured by the checker
        frame_info = getframeinfo(stack()[0][0])  # get frame info of current file and lineno (+1 than the above lineno)
        for warning in checker:
            if warning.filename == frame_info.filename and warning.lineno + 1 == frame_info.lineno:  # pragma: no cover
                break
        else:  # pragma: no cover
            pytest.fail("No warnings of stacklevel=2 matching.")


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_context_decorator(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    @lock
    def decorated_method() -> None:
        assert lock.is_locked

    assert not lock.is_locked
    decorated_method()
    assert not lock.is_locked


def test_lock_mode(tmp_path: Path) -> None:
    # test file lock permissions are independent of umask
    lock_path = tmp_path / "a.lock"
    lock = FileLock(str(lock_path), mode=0o666)

    # set umask so permissions can be anticipated
    initial_umask = os.umask(0o022)
    try:
        lock.acquire()
        assert lock.is_locked

        mode = filemode(lock_path.stat().st_mode)
        assert mode == "-rw-rw-rw-"
    finally:
        os.umask(initial_umask)

    lock.release()


def test_lock_mode_soft(tmp_path: Path) -> None:
    # test soft lock permissions are dependent of umask
    lock_path = tmp_path / "a.lock"
    lock = SoftFileLock(str(lock_path), mode=0o666)

    # set umask so permissions can be anticipated
    initial_umask = os.umask(0o022)
    try:
        lock.acquire()
        assert lock.is_locked

        mode = filemode(lock_path.stat().st_mode)
        if sys.platform == "win32":
            assert mode == "-rw-rw-rw-"
        else:
            assert mode == "-rw-r--r--"
    finally:
        os.umask(initial_umask)

    lock.release()


def test_umask(tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    lock = FileLock(str(lock_path), mode=0o666)

    initial_umask = os.umask(0)
    os.umask(initial_umask)

    lock.acquire()
    assert lock.is_locked

    current_umask = os.umask(0)
    os.umask(current_umask)
    assert initial_umask == current_umask

    lock.release()


def test_umask_soft(tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    lock = SoftFileLock(str(lock_path), mode=0o666)

    initial_umask = os.umask(0)
    os.umask(initial_umask)

    lock.acquire()
    assert lock.is_locked

    current_umask = os.umask(0)
    os.umask(current_umask)
    assert initial_umask == current_umask

    lock.release()


def test_wrong_platform(tmp_path: Path) -> None:
    assert not inspect.isabstract(UnixFileLock)
    assert not inspect.isabstract(WindowsFileLock)
    assert inspect.isabstract(BaseFileLock)

    lock_type = UnixFileLock if sys.platform == "win32" else WindowsFileLock
    lock = lock_type(tmp_path / "lockfile")

    with pytest.raises(NotImplementedError):
        lock.acquire()
    with pytest.raises(NotImplementedError):
        lock._release()  # noqa: SLF001


@pytest.mark.skipif(sys.platform == "win32", reason="flock not run on windows")
def test_flock_not_implemented_unix(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("fcntl.flock", side_effect=OSError(ENOSYS, "mock error"))
    with pytest.raises(NotImplementedError), FileLock(tmp_path / "a.lock"):
        pass


def test_soft_errors(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("os.open", side_effect=OSError(ENOSYS, "mock error"))
    with pytest.raises(OSError, match="mock error"):
        SoftFileLock(tmp_path / "a.lock").acquire()


def _check_file_read_write(txt_file: Path) -> None:
    for _ in range(3):
        uuid = str(uuid4())
        txt_file.write_text(uuid, encoding="utf-8")
        assert txt_file.read_text(encoding="utf-8") == uuid


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_thrashing_with_thread_pool_passing_lock_to_threads(tmp_path: Path, lock_type: type[BaseFileLock]) -> None:
    def mess_with_file(lock_: BaseFileLock) -> None:
        with lock_:
            _check_file_read_write(txt_file)

    lock_file, txt_file = tmp_path / "test.txt.lock", tmp_path / "test.txt"
    lock = lock_type(lock_file)
    with ThreadPoolExecutor() as executor:
        results = [executor.submit(mess_with_file, lock) for _ in range(100)]
    assert all(r.result() is None for r in results)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_thrashing_with_thread_pool_global_lock(tmp_path: Path, lock_type: type[BaseFileLock]) -> None:
    def mess_with_file() -> None:
        with lock:
            _check_file_read_write(txt_file)

    lock_file, txt_file = tmp_path / "test.txt.lock", tmp_path / "test.txt"
    lock = lock_type(lock_file)
    with ThreadPoolExecutor() as executor:
        results = [executor.submit(mess_with_file) for _ in range(100)]

    assert all(r.result() is None for r in results)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_thrashing_with_thread_pool_lock_recreated_in_each_thread(
    tmp_path: Path,
    lock_type: type[BaseFileLock],
) -> None:
    def mess_with_file() -> None:
        with lock_type(lock_file):
            _check_file_read_write(txt_file)

    lock_file, txt_file = tmp_path / "test.txt.lock", tmp_path / "test.txt"
    with ThreadPoolExecutor() as executor:
        results = [executor.submit(mess_with_file) for _ in range(100)]

    assert all(r.result() is None for r in results)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_lock_can_be_non_thread_local(
    tmp_path: Path,
    lock_type: type[BaseFileLock],
) -> None:
    lock = lock_type(tmp_path / "test.lock", thread_local=False)

    for _ in range(2):
        thread = threading.Thread(target=lock.acquire, kwargs={"timeout": 2})
        thread.start()
        thread.join()

    assert lock.lock_counter == 2

    lock.release(force=True)


def test_subclass_compatibility(tmp_path: Path) -> None:
    class MyFileLock(FileLock):
        def __init__(
            self,
            lock_file: str | os.PathLike[str],
            timeout: float = -1,
            mode: int = 0o644,
            thread_local: bool = True,
            my_param: int = 0,
            **kwargs: dict[str, Any],  # noqa: ARG002
        ) -> None:
            super().__init__(lock_file, timeout, mode, thread_local, is_singleton=True)
            self.blocking = True
            self.my_param = my_param

    lock_path = tmp_path / "a"
    MyFileLock(str(lock_path), my_param=1)

    class MySoftFileLock(SoftFileLock):
        def __init__(
            self,
            lock_file: str | os.PathLike[str],
            timeout: float = -1,
            mode: int = 0o644,
            thread_local: bool = True,
            my_param: int = 0,
            **kwargs: dict[str, Any],  # noqa: ARG002
        ) -> None:
            super().__init__(lock_file, timeout, mode, thread_local, blocking=True, is_singleton=True)
            self.my_param = my_param

    MySoftFileLock(str(lock_path), my_param=1)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_and_non_singleton_locks_are_distinct(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock_1 = lock_type(str(lock_path), is_singleton=False)
    assert lock_1.is_singleton is False

    lock_2 = lock_type(str(lock_path), is_singleton=True)
    assert lock_2.is_singleton is True
    assert lock_2 is not lock_1


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_are_the_same(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock_1 = lock_type(str(lock_path), is_singleton=True)

    lock_2 = lock_type(str(lock_path), is_singleton=True)
    assert lock_2 is lock_1


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_are_distinct_per_lock_file(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path_1 = tmp_path / "a"
    lock_1 = lock_type(str(lock_path_1), is_singleton=True)

    lock_path_2 = tmp_path / "b"
    lock_2 = lock_type(str(lock_path_2), is_singleton=True)
    assert lock_1 is not lock_2


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_must_be_initialized_with_the_same_args(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    args: dict[str, Any] = {"timeout": -1, "mode": 0o644, "thread_local": True, "blocking": True}
    alternate_args: dict[str, Any] = {"timeout": 10, "mode": 0, "thread_local": False, "blocking": False}

    lock = lock_type(str(lock_path), is_singleton=True, **args)

    for arg_name in args:
        general_msg = "Singleton lock instances cannot be initialized with differing arguments"
        altered_args = args.copy()
        altered_args[arg_name] = alternate_args[arg_name]
        with pytest.raises(ValueError, match=general_msg) as exc_info:
            lock_type(str(lock_path), is_singleton=True, **altered_args)
        exc_info.match(arg_name)  # ensure specific non-matching argument is included in exception text
    del lock, exc_info


@pytest.mark.skipif(hasattr(sys, "pypy_version_info"), reason="del() does not trigger GC in PyPy")
@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_are_deleted_when_no_external_references_exist(
    lock_type: type[BaseFileLock],
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path), is_singleton=True)

    assert lock_type._instances == {str(lock_path): lock}  # noqa: SLF001
    del lock
    assert lock_type._instances == {}  # noqa: SLF001


@pytest.mark.skipif(hasattr(sys, "pypy_version_info"), reason="del() does not trigger GC in PyPy")
@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_instance_tracking_is_unique_per_subclass(lock_type: type[BaseFileLock]) -> None:
    class Lock1(lock_type):  # type: ignore[valid-type, misc]
        pass

    class Lock2(lock_type):  # type: ignore[valid-type, misc]
        pass

    assert isinstance(Lock1._instances, WeakValueDictionary)  # noqa: SLF001
    assert isinstance(Lock2._instances, WeakValueDictionary)  # noqa: SLF001
    assert Lock1._instances is not Lock2._instances  # noqa: SLF001


def test_singleton_locks_when_inheriting_init_is_called_once(tmp_path: Path) -> None:
    init_calls = 0

    class MyFileLock(FileLock):
        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            super().__init__(*args, **kwargs)
            nonlocal init_calls
            init_calls += 1

    lock_path = tmp_path / "a"
    lock1 = MyFileLock(str(lock_path), is_singleton=True)
    lock2 = MyFileLock(str(lock_path), is_singleton=True)

    assert lock1 is lock2
    assert init_calls == 1


def test_file_lock_positional_argument(tmp_path: Path) -> None:
    class FilePathLock(FileLock):
        def __init__(self, file_path: str) -> None:
            super().__init__(file_path + ".lock")

    lock_path = tmp_path / "a"
    lock = FilePathLock(str(lock_path))
    assert lock.lock_file == str(lock_path) + ".lock"


@pytest.mark.parametrize(
    ("lock_type", "expected_exc"),
    [
        (SoftFileLock, TimeoutError),
        (FileLock, TimeoutError) if sys.platform == "win32" else (FileLock, PermissionError),
    ],
)
def test_mtime_zero_exit_branch(
    lock_type: type[BaseFileLock], expected_exc: type[BaseException], tmp_path: Path
) -> None:
    p = tmp_path / "z.lock"
    p.touch()
    Path(p).chmod(0o444)
    os.utime(p, (0, 0))

    lock = lock_type(str(p))

    with pytest.raises(expected_exc):
        lock.acquire(timeout=0)


# ---------------------------------------------------------------------------
# SoftFileLock(recover_abandoned=True): recoverable soft locks
# ---------------------------------------------------------------------------

_LINUX_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="recover_abandoned is supported on Linux only")


def _recover_worker_env() -> dict[str, str]:
    """Environment that makes spawned worker processes import the same filelock tree as the test session."""
    soft_module_file = inspect.getfile(SoftFileLock)
    source_dir = str(Path(soft_module_file).resolve().parent.parent)
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = source_dir + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    return env


def _start_recover_worker(tmp_path: Path, mode: str, *args: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-c", _RECOVER_WORKER_SCRIPT, mode, *args],
        cwd=str(tmp_path),
        env=_recover_worker_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _wait_for_file(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.01)
    message = f"timed out waiting for file {path}"
    raise AssertionError(message)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_pid_gone(pid: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.02)
    message = f"pid {pid} is still alive"
    raise AssertionError(message)


def _write_recover_record(path: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    stat = _process_stat(os.getpid())
    assert stat is not None
    record: dict[str, Any] = {
        "magic": _RECORD_MAGIC,
        "version": _RECORD_VERSION,
        "pid": os.getpid(),
        "start": stat[1],
        "boot": None,
        "token": uuid4().hex,
    }
    if overrides:
        record.update(overrides)
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return record


_RECOVER_WORKER_SCRIPT = r"""
from __future__ import annotations

import os
import sys
import time


def write_file(path: str, data: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data.encode())
    finally:
        os.close(fd)


mode = sys.argv[1]

if mode == "hold":
    # Acquire the recoverable lock and stay alive until killed (no release on SIGKILL).
    lock_path, ready_path = sys.argv[2], sys.argv[3]
    from filelock import SoftFileLock

    lock = SoftFileLock(lock_path, recover_abandoned=True)
    lock.acquire()
    write_file(ready_path, str(os.getpid()))
    while True:
        time.sleep(0.05)

elif mode == "hold_fork":
    # Like "hold", but the holder forks a long-lived descendant that must not be mistaken for the holder.
    lock_path, ready_path, child_ready_path = sys.argv[2], sys.argv[3], sys.argv[4]
    from filelock import SoftFileLock

    lock = SoftFileLock(lock_path, recover_abandoned=True)
    lock.acquire()
    grandchild = os.fork()
    if grandchild == 0:
        while True:
            time.sleep(0.05)
    write_file(child_ready_path, str(grandchild))
    write_file(ready_path, str(os.getpid()))
    while True:
        time.sleep(0.05)

elif mode == "oneshot":
    # Exactly one non-blocking acquisition attempt; a winner holds until the release flag appears.
    lock_path, result_path, start_flag, release_flag = sys.argv[2:6]
    from filelock import SoftFileLock, Timeout

    for _ in range(4000):
        if os.path.exists(start_flag):
            break
        time.sleep(0.005)
    lock = SoftFileLock(lock_path, recover_abandoned=True)
    try:
        lock.acquire(blocking=False)
    except Timeout:
        write_file(result_path, "TIMEOUT")
    else:
        write_file(result_path, "OK")
        for _ in range(6000):
            if os.path.exists(release_flag):
                break
            time.sleep(0.01)
        lock.release()

elif mode == "stress":
    # Repeated critical sections; each enter/exit is appended as one line for overlap analysis.
    lock_path, events_path, rounds = sys.argv[2], sys.argv[3], int(sys.argv[4])
    from filelock import SoftFileLock

    lock = SoftFileLock(lock_path, recover_abandoned=True)
    for i in range(rounds):
        with lock.acquire(timeout=60, poll_interval=0.01):
            fd = os.open(events_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.write(fd, f"ENTER {os.getpid()} {i}\n".encode())
            os.close(fd)
            time.sleep(0.002)
            fd = os.open(events_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.write(fd, f"EXIT {os.getpid()} {i}\n".encode())
            os.close(fd)

else:
    raise SystemExit(f"unknown worker mode: {mode}")
"""


def test_soft_recover_flag_defaults_to_disabled(tmp_path: Path) -> None:
    lock = SoftFileLock(tmp_path / "a.lock")
    assert lock.recover_abandoned is False
    with lock as locked:
        assert locked is lock
        assert lock.is_locked
    assert not (tmp_path / "a.lock").exists()


def test_soft_recover_unsupported_platform_raises_value_error(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("sys.platform", "win32")
    lock_path = tmp_path / "a.lock"
    lock = SoftFileLock(lock_path, recover_abandoned=True)
    with pytest.raises(ValueError, match="Linux"):
        lock.acquire()
    assert not lock_path.exists()


@_LINUX_ONLY
def test_soft_recover_record_lifecycle_and_reentrancy(tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    lock = SoftFileLock(lock_path, recover_abandoned=True)
    assert lock.recover_abandoned is True

    lock.acquire()
    assert lock.is_locked
    assert lock.lock_counter == 1
    record = json.loads(lock_path.read_text(encoding="utf-8"))
    assert record["magic"] == _RECORD_MAGIC
    assert record["version"] == _RECORD_VERSION
    assert record["pid"] == os.getpid()
    assert isinstance(record["start"], int)
    assert isinstance(record["token"], str)
    assert record["token"]

    # Reentrant on the same instance: the nested level must not remove the lock file.
    lock.acquire()
    assert lock.lock_counter == 2
    lock.release()
    assert lock.lock_counter == 1
    assert lock.is_locked
    assert lock_path.exists()

    lock.release()
    assert lock.lock_counter == 0
    assert not lock.is_locked
    assert not lock_path.exists()

    with SoftFileLock(lock_path, recover_abandoned=True) as nested:
        assert nested.lock_counter == 1
        with nested:
            assert nested.lock_counter == 2
        assert nested.lock_counter == 1
    assert not lock_path.exists()


@_LINUX_ONLY
def test_soft_recover_force_release_drops_all_reentry_levels(tmp_path: Path) -> None:
    lock_path = tmp_path / "force.lock"
    lock = SoftFileLock(lock_path, recover_abandoned=True)
    lock.acquire()
    lock.acquire()
    lock.acquire()
    assert lock.lock_counter == 3
    assert lock_path.exists()

    lock.release(force=True)
    assert lock.lock_counter == 0
    assert not lock.is_locked
    assert not lock_path.exists()

    # Releasing again without a hold is a no-op.
    lock.release(force=True)
    assert lock.lock_counter == 0


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty-old-soft-lock"),
        pytest.param(b"legacy soft lock without a record", id="plain-text"),
        pytest.param(b"{not valid json", id="truncated-json"),
        pytest.param(json.dumps({"pid": os.getpid()}).encode(), id="missing-fields"),
        pytest.param(
            json.dumps({"magic": "something-else", "pid": 1, "start": 1, "token": "x"}).encode(),
            id="bad-magic",
        ),
    ],
)
def test_soft_recover_unknown_occupancy_stays_locked(tmp_path: Path, content: bytes) -> None:
    lock_path = tmp_path / "unknown.lock"
    lock_path.write_bytes(content)
    lock = SoftFileLock(lock_path, recover_abandoned=True)

    with pytest.raises(Timeout, match="could not be acquired"):
        lock.acquire(blocking=False)

    assert lock.lock_counter == 0
    assert lock.is_locked is False
    # The unrecognizable occupation must be left exactly as found, never replaced or removed.
    assert lock_path.read_bytes() == content


@_LINUX_ONLY
def test_soft_recover_recycled_pid_is_recognized(tmp_path: Path) -> None:
    lock_path = tmp_path / "reuse.lock"
    process_stat = _process_stat(os.getpid())
    assert process_stat is not None
    current_start = process_stat[1]
    old_token = uuid4().hex
    _write_recover_record(lock_path, {"start": current_start + 10_000_000, "token": old_token})

    lock = SoftFileLock(lock_path, recover_abandoned=True)
    lock.acquire(blocking=False)
    assert lock.is_locked
    new_record = json.loads(lock_path.read_text(encoding="utf-8"))
    assert new_record["token"] != old_token
    assert new_record["pid"] == os.getpid()
    lock.release()
    assert not lock_path.exists()


@_LINUX_ONLY
def test_soft_recover_live_original_holder_is_not_taken_over(tmp_path: Path) -> None:
    lock_path = tmp_path / "live.lock"
    old_record = _write_recover_record(lock_path, {"token": uuid4().hex})

    lock = SoftFileLock(lock_path, recover_abandoned=True)
    with pytest.raises(Timeout, match="could not be acquired"):
        lock.acquire(blocking=False)

    assert lock.lock_counter == 0
    assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] == old_record["token"]


@_LINUX_ONLY
def test_soft_recover_takes_over_after_holder_is_killed(tmp_path: Path) -> None:
    lock_path = tmp_path / "hold.lock"
    ready_path = tmp_path / "holder.ready"
    worker = _start_recover_worker(tmp_path, "hold", str(lock_path), str(ready_path))
    try:
        _wait_for_file(ready_path)
        holder_pid = int(ready_path.read_text(encoding="utf-8"))
        assert worker.pid == holder_pid
        assert json.loads(lock_path.read_text(encoding="utf-8"))["pid"] == holder_pid

        worker.kill()
        assert worker.wait(timeout=10) == -signal.SIGKILL
        _wait_pid_gone(holder_pid)

        recovery = SoftFileLock(lock_path, recover_abandoned=True)
        recovery.acquire(blocking=False)
        assert recovery.is_locked
        assert recovery.lock_counter == 1
        record = json.loads(lock_path.read_text(encoding="utf-8"))
        assert record["pid"] == os.getpid()

        recovery.release()
        assert not lock_path.exists()
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=10)
        if worker.stdout is not None:
            worker.stdout.close()
        if worker.stderr is not None:
            worker.stderr.close()


@_LINUX_ONLY
def test_soft_recover_alive_forked_descendant_does_not_block_takeover(tmp_path: Path) -> None:
    lock_path = tmp_path / "grandchild.lock"
    ready_path = tmp_path / "holder.ready"
    child_ready_path = tmp_path / "grandchild.ready"
    worker = _start_recover_worker(tmp_path, "hold_fork", str(lock_path), str(ready_path), str(child_ready_path))
    grandchild_pid: int | None = None
    try:
        _wait_for_file(ready_path)
        _wait_for_file(child_ready_path)
        holder_pid = int(ready_path.read_text(encoding="utf-8"))
        grandchild_pid = int(child_ready_path.read_text(encoding="utf-8"))
        assert _pid_alive(grandchild_pid)
        assert json.loads(lock_path.read_text(encoding="utf-8"))["pid"] == holder_pid

        worker.kill()
        assert worker.wait(timeout=10) == -signal.SIGKILL
        _wait_pid_gone(holder_pid)
        # The forked descendant is still alive, but the record names the dead original holder.
        assert _pid_alive(grandchild_pid)

        lock = SoftFileLock(lock_path, recover_abandoned=True)
        lock.acquire(blocking=False)
        assert lock.is_locked
        lock.release()
        assert not lock_path.exists()
    finally:
        if grandchild_pid is not None and _pid_alive(grandchild_pid):
            os.kill(grandchild_pid, signal.SIGKILL)
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=10)
        if worker.stdout is not None:
            worker.stdout.close()
        if worker.stderr is not None:
            worker.stderr.close()


def test_soft_recover_nonblocking_uses_one_attempt(tmp_path: Path) -> None:
    lock_path = tmp_path / "busy.lock"
    holder = SoftFileLock(lock_path, recover_abandoned=True)
    holder.acquire()
    waiter = SoftFileLock(lock_path, recover_abandoned=True)

    start = time.monotonic()
    with pytest.raises(Timeout, match="could not be acquired"):
        waiter.acquire(blocking=False)
    assert time.monotonic() - start < 1.0
    assert waiter.lock_counter == 0

    holder.release()
    assert not lock_path.exists()


def test_soft_recover_timeout_zero_uses_one_attempt(tmp_path: Path) -> None:
    lock_path = tmp_path / "busy.lock"
    holder = SoftFileLock(lock_path, recover_abandoned=True)
    holder.acquire()
    waiter = SoftFileLock(lock_path, recover_abandoned=True)

    with pytest.raises(Timeout, match="could not be acquired"):
        waiter.acquire(timeout=0)
    assert waiter.lock_counter == 0

    holder.release()


@_LINUX_ONLY
def test_soft_recover_blocking_timeout_follows_timeout_rules(tmp_path: Path) -> None:
    lock_path = tmp_path / "busy.lock"
    holder = SoftFileLock(lock_path, recover_abandoned=True)
    holder.acquire()
    waiter = SoftFileLock(lock_path, recover_abandoned=True)

    start = time.monotonic()
    with pytest.raises(Timeout, match="could not be acquired"):
        waiter.acquire(timeout=0.2, poll_interval=0.02)
    elapsed = time.monotonic() - start
    assert 0.15 <= elapsed < 2.0
    assert waiter.lock_counter == 0

    holder.release()


@_LINUX_ONLY
def test_soft_recover_blocking_waiter_acquires_after_release(tmp_path: Path) -> None:
    lock_path = tmp_path / "wait.lock"
    holder = SoftFileLock(lock_path, recover_abandoned=True)
    holder.acquire()
    waiter = SoftFileLock(lock_path, recover_abandoned=True)
    outcome: dict[str, Any] = {}

    def acquire_waiter() -> None:
        try:
            with waiter.acquire(timeout=5, poll_interval=0.01):
                outcome["locked"] = waiter.is_locked
                outcome["counter"] = waiter.lock_counter
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = repr(exc)

    thread = threading.Thread(target=acquire_waiter)
    thread.start()
    time.sleep(0.3)
    holder.release()  # released from the same thread that acquired this thread-local instance
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert outcome.get("error") is None, outcome
    assert outcome.get("locked") is True
    assert outcome.get("counter") == 1
    assert not lock_path.exists()


def test_soft_recover_singleton_switch_must_match(tmp_path: Path) -> None:
    lock_path = tmp_path / "singleton.lock"
    first = SoftFileLock(lock_path, is_singleton=True, recover_abandoned=True)
    assert SoftFileLock(lock_path, is_singleton=True, recover_abandoned=True) is first

    with pytest.raises(ValueError, match="recover_abandoned"):
        SoftFileLock(lock_path, is_singleton=True, recover_abandoned=False)


def test_soft_recover_singleton_switch_mismatch_reverse(tmp_path: Path) -> None:
    lock_path = tmp_path / "singleton.lock"
    first = SoftFileLock(lock_path, is_singleton=True, recover_abandoned=False)
    assert SoftFileLock(lock_path, is_singleton=True, recover_abandoned=False) is first

    with pytest.raises(ValueError, match="recover_abandoned"):
        SoftFileLock(lock_path, is_singleton=True, recover_abandoned=True)


def test_soft_recover_is_mutually_exclusive_with_classic_soft_lock(tmp_path: Path) -> None:
    lock_path = tmp_path / "mix.lock"

    classic = SoftFileLock(lock_path)  # recover_abandoned defaults to False
    classic.acquire()
    assert lock_path.read_bytes() == b""
    recovered = SoftFileLock(lock_path, recover_abandoned=True)
    with pytest.raises(Timeout, match="could not be acquired"):
        recovered.acquire(blocking=False)
    classic.release()
    assert not lock_path.exists()

    recovered = SoftFileLock(lock_path, recover_abandoned=True)
    recovered.acquire()
    classic = SoftFileLock(lock_path)
    with pytest.raises(Timeout, match="could not be acquired"):
        classic.acquire(blocking=False)
    recovered.release()
    assert not lock_path.exists()


@_LINUX_ONLY
def test_soft_recover_late_release_does_not_remove_newer_generation(tmp_path: Path) -> None:
    lock_path = tmp_path / "token.lock"
    lock = SoftFileLock(lock_path, recover_abandoned=True)
    lock.acquire()
    newer_record = _write_recover_record(lock_path, {"pid": 999_999, "start": 1, "token": uuid4().hex})

    lock.release()

    assert lock_path.exists()
    assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] == newer_record["token"]


def test_soft_recover_fork_child_sees_unheld_instance(tmp_path: Path) -> None:  # noqa: C901
    lock_path = tmp_path / "fork.lock"
    lock = SoftFileLock(lock_path, recover_abandoned=True)
    lock.acquire()

    read_fd, write_fd = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        os.close(read_fd)
        errors: list[str] = []
        try:
            if lock.is_locked:
                errors.append("child reports is_locked=True")
            if lock.lock_counter != 0:
                errors.append(f"child lock_counter={lock.lock_counter}")
            # A forced release in the child must be a no-op for the parent's lock.
            lock.release(force=True)
            if not lock_path.exists():
                errors.append("child release(force=True) removed the parent lock file")
            try:
                lock.acquire(blocking=False)
            except Timeout:
                pass
            else:
                errors.append("child acquired while the parent still holds the lock")
            if lock.is_locked or lock.lock_counter != 0:
                errors.append(f"child state after failed acquire locked={lock.is_locked} counter={lock.lock_counter}")
        except BaseException as exc:  # noqa: BLE001
            errors.append(repr(exc))
        os.write(write_fd, "\n".join(errors).encode())
        os.close(write_fd)
        os._exit(1 if errors else 0)

    os.close(write_fd)
    output = b""
    while True:
        chunk = os.read(read_fd, 4096)
        if not chunk:
            break
        output += chunk
    os.close(read_fd)
    _, status = os.waitpid(child_pid, 0)

    assert os.waitstatus_to_exitcode(status) == 0, output.decode()
    # The parent's own acquisition is completely untouched.
    assert lock.is_locked
    assert lock.lock_counter == 1
    assert lock_path.exists()
    lock.release()
    assert lock.lock_counter == 0
    assert not lock_path.exists()


@_LINUX_ONLY
def test_soft_recover_fork_child_can_reacquire_after_parent_release(tmp_path: Path) -> None:
    lock_path = tmp_path / "fork-reacquire.lock"
    lock = SoftFileLock(lock_path, recover_abandoned=True)
    lock.acquire()

    result_r, result_w = os.pipe()
    signal_r, signal_w = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        os.close(result_r)
        os.close(signal_w)
        errors: list[str] = []
        try:
            if lock.is_locked or lock.lock_counter != 0:
                errors.append("inherited lock state was not reset in child")
            lock.release(force=True)
            # Wait until the parent has released its own lock and signaled.
            assert os.read(signal_r, 1) == b"g"
            lock.acquire(timeout=5, poll_interval=0.01)
            if not lock.is_locked or lock.lock_counter != 1:
                errors.append(f"child acquisition state wrong: locked={lock.is_locked} counter={lock.lock_counter}")
            lock.release()
            if lock.is_locked or lock.lock_counter != 0:
                errors.append("child release did not drain its own counter")
        except BaseException as exc:  # noqa: BLE001
            errors.append(repr(exc))
        os.write(result_w, "\n".join(errors).encode())
        os.close(result_w)
        os.close(signal_r)
        os._exit(1 if errors else 0)

    os.close(result_w)
    os.close(signal_r)
    lock.release()
    os.write(signal_w, b"g")
    os.close(signal_w)

    output = b""
    while True:
        chunk = os.read(result_r, 4096)
        if not chunk:
            break
        output += chunk
    os.close(result_r)
    _, status = os.waitpid(child_pid, 0)

    assert os.waitstatus_to_exitcode(status) == 0, output.decode()
    assert not lock.is_locked
    assert lock.lock_counter == 0
    assert not lock_path.exists()


@_LINUX_ONLY
def test_soft_recover_concurrent_processes_never_overlap(tmp_path: Path) -> None:
    lock_path = tmp_path / "stress.lock"
    events_path = tmp_path / "events.log"
    worker_count = 8
    rounds = 15
    workers = [
        _start_recover_worker(tmp_path, "stress", str(lock_path), str(events_path), str(rounds))
        for _ in range(worker_count)
    ]
    try:
        for worker in workers:
            return_code = worker.wait(timeout=120)
            if return_code != 0:
                stderr = worker.stderr.read().decode(errors="replace") if worker.stderr else ""
                pytest.fail(f"stress worker exited with {return_code}:\n{stderr}")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=10)
            if worker.stdout is not None:
                worker.stdout.close()
            if worker.stderr is not None:
                worker.stderr.close()

    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * worker_count * rounds
    depth = 0
    for line in lines:
        kind = line.split()[0]
        if kind == "ENTER":
            assert depth == 0, f"critical sections overlap at: {line}"
            depth += 1
        else:
            assert depth == 1, f"unmatched exit at: {line}"
            depth -= 1
    assert depth == 0


@_LINUX_ONLY
def test_soft_recover_concurrent_takeover_has_single_winner(  # noqa: C901, PLR0912
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "takeover.lock"
    ready_path = tmp_path / "holder.ready"
    holder = _start_recover_worker(tmp_path, "hold", str(lock_path), str(ready_path))
    try:
        _wait_for_file(ready_path)
        holder_pid = int(ready_path.read_text(encoding="utf-8"))
        holder.kill()
        assert holder.wait(timeout=10) == -signal.SIGKILL
        _wait_pid_gone(holder_pid)

        contender_count = 6
        result_dir = tmp_path / "results"
        result_dir.mkdir()
        start_flag = tmp_path / "start.flag"
        release_flag = tmp_path / "release.flag"
        contenders = [
            _start_recover_worker(
                tmp_path,
                "oneshot",
                str(lock_path),
                str(result_dir / f"r{i}.txt"),
                str(start_flag),
                str(release_flag),
            )
            for i in range(contender_count)
        ]
        try:
            start_flag.write_text("go", encoding="utf-8")
            results: dict[int, str] = {}
            deadline = time.monotonic() + 60
            while len(results) < contender_count and time.monotonic() < deadline:
                for i in range(contender_count):
                    result_file = result_dir / f"r{i}.txt"
                    if result_file.exists() and i not in results:
                        results[i] = result_file.read_text(encoding="utf-8").strip()
                time.sleep(0.02)
            assert len(results) == contender_count, results
            winners = [i for i, outcome in results.items() if outcome == "OK"]
            assert len(winners) == 1, f"expected exactly one takeover winner, got {results}"
            assert all(outcome == "TIMEOUT" for i, outcome in results.items() if i not in winners)

            release_flag.write_text("release", encoding="utf-8")
            for contender in contenders:
                assert contender.wait(timeout=30) == 0
            assert not lock_path.exists()
        finally:
            for contender in contenders:
                if contender.poll() is None:
                    contender.kill()
                    contender.wait(timeout=10)
                if contender.stdout is not None:
                    contender.stdout.close()
                if contender.stderr is not None:
                    contender.stderr.close()
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=10)
        if holder.stdout is not None:
            holder.stdout.close()
        if holder.stderr is not None:
            holder.stderr.close()
