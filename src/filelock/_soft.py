from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from contextlib import suppress
from enum import Enum
from errno import EACCES, EAGAIN, EEXIST, EWOULDBLOCK
from pathlib import Path
from typing import Any, cast

from ._api import BaseFileLock
from ._util import ensure_directory_exists, raise_on_not_writable_file

_LOGGER = logging.getLogger("filelock")

#: Magic marker and record format version written by recoverable soft locks.
_RECORD_MAGIC = "filelock-soft-recover"
_RECORD_VERSION = 1

#: In the tokens following the closing ``)`` of ``/proc/<pid>/stat`` the state (field 3) is index 0 and the
#: start time in clock ticks (field 22) is index 19.
_PROC_STAT_STATE_INDEX = 0
_PROC_STAT_STARTTIME_INDEX = 19

#: Suffix of the staging file used to publish a complete record atomically.
_STAGING_SUFFIX = ".staging"


class _Occupancy(str, Enum):
    """Verdict for the lock path found by a recoverable soft lock."""

    #: The lock path does not exist, so a new lock can be published.
    FREE = "free"

    #: A recognizable record whose original holder process is still alive with the same identity.
    HELD = "held"

    #: A recognizable record whose original holder is confirmed gone (process dead, reaped zombie or PID recycled).
    STALE = "stale"

    #: The path exists but ownership cannot be determined (empty/legacy file, corrupt record, unreadable process).
    UNKNOWN = "unknown"


def _boot_id() -> str | None:
    """:return: the kernel boot id, used to notice a reboot that invalidates recorded PIDs."""
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return None
    return boot_id or None


def _process_stat(pid: int) -> tuple[str, int] | None:
    """
    Read the process state and start time from ``/proc/<pid>/stat``.

    :param pid: process identifier
    :return: ``(state character, starttime in clock ticks)`` or ``None`` if the process/stat cannot be read
    """
    try:
        data = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    closing_paren = data.rfind(b")")
    if closing_paren == -1:
        return None
    fields = data[closing_paren + 2 :].split()
    try:
        state = fields[_PROC_STAT_STATE_INDEX].decode("ascii")
        starttime = int(fields[_PROC_STAT_STARTTIME_INDEX])
    except (IndexError, ValueError, UnicodeDecodeError):
        return None
    return state, starttime


def _make_record(token: str) -> bytes:
    """Build the identity record for a new lock generation."""
    pid = os.getpid()
    process_stat = _process_stat(pid)
    if process_stat is None:  # pragma: no cover - Linux with /proc is guaranteed by the platform gate
        msg = f"cannot read /proc/{pid}/stat; recover_abandoned requires a Linux /proc filesystem"
        raise OSError(msg)
    record = {
        "magic": _RECORD_MAGIC,
        "version": _RECORD_VERSION,
        "pid": pid,
        "start": process_stat[1],
        "boot": _boot_id(),
        "token": token,
    }
    return (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def _parse_record(data: bytes) -> dict[str, Any] | None:  # noqa: PLR0911
    """
    Parse and validate a lock record.

    :param data: raw bytes read from the lock path
    :return: the record mapping or ``None`` when the content is not a complete record of this mode
    """
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(record, dict):
        return None
    if record.get("magic") != _RECORD_MAGIC or record.get("version") != _RECORD_VERSION:
        return None
    pid = record.get("pid")
    start = record.get("start")
    token = record.get("token")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        return None
    if not isinstance(token, str) or not token:
        return None
    return record


def _classify_record(record: dict[str, Any]) -> _Occupancy:  # noqa: PLR0911
    """Decide whether the holder described by a valid record is still the original live process."""
    pid = cast("int", record["pid"])
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        # The PID does not exist: the original holder has exited.
        return _Occupancy.STALE
    except PermissionError:
        # The process exists but we cannot signal it; we cannot confirm the holder exited, so stay occupied.
        return _Occupancy.HELD
    except OSError:
        return _Occupancy.UNKNOWN

    process_stat = _process_stat(pid)
    if process_stat is None:
        # kill(2) reported the process but /proc cannot describe it; ownership is not verifiable.
        return _Occupancy.UNKNOWN
    state, starttime = process_stat
    if state == "Z":
        # Exited but not yet reaped: the recorded holder is gone.
        return _Occupancy.STALE
    if starttime != cast("int", record["start"]):
        # Same PID, different process start: the PID was recycled and the original holder is gone.
        return _Occupancy.STALE
    recorded_boot = record.get("boot")
    current_boot = _boot_id()
    if isinstance(recorded_boot, str) and recorded_boot and current_boot is not None and recorded_boot != current_boot:
        # The machine rebooted since the record was written; every recorded process is gone.
        return _Occupancy.STALE
    return _Occupancy.HELD


def _inspect_lock_path(path: str) -> tuple[_Occupancy, dict[str, Any] | None]:
    """Read and classify the current lock path contents."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return _Occupancy.FREE, None
    except OSError:
        return _Occupancy.UNKNOWN, None
    record = _parse_record(data)
    if record is None:
        # Empty legacy soft-lock file, truncated/corrupt content or an unknown format: never auto-recover.
        return _Occupancy.UNKNOWN, None
    return _classify_record(record), record


class SoftFileLock(BaseFileLock):
    """
    Watch the existence of the lock file, optionally recovering abandoned holders.

    With the default ``recover_abandoned=False`` the lock is the classic soft lock: acquiring atomically creates the
    lock file and releasing removes it, so a crashed holder leaves the file behind and blocks later acquisitions
    until it is deleted manually.

    With ``recover_abandoned=True`` (Linux only, same PID namespace and local filesystem) the lock file additionally
    contains an identity record (holder PID, process start time, boot id and a unique generation token). A contender
    may take over an abandoned lock only after it has confirmed that the original holder process is gone; a recycled
    PID is recognized via the process start time. Empty files, corrupt records and anything whose ownership cannot be
    determined keep the lock occupied. Publication and takeover are atomic and serialized, and a release only removes
    the lock file when its record still carries the releasing generation's token.
    """

    def _acquire(self) -> None:
        if not self.recover_abandoned:
            self._acquire_classic()
        else:
            self._acquire_recoverable()

    def _release(self) -> None:
        if not self.recover_abandoned:
            self._release_classic()
        else:
            self._release_recoverable()

    def _acquire_classic(self) -> None:
        raise_on_not_writable_file(self.lock_file)
        ensure_directory_exists(self.lock_file)
        # first check for exists and read-only mode as the open will mask this case as EEXIST
        flags = (
            os.O_WRONLY  # open for writing only
            | os.O_CREAT
            | os.O_EXCL  # together with above raise EEXIST if the file specified by filename exists
            | os.O_TRUNC  # truncate the file to zero byte
        )
        try:
            file_handler = os.open(self.lock_file, flags, self._context.mode)
        except OSError as exception:  # re-raise unless expected exception
            if not (
                exception.errno == EEXIST  # lock already exist
                or (exception.errno == EACCES and sys.platform == "win32")  # has no access to this lock
            ):  # pragma: win32 no cover
                raise
        else:
            self._context.lock_file_fd = file_handler

    def _release_classic(self) -> None:
        assert self._context.lock_file_fd is not None  # noqa: S101
        os.close(self._context.lock_file_fd)  # the lock file is definitely not None
        self._context.lock_file_fd = None
        with suppress(OSError):  # the file is already deleted and that's what we want
            Path(self.lock_file).unlink()

    def _acquire_recoverable(self) -> None:
        if sys.platform != "linux":
            msg = (
                "SoftFileLock(recover_abandoned=True) is only supported on a Linux host with a local filesystem "
                "and all lock participants in the same PID namespace"
            )
            raise ValueError(msg)

        raise_on_not_writable_file(self.lock_file)
        ensure_directory_exists(self.lock_file)

        path = self.lock_file
        token = uuid.uuid4().hex
        occupancy, record = _inspect_lock_path(path)

        if occupancy is _Occupancy.FREE:
            self._publish_new_record(path, token)
            return
        if occupancy is _Occupancy.STALE and record is not None:
            self._take_over_stale(path, record, token)
            return
        # HELD: the original holder is still alive with the same identity. UNKNOWN: legacy empty file, bad record or
        # unidentifiable occupancy. In both cases this single attempt reports "busy" and the base acquire loop either
        # retries (blocking/timeout rules) or raises Timeout for blocking=False / timeout=0.
        _LOGGER.debug("Recoverable lock %s on %s is occupied (%s); not taking it over", id(self), path, occupancy.value)

    def _create_staging(self, path: str, token: str) -> tuple[Path, int]:
        """Create a unique staging file in the lock directory and write the complete record into it."""
        lock_path = Path(path)
        staging_path = lock_path.parent / f".{lock_path.name}.{token}{_STAGING_SUFFIX}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        file_descriptor = os.open(staging_path, flags, self._context.mode)
        try:
            payload = _make_record(token)
            view = memoryview(payload)
            while view:
                written = os.write(file_descriptor, view)
                view = view[written:]
        except BaseException:
            with suppress(OSError):
                os.close(file_descriptor)
            with suppress(OSError):
                staging_path.unlink()
            raise
        return staging_path, file_descriptor

    def _publish_new_record(self, path: str, token: str) -> None:
        """Publish a record at a path that was absent, using a hard link as the atomic create-if-absent gate."""
        staging_path, file_descriptor = self._create_staging(path, token)
        try:
            os.link(staging_path, path)
        except OSError as exception:
            with suppress(OSError):
                os.close(file_descriptor)
            with suppress(OSError):
                staging_path.unlink()
            if exception.errno == EEXIST:
                # A concurrent contender published the lock first; this attempt lost the race and stays busy.
                return
            raise
        with suppress(OSError):  # the staging name is no longer needed; the inode remains linked at the lock path
            staging_path.unlink()
        self._context.lock_file_fd = file_descriptor
        self._context.owner_token = token
        self._context.owner_pid = os.getpid()

    def _replace_record(self, path: str, token: str) -> None:
        """Atomically replace the lock path with a freshly written complete record."""
        staging_path, file_descriptor = self._create_staging(path, token)
        try:
            staging_path.replace(path)
        except OSError:
            with suppress(OSError):
                os.close(file_descriptor)
            with suppress(OSError):
                staging_path.unlink()
            raise
        self._context.lock_file_fd = file_descriptor
        self._context.owner_token = token
        self._context.owner_pid = os.getpid()

    def _take_over_stale(self, path: str, old_record: dict[str, Any], token: str) -> None:
        """
        Take over a confirmed stale generation.

        Contenders serialize on an ``flock`` taken on the stale lock file's own inode. After acquiring the lock the
        path is inspected again and the generation token must still match the one that was diagnosed stale; this makes
        the takeover linearizable even if the path was replaced while waiting.
        """
        try:
            arbitration_fd = os.open(path, os.O_RDWR)
        except OSError:
            # The stale path vanished (for example it was removed externally): publish a fresh generation.
            self._publish_new_record(path, token)
            return

        import fcntl  # noqa: PLC0415  # imported lazily: this module is imported on every platform, fcntl is POSIX only

        try:
            try:
                fcntl.flock(arbitration_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exception:
                if exception.errno in {EAGAIN, EWOULDBLOCK}:
                    # Another contender is performing the takeover; retry through the normal poll loop.
                    return
                raise

            occupancy, record = _inspect_lock_path(path)
            if occupancy is _Occupancy.FREE:
                self._publish_new_record(path, token)
            elif (
                occupancy is _Occupancy.STALE and record is not None and record.get("token") == old_record.get("token")
            ):
                self._replace_record(path, token)
            else:
                # A live holder or a different generation now owns the path; never remove or replace it.
                _LOGGER.debug(
                    "Abandoned lock %s on %s changed to %s before takeover; leaving it occupied",
                    id(self),
                    path,
                    occupancy.value,
                )
        finally:
            with suppress(OSError):
                fcntl.flock(arbitration_fd, fcntl.LOCK_UN)
            with suppress(OSError):
                os.close(arbitration_fd)

    def _release_recoverable(self) -> None:
        context = self._context
        file_descriptor = context.lock_file_fd
        assert file_descriptor is not None  # noqa: S101
        token = context.owner_token
        path = self.lock_file

        # Only remove the path when it still carries this generation's token. A late release or a stale cleanup must
        # never delete a lock that a later acquisition published.
        try:
            current_record = _parse_record(Path(path).read_bytes())
        except OSError:
            current_record = None
        still_ours = current_record is not None and current_record.get("token") == token

        os.close(file_descriptor)
        context.lock_file_fd = None
        context.owner_token = None
        context.owner_pid = None

        if still_ours:
            with suppress(OSError):  # the file is already deleted and that's what we want
                Path(path).unlink()
        else:
            _LOGGER.debug(
                "Not unlinking lock %s on %s: the on-disk record belongs to a newer generation",
                id(self),
                path,
            )


__all__ = [
    "SoftFileLock",
]
