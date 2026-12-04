# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared and exclusive advisory locks on a file, across processes.

Any number of processes can hold a shared lock on the same file at once; an
exclusive lock excludes every other lock. :mod:`venv_provision` uses shared
locks to mark an environment as in use and exclusive ones to build and prune.

POSIX uses ``flock``, Windows ``LockFileEx``. Both lock an open file, not a
path, and are released when it is closed -- including by the OS when the
process dies, so a crash never leaves a lock behind.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from typing_extensions import Self

logger = logging.getLogger("tesseract")

# How often a blocking acquire retries on Windows; see _lock.
_WINDOWS_POLL_INTERVAL = 0.05


if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        """The OVERLAPPED struct LockFileEx takes; its offset says where the locked range starts."""

        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.LockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _kernel32.LockFileEx.restype = wintypes.BOOL
    _kernel32.UnlockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _kernel32.UnlockFileEx.restype = wintypes.BOOL

    _LOCKFILE_FAIL_IMMEDIATELY = 0x1
    _LOCKFILE_EXCLUSIVE_LOCK = 0x2
    _ERROR_LOCK_VIOLATION = 33

    def _try_lock(fd: int, shared: bool) -> bool:
        """Lock the file's first byte without waiting; False if another lock is in the way."""
        flags = _LOCKFILE_FAIL_IMMEDIATELY
        if not shared:
            flags |= _LOCKFILE_EXCLUSIVE_LOCK
        handle = msvcrt.get_osfhandle(fd)
        # Every lock covers the same single byte, which need not exist in the file.
        if _kernel32.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(_Overlapped())):
            return True
        error = ctypes.get_last_error()
        if error == _ERROR_LOCK_VIOLATION:
            return False
        raise ctypes.WinError(error)

    def _unlock(fd: int) -> None:
        handle = msvcrt.get_osfhandle(fd)
        if not _kernel32.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(_Overlapped())):
            raise ctypes.WinError(ctypes.get_last_error())

    def _lock(fd: int, shared: bool, blocking: bool) -> bool:
        # LockFileEx can wait by itself, but a thread blocked in it cannot be
        # interrupted with Ctrl-C. Polling can.
        while not _try_lock(fd, shared):
            if not blocking:
                return False
            time.sleep(_WINDOWS_POLL_INTERVAL)
        return True

else:
    import fcntl

    def _lock(fd: int, shared: bool, blocking: bool) -> bool:
        """Lock the file, waiting unless `blocking` is False; False if that failed."""
        operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:
            operation |= fcntl.LOCK_NB
        try:
            fcntl.flock(fd, operation)
        except BlockingIOError:
            return False
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _is_same_file(fd: int, path: Path) -> bool:
    """Whether `path` still names the file open at `fd`."""
    try:
        at_path = os.stat(path)
    except FileNotFoundError:
        return False
    opened = os.fstat(fd)
    return (opened.st_dev, opened.st_ino) == (at_path.st_dev, at_path.st_ino)


class LockedFile:
    """An open file this process holds a lock on, until :meth:`release`.

    Also released when garbage collected, and by the OS when the process exits.
    """

    def __init__(self, fd: int, path: Path) -> None:
        self._fd: int | None = fd
        self.path = path

    @property
    def fd(self) -> int | None:
        """The descriptor the lock is held through, or None once released.

        The descriptor is not inherited by child processes. On POSIX, a lock
        belongs to the open file rather than to the process, so it can be kept
        across ``os.execve`` with ``os.set_inheritable(fd, True)``; the new
        program then holds it until it exits.
        """
        return self._fd

    def release(self, *, unlink: bool = False) -> None:
        """Release the lock and close the file. Safe to call more than once.

        Args:
            unlink: Also delete the file. Only meaningful for an exclusive lock:
                deleting a file others hold a lock through would let a newcomer
                lock a fresh file at the same path while they still hold theirs.
                (:func:`lock_file` notices that and retries, so it is safe, but
                not useful.) Failure to delete is logged and otherwise ignored.
        """
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        # POSIX deletes while still holding the lock, so that nobody can lock
        # the file between our release and the deletion. Windows refuses to
        # delete an open file, so there it has to be closed first; someone may
        # open it in between, which makes the deletion fail, harmlessly.
        if unlink and os.name != "nt":
            self._unlink()
        try:
            _unlock(fd)
        finally:
            os.close(fd)
        if unlink and os.name == "nt":
            self._unlink()

    def _unlink(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError as e:
            logger.debug("Could not remove lock file %s: %s", self.path, e)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


def lock_file(path: Path, *, shared: bool, blocking: bool = True) -> LockedFile | None:
    """Open `path` (creating it if need be) and lock it.

    Args:
        path: The file to lock. Its directory must exist.
        shared: Take a shared lock rather than an exclusive one.
        blocking: Wait for the lock. If False, return None at once when another
            process holds a lock that conflicts with this one.

    Returns:
        The locked file, or None if `blocking` is False and the lock was taken.
    """
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            locked = _lock(fd, shared, blocking)
        except BaseException:
            os.close(fd)
            raise
        if not locked:
            os.close(fd)
            return None
        # Whoever held the lock before us may have deleted the file while we
        # waited (see LockedFile.release), in which case ours is an orphan that
        # nobody else will ever lock. Start over on whatever is there now.
        if _is_same_file(fd, path):
            return LockedFile(fd, path)
        _unlock(fd)
        os.close(fd)
