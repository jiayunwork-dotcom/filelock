filelock
========

This package contains a single module, which implements a platform independent file lock in Python, which provides a
simple way of inter-process communication:

.. code-block:: python

    from filelock import Timeout, FileLock

    lock = FileLock("high_ground.txt.lock")
    with lock:
        with open("high_ground.txt", "a") as f:
            f.write("You were the chosen one.")

**Don't use** a :class:`FileLock <filelock.FileLock>` to lock the file you want to write to, instead create a separate
``.lock`` file as shown above.

.. image:: example.gif
  :alt: Example gif


Similar libraries
-----------------

Perhaps you are looking for something like:

- the `pid <https://pypi.python.org/pypi/pid>`_ 3rd party library,
- for Windows the `msvcrt <https://docs.python.org/3/library/msvcrt.html#msvcrt.locking>`_ module in the standard
  library,
- for UNIX the `fcntl <https://docs.python.org/3/library/fcntl.html#fcntl.flock>`_ module in the standard library,
- the `flufl.lock <https://pypi.org/project/flufl.lock/>`_ 3rd party library.


Installation
------------

``filelock`` is available via PyPI, so you can pip install it:

.. code-block:: bash

    python -m pip install filelock

Tutorial
--------

A :class:`FileLock <filelock.FileLock>` is used to indicate another process of your application that a resource or
working directory is currently used. To do so, create a :class:`FileLock <filelock.FileLock>` first:

.. code-block:: python

    import os
    from filelock import Timeout, FileLock

    file_path = "high_ground.txt"
    lock_path = "high_ground.txt.lock"

    lock = FileLock(lock_path, timeout=1)

The lock object represents an exclusive/write lock and can be acquired in multiple ways, including the ones used to acquire standard Python thread
locks:

.. code-block:: python

    with lock:
        if not os.path.exists(file_path):
            with open(file_path, "w") as f:
                f.write("Hello there!")
    # here, all processes can see consistent content in the file

    lock.acquire()
    try:
        if not os.path.exists(file_path):
            with open(file_path, "w") as f:
                f.write("General Kenobi!")
    finally:
        lock.release()
    # here, all processes can see consistent content in the file

    @lock
    def decorated():
        print("You're a decorated Jedi!")


    decorated()

Note: When a process gets the lock (i.e. within the `with lock:` region), it is usually good to check what has
already been done by other processes. For example, each process above first check the existence of the file. If
it is already created, we should not destroy the work of other processes. This is typically the case when we want
just one process to write content into a file, and let every process to read the content.

The lock objects are recursive locks, which means that once acquired, they will not block on successive lock requests:

.. code-block:: python

    def cite1():
        with lock:
            with open(file_path, "a") as f:
                f.write("I hate it when he does that.")


    def cite2():
        with lock:
            with open(file_path, "a") as f:
                f.write("You don't want to sell me death sticks.")


    # The lock is acquired here.
    with lock:
        cite1()
        cite2()
    # And released here.


Timeouts and non-blocking locks
-------------------------------
The :meth:`acquire <filelock.BaseFileLock.acquire>` method accepts a ``timeout`` parameter. If the lock cannot be
acquired within ``timeout`` seconds, a :class:`Timeout <filelock.Timeout>` exception is raised:

.. code-block:: python

    try:
        with lock.acquire(timeout=10):
            with open(file_path, "a") as f:
                f.write("I have a bad feeling about this.")
    except Timeout:
        print("Another instance of this application currently holds the lock.")

Using a ``timeout < 0`` makes the lock block until it can be acquired
while ``timeout == 0`` results in only one attempt to acquire the lock before raising a :class:`Timeout <filelock.Timeout>` exception (-> non-blocking).

You can also use the ``blocking`` parameter to attempt a non-blocking :meth:`acquire <filelock.BaseFileLock.acquire>`.

.. code-block:: python

    try:
        with lock.acquire(blocking=False):
            with open(file_path, "a") as f:
                f.write("I have a bad feeling about this.")
    except Timeout:
        print("Another instance of this application currently holds the lock.")


The ``blocking`` option takes precedence over ``timeout``.
Meaning, if you set ``blocking=False`` while ``timeout > 0``, a :class:`Timeout <filelock.Timeout>` exception is raised without waiting for the lock to release.

You can pre-parametrize both of these options when constructing the lock for ease-of-use.

.. code-block:: python

    from filelock import Timeout, FileLock

    lock_1 = FileLock("high_ground.txt.lock", blocking = False)
    try:
        with lock_1:
            # do some work
            pass
    except Timeout:
        print("Well, we tried once and couldn't acquire.")

    lock_2 = FileLock("high_ground.txt.lock", timeout = 10)
    try:
        with lock_2:
            # do some other work
            pass
    except Timeout:
        print("Ten seconds feel like forever sometimes.")

Logging
-------
All log messages by this library are made using the ``DEBUG_ level``, under the ``filelock`` name. On how to control
displaying/hiding that please consult the
`logging documentation of the standard library <https://docs.python.org/3/howto/logging.html>`_. E.g. to hide these
messages you can use:

.. code-block:: python

    logging.getLogger("filelock").setLevel(logging.INFO)

FileLock vs SoftFileLock
------------------------

The :class:`FileLock <filelock.FileLock>` is platform dependent while the :class:`SoftFileLock <filelock.SoftFileLock>`
is not. Use the :class:`FileLock <filelock.FileLock>` if all instances of your application are running on the same
platform and a :class:`SoftFileLock <filelock.SoftFileLock>` otherwise.

The :class:`SoftFileLock <filelock.SoftFileLock>` only watches the existence of the lock file. This makes it ultra
portable, but also more prone to dead locks if the application crashes. You can simply delete the lock file in such
cases.

Recovering abandoned soft locks
-------------------------------

The classic :class:`SoftFileLock <filelock.SoftFileLock>` never removes the lock file when a process is killed with
``SIGKILL`` or crashes, so every later acquisition keeps waiting on the file left on disk. Pass
``recover_abandoned=True`` to opt into a recoverable soft lock for the case where all participants run on the same
Linux host and in the same PID namespace and use a local filesystem:

.. code-block:: python

    from filelock import SoftFileLock, Timeout

    lock = SoftFileLock("high_ground.txt.lock", recover_abandoned=True)

    try:
        with lock.acquire(timeout=10):
            with open("high_ground.txt", "a") as f:
                f.write("I was the chosen one.")
    except Timeout:
        print("Another writer is still alive, or the lock record cannot be trusted.")

When the lock is acquired in this mode the lock file contains an identity record (holder PID, the process start time
from ``/proc/<pid>/stat``, the boot id and a unique generation token). A later contender takes over an abandoned
lock only after it can confirm the original holder has exited: the PID no longer exists, the process is a reaped
zombie, or the PID has been recycled by a different process (the recorded start time no longer matches). A machine
reboot also invalidates the record. The takeover is atomic and serialized between contenders, and a release only
removes the lock file when its record still carries the releasing generation's token, so a late cleanup can never
delete a lock that a later process acquired.

Occupancy that cannot be attributed to a confirmed-dead holder keeps the lock occupied: this includes the zero-byte
files left by the classic :class:`SoftFileLock <filelock.SoftFileLock>`, truncated or corrupt records and unknown
formats. Such a lock is intentionally not removed automatically; delete the file manually after inspecting it.

The recovery mode is mutually exclusive with the classic soft lock on the same path: a classic lock holds a zero-byte
file that the recovery mode treats as unidentifiable occupancy, while a recovery record blocks the classic
create-if-absent open. ``acquire(blocking=False)`` and ``timeout=0`` still make exactly one attempt and raise
:class:`Timeout <filelock.Timeout>` when the lock is busy; blocking calls keep the usual timeout and polling rules.
The lock remains reentrant on the same instance. After ``fork`` a child sees the inherited object as unlocked with a
zero counter and must contend for the lock itself; a forked child that stays alive does not prevent recovery after the
original holder exits, because the record identifies the original holder by PID and start time.

Using ``is_singleton=True`` for the same path caches one instance per class; creating a singleton with a different
``recover_abandoned`` value raises :class:`ValueError`, just like the other constructor arguments. On any platform
other than Linux, opening a recovery-mode lock (calling :meth:`acquire <filelock.BaseFileLock.acquire>`) raises
:class:`ValueError`.

Asyncio support
---------------

The :class:`AsyncFileLock <filelock.AsyncFileLock>` and :class:`AsyncSoftFileLock <filelock.AsyncSoftFileLock>` classes
provide an asyncio compatible interface over the same lock files. Acquire them with ``await lock.acquire()``, use them
as an async context manager (``async with lock:``) or combine both (``async with await lock.acquire():``). Use ``async
with`` rather than ``with`` — the async locks reject ``with`` because it cannot await.

By default an async lock is reentrant for every user of the instance: once acquired, another coroutine using the same
instance is allowed straight in. This mirrors the threading behaviour but is rarely what you want when several tasks
share one lock object, as the second task will not wait for the first one to finish writing.

Pass ``task_owned=True`` to make the lock reentrant per asyncio task instead. The task that acquires the lock owns it;
any other task keeps waiting until that task releases every level. ``task_owned`` is limited to a single event loop and
cannot be combined with ``thread_local=True`` or ``is_singleton=True``:

.. code-block:: python

    from filelock import AsyncFileLock, Timeout

    lock = AsyncFileLock("high_ground.txt.lock", task_owned=True)

    async def writer():
        async with lock:
            # Reentrant within this task only; other tasks wait here.
            async with lock:
                ...
        # The last level exited here, so another task may enter.

    async def reader():
        # ``blocking=False`` / ``timeout=0`` make exactly one attempt.
        try:
            async with await lock.acquire(timeout=1):
                ...
        except Timeout:
            print("Another task is still writing.")

A few rules apply to the task-owned mode:

- ``is_locked`` reports whether the lock has a holder and ``lock_counter`` counts the successful acquisitions made by
  the current holder.
- Releasing when nobody holds the lock is a no-op. A task other than the holder cannot release it, even with
  ``force=True`` — that raises :class:`RuntimeError`. The holder may release with ``force=True`` to drop every level.
- Cancelling a waiter raises :class:`asyncio.CancelledError` immediately in that waiter and leaves the current holder
  untouched. If a backend acquisition completes after the requester timed out or was cancelled, the backend lock is
  handed straight back — the late acquisition is never treated as ownership and the next task on this instance still
  waits.
- Once the final release starts it runs to completion even if the releasing task is cancelled, so the next task on the
  instance keeps waiting until the backend is actually free.

FileLocks and threads
---------------------

By default the :class:`FileLock <filelock.FileLock>` internally uses :class:`threading.local <threading.local>`
to ensure that the lock is thread-local. If you have a use case where you'd like an instance of ``FileLock`` to be shared
across threads, you can set the ``thread_local`` parameter to ``False`` when creating a lock. For example:

.. code-block:: python

    lock = FileLock("test.lock", thread_local=False)
    # lock will be re-entrant across threads

    # The same behavior would also work with other instances of BaseFileLock like SoftFileLock:
    soft_lock = SoftFileLock("soft_test.lock", thread_local=False)
    # soft_lock will be re-entrant across threads.


Behavior where :class:`FileLock <filelock.FileLock>` is thread-local started in version 3.11.0. Previous versions,
were not thread-local by default.

Note: If disabling thread-local, be sure to remember that locks are re-entrant: You will be able to
:meth:`acquire <filelock.BaseFileLock.acquire>` the same lock multiple times across multiple threads.

Contributions and issues
------------------------

Contributions are always welcome, please make sure they pass all tests before creating a pull request. This module is
hosted on `GitHub <https://github.com/tox-dev/py-filelock>`_. If you have any questions or suggestions, don't hesitate
to open a new issue 😊. There's no bad question, just a missed opportunity to learn more.

.. toctree::
   :hidden:

   self
   api
   license
   changelog
