# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Runs the groups of tests that share amortized decorators (--fast-run), or
# each test on its own (--slow-run), in several worker processes at once (--procs).
#
# The parent process compiles the tests once, then starts up to --procs
# workers, each of which is this test framework started with --worker-slot and
# --worker-shared-dir. The shared directory holds the ordered list of groups.
# Each worker claims the next unclaimed group in the list, runs it, and claims
# another until none are left, so no group has to be assigned to a worker ahead
# of time and a slow group does not leave the other workers idle. With
# --procs 1, the tests are not run through here at all. With --slow-run each
# test is a group of its own.
#
# A worker that finds no group left to claim helps with the group that has the
# most tests no worker has started yet (fast-run only, and never an exclusive
# group). It claims one of those tests, enters the group's decorators itself,
# and keeps claiming tests of the group until none are left, so the tests of
# a few big groups end up spread over the workers that would otherwise be idle.
# A test is claimed, like a group, by creating a file; see claim_tests. A group
# is done for the worker waiting to run the exclusive groups once its owner has
# finished it and no helper is left in it.
#
# Groups containing a test listed in tests_to_run_exclusively in
# config_tests.json are last in the list. Only worker EXCLUSIVE_SLOT runs them,
# one at a time, once every other group is done; the other workers exit when
# they reach them. That serializes them without a barrier in the parent.
#
# Workers run on injected GPUs, so they do not share any hardware. What they
# would share instead, such as ports, sockets and files, is made unique to
# the worker (see DCGM_TEST_WORKER, test_globals.py and test_utils.py).
#
# What the workers leave outside the log directory (the absolute paths
# test_utils.worker_unique_path() gave them, and their NVML injection folders)
# is removed before a run starts, so an earlier run does not affect it, and
# after it, if every test passed, so a failed run's are there to look at.

import collections
import datetime
import fcntl
import glob
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import types

import logger
import option_parser
import test_compile

QUEUE_FILE = "groups.txt"
CLAIMS_DIR = "claims"
DONE_DIR = "done"
TESTS_DIR = "tests"
HELPERS_DIR = "helpers"
SIZES_FILE = "sizes.json"
# Seconds each test took, by "module.function". A run writes the file for its
# mode to the log directory. Copy one (--slow-run's is more accurate) to the
# directory the tests run from as DURATIONS_FILE, to order the next run's
# groups, longest first.
DURATIONS_FILE = "durations.json"
DURATIONS_FILE_FAST = "durations.fast.json"
DURATIONS_FILE_SLOW = "durations.slow.json"
EXCLUSIVE_PREFIX = "exclusive:"
EXCLUSIVE_SLOT = 0
EXCLUSIVE_POLL_SECONDS = 0.5
PROGRESS_INTERVAL_SECONDS = 30
STDOUT_TAIL_LINES = 30
STRAY_CLEANUP_TIMEOUT_SECONDS = 30
GROUP_BEGIN_MARK = "@@DCGM_GROUP_BEGIN@@ "
# The folder of the injected NVML library of a worker is this, and its slot.
NVML_INJECTION_FOLDER_PREFIX = "/run/nvml-injection"
# The files recording what the workers handed out, to remove it (see
# record_worker_path), are named for their slots in the directory that is this
# and the user, in the temporary directory. Only the user may use it.
LEFTOVERS_MANIFEST_PREFIX = "dcgm_test_worker_leftovers"
# The processes of the run of each user that has them are recorded in the
# directory that is this and the user, in SINGLE_INSTANCE_LOCK_DIR, as the lock
# is, so that the next run, of any user, finds them and stops them if the run
# is killed. The workers of the run: their slots, process ids, start times and
# directories. The hostengines of a run with no workers: their process ids and
# start times.
PROCESSES_DIR_PREFIX = "dcgm_test_processes"
WORKERS_RECORD = "workers"
HOSTENGINES_RECORD = "hostengines"
# Held, for as long as the test framework runs, by the one that is running, as
# the paths, ports and folders tests use are the same for every run.
SINGLE_INSTANCE_LOCK_FILE = "dcgm_test_framework.lock"
# Not the temporary directory, which TMPDIR and the like change, as every run
# must use the same file.
SINGLE_INSTANCE_LOCK_DIR = "/tmp"
# Set, to an id of the run, in the environment of the run, which everything it
# starts inherits, so the next run finds what it left running even when nothing
# recorded it, such as an nvvs whose hostengine was killed. A test that means a
# process to outlive the run starts it without this in its environment.
RUN_MARKER_ENV = "DCGM_TEST_RUN"


def test_entry_name(module, function):
    """
    The queue entry for a test that runs on its own (--slow-run).
    """
    return f"{module.__name__}.{function.__name__}"


# The group the worker is running, for claim_tests: its queue entry, whether
# the worker is helping (not the one that claimed the group), and the index of
# the test a helper has claimed to start with, if it has not run it yet.
_running = None


def _claim_file(path):
    """
    Creates the file at path, and returns whether this worker created it.
    Creating the file is the claim. Exactly one worker succeeds.
    """
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False

    return True


def _claim_next_test(sharedDir, name, size, reverse):
    """
    Claims and returns the index of a test of the group that no worker has
    started, or None if there is none. A helper claims from the end of the
    group, as the worker that owns it runs the tests from the start.
    """
    testsDir = os.path.join(sharedDir, TESTS_DIR, name)
    os.makedirs(testsDir, exist_ok=True)
    for index in (reversed(range(size)) if reverse else range(size)):
        if _claim_file(os.path.join(testsDir, str(index))):
            return index

    return None


def claim_tests(functions, replay=False):
    """
    Worker side. Yields the functions, from the list of the functions of the
    group the worker is running (see claim_groups), that this worker claims,
    claiming each just before it is yielded. The group may be run by several
    workers at once, each running the tests it claims. Outside a parallel
    worker, or in a group that is not shared, it yields all of them.

    With replay, as when a decorator of the group failed before any test ran,
    a helper only yields the test it claimed to start with, as the owner of the
    group is the one that reports the others.
    """
    if _running is None:
        yield from functions
        return

    sharedDir = option_parser.options.worker_shared_dir
    first = _running.first
    _running.first = None
    if first is not None:
        yield functions[first]

    if replay and _running.helper:
        return

    while True:
        index = _claim_next_test(sharedDir, _running.name, len(functions),
                                 _running.helper)
        if index is None:
            return

        yield functions[index]


def claim_groups(functions, key=lambda f: f.__name__):
    """
    Worker side. Yields the functions, from the list of amortized decorator
    functions (or, with --slow-run, of tests) the worker was given, that this
    worker claims from the queue, in queue order, claiming each just before it
    is yielded. key gives the queue entry of a function.

    Exclusive groups are claimed only by worker EXCLUSIVE_SLOT, and only after
    every other group is done. The other workers stop at the first one. The
    functions are all the groups of the tests, as the compiled tests are one
    module, so this is called once per worker. The tests of --slow-run are in
    modules, so it is called once per module.

    Once there is no group left to claim, with --fast-run, the worker yields
    groups other workers are running that have tests no worker has started,
    most such tests first, and claim_tests gives it those tests. The worker
    waiting to run the exclusive groups does that first.
    """
    global _running

    sharedDir = option_parser.options.worker_shared_dir
    slot = option_parser.options.worker_slot
    byName = {key(f): f for f in functions}

    with open(os.path.join(sharedDir, QUEUE_FILE)) as queueFile:
        entries = queueFile.read().split()

    names = [e[len(EXCLUSIVE_PREFIX):] if e.startswith(EXCLUSIVE_PREFIX) else e
             for e in entries]
    parallelNames = [e for e in entries if not e.startswith(EXCLUSIVE_PREFIX)]

    def mark_done(name):
        open(os.path.join(sharedDir, DONE_DIR, name), "w").close()

    def all_parallel_done():
        # In this order: a helper registers before it claims a test, and the
        # owner marks the group done after claiming the last one.
        if not set(parallelNames) <= set(os.listdir(os.path.join(sharedDir, DONE_DIR))):
            return False

        return not os.listdir(os.path.join(sharedDir, HELPERS_DIR))

    def helpable():
        """
        Returns (tests no worker has started, name) of the groups of the
        queue that this worker may help with, most tests first.
        """
        try:
            with open(os.path.join(sharedDir, SIZES_FILE)) as sizesFile:
                sizes = json.load(sizesFile)
        except (OSError, ValueError):
            return []  # Not --fast-run, so there are no tests to share.

        done = set(os.listdir(os.path.join(sharedDir, DONE_DIR)))
        claimed = set(os.listdir(os.path.join(sharedDir, CLAIMS_DIR)))
        candidates = []
        for name in parallelNames:
            if name not in byName or name not in claimed or name in done:
                continue

            try:
                started = len(os.listdir(
                    os.path.join(sharedDir, TESTS_DIR, name)))
            except OSError:
                started = 0

            if sizes.get(name, 0) > started:
                candidates.append((started - sizes[name], name))

        return sorted(candidates)

    def help_others():
        global _running

        while True:
            for _, name in helpable():
                helperPath = os.path.join(
                    sharedDir, HELPERS_DIR, f"{name}.{slot}")
                # Before claiming the test, so the worker waiting for the
                # exclusive groups sees this one if it got a test.
                open(helperPath, "w").close()
                try:
                    with open(os.path.join(sharedDir, SIZES_FILE)) as sizesFile:
                        size = json.load(sizesFile)[name]

                    first = _claim_next_test(sharedDir, name, size, True)
                    if first is None:
                        continue  # The others got them all.

                    _running = types.SimpleNamespace(
                        name=name, helper=True, first=first)
                    try:
                        logger.print_stdout_line(GROUP_BEGIN_MARK + name)
                    except Exception as ex:
                        logger.warning(
                            f"Could not mark the start of helping with group {name}: {ex}")

                    yield byName[name]
                    break  # Look again, as the others may have changed.
                finally:
                    _running = None
                    try:
                        os.unlink(helperPath)
                    except OSError:
                        pass
            else:
                return  # Nothing to help with.

    helped = False
    for entry, name in zip(entries, names):
        if entry != name:
            if not helped:
                helped = True
                yield from help_others()

            if slot != EXCLUSIVE_SLOT:
                return

            # The parent stops this worker if another one fails to finish.
            while not all_parallel_done():
                time.sleep(EXCLUSIVE_POLL_SECONDS)

        if name not in byName:
            continue

        # Creating the file is the claim.
        if not _claim_file(os.path.join(sharedDir, CLAIMS_DIR, name)):
            continue

        # However the caller leaves the group, including by an exception that
        # ends this generator, it is done. Otherwise the worker waiting to run
        # the exclusive groups would wait for it forever.
        try:
            # Tells the parent who is running the group, and since when. The
            # group is run even if this fails, as it only reports progress.
            try:
                with open(os.path.join(sharedDir, CLAIMS_DIR, name), "w") as claimFile:
                    claimFile.write(f"{slot} {time.time()}\n")

                # Lets the parent keep the output of the group together.
                logger.print_stdout_line(GROUP_BEGIN_MARK + name)
            except Exception as ex:
                logger.warning(
                    f"Could not record the claim of group {name}: {ex}")

            _running = types.SimpleNamespace(
                name=name, helper=False, first=None)
            yield byName[name]
        finally:
            _running = None
            mark_done(name)

    if not helped:
        yield from help_others()


def write_worker_result(stats):
    """
    Worker side. Records the counts of tests run by this worker, and of the
    framework warnings it logged, for the parent.
    """
    sharedDir = option_parser.options.worker_shared_dir
    slot = option_parser.options.worker_slot
    with open(os.path.join(sharedDir, f"result.{slot}.json"), "w") as resultFile:
        json.dump(
            {**stats, "warnings": logger.messages_level_counts[logger.WARNING]}, resultFile)


def _strip_option(argv, name):
    """
    Returns argv without the option name and its value, in either the
    "name value" or "name=value" form.
    """
    stripped = []
    skipNext = False
    for arg in argv:
        if skipNext:
            skipNext = False
        elif arg == name:
            skipNext = True
        elif not arg.startswith(name + "="):
            stripped.append(arg)

    return stripped


def _load_durations():
    """
    Returns the durations of tests, by "module.function", from DURATIONS_FILE
    in the current directory, or an empty dict if there is no usable file.
    """
    try:
        with open(DURATIONS_FILE) as durationsFile:
            durations = json.load(durationsFile)
    except (OSError, ValueError):
        return {}

    if not isinstance(durations, dict):
        return {}

    return {k: v for k, v in durations.items()
            if isinstance(v, (int, float)) and v >= 0}


def _group_duration(groups, name, durations, default):
    """
    Returns the expected seconds a group takes: the sum of the durations of its
    tests, using default for a test with none.
    """
    return sum(durations.get(f"{module}.{function}", default)
               for module, function in groups[name][1])


def _plan_groups(groups):
    """
    Returns the names of the groups that run in any worker, and the names of
    those that run on their own, after the others.

    The first are longest first, if there is a DURATIONS_FILE, so the groups
    left at the end are the short ones and the workers finish together.
    Without one, with --fast-run they are largest first, and with --slow-run
    they stay in the order the tests would run serially. The second are the
    groups containing a test listed in tests_to_run_exclusively in
    config_tests.json.
    """
    exclusiveTests = set(test_compile.json_data.get(
        "tests_to_run_exclusively", []))

    def is_exclusive(name):
        return any(function_name in exclusiveTests
                   for _, function_name in groups[name][1])

    parallel = [name for name in groups if not is_exclusive(name)]
    durations = _load_durations()
    if durations:
        default = sum(durations.values()) / len(durations)
        parallel.sort(key=lambda name: (
            -_group_duration(groups, name, durations, default), name))
    elif option_parser.options.fast_run:
        parallel.sort(key=lambda name: (-len(groups[name][1]), name))
    exclusive = sorted(name for name in groups if is_exclusive(name))

    return parallel, exclusive


def _add_results(totals, results):
    """
    Adds the counts each of the results of workers has, to those in totals,
    which are the tests of each outcome and the framework warnings.
    """
    for result in results:
        for key in totals:
            totals[key] += result.get(key, 0)


_instanceLock = None


def single_instance_lock_path():
    return os.path.join(SINGLE_INSTANCE_LOCK_DIR, SINGLE_INSTANCE_LOCK_FILE)


def acquire_single_instance_lock():
    """
    Takes the lock that only one test framework at a time on this machine, of
    any user, may hold, until this process ends. Returns whether it was taken,
    which it is not if another test framework is running. The operating system
    releases the lock when its holder ends, however it does, so one is never
    left behind.
    """
    global _instanceLock
    if _instanceLock is not None:
        return True

    path = single_instance_lock_path()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    while True:
        # Not creating it first, which a file of another user in a
        # directory everyone can use may not allow.
        try:
            descriptor = os.open(path, flags)
            break
        except FileNotFoundError:
            pass

        try:
            descriptor = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o666)
            os.fchmod(descriptor, 0o666)
            break
        except FileExistsError:
            continue

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return False
    except OSError:
        os.close(descriptor)
        raise

    _instanceLock = descriptor
    return True


def _nvml_injection_folder(slot):
    return f"{NVML_INJECTION_FOLDER_PREFIX}.{slot}"


def _leftovers_dir():
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return os.path.join(tempfile.gettempdir(), f"{LEFTOVERS_MANIFEST_PREFIX}.{uid}")


def _leftovers_manifest(slot):
    return os.path.join(_leftovers_dir(), str(slot))


def _read_record(path):
    """
    Returns the lines of the record at path, without following a link in place
    of it, or waiting on anything but a regular file, such as a FIFO another
    user put there. Raises OSError if there is none to read.
    """
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK |
                         getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor) as recordFile:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            logger.error(f"Ignoring {path}, which is not a regular file.")
            raise OSError(f"{path} is not a regular file")
        return recordFile.read().splitlines()


def _open_record(path, flags):
    """
    Opens the record at path for writing, with flags (os.O_APPEND or
    os.O_TRUNC), making it with no access for anyone but this user.
    """
    descriptor = os.open(path,
                         os.O_WRONLY | os.O_CREAT | getattr(
                             os, "O_NOFOLLOW", 0) | flags,
                         0o600)
    return os.fdopen(descriptor, "w")


def _read_manifest(slot):
    """
    Returns the paths recorded for slot. Raises OSError if there is none to read.
    """
    return _read_record(_leftovers_manifest(slot))


def _open_manifest(slot, flags):
    """
    Opens the record of paths of slot for writing, with flags.
    """
    return _open_record(_leftovers_manifest(slot), flags)


def _is_private_dir(path, uid=None):
    """
    Returns whether path is a directory, not a link to one, that only the user
    uid, by default this one, can use. The temporary directory is shared, so
    another user could otherwise have made it, and have the records in it name
    what to remove.
    """
    try:
        info = os.lstat(path)
    except OSError:
        return False

    if not stat.S_ISDIR(info.st_mode):
        return False

    if hasattr(os, "getuid"):
        return (info.st_uid == (os.getuid() if uid is None else uid)
                and not info.st_mode & 0o077)

    return True


def _make_leftovers_dir():
    """
    Makes the directory of the records of paths, private to this user from the
    start, if there is none. Returns whether it is there and private.
    """
    return _make_private_dir(_leftovers_dir())


def _make_private_dir(path):
    """
    Makes the directory path, private to this user from the start, if there is
    none. Returns whether it is there and private.
    """
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError as ex:
        logger.debug(f"Could not make {path}: {ex}")
        return False

    return _is_private_dir(path)


# The paths this worker has recorded, so that each is written once.
_recorded_paths = set()


def record_worker_path(path):
    """
    Worker side. Records path, which test_utils.worker_unique_path() or
    worker_unique_dir_path() gave a test to create, so the parent can remove it
    when the run is over (see _remove_worker_leftovers). Only absolute paths
    are recorded, as a relative one, such as the name of a service account,
    does not say where it is. Does nothing outside a worker.
    """
    slot = os.environ.get("DCGM_TEST_WORKER")
    if slot is None or not os.path.isabs(path) or path in _recorded_paths:
        return

    if not _make_leftovers_dir():
        logger.debug(
            f"Could not record {path} for removal: {_leftovers_dir()} is not private to this user")
        return

    try:
        with _open_manifest(slot, os.O_APPEND) as manifest:
            manifest.write(path + "\n")
        _recorded_paths.add(path)
    except OSError as ex:
        logger.debug(f"Could not record {path} for removal: {ex}")


def _is_below_top_directory(path):
    """
    Returns whether path is absolute, in normal form, and below the top
    directory, so not "/" or a directory directly in it.
    """
    return (os.path.isabs(path)
            and os.path.normpath(path) == path
            and len(path.split(os.sep)) > 2)


def _is_in_worker_root(path):
    """
    Returns whether path is in a directory that tests are given paths in, once
    links are followed. A record of paths may be written by another user, so it
    cannot name what is outside of those.
    """
    parent = os.path.realpath(os.path.dirname(path))
    for root in {"/tmp", "/var/tmp", tempfile.gettempdir()}:
        root = os.path.realpath(root)
        if parent == root or parent.startswith(root + os.sep):
            return True

    return False


def _is_worker_path(path, slot):
    """
    Returns whether path is one of those a worker in slot is given, and so
    safe to remove: below the top directory, in a directory tests are given
    paths in, and named for the slot.
    """
    return (_is_below_top_directory(path)
            and _is_in_worker_root(path)
            and (path.endswith(f".{slot}")
                 or os.path.basename(path) == f"dcgm_test_worker_{slot}"))


def _remove_path(path):
    """
    Removes the file, directory tree or link at path, if there is one, and
    returns whether it did. Does not follow links. Never removes the top
    directory, or one directly in it.
    """
    if not _is_below_top_directory(path):
        logger.warning(
            f"Not removing {path}, which is not below the top directory.")
        return False

    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)
    except FileNotFoundError:
        return False
    except OSError as ex:
        logger.debug(f"Could not remove {path}: {ex}")
        return False

    return True


def _leftover_slots(slots):
    """
    Returns slots and the slots of earlier runs that left an NVML injection
    folder or a record of paths, sorted. An earlier run may have had more
    workers than this one.
    """
    found = set(slots)
    prefix = NVML_INJECTION_FOLDER_PREFIX + "."
    for path in glob.glob(glob.escape(prefix) + "*"):
        suffix = path[len(prefix):]
        if suffix.isdigit():
            found.add(int(suffix))

    if _is_private_dir(_leftovers_dir()):
        try:
            found.update(int(name) for name in os.listdir(_leftovers_dir())
                         if name.isdigit())
        except OSError:
            pass

    return sorted(found)


def _remove_worker_leftovers(slots):
    """
    Removes what workers in slots, and in the slots of earlier runs, left
    outside the log directory: their NVML
    injection folders, and the paths recorded by record_worker_path(), such as
    the home directories of tests, sockets and files. Best effort: what cannot
    be removed, such as files of another user without root, is left, and stays
    recorded for a later run to try again. Returns
    how many were removed.
    """
    removed = 0
    # What another user could have written is not trusted.
    trusted = _is_private_dir(_leftovers_dir())
    for slot in _leftover_slots(slots):
        paths = {_nvml_injection_folder(slot)}
        recorded = set()
        manifest = _leftovers_manifest(slot)
        try:
            if not trusted:
                raise OSError
            for line in _read_manifest(slot):
                if _is_worker_path(line, slot):
                    paths.add(line)
                    recorded.add(line)
                else:
                    logger.debug(
                        f"Not removing {line}, which is not a path of worker {slot}.")
        except OSError:
            pass

        kept = []
        for path in sorted(paths):
            removed += _remove_path(path)
            if os.path.lexists(path) and path in recorded:
                kept.append(path)

        # What could not be removed stays recorded, to try again later.
        if not trusted:
            continue

        if kept:
            try:
                with _open_manifest(slot, os.O_TRUNC) as manifestFile:
                    manifestFile.write("\n".join(kept) + "\n")
            except OSError as ex:
                logger.debug(f"Could not keep the record {manifest}: {ex}")
        else:
            _remove_path(manifest)

    if trusted:
        try:
            os.rmdir(_leftovers_dir())
        except OSError:
            pass  # Records are kept in it, or a worker is making one.

    return removed


def _processes_dir(uid=None):
    if uid is None:
        uid = os.getuid() if hasattr(os, "getuid") else 0

    return os.path.join(SINGLE_INSTANCE_LOCK_DIR, f"{PROCESSES_DIR_PREFIX}.{uid}")


def _workers_record(directory=None):
    return os.path.join(directory or _processes_dir(), WORKERS_RECORD)


def _hostengines_record(directory=None):
    return os.path.join(directory or _processes_dir(), HOSTENGINES_RECORD)


def _record_worker(slot, pid, workerDir):
    """
    Records the worker slot, its process id and when it started, and its
    directory, for reap_earlier_workers() to find if this process is killed
    before it can stop the worker. Best effort.
    """
    startTime = _process_start_time(pid)
    if startTime is None or not _make_private_dir(_processes_dir()):
        return

    try:
        with _open_record(_workers_record(), os.O_APPEND) as recordFile:
            recordFile.write(f"{slot} {pid} {startTime} {workerDir}\n")
    except OSError as ex:
        logger.debug(f"Could not record worker {slot}: {ex}")


def _clear_workers_record():
    try:
        os.unlink(_workers_record())
    except OSError:
        pass


def record_hostengine(pid):
    """
    Records the hostengine pid, and when it started, for reap_earlier_workers()
    to stop if this run is killed before it can. Not for a parallel test
    worker's, which its slot tells (see _kill_stray_hostengines()). Best effort.
    """
    if os.environ.get("DCGM_TEST_WORKER") is not None:
        return

    startTime = _process_start_time(pid)
    if startTime is None or not _make_private_dir(_processes_dir()):
        return

    try:
        with _open_record(_hostengines_record(), os.O_APPEND) as recordFile:
            recordFile.write(f"{pid} {startTime}\n")
    except OSError as ex:
        logger.debug(f"Could not record hostengine {pid}: {ex}")


def _recorded_hostengines(directory=None):
    """
    Returns the hostengines in the record in directory, by default this user's,
    that are still running, as a dict of their start times by process id.
    """
    running = {}
    path = _hostengines_record(directory)
    try:
        lines = _read_record(path)
    except OSError:
        return running

    for line in lines:
        try:
            pid, startTime = (int(field) for field in line.split(" "))
        except ValueError:
            logger.error(
                f"Ignoring a hostengine record that is not valid in {path}: {line!r}")
            continue

        if _process_start_time(pid) == startTime:
            running[pid] = startTime

    return running


def forget_hostengines():
    """
    Removes the record of hostengines when none of them is running, as it is
    when a run ends as it should. Otherwise it is kept for the next run.
    """
    if _is_private_dir(_processes_dir()) and not _recorded_hostengines():
        try:
            os.unlink(_hostengines_record())
        except OSError:
            pass


def _process_owner(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def _may_stop(pid, uid):
    """
    Returns whether a record of the user uid may name process pid: one the user
    owns, or any if the user is root or uid is None, as for this run's own.
    """
    return uid in (None, 0) or _process_owner(pid) == uid


def _recorded_workers(directory=None):
    """
    Returns the valid entries of the workers' record in directory, by default
    this user's, as (slot, pid, start time, worker directory) tuples, logging
    those that are not valid. It can hold those of more than one run, when an
    earlier run's cleanup gave up.
    """
    path = _workers_record(directory)
    try:
        lines = _read_record(path)
    except OSError:
        return []

    workers = []
    for line in lines:
        try:
            slot, pid, startTime, workerDir = line.split(" ", 3)
            slot, pid, startTime = int(slot), int(pid), int(startTime)
        except ValueError:
            logger.error(
                f"Ignoring a worker record that is not valid in {path}: {line!r}")
            continue

        if os.path.normpath(workerDir) != workerDir or not os.path.isabs(workerDir):
            logger.error(
                f"Ignoring a worker record whose directory is not an absolute, normalized path in {path}: {line!r}")
            continue

        workers.append((slot, pid, startTime, workerDir))

    return workers


def _reap_user(directory, uid):
    """
    Stops the processes recorded in directory, which is that of the user uid,
    and what they started, then removes it. Returns how many it stopped. A
    record is only trusted for processes the user owns, unless the user is
    root: another could otherwise have it name the processes of someone else.
    """
    stray = {}
    workerDirs = set()
    for slot, pid, startTime, workerDir in _recorded_workers(directory):
        # A worker that has ended, as one killed by a second interrupt, can
        # still have left hostengines and nvvs running, which its slot and
        # directory find. Only the recorded process itself is stopped, not
        # another that has its id.
        workerDirs.add((slot, workerDir))
        if _process_start_time(pid) != startTime or not _may_stop(pid, uid):
            continue

        # The tests it started are orphaned once it is gone, so list them first.
        for child in _find_descendants(pid):
            childStart = _process_start_time(child)
            if childStart is not None and _may_stop(int(child), uid):
                stray[int(child)] = (
                    f"process {child} started by worker {slot}, left running by a killed test run",
                    childStart)

        stray[pid] = (
            f"worker {slot} (process {pid}), left running by a killed test run", startTime)

    # Those of a run with no workers.
    hostengines = [pid for pid in _recorded_hostengines(directory)
                   if _may_stop(pid, uid)]
    for pid in hostengines:
        _kill_hostengine(pid, "a killed test run", stray, uid)

    _stop_processes(stray)
    records = [_hostengines_record(directory)]
    # Kept for the next run to look again if some could not be stopped.
    if not workerDirs or _kill_stray_processes(workerDirs, uid):
        records.append(_workers_record(directory))

    for path in records:
        try:
            os.unlink(path)
        except OSError:
            pass

    try:
        os.rmdir(directory)
    except OSError:
        pass

    return len(stray) + len(hostengines)


def reap_earlier_workers():
    """
    Stops the workers a run, of any user, left running because it was killed,
    as it could not stop them, and the hostengines and nvvs processes they and
    their tests started, then forgets them. Call it once the single instance
    lock is held, as no other run is then using them. A process is told from
    another by the time it started, as well as its id. Only root can stop those
    of another user, and a run of another user is only warned of. Returns how
    many processes it stopped.
    """
    stopped = 0
    prefix = glob.escape(os.path.join(
        SINGLE_INSTANCE_LOCK_DIR, PROCESSES_DIR_PREFIX)) + "."
    for directory in sorted(glob.glob(prefix + "*")):
        suffix = directory[len(prefix):]
        if not suffix.isdigit():
            continue

        uid = int(suffix)
        if not _is_private_dir(directory, uid):
            continue

        if hasattr(os, "geteuid") and os.geteuid() not in (0, uid):
            logger.warning(
                f"A killed test run of user {uid} may have left processes running; {directory} has them. Run as that user, or root, to stop them.")
            continue

        stopped += _reap_user(directory, uid)

    stopped += _kill_marked_processes(
        os.geteuid() if hasattr(os, "geteuid") else None)

    if stopped:
        logger.info(
            f"Stopped {stopped} process(es) left running by a killed test run.")

    return stopped


def mark_run():
    """
    Marks the environment of this run, and so of everything it starts, for
    _kill_marked_processes() of the next run. Call it after
    reap_earlier_workers().
    """
    os.environ[RUN_MARKER_ENV] = f"{os.getpid()}.{_process_start_time(os.getpid())}"


def _kill_marked_processes(uid):
    """
    Stops the processes another run marked (see mark_run()), those of the user
    uid, or any if uid is root or None. Call it once the single instance lock
    is held, as that run has then ended. Returns how many it stopped.
    """
    stray = {}
    thisRun = os.environ.get(RUN_MARKER_ENV)
    # Every process with a command line, which leaves out kernel threads.
    for pid in _find_pids("."):
        if int(pid) == os.getpid():
            continue

        run = _process_environment(pid).get(RUN_MARKER_ENV)
        startTime = _process_start_time(pid)
        if (run is not None and run != thisRun and startTime is not None
                and _may_stop(int(pid), uid)):
            stray[int(pid)] = (
                f"process {pid} left running by a killed test run", startTime)

    _stop_processes(stray)
    return len(stray)


def _run_passed(totals, failedWorkers):
    """
    Returns whether every test passed, given the counts of tests of the
    workers and the descriptions of workers that failed without reporting.
    """
    return not (failedWorkers or totals["failed"] or totals["failureLogged"])


def _make_shared_dir(path, mode=0o700):
    """
    Creates the directory at path, private to this user unless mode says
    otherwise. The coordination directories are only used by the workers, which
    run as the user of the parent.
    """
    os.makedirs(path, mode=mode, exist_ok=True)
    os.chmod(path, mode)


# For directories tests run as another user write in, as with the log dir. The
# sticky bit keeps users from deleting or renaming each other's files there.
_WORLD_WRITABLE = 0o1777
# For the directories above them, which such tests only need to reach.
_WORLD_TRAVERSABLE = 0o755


def _worker_environment(slot, workerDir):
    """
    Returns the environment for a worker, in which everything a worker would
    otherwise share with the others is private to it.
    """
    homeDir = os.path.join(workerDir, "home")
    _make_shared_dir(homeDir, _WORLD_WRITABLE)

    env = os.environ.copy()
    env["DCGM_TEST_WORKER"] = str(slot)
    # Not DCGM_HOME_DIR: starting an embedded hostengine changes the current
    # directory of the process to it, and tests find their files relative to
    # the current directory. Standalone hostengines are given it instead.
    env["DCGM_TEST_WORKER_HOME_DIR"] = homeDir
    env["DCGM_POLICY_CONFIG_PATH"] = os.path.join(workerDir, "policies.yaml")
    # The injected NVML library reads GPU bind, unbind and other events from
    # files in this folder, and deletes them. A shared folder would let one
    # worker's library take, and act on, another worker's events.
    env["DCGM_NVML_INJECTION_FOLDER"] = _nvml_injection_folder(slot)
    env["DCGM_POLICY_ALLOWED_DIRS"] = workerDir
    return env


def _worker_command(slot, workerDir, sharedDir):
    argv = _strip_option(sys.argv[1:], "--procs")
    argv = _strip_option(argv, "--log-dir")

    # The parent has already checked the environment, and workers checking for
    # other processes would see each other.
    return ([sys.executable, os.path.abspath(sys.argv[0])] + argv
            + ["--log-dir", workerDir,
               "--no-env-check", "--no-process-check",
               "--worker-slot", str(slot),
               "--worker-shared-dir", sharedDir])


def _stdout_path(sharedDir, slot):
    return os.path.join(sharedDir, f"stdout.{slot}.txt")


def _tail(path, lines):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return ""


def _exit_at_once(workers=()):
    """
    Ends this process without finishing the cleanup. What is left running is
    stopped by the next run.
    """
    for process in workers:
        if process.poll() is None:
            process.kill()
    logger.warning(
        "Interrupted again; exiting without finishing the cleanup. Processes left running are stopped by the next run.")
    os._exit(130)


def acknowledge_interrupt(what, workers=()):
    """
    Says that an interrupt was seen and what is being stopped, as that can take
    a while, and has a second interrupt end the run at once.
    """
    logger.warning(f"Interrupted; {what}. Press ^C again to exit at once.")
    signal.signal(signal.SIGINT, lambda signum, frame: _exit_at_once(workers))


def _stop_workers(workers):
    # SIGINT, as a KeyboardInterrupt lets a worker stop its hostengines on
    # the way out. SIGTERM would end it at once.
    acknowledge_interrupt(
        "waiting up to 15 seconds for the workers to stop their hostengines",
        workers.values())
    for process in workers.values():
        if process.poll() is None:
            process.send_signal(signal.SIGINT)

    deadline = time.time() + 15
    for process in workers.values():
        try:
            process.wait(max(0.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _find_pids(pattern):
    """
    Returns the ids of the processes whose command line matches the regular
    expression pattern, or an empty list if they cannot be listed.
    """
    try:
        return subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True,
                              check=False).stdout.split()
    except OSError:
        return []


def _find_descendants(pid):
    """
    Returns the ids of all the descendants of the process pid, or an empty list
    if they cannot be listed.
    """
    descendants = []
    try:
        children = subprocess.run(["pgrep", "-P", str(pid)], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, universal_newlines=True,
                                  check=False).stdout.split()
    except OSError:
        return descendants

    for child in children:
        descendants.append(child)
        descendants.extend(_find_descendants(child))
    return descendants


def _process_start_time(pid):
    """
    Returns when the process pid started, in clock ticks since boot, or None if
    there is no such process or it cannot be read. With its id, it tells the
    process from another that is later given the same id.
    """
    try:
        with open(f"/proc/{pid}/stat") as statFile:
            stat = statFile.read()
        # The command name, before the other fields, may contain spaces.
        return int(stat[stat.rindex(")") + 1:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _process_environment(pid):
    """
    Returns the environment the process pid started with, or an empty dict if
    there is no such process or it cannot be read.
    """
    try:
        with open(f"/proc/{pid}/environ", "rb") as environFile:
            entries = environFile.read().split(b"\0")
    except OSError:
        return {}
    env = {}
    for entry in entries:
        name, sep, value = entry.partition(b"=")
        if sep:
            env[name.decode(errors="replace")] = value.decode(errors="replace")
    return env


def _stop_processes(stray):
    """
    Stops the processes in stray, given as a dict of (description, start time
    from _process_start_time()) by process id. They are asked to exit first, as
    they may be stopping their own children, and killed if they have not exited
    after a few seconds. A process that has exited is never signalled, even if
    its id has since been given to another process.
    """
    def signal_process(pid, startTime, sig):
        if _process_start_time(pid) != startTime:
            return
        try:
            os.kill(pid, sig)
        except OSError:
            pass

    for pid, (description, startTime) in stray.items():
        logger.warning(f"Stopping {description}.")
        signal_process(pid, startTime, signal.SIGTERM)

    deadline = time.time() + 5
    remaining = dict(stray)
    while remaining and time.time() < deadline:
        for pid, (_, startTime) in list(remaining.items()):
            if _process_start_time(pid) != startTime:
                del remaining[pid]
        time.sleep(0.1)

    for pid, (description, startTime) in remaining.items():
        logger.warning(f"Killing {description}.")
        signal_process(pid, startTime, signal.SIGKILL)


def _kill_stray_hostengines(slots, uid=None):
    """
    Kills any hostengines the workers in slots left running, for example by
    crashing, and the processes they started, such as nvvs. A worker's
    hostengines are those started with its pid file (see
    test_utils.get_worker_hostengine_pid_basename()). Only those a record of
    the user uid may name are killed (see _may_stop()). Returns whether any
    were found.
    """
    found = False
    children = {}
    for slot in slots:
        # Anchored to a command whose executable is nv-hostengine, and to the
        # pid file of this run's worker, so no other process matches.
        pidBasename = f"nv-hostengine.{slot}.pid"
        pattern = (r"^[^[:space:]]*nv-hostengine[[:space:]].*--pid[[:space:]]+"
                   r"[^[:space:]]*/" + re.escape(pidBasename) + r"([[:space:]]|$)")
        for pid in _find_pids(pattern):
            if not _may_stop(int(pid), uid):
                continue
            found = True
            _kill_hostengine(int(pid), f"test worker {slot}", children, uid)

    _stop_processes(children)
    return found


def _kill_hostengine(pid, owner, children, uid=None):
    """
    Kills the hostengine pid that owner, such as a test worker, left running,
    and adds the processes it started, such as nvvs, to children, as
    _stop_processes() takes them, for the caller to stop. They are listed
    first: they are orphaned, and so no longer attributable to the hostengine,
    once it is gone. Only those a record of the user uid may name are added
    (see _may_stop()).
    """
    for child in _find_descendants(pid):
        startTime = _process_start_time(child)
        if startTime is not None and _may_stop(int(child), uid):
            children[int(child)] = (
                f"process {child} left running by hostengine {pid} of {owner}",
                startTime)
    logger.warning(f"Killing hostengine {pid} left running by {owner}.")
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _kill_stray_nvvs(workerDirs, uid=None):
    """
    Kills any nvvs processes left running by the workers, given as (slot,
    directory) pairs, for example when the run was interrupted. A worker's
    nvvs processes log under its directory (see _worker_command()), or have its
    home directory in their environment (see _worker_environment()), which is
    how they are told from those of anything else. Only those a record of the
    user uid may name are killed (see _may_stop()). Returns whether any were
    found.
    """
    def add(pid, slot):
        startTime = _process_start_time(pid)
        if startTime is not None and _may_stop(int(pid), uid):
            stray[int(pid)] = (
                f"nvvs {pid} left running by test worker {slot}", startTime)

    stray = {}
    for slot, workerDir in workerDirs:
        pattern = (r"^[^[:space:]]*nvvs[[:space:]].*[[:space:]]-l[[:space:]]+" +
                   re.escape(os.path.abspath(workerDir) + os.sep))
        for pid in _find_pids(pattern):
            add(pid, slot)

    # One a hostengine started has no -l, and outlives the hostengine if that
    # is killed, but has the environment of the worker that started it.
    homeDirs = {os.path.join(os.path.abspath(workerDir), "home"): slot
                for slot, workerDir in workerDirs}
    for pid in _find_pids(r"^[^[:space:]]*nvvs([[:space:]]|$)"):
        homeDir = _process_environment(pid).get("DCGM_TEST_WORKER_HOME_DIR")
        if homeDir in homeDirs:
            add(pid, homeDirs[homeDir])

    _stop_processes(stray)
    return bool(stray)


def _kill_stray_processes(workerDirs, uid=None):
    """
    Kills the hostengines and nvvs processes the workers, given as (slot,
    directory) pairs, left running, those of the user uid if given.
    Killing one can let another start (a hostengine's nvvs, or an nvvs's
    parent restarting it), so this scans again until a scan finds nothing,
    giving up after STRAY_CLEANUP_TIMEOUT_SECONDS. Returns whether a scan found
    nothing, so the workers' record is only needed again if it did not.
    """
    workerDirs = set(workerDirs)
    slots = {slot for slot, _ in workerDirs}
    deadline = time.time() + STRAY_CLEANUP_TIMEOUT_SECONDS
    while time.time() < deadline:
        foundHostengines = _kill_stray_hostengines(slots, uid)
        foundNvvs = _kill_stray_nvvs(workerDirs, uid)
        if not (foundHostengines or foundNvvs):
            return True
        time.sleep(0.2)

    logger.warning(
        f"Gave up looking for stray hostengines and nvvs processes after {STRAY_CLEANUP_TIMEOUT_SECONDS} seconds; some may remain, for the next run to stop.")
    return False


def _clean_up_after_workers(workerDirs):
    """
    Kills what the workers, given as a dict of their directories by slot, left
    running, and what those of earlier runs recorded with them did, if their
    cleanup gave up. The record is only removed once they, and the recorded
    workers themselves, are all gone, so the next run can look again otherwise.
    """
    # Only a record no other user could have written is used, or removed:
    # another could otherwise have it name their processes for root to kill.
    trusted = _is_private_dir(_processes_dir())
    recorded = _recorded_workers() if trusted else []
    workers = set(workerDirs.items()) | {
        (slot, workerDir) for slot, _, _, workerDir in recorded}
    if not _kill_stray_processes(workers):
        return

    for slot, pid, startTime, _ in recorded:
        if _process_start_time(pid) == startTime:
            logger.warning(
                f"Worker {slot} (process {pid}) is still running; keeping its record for the next run to stop it.")
            return

    if trusted:
        _clear_workers_record()


def _describe_group(groups, name):
    functions = groups[name][1]
    others = len(functions) - 1
    return f"{functions[0][1]}" + (f" and {others} more" if others else "")


def _progress_message(sharedDir, groups, names, exclusiveNames, running):
    """
    Returns a message saying how many of the groups are finished, followed by
    a line per worker, in worker order, saying which group it is running and
    for how long, or that exclusive groups are waiting for the others.
    """
    done = set(os.listdir(os.path.join(sharedDir, DONE_DIR)))
    claimed = set(os.listdir(os.path.join(sharedDir, CLAIMS_DIR)))
    now = time.time()
    active = []
    for name in sorted(claimed - done):
        try:
            with open(os.path.join(sharedDir, CLAIMS_DIR, name)) as claimFile:
                slot, started = claimFile.read().split()
            active.append(
                (int(slot), f"worker {slot} on {_describe_group(groups, name)} for {int(now - float(started))}s"))
        except (OSError, ValueError):
            pass  # Claimed, but the worker has not yet said who it is.

    helpersDir = os.path.join(sharedDir, HELPERS_DIR)
    for helper in sorted(os.listdir(helpersDir)) if os.path.isdir(helpersDir) else []:
        name, slot = helper.rsplit(".", 1)
        if name in groups:
            active.append(
                (int(slot), f"worker {slot} helping with {_describe_group(groups, name)}"))

    message = f"{len(done)} of {len(names)} group(s) done, {len(running)} worker(s) running"
    for _, line in sorted(active, key=lambda entry: entry[0]):
        message += "\n    " + line

    waiting = [n for n in exclusiveNames if n not in claimed]
    if waiting and set(names) - set(exclusiveNames) - done:
        message += (f"\n    {len(waiting)} exclusive group(s) will run on worker "
                    f"{EXCLUSIVE_SLOT} once the others are done")

    return message


def _mark_orphans_done(sharedDir, slot, failed):
    """
    Marks done, and describes in failed, the groups claimed by the worker in
    slot that it left unfinished, so that no worker waits for them.
    """
    claimsDir = os.path.join(sharedDir, CLAIMS_DIR)
    doneDir = os.path.join(sharedDir, DONE_DIR)
    helpersDir = os.path.join(sharedDir, HELPERS_DIR)
    # The worker that waits for the exclusive groups waits for helpers too.
    for helper in os.listdir(helpersDir) if os.path.isdir(helpersDir) else []:
        if helper.rsplit(".", 1)[-1] == str(slot):
            os.unlink(os.path.join(helpersDir, helper))
            failed.append(
                f"worker {slot} left helping with group {helper.rsplit('.', 1)[0]} unfinished")

    done = set(os.listdir(doneDir))
    for name in sorted(set(os.listdir(claimsDir)) - done):
        try:
            with open(os.path.join(claimsDir, name)) as claimFile:
                owner = claimFile.read().split()[0]
        except (OSError, IndexError):
            continue  # Not (yet) said who claimed it.

        if owner == str(slot):
            open(os.path.join(doneDir, name), "w").close()
            failed.append(f"worker {slot} left group {name} unfinished")


def _run_workers(names, exclusiveNames, workerCount, workRoot, groups):
    """
    Runs the groups in workerCount workers and returns a list of the counts of
    tests reported by the workers, and a list of descriptions of workers that
    failed without reporting.
    """
    sharedDir = workRoot
    _make_shared_dir(os.path.join(sharedDir, CLAIMS_DIR))
    _make_shared_dir(os.path.join(sharedDir, DONE_DIR))
    _make_shared_dir(os.path.join(sharedDir, TESTS_DIR))
    _make_shared_dir(os.path.join(sharedDir, HELPERS_DIR))
    if option_parser.options.fast_run:
        # Without it, the workers do not share the tests of groups.
        with open(os.path.join(sharedDir, SIZES_FILE), "w") as sizesFile:
            json.dump({n: len(groups[n][1]) for n in names}, sizesFile)
        for name in names:
            _make_shared_dir(os.path.join(sharedDir, TESTS_DIR, name))
    with open(os.path.join(sharedDir, QUEUE_FILE), "w") as queueFile:
        queueFile.write("\n".join(
            (EXCLUSIVE_PREFIX + n if n in exclusiveNames else n) for n in names) + "\n")

    logger.info(
        f"Running {len(names)} group(s) of tests, {len(exclusiveNames)} of them exclusive, with {workerCount} worker(s).")

    workers = {}
    workerDirs = {}
    stdoutFiles = []
    failed = []
    try:
        for slot in range(workerCount):
            workerDir = os.path.join(sharedDir, f"w{slot}")
            _make_shared_dir(workerDir, _WORLD_WRITABLE)
            workerDirs[slot] = workerDir
            stdoutFile = open(_stdout_path(sharedDir, slot), "w")
            stdoutFiles.append(stdoutFile)
            workers[slot] = subprocess.Popen(
                _worker_command(slot, workerDir, sharedDir),
                stdout=stdoutFile, stderr=subprocess.STDOUT,
                env=_worker_environment(slot, workerDir))
            _record_worker(slot, workers[slot].pid, workerDir)
            logger.info(
                f"Started worker {slot} (pid {workers[slot].pid}); its output is in {_stdout_path(sharedDir, slot)}")

        running = dict(workers)
        lastProgress = time.time()
        while running:
            for slot, process in list(running.items()):
                if process.poll() is not None:
                    del running[slot]
                    logger.info(
                        f"Worker {slot} finished with exit status {process.returncode}.")
                    _mark_orphans_done(sharedDir, slot, failed)
                    if (running and not os.path.exists(
                            os.path.join(sharedDir, f"result.{slot}.json"))):
                        # Its groups are never marked done, so the worker
                        # waiting to run the exclusive groups would wait forever.
                        logger.error(
                            f"Worker {slot} exited without reporting results; stopping the other workers.")
                        _stop_workers(workers)
                        running.clear()
                        break

            if time.time() - lastProgress >= PROGRESS_INTERVAL_SECONDS:
                lastProgress = time.time()
                logger.info(_progress_message(
                    sharedDir, groups, names, exclusiveNames, running))

            if running:
                time.sleep(0.5)
    except BaseException as ex:
        # Includes KeyboardInterrupt. Don't leave workers, and their
        # hostengines, running.
        if isinstance(ex, KeyboardInterrupt):
            logger.warning(
                "SIGINT intercepted; stopping the workers and cleaning up the hostengine and nvvs processes they left running.")
        _stop_workers(workers)
        raise
    finally:
        for stdoutFile in stdoutFiles:
            stdoutFile.close()
        if sys.exc_info()[0] is not None:
            logger.info(
                "Cleaning up the hostengine and nvvs processes the workers left running.")
            signal.signal(signal.SIGINT, lambda signum, frame: _exit_at_once())
        _clean_up_after_workers(workerDirs)

    claimed = set(os.listdir(os.path.join(sharedDir, CLAIMS_DIR)))
    for name in names:
        if name not in claimed:
            failed.append(f"group {name} was never run")

    results = []
    for slot, process in workers.items():
        resultPath = os.path.join(sharedDir, f"result.{slot}.json")
        try:
            with open(resultPath) as resultFile:
                results.append(json.load(resultFile))
        except (OSError, ValueError):
            failed.append(
                f"worker {slot} exited with status {process.returncode} "
                f"without reporting results. Last output:\n{_tail(_stdout_path(sharedDir, slot), STDOUT_TAIL_LINES)}")

    return results, failed


def _write_durations(workRoot, names, groups):
    """
    Writes the seconds each test took to the durations file of the mode, in the
    log directory.
    A group's time, from its claim to its being marked done, is shared evenly
    between its tests, so with --fast-run the times are approximate, and short
    when other workers helped with the group. Groups that did not finish are
    left out.
    """
    durations = {}
    for name in names:
        try:
            with open(os.path.join(workRoot, CLAIMS_DIR, name)) as claimFile:
                started = float(claimFile.read().split()[1])
            finished = os.path.getmtime(os.path.join(workRoot, DONE_DIR, name))
        except (OSError, ValueError, IndexError):
            continue

        tests = groups[name][1]
        for module, function in tests:
            durations[f"{module}.{function}"] = round(
                max(finished - started, 0) / len(tests), 3)

    fileName = DURATIONS_FILE_FAST if option_parser.options.fast_run else DURATIONS_FILE_SLOW
    try:
        with open(os.path.join(logger.log_dir, fileName), "w") as durationsFile:
            json.dump(durations, durationsFile, indent=1, sort_keys=True)
    except OSError as ex:
        logger.warning(f"Could not write {fileName}: {ex}")


def _merge_test_data(workRoot):
    """
    Writes the results of all workers, in the form a serial run writes, to
    test_data.json.
    """
    summaryCounts = ["numberOfTestsRun", "testsPassed",
                     "testsFailed", "testsSkipped"]
    summary = {key: 0 for key in summaryCounts}
    testSuite = {}

    for path in sorted(glob.glob(os.path.join(workRoot, "test_data.[0-9]*.json"))):
        try:
            with open(path) as dataFile:
                data = json.load(dataFile)
        except (OSError, ValueError):
            logger.warning(f"Could not read the test data in {path}.")
            continue

        for key in summaryCounts:
            summary[key] += data.get("summary", {}).get(key, 0)

        for key in ("startTime", "endTime"):
            value = data.get("summary", {}).get(key)
            if value:
                pick = min if key == "startTime" else max
                summary[key] = pick(summary.get(key, value), value)

        # Every worker records its tests under the same module names, so
        # merge each module's tests rather than replacing the module.
        for module, tests in data.get("testSuite", {}).items():
            testSuite.setdefault(module, {}).update(tests)

    if summary.get("startTime") and summary.get("endTime"):
        timeFormat = "%Y-%m-%d %H:%M:%S.%f"
        summary["timeOfRun"] = str(
            datetime.datetime.strptime(summary["endTime"], timeFormat) -
            datetime.datetime.strptime(summary["startTime"], timeFormat))

    with open("test_data.json", "w") as mergedFile:
        json.dump({"summary": summary, "testSuite": testSuite},
                  mergedFile, indent=4)


def _print_interleaved_output(workRoot, workerCount):
    """
    Prints the output of all workers to stdout. A worker runs a group of tests
    that share amortized decorators from start to finish, so the output of a
    group is printed together, and the groups are in the order they started.
    The output a worker printed before its first group comes first. Every
    worker prints the same preamble (the "Main" test and the environment
    information), so only the first worker's is printed in full. Lines in
    another worker's preamble that the first worker's lacks, such as startup
    warnings, are still printed.

    Workers stamp the lines they log (see logger.py); a line without a stamp,
    such as output of a subprocess, belongs with the line before it. The "&&&&"
    markers --eris makes the workers print are renumbered across all workers,
    as each worker numbers its tests from 1.
    """
    stamp = re.compile(
        re.escape(logger.STDOUT_STAMP_MARK) + r"([0-9.]+)" +
        re.escape(logger.STDOUT_STAMP_MARK) + "(.*)$", re.DOTALL)
    marker = re.compile(r"^&&&& (\w+) (.*) - \d+\s*$")

    # (start time, worker, lines) for each group, and the lines before the
    # first group of each worker, which sort first.
    blocks = []

    for slot in range(workerCount):
        try:
            with open(_stdout_path(workRoot, slot), errors="replace") as stdoutFile:
                # Not splitlines(), which also splits on the stamp's mark.
                lines = stdoutFile.read().split("\n")
        except OSError:
            continue

        if lines and lines[-1] == "":
            lines.pop()

        current = [float("-inf"), slot, []]
        blocks.append(current)
        for line in lines:
            match = stamp.match(line)
            if match:
                when, line = float(match.group(1)), match.group(2)
                if line.startswith(GROUP_BEGIN_MARK):
                    current = [when, slot, []]
                    blocks.append(current)
                    continue
            current[2].append(line)

    blocks.sort(key=lambda block: (block[0], block[1]))

    testNumber = 0
    preambleSlot = None
    preambleLines = collections.Counter()
    for when, slot, lines in blocks:
        if when == float("-inf"):
            if preambleSlot is None and lines:
                preambleSlot = slot
                preambleLines.update(lines)
            elif slot != preambleSlot:
                unique = []
                remaining = preambleLines.copy()
                for line in lines:
                    if remaining[line] > 0:
                        remaining[line] -= 1
                    else:
                        unique.append(line)
                lines = unique
        numbers = {}
        for line in lines:
            match = marker.match(line)
            if match:
                status, name = match.groups()
                if status == "RUNNING":
                    testNumber += 1
                    numbers[name] = testNumber
                line = f"&&&& {status} {name} - {numbers.get(name, testNumber)}"
            print(line)


def _test_groups():
    """
    Returns each test, with --slow-run, as a group of its own, in the form of
    test_compile.compiled_groups, in the order the tests run serially.
    """
    import test_utils

    groups = {}
    for module, functions in test_utils.get_test_content():
        for function in functions:
            groups[test_entry_name(module, function)] = (
                None, [(module.__name__, function.__name__)])

    return groups


def run():
    """
    Parent side. Compiles the tests (with --fast-run), runs all groups in parallel worker
    processes, and returns the total of the counts of tests the workers ran,
    as the dict test_utils.SubTest statistics are summarized from, and a list
    of descriptions of workers that failed without reporting results.
    """
    if option_parser.options.fast_run:
        test_compile.run_compilation()
        groups = test_compile.compiled_groups
    else:
        groups = _test_groups()

    workRoot = os.path.join(logger.log_dir, "workers")
    _make_shared_dir(workRoot, _WORLD_TRAVERSABLE)

    totals = {"ok": 0, "failed": 0,
              "failureLogged": 0, "waived": 0, "warnings": 0}
    failedWorkers = []

    parallel, exclusive = _plan_groups(groups)
    testCount = sum(len(functions) for _, functions in groups.values())
    logger.info(
        f"Running {testCount} test(s) in {len(groups)} group(s) with up to {option_parser.options.procs} worker(s).")

    # With --fast-run, a worker with no group left to claim helps with the
    # tests of groups the others are running, so up to one worker per test is
    # useful. Otherwise, one per group is.
    useful = len(parallel)
    if option_parser.options.fast_run:
        useful = sum(len(groups[name][1]) for name in parallel)

    # One worker, at least, as only exclusive groups may be left.
    workerCount = max(1, min(option_parser.options.procs, useful))
    # What an earlier run left would affect this one, such as events its NVML
    # injection folders still hold.
    removed = _remove_worker_leftovers(range(workerCount))
    if removed:
        logger.info(f"Removed {removed} leftover(s) of earlier test workers.")

    results, failed = _run_workers(
        parallel + exclusive, exclusive, workerCount, workRoot, groups)
    failedWorkers.extend(failed)
    _add_results(totals, results)

    # Kept when something failed, to look at.
    if _run_passed(totals, failedWorkers):
        removed = _remove_worker_leftovers(range(workerCount))
        logger.info(f"Removed {removed} leftover(s) of the test workers.")

    _write_durations(workRoot, parallel + exclusive, groups)

    _merge_test_data(workRoot)

    _print_interleaved_output(workRoot, workerCount)

    return totals, failedWorkers
