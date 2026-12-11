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
'''
Tests written for parallel_run.py
'''
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types

import option_parser
import parallel_run

# How long a test process is given to start or end, and how often it is checked.
PROCESS_WAIT_SEC = 10
PROCESS_POLL_SEC = 0.05
# How long a test process runs, if not ended first: longer than any test.
PROCESS_LIFETIME_SEC = 30


def _make_shared_dir(root, claims):
    '''
    Creates the claims and done directories under root, with a claim file for
    each (group name, claim file content) in claims.
    '''
    os.makedirs(os.path.join(root, parallel_run.CLAIMS_DIR))
    os.makedirs(os.path.join(root, parallel_run.DONE_DIR))
    for name, content in claims:
        with open(os.path.join(root, parallel_run.CLAIMS_DIR, name), "w") as claimFile:
            claimFile.write(content)


def _make_sharing_dir(root, queue, sizes, claimed=(), done=()):
    '''
    Creates a shared directory with the queue and the sizes of the groups, in
    which the groups in claimed are claimed by worker 0 and those in done are
    done.
    '''
    _make_shared_dir(root, [(name, "0 100.0\n") for name in claimed])
    for subDir in (parallel_run.TESTS_DIR, parallel_run.HELPERS_DIR):
        os.makedirs(os.path.join(root, subDir))
    for name in done:
        open(os.path.join(root, parallel_run.DONE_DIR, name), "w").close()
    with open(os.path.join(root, parallel_run.QUEUE_FILE), "w") as queueFile:
        queueFile.write("\n".join(queue) + "\n")
    with open(os.path.join(root, parallel_run.SIZES_FILE), "w") as sizesFile:
        json.dump(sizes, sizesFile)


@contextlib.contextmanager
def _as_worker(root, slot, running=None):
    '''
    Runs as parallel test worker slot, sharing root, running the group running
    (a namespace of name, helper and first) if given.
    '''
    options = option_parser.options
    saved = (options.worker_shared_dir,
             options.worker_slot, parallel_run._running)
    options.worker_shared_dir, options.worker_slot = root, slot
    parallel_run._running = running
    try:
        yield
    finally:
        options.worker_shared_dir, options.worker_slot, parallel_run._running = saved


def _running(name, helper=False, first=None):
    return types.SimpleNamespace(name=name, helper=helper, first=first)


def _done(root):
    return set(os.listdir(os.path.join(root, parallel_run.DONE_DIR)))


# NO HARDWARE

def test_parallel_run_mark_orphans_done_marks_unfinished_groups_of_the_worker():
    with tempfile.TemporaryDirectory() as root:
        _make_shared_dir(
            root, [("a", "1 100.0\n"), ("b", "2 100.0\n"), ("c", "1 100.0\n")])
        open(os.path.join(root, parallel_run.DONE_DIR, "c"), "w").close()
        failed = []

        parallel_run._mark_orphans_done(root, 1, failed)

        assert _done(root) == {
            "a", "c"}, "Only the unfinished group of worker 1 should be marked done"
        assert len(failed) == 1 and "worker 1" in failed[0] and "a" in failed[0], \
            "Expected one description of the group worker 1 left, got %s" % failed


# NO HARDWARE

def test_parallel_run_mark_orphans_done_leaves_other_workers_groups():
    with tempfile.TemporaryDirectory() as root:
        _make_shared_dir(root, [("a", "2 100.0\n"), ("b", "3 100.0\n")])
        failed = []

        parallel_run._mark_orphans_done(root, 1, failed)

        assert _done(root) == set()
        assert failed == []


# NO HARDWARE

def test_parallel_run_mark_orphans_done_ignores_claims_without_an_owner():
    with tempfile.TemporaryDirectory() as root:
        # A worker creates the claim file before it writes who it is.
        _make_shared_dir(root, [("a", "")])
        failed = []

        parallel_run._mark_orphans_done(root, 1, failed)

        assert _done(root) == set()
        assert failed == []


# NO HARDWARE

def test_parallel_run_mark_orphans_done_with_nothing_claimed():
    with tempfile.TemporaryDirectory() as root:
        _make_shared_dir(root, [])
        failed = []

        parallel_run._mark_orphans_done(root, 0, failed)

        assert _done(root) == set()
        assert failed == []


# NO HARDWARE

def test_parallel_run_claim_tests_outside_a_worker_yields_all():
    with _as_worker(None, None):
        assert list(parallel_run.claim_tests(
            ["a", "b", "c"])) == ["a", "b", "c"]


# NO HARDWARE

def test_parallel_run_claim_tests_shares_the_tests_of_a_group_between_workers():
    with tempfile.TemporaryDirectory() as root:
        _make_sharing_dir(root, ["g"], {"g": 4}, claimed=["g"])
        functions = ["a", "b", "c", "d"]

        with _as_worker(root, 0, _running("g")):
            owner = parallel_run.claim_tests(functions)
            assert next(owner) == "a"

            with _as_worker(root, 1, _running("g", helper=True)):
                helped = list(parallel_run.claim_tests(functions))
            assert helped == ["d", "c", "b"], \
                "A helper should claim the tests the owner has not started, from the end, got %s" % helped

            assert list(
                owner) == [], "The owner should find nothing left to claim"


# NO HARDWARE

def test_parallel_run_claim_tests_helper_with_a_failed_decorator_only_replays_its_test():
    with tempfile.TemporaryDirectory() as root:
        _make_sharing_dir(root, ["g"], {"g": 4}, claimed=["g"])
        functions = ["a", "b", "c", "d"]
        # The helper claimed the last test, as claim_groups does.
        os.makedirs(os.path.join(root, parallel_run.TESTS_DIR, "g"))
        open(os.path.join(root, parallel_run.TESTS_DIR, "g", "3"), "w").close()

        with _as_worker(root, 1, _running("g", helper=True, first=3)):
            assert list(parallel_run.claim_tests(
                functions, replay=True)) == ["d"]
            assert list(parallel_run.claim_tests(functions, replay=True)) == [], \
                "The test is replayed once"

        with _as_worker(root, 0, _running("g")):
            assert list(parallel_run.claim_tests(functions, replay=True)) == ["a", "b", "c"], \
                "The owner reports every test no worker has started"


def _helper_files(root):
    return set(os.listdir(os.path.join(root, parallel_run.HELPERS_DIR)))


# NO HARDWARE

def test_parallel_run_claim_groups_idle_worker_helps_the_group_with_most_tests_left():
    with tempfile.TemporaryDirectory() as root:
        _make_sharing_dir(root, ["small", "big", "exclusive:ex"],
                          {"small": 2, "big": 5, "ex": 3},
                          claimed=["small", "big", "ex"])
        # One test of each has been started.
        for name in ("small", "big", "ex"):
            os.makedirs(os.path.join(root, parallel_run.TESTS_DIR, name))
            open(os.path.join(root, parallel_run.TESTS_DIR, name, "0"), "w").close()
        functions = [types.SimpleNamespace(__name__=n)
                     for n in ("small", "big", "ex")]

        with _as_worker(root, 1):
            groups = parallel_run.claim_groups(functions)
            first = next(groups)
            assert first.__name__ == "big", "Expected to help the group with most tests left"
            assert parallel_run._running.helper and parallel_run._running.first == 4
            assert _helper_files(root) == {"big.1"}

            # The others finish the rest of big, so only small is left.
            for index in (1, 2, 3):
                open(os.path.join(root, parallel_run.TESTS_DIR,
                     "big", str(index)), "w").close()

            second = next(groups)
            assert second.__name__ == "small"
            assert _helper_files(root) == {
                "small.1"}, "A helper is registered only while in a group"

            assert list(groups) == [
            ], "Exclusive groups are not for a helper, and a worker that is not worker 0 stops"
            assert _helper_files(root) == set()
            assert _done(root) == set(), "A helper does not finish the group"


# NO HARDWARE

def test_parallel_run_claim_groups_does_not_help_without_sizes():
    with tempfile.TemporaryDirectory() as root:
        _make_sharing_dir(root, ["g"], {"g": 3}, claimed=["g"])
        os.unlink(os.path.join(root, parallel_run.SIZES_FILE))

        with _as_worker(root, 1):
            assert list(parallel_run.claim_groups(
                [types.SimpleNamespace(__name__="g")])) == []


# NO HARDWARE

def test_parallel_run_mark_orphans_done_removes_helpers_of_the_worker():
    with tempfile.TemporaryDirectory() as root:
        _make_sharing_dir(root, ["g"], {"g": 3}, claimed=["g"])
        for helper in ("g.1", "g.2"):
            open(os.path.join(root, parallel_run.HELPERS_DIR, helper), "w").close()
        failed = []

        parallel_run._mark_orphans_done(root, 1, failed)

        assert _helper_files(root) == {"g.2"}
        assert len(failed) == 1 and "worker 1" in failed[0]


# NO HARDWARE

def test_parallel_run_write_durations_shares_group_time_between_its_tests():
    with tempfile.TemporaryDirectory() as root:
        _make_shared_dir(
            root, [("g", "0 100.0\n"), ("h", "0 100.0\n"), ("unfinished", "0 100.0\n")])
        for name, finished in (("g", 110.0), ("h", 104.0)):
            donePath = os.path.join(root, parallel_run.DONE_DIR, name)
            open(donePath, "w").close()
            os.utime(donePath, (finished, finished))
        groups = {"g": (None, [("m", "a"), ("m", "b")]), "h": (None, [("m", "c")]),
                  "unfinished": (None, [("m", "d")])}
        savedLogDir = parallel_run.logger.log_dir
        savedFastRun = option_parser.options.fast_run
        parallel_run.logger.log_dir = root
        try:
            for fastRun, fileName in ((True, parallel_run.DURATIONS_FILE_FAST),
                                      (False, parallel_run.DURATIONS_FILE_SLOW)):
                option_parser.options.fast_run = fastRun
                parallel_run._write_durations(
                    root, ["g", "h", "unfinished"], groups)
                with open(os.path.join(root, fileName)) as durationsFile:
                    assert json.load(durationsFile) == {
                        "m.a": 5.0, "m.b": 5.0, "m.c": 4.0}
        finally:
            parallel_run.logger.log_dir = savedLogDir
            option_parser.options.fast_run = savedFastRun

        assert not os.path.exists(os.path.join(
            root, parallel_run.DURATIONS_FILE))


# NO HARDWARE

def test_parallel_run_plan_groups_orders_longest_first_with_durations():
    groups = {"short": (None, [("m", "a")]), "long": (None, [("m", "b")]),
              "unknown": (None, [("m", "c")])}
    savedCwd = os.getcwd()
    savedFastRun = option_parser.options.fast_run
    with tempfile.TemporaryDirectory() as root:
        with open(os.path.join(root, parallel_run.DURATIONS_FILE), "w") as durationsFile:
            json.dump({"m.a": 1.0, "m.b": 50.0}, durationsFile)
        os.chdir(root)
        option_parser.options.fast_run = False
        try:
            parallel, exclusive = parallel_run._plan_groups(groups)
        finally:
            os.chdir(savedCwd)
            option_parser.options.fast_run = savedFastRun

    # The unknown test counts as the mean, 25.5 seconds.
    assert parallel == ["long", "unknown", "short"]
    assert exclusive == []


# NO HARDWARE

def test_parallel_run_add_results_adds_the_warnings_of_the_workers():
    totals = {"ok": 0, "failed": 0,
              "failureLogged": 0, "waived": 0, "warnings": 0}
    parallel_run._add_results(totals, [
        {"ok": 3, "failed": 1, "failureLogged": 0, "waived": 2, "warnings": 4},
        {"ok": 5, "warnings": 1},
        {"ok": 1},
    ])

    assert totals == {"ok": 9, "failed": 1, "failureLogged": 0, "waived": 2, "warnings": 5}, \
        "Expected the counts, including the warnings, of every worker to be added, got %s" % totals


@contextlib.contextmanager
def _worker_leftovers(root, slot):
    '''
    Runs as parallel test worker slot, with the manifest of what it recorded
    and its NVML injection folder in root instead of where they usually are.
    '''
    saved = (os.environ.get("DCGM_TEST_WORKER"), tempfile.tempdir,
             parallel_run.NVML_INJECTION_FOLDER_PREFIX,
             set(parallel_run._recorded_paths))
    if slot is None:
        os.environ.pop("DCGM_TEST_WORKER", None)
    else:
        os.environ["DCGM_TEST_WORKER"] = str(slot)
    tempfile.tempdir = root
    parallel_run.NVML_INJECTION_FOLDER_PREFIX = os.path.join(
        root, "nvml-injection")
    parallel_run._recorded_paths.clear()
    try:
        yield
    finally:
        if saved[0] is None:
            os.environ.pop("DCGM_TEST_WORKER", None)
        else:
            os.environ["DCGM_TEST_WORKER"] = saved[0]
        tempfile.tempdir = saved[1]
        parallel_run.NVML_INJECTION_FOLDER_PREFIX = saved[2]
        parallel_run._recorded_paths.clear()
        parallel_run._recorded_paths.update(saved[3])


def _write_manifest(slot, lines):
    assert parallel_run._make_leftovers_dir()
    with open(parallel_run._leftovers_manifest(slot), "w") as manifest:
        manifest.write("\n".join(lines) + "\n")


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


@contextlib.contextmanager
def _single_instance_lock_in(root):
    '''
    Runs with the lock file of the test framework in root, and no lock held,
    and releases what was taken.
    '''
    saved = (parallel_run.SINGLE_INSTANCE_LOCK_DIR, parallel_run._instanceLock)
    parallel_run.SINGLE_INSTANCE_LOCK_DIR = root
    parallel_run._instanceLock = None
    try:
        yield
    finally:
        if parallel_run._instanceLock is not None:
            os.close(parallel_run._instanceLock)
        parallel_run.SINGLE_INSTANCE_LOCK_DIR, parallel_run._instanceLock = saved


# NO HARDWARE

def test_parallel_run_acquire_single_instance_lock_is_not_taken_while_another_holds_it():
    with tempfile.TemporaryDirectory() as root:
        with _single_instance_lock_in(root):
            other = os.open(
                parallel_run.single_instance_lock_path(), os.O_RDONLY | os.O_CREAT, 0o666)
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

                assert not parallel_run.acquire_single_instance_lock(), \
                    "Expected the lock not to be taken while another holds it"
            finally:
                os.close(other)


# NO HARDWARE

def test_parallel_run_acquire_single_instance_lock_is_taken_again_once_released():
    with tempfile.TemporaryDirectory() as root:
        with _single_instance_lock_in(root):
            assert parallel_run.acquire_single_instance_lock(), \
                "Expected the lock to be taken when nothing holds it"
            assert parallel_run.acquire_single_instance_lock(), \
                "Expected the holder to be able to ask again"

            os.close(parallel_run._instanceLock)
            parallel_run._instanceLock = None

            assert parallel_run.acquire_single_instance_lock(), \
                "Expected the lock to be taken once its holder released it"


@contextlib.contextmanager
def _earlier_workers(root):
    '''
    Runs with the records of the processes of runs in root instead of where they
    usually are, and with what reap_earlier_workers() scans for in the processes
    of workers replaced by one that notes the directories it is given in the
    list it yields, and no processes marked by a run looked for. It runs as the
    parent of a run, as a test of --fast-run --procs 0 is run by a worker,
    which does not record hostengines.
    '''
    scanned = []
    worker = os.environ.pop("DCGM_TEST_WORKER", None)
    saved = (parallel_run.SINGLE_INSTANCE_LOCK_DIR,
             parallel_run._kill_stray_processes,
             parallel_run._kill_marked_processes)
    parallel_run.SINGLE_INSTANCE_LOCK_DIR = root

    def kill_stray_processes(dirs, uid=None):
        scanned.append(set(dirs))
        return True

    parallel_run._kill_stray_processes = kill_stray_processes
    parallel_run._kill_marked_processes = lambda uid: 0
    try:
        yield scanned
    finally:
        (parallel_run.SINGLE_INSTANCE_LOCK_DIR, parallel_run._kill_stray_processes,
         parallel_run._kill_marked_processes) = saved
        if worker is not None:
            os.environ["DCGM_TEST_WORKER"] = worker


def _start_blocked_process(env=None):
    '''
    Starts a process that runs until its input is closed, as a worker a
    killed run left running does. Its exit is waited for, as that of an orphan
    is by init, so it is not left a zombie, which still has its start time.
    '''
    process = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE, env=env)
    threading.Thread(target=process.wait, daemon=True).start()
    return process


def _end_process(process):
    process.stdin.close()
    process.wait()


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_stops_the_workers_a_killed_run_left_running():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            worker = _start_blocked_process()
            try:
                workerDir = os.path.join(root, "w3")
                parallel_run._record_worker(3, worker.pid, workerDir)

                assert parallel_run.reap_earlier_workers() == 1, \
                    "Expected the worker to be stopped"
                assert worker.wait(PROCESS_WAIT_SEC) is not None, \
                    "Expected the worker to have ended"
            finally:
                _end_process(worker)

            assert scanned == [{(3, workerDir)}], \
                "Expected the hostengines and nvvs of the worker's slot to be looked for, got %s" % scanned
            assert not os.path.exists(parallel_run._workers_record()), \
                "Expected the record to be removed once its workers are stopped"


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_leaves_a_process_that_only_has_the_id_of_a_worker():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            process = _start_blocked_process()
            try:
                assert parallel_run._make_private_dir(
                    parallel_run._processes_dir())
                startTime = parallel_run._process_start_time(process.pid)
                workerDir = os.path.join(root, 'w1')
                with open(parallel_run._workers_record(), "w") as recordFile:
                    recordFile.write(
                        f"1 {process.pid} {startTime + 1} {workerDir}\n")

                assert parallel_run.reap_earlier_workers() == 0, \
                    "Expected a process that started at another time to be left"
                assert process.poll() is None, \
                    "Expected the process to still be running"
                assert scanned == [{(1, workerDir)}], \
                    "Expected what the ended worker left running to still be looked for, got %s" % scanned
            finally:
                _end_process(process)


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_looks_for_what_an_ended_worker_left_running():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            worker = _start_blocked_process()
            workerDir = os.path.join(root, "w4")
            parallel_run._record_worker(4, worker.pid, workerDir)
            # As a second interrupt kills the workers before the run exits.
            _end_process(worker)

            assert parallel_run.reap_earlier_workers() == 0, \
                "Expected no worker to be stopped, as it has ended"
            assert scanned == [{(4, workerDir)}], \
                "Expected the hostengines and nvvs of the ended worker's slot to be looked for, got %s" % scanned
            assert not os.path.exists(parallel_run._workers_record()), \
                "Expected the record to be removed once it has been looked through"


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_keeps_the_record_if_some_could_not_be_stopped():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root):
            worker = _start_blocked_process()
            workerDir = os.path.join(root, "w5")
            parallel_run._record_worker(5, worker.pid, workerDir)
            _end_process(worker)
            # As when it gives up on a hostengine or nvvs that keeps running.
            parallel_run._kill_stray_processes = lambda dirs, uid=None: False

            parallel_run.reap_earlier_workers()

            assert os.path.exists(parallel_run._workers_record()), \
                "Expected the record to be kept for the next run to look again"


# NO HARDWARE

def test_parallel_run_clean_up_after_workers_also_looks_for_what_earlier_runs_left():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            # Kept by an earlier run whose cleanup gave up, with the same slot.
            earlierDir = os.path.join(root, "earlier", "w3")
            worker = _start_blocked_process()
            parallel_run._record_worker(3, worker.pid, earlierDir)
            _end_process(worker)
            workerDir = os.path.join(root, "w3")

            parallel_run._clean_up_after_workers({3: workerDir})

            assert scanned == [{(3, earlierDir), (3, workerDir)}], \
                "Expected the directories of both runs to be looked through, got %s" % scanned
            assert not os.path.exists(parallel_run._workers_record()), \
                "Expected the record to be removed once all were looked through"

            worker = _start_blocked_process()
            parallel_run._record_worker(3, worker.pid, earlierDir)
            _end_process(worker)
            parallel_run._kill_stray_processes = lambda dirs, uid=None: False

            parallel_run._clean_up_after_workers({3: workerDir})

            assert os.path.exists(parallel_run._workers_record()), \
                "Expected the record to be kept for the next run to look again"


# NO HARDWARE

def test_parallel_run_clean_up_after_workers_keeps_the_record_while_a_worker_runs():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root):
            worker = _start_blocked_process()
            try:
                workerDir = os.path.join(root, "w6")
                parallel_run._record_worker(6, worker.pid, workerDir)

                parallel_run._clean_up_after_workers({6: workerDir})

                assert os.path.exists(parallel_run._workers_record()), \
                    "Expected the record to be kept while its worker is running"
            finally:
                _end_process(worker)

            parallel_run._clean_up_after_workers({6: workerDir})

            assert not os.path.exists(parallel_run._workers_record()), \
                "Expected the record to be removed once its worker has ended"


# NO HARDWARE

def test_parallel_run_clean_up_after_workers_ignores_a_record_others_could_have_written():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            assert parallel_run._make_private_dir(
                parallel_run._processes_dir())
            os.chmod(parallel_run._processes_dir(), 0o755)
            othersDir = os.path.join(root, "others", "w2")
            with open(parallel_run._workers_record(), "w") as recordFile:
                recordFile.write(f"2 1 1 {othersDir}\n")
            workerDir = os.path.join(root, "w1")

            parallel_run._clean_up_after_workers({1: workerDir})

            assert scanned == [{(1, workerDir)}], \
                "Expected only this run's workers to be looked for, got %s" % scanned
            assert os.path.exists(parallel_run._workers_record()), \
                "Expected a record others could have written not to be removed"


# NO HARDWARE

def test_parallel_run_kill_stray_processes_leaves_those_the_user_does_not_own():
    process = _start_blocked_process()
    saved = parallel_run._find_pids
    parallel_run._find_pids = lambda pattern: [str(process.pid)]
    try:
        other = os.getuid() + 1
        assert not parallel_run._kill_stray_hostengines([1], other), \
            "Expected a hostengine of another user not to be killed"
        assert not parallel_run._kill_stray_nvvs({(1, "/nonexistent/w1")}, other), \
            "Expected an nvvs of another user not to be stopped"
        assert process.poll() is None, \
            "Expected the process of another user to still be running"
    finally:
        parallel_run._find_pids = saved
        _end_process(process)


# NO HARDWARE

def test_parallel_run_kill_stray_nvvs_finds_one_by_the_environment_of_its_worker():
    with tempfile.TemporaryDirectory() as root:
        workerDir = os.path.join(root, "w3")
        env = dict(os.environ)
        env["DCGM_TEST_WORKER_HOME_DIR"] = os.path.join(workerDir, "home")
        nvvs = _start_blocked_process(env)
        env["DCGM_TEST_WORKER_HOME_DIR"] = os.path.join(root, "w4", "home")
        other = _start_blocked_process(env)
        saved = parallel_run._find_pids
        # As for an nvvs a hostengine started, which has no -l on its command line.
        parallel_run._find_pids = lambda pattern: (
            [] if "-l" in pattern else [str(nvvs.pid), str(other.pid)])
        try:
            assert parallel_run._kill_stray_nvvs({(3, workerDir)}), \
                "Expected an nvvs with the worker's home directory to be found"
            assert nvvs.wait(PROCESS_WAIT_SEC) is not None, \
                "Expected the nvvs with the worker's home directory to be stopped"
            assert other.poll() is None, \
                "Expected an nvvs of another worker to still be running"
        finally:
            parallel_run._find_pids = saved
            _end_process(nvvs)
            _end_process(other)


# NO HARDWARE

def test_parallel_run_kill_marked_processes_stops_those_another_run_left_running():
    env = dict(os.environ)
    env[parallel_run.RUN_MARKER_ENV] = "earlier"
    earlier = _start_blocked_process(env)
    env[parallel_run.RUN_MARKER_ENV] = "this"
    this = _start_blocked_process(env)
    del env[parallel_run.RUN_MARKER_ENV]
    unmarked = _start_blocked_process(env)
    savedFindPids = parallel_run._find_pids
    savedRun = os.environ.get(parallel_run.RUN_MARKER_ENV)
    parallel_run._find_pids = lambda pattern: [
        str(process.pid) for process in (earlier, this, unmarked)]
    os.environ[parallel_run.RUN_MARKER_ENV] = "this"
    try:
        assert parallel_run._kill_marked_processes(os.getuid()) == 1, \
            "Expected only the process another run marked to be stopped"
        assert earlier.wait(PROCESS_WAIT_SEC) is not None, \
            "Expected the process another run marked to be stopped"
        assert this.poll() is None, \
            "Expected a process this run marked to still be running"
        assert unmarked.poll() is None, \
            "Expected a process no run marked to still be running"
    finally:
        parallel_run._find_pids = savedFindPids
        if savedRun is None:
            del os.environ[parallel_run.RUN_MARKER_ENV]
        else:
            os.environ[parallel_run.RUN_MARKER_ENV] = savedRun
        for process in (earlier, this, unmarked):
            _end_process(process)


# NO HARDWARE

def test_parallel_run_kill_hostengine_leaves_what_it_started_that_the_user_does_not_own():
    hostengine = _start_blocked_process()
    child = _start_blocked_process()
    saved = parallel_run._find_descendants
    parallel_run._find_descendants = lambda pid: [str(child.pid)]
    try:
        children = {}
        parallel_run._kill_hostengine(
            hostengine.pid, "a test", children, os.getuid() + 1)
        assert children == {}, \
            "Expected a process of another user not to be listed to stop, got %s" % children
    finally:
        parallel_run._find_descendants = saved
        _end_process(hostengine)
        _end_process(child)


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_ignores_records_it_cannot_trust():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            process = _start_blocked_process()
            try:
                assert parallel_run._make_private_dir(
                    parallel_run._processes_dir())
                startTime = parallel_run._process_start_time(process.pid)
                workerDir = os.path.join(root, "w2")
                with open(parallel_run._workers_record(), "w") as recordFile:
                    recordFile.write("not a record\n")
                    recordFile.write(
                        f"2 {process.pid} {startTime} relative/w2\n")
                    recordFile.write(
                        f"2 {process.pid} {startTime} {root}/../w2\n")

                assert parallel_run.reap_earlier_workers() == 0, \
                    "Expected nothing to be stopped for records that are not valid"
                assert process.poll() is None
                assert scanned == [], \
                    "Expected no directory from an invalid record to be used, got %s" % scanned

                # What another user could have written is not read.
                assert parallel_run._make_private_dir(
                    parallel_run._processes_dir())
                os.chmod(parallel_run._processes_dir(), 0o755)
                with open(parallel_run._workers_record(), "w") as recordFile:
                    recordFile.write(
                        f"2 {process.pid} {startTime} {workerDir}\n")

                assert parallel_run.reap_earlier_workers() == 0, \
                    "Expected a directory others can write to not to be trusted"
                assert process.poll() is None
            finally:
                _end_process(process)


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_does_not_wait_on_a_record_that_is_not_a_file():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            assert parallel_run._make_private_dir(
                parallel_run._processes_dir())
            os.mkfifo(parallel_run._workers_record())
            os.mkfifo(parallel_run._hostengines_record())

            # Opened for reading, a FIFO with no writer would block forever.
            result = []
            reaper = threading.Thread(
                target=lambda: result.append(
                    parallel_run.reap_earlier_workers()),
                daemon=True)
            reaper.start()
            reaper.join(PROCESS_WAIT_SEC)

            assert not reaper.is_alive(), \
                "Expected a record that is not a regular file not to be waited on"
            assert result == [0], \
                "Expected nothing to be stopped for records that are not files, got %s" % result
            assert scanned == []


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_ignores_the_directory_of_a_user_it_does_not_belong_to():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            process = _start_blocked_process()
            try:
                startTime = parallel_run._process_start_time(process.pid)
                # Named for another user, but made by this one.
                other = parallel_run._processes_dir(os.getuid() + 1)
                os.mkdir(other, 0o700)
                with open(os.path.join(other, parallel_run.HOSTENGINES_RECORD), "w") as recordFile:
                    recordFile.write(f"{process.pid} {startTime}\n")

                assert parallel_run.reap_earlier_workers() == 0, \
                    "Expected the directory of a user it does not belong to not to be trusted"
                assert process.poll() is None
                assert os.path.exists(os.path.join(
                    other, parallel_run.HOSTENGINES_RECORD))
            finally:
                _end_process(process)


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_does_not_stop_a_process_its_user_does_not_own():
    if os.geteuid() == 0:
        import test_utils
        test_utils.skip_test("Root may stop the processes of anyone")

    # The record would otherwise really stop it, as in a container whose init
    # this user owns.
    if parallel_run._process_owner(1) in (None, os.getuid()):
        import test_utils
        test_utils.skip_test("Process 1 must belong to another user")

    startTime = parallel_run._process_start_time(1)
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root):
            assert parallel_run._make_private_dir(
                parallel_run._processes_dir())
            with open(parallel_run._hostengines_record(), "w") as recordFile:
                recordFile.write(f"1 {startTime}\n")

            assert parallel_run.reap_earlier_workers() == 0, \
                "Expected a record not to be able to name the process of another user"


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_does_nothing_when_no_run_was_killed():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root) as scanned:
            assert parallel_run.reap_earlier_workers() == 0
            assert scanned == []


# NO HARDWARE

def test_parallel_run_record_hostengine_records_the_hostengine_of_a_run_with_no_workers():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root):
            process = _start_blocked_process()
            try:
                parallel_run.record_hostengine(process.pid)
                startTime = parallel_run._process_start_time(process.pid)

                assert parallel_run._recorded_hostengines() == {process.pid: startTime}, \
                    "Expected the hostengine to be recorded with when it started"

                saved = os.environ.get("DCGM_TEST_WORKER")
                os.environ["DCGM_TEST_WORKER"] = "1"
                try:
                    os.unlink(parallel_run._hostengines_record())
                    parallel_run.record_hostengine(process.pid)
                finally:
                    if saved is None:
                        del os.environ["DCGM_TEST_WORKER"]
                    else:
                        os.environ["DCGM_TEST_WORKER"] = saved

                assert parallel_run._recorded_hostengines() == {}, \
                    "Expected the hostengine of a worker not to be recorded, as its slot tells it"
            finally:
                _end_process(process)


# NO HARDWARE

def test_parallel_run_reap_earlier_workers_stops_the_hostengines_of_a_killed_run_and_what_they_started():
    code = ("import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], "
            "stdin=subprocess.PIPE); sys.stdin.read()")
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root):
            hostengine = subprocess.Popen(
                [sys.executable, "-c", code], stdin=subprocess.PIPE)
            threading.Thread(target=hostengine.wait, daemon=True).start()
            nvvs = None
            try:
                deadline = time.time() + PROCESS_WAIT_SEC
                while not nvvs and time.time() < deadline:
                    children = parallel_run._find_descendants(hostengine.pid)
                    nvvs = int(children[0]) if children else None
                    time.sleep(PROCESS_POLL_SEC)
                assert nvvs, "Expected the hostengine to have started a process"

                parallel_run.record_hostengine(hostengine.pid)

                assert parallel_run.reap_earlier_workers() == 2, \
                    "Expected the hostengine and what it started to be stopped"

                deadline = time.time() + PROCESS_WAIT_SEC
                while (parallel_run._process_start_time(nvvs) is not None
                       and time.time() < deadline):
                    time.sleep(PROCESS_POLL_SEC)
                assert parallel_run._process_start_time(nvvs) is None, \
                    "Expected what the hostengine started to have ended"
                assert hostengine.wait(PROCESS_WAIT_SEC) is not None
                assert not os.path.exists(parallel_run._hostengines_record()), \
                    "Expected the record to be removed once its hostengines are stopped"
            finally:
                if nvvs and parallel_run._process_start_time(nvvs) is not None:
                    os.kill(nvvs, signal.SIGKILL)
                hostengine.stdin.close()
                hostengine.wait()


# NO HARDWARE

def test_parallel_run_forget_hostengines_keeps_the_record_while_one_is_running():
    with tempfile.TemporaryDirectory() as root:
        with _earlier_workers(root):
            process = _start_blocked_process()
            try:
                parallel_run.record_hostengine(process.pid)
                parallel_run.forget_hostengines()

                assert os.path.exists(parallel_run._hostengines_record()), \
                    "Expected the record to be kept for the next run while the hostengine is running"
            finally:
                _end_process(process)

            parallel_run.forget_hostengines()

            assert not os.path.exists(parallel_run._hostengines_record()), \
                "Expected the record to be removed when none of its hostengines is running"


# NO HARDWARE

def test_parallel_run_record_worker_path_records_absolute_paths_of_a_worker():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            parallel_run.record_worker_path(os.path.join(root, "a.3"))
            parallel_run.record_worker_path(os.path.join(root, "a.3"))
            parallel_run.record_worker_path("dcgm-tests-service-account.3")
            with open(parallel_run._leftovers_manifest(3)) as manifest:
                assert manifest.read().splitlines() == [os.path.join(root, "a.3")], \
                    "Expected the absolute path, once, and not the relative one"
            assert (os.stat(parallel_run._leftovers_manifest(3)).st_mode & 0o777) == 0o600, \
                "Expected the record to be made with no access for anyone but the user"

        with _worker_leftovers(root, None):
            parallel_run.record_worker_path(os.path.join(root, "b"))
            assert not os.path.exists(parallel_run._leftovers_manifest(None)), \
                "Expected nothing to be recorded outside a worker"


# NO HARDWARE

def test_parallel_run_record_worker_path_records_a_path_again_after_a_failed_write():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            path = os.path.join(root, "a.3")
            manifestPath = parallel_run._leftovers_manifest(3)

            # A directory where the manifest goes makes the write fail.
            assert parallel_run._make_leftovers_dir()
            os.mkdir(manifestPath)
            parallel_run.record_worker_path(path)
            os.rmdir(manifestPath)

            parallel_run.record_worker_path(path)
            with open(manifestPath) as manifest:
                assert manifest.read().splitlines() == [path], \
                    "Expected the path to be recorded once the write could succeed"


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_removes_what_the_workers_recorded():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            home = os.path.join(root, "home_dir.3")
            _touch(os.path.join(home, "dcgm_sdc_stdout.log"))
            sock = os.path.join(root, "nv-hostengine.3")
            _touch(sock)
            workerDir = os.path.join(root, "dcgm_test_worker_3")
            _touch(os.path.join(workerDir, "exe"))
            injection = parallel_run._nvml_injection_folder(3)
            _touch(os.path.join(injection, "event.yaml"))
            other = os.path.join(root, "home_dir.4")
            _touch(os.path.join(other, "log"))
            for path in (home, sock, workerDir):
                parallel_run.record_worker_path(path)
            parallel_run.record_worker_path(other)

            removed = parallel_run._remove_worker_leftovers([3])

            assert removed == 4, f"Expected 4 removals, got {removed}"
            for path in (home, sock, workerDir, injection,
                         parallel_run._leftovers_manifest(3)):
                assert not os.path.exists(
                    path), f"Expected {path} to be removed"
            assert os.path.exists(other), \
                "Expected a path recorded by worker 3 but named for worker 4 to stay"


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_removes_those_of_slots_an_earlier_run_used():
    with tempfile.TemporaryDirectory() as root:
        # An earlier run of 8 workers left slots 2 to 7; this one has 2.
        leftovers = []
        for slot in range(2, 8):
            with _worker_leftovers(root, slot):
                home = os.path.join(root, f"home_dir.{slot}")
                _touch(os.path.join(home, "log"))
                parallel_run.record_worker_path(home)
                injection = parallel_run._nvml_injection_folder(slot)
                _touch(os.path.join(injection, "event.yaml"))
                leftovers += [home, injection]
        unrelated = os.path.join(root, "nvml-injection.x")
        _touch(unrelated)

        with _worker_leftovers(root, None):
            parallel_run._remove_worker_leftovers(range(2))

        for path in leftovers:
            assert not os.path.exists(path), f"Expected {path} to be removed"
        assert os.path.exists(
            unrelated), "Expected a name without a slot to stay"


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_keeps_the_record_of_what_it_could_not_remove():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            stuck = os.path.join(root, "stuck.3")
            _touch(os.path.join(stuck, "f"))
            gone = os.path.join(root, "gone.3")
            _touch(gone)
            parallel_run.record_worker_path(stuck)
            parallel_run.record_worker_path(gone)

            realRemove = parallel_run._remove_path
            parallel_run._remove_path = lambda path: False if path == stuck else realRemove(
                path)
            try:
                parallel_run._remove_worker_leftovers([3])
            finally:
                parallel_run._remove_path = realRemove

            assert not os.path.exists(
                gone), "Expected the removable path to be removed"
            with open(parallel_run._leftovers_manifest(3)) as manifest:
                assert manifest.read().splitlines() == [stuck], \
                    "Expected only the path that is still there to stay recorded"

            parallel_run._remove_worker_leftovers([3])
            assert not os.path.exists(stuck), "Expected the retry to remove it"
            assert not os.path.exists(parallel_run._leftovers_manifest(3)), \
                "Expected the record to go when nothing is left"


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_does_not_remove_paths_that_are_not_a_workers():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            unrelated = os.path.join(root, "important")
            _touch(unrelated)
            relative = "relative.3"
            _write_manifest(3, [unrelated, relative, "/", "/tmp",
                                os.path.join(root, "x", "..", "important")])

            parallel_run._remove_worker_leftovers([3])

            assert os.path.exists(unrelated), \
                "Expected a path not named for the worker to stay"


def _make_dir_outside_worker_roots():
    '''
    Returns a new temporary directory that is not in a directory tests are given
    paths in, or None if there is nowhere to make one. The working directory
    is not reliable for this, as the tests may be run from /tmp.
    '''
    for parent in (os.getcwd(), os.path.expanduser("~")):
        if (os.path.isdir(parent) and os.access(parent, os.W_OK)
                and not parallel_run._is_in_worker_root(os.path.join(parent, "x"))):
            return tempfile.TemporaryDirectory(dir=parent)

    return None


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_does_not_follow_a_link_in_place_of_the_record():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            leftover = os.path.join(root, "home_dir.3")
            _touch(leftover)
            elsewhere = os.path.join(root, "record")
            with open(elsewhere, "w") as record:
                record.write(leftover + "\n")
            assert parallel_run._make_leftovers_dir()
            os.symlink(elsewhere, parallel_run._leftovers_manifest(3))

            parallel_run._remove_worker_leftovers([3])

            assert os.path.exists(leftover), \
                "Expected a path named by a record that is a link to stay"


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_does_not_remove_paths_outside_the_directories_of_tests():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            outsideDir = _make_dir_outside_worker_roots()
            if outsideDir is None:
                import test_utils
                test_utils.skip_test(
                    "No writable directory outside the directories tests are given paths in")

            with outsideDir as outside:
                # Named for the slot, but not where tests are given paths.
                elsewhere = os.path.join(outside, "home_dir.3")
                _touch(elsewhere)
                link = os.path.join(root, "link")
                os.symlink(outside, link)
                throughLink = os.path.join(link, "home_dir.3")
                _write_manifest(3, [elsewhere, throughLink])

                parallel_run._remove_worker_leftovers([3])

                assert os.path.exists(elsewhere), \
                    "Expected a path outside the directories of tests to stay, even through a link"


# NO HARDWARE

def test_parallel_run_make_leftovers_dir_makes_a_directory_only_the_user_can_use():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            savedUmask = os.umask(0)
            try:
                assert parallel_run._make_leftovers_dir()
            finally:
                os.umask(savedUmask)
            path = parallel_run._leftovers_dir()
            assert (os.stat(path).st_mode & 0o777) == 0o700, \
                "Expected the directory to be made with no access for anyone but the user"
            assert parallel_run._make_leftovers_dir(), \
                "Expected an existing private directory to be used"

            os.chmod(path, 0o755)
            assert not parallel_run._make_leftovers_dir(), \
                "Expected a directory others can use not to be used"

            os.rmdir(path)
            os.symlink(root, path)
            assert not parallel_run._make_leftovers_dir(), \
                "Expected a link not to be used"


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_ignores_records_in_a_directory_others_can_use():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            home = os.path.join(root, "home_dir.3")
            _touch(os.path.join(home, "log"))
            _write_manifest(3, [home])
            os.chmod(parallel_run._leftovers_dir(), 0o755)

            parallel_run._remove_worker_leftovers([3])

            assert os.path.exists(home), \
                "Expected a path from records others could have written to stay"


# NO HARDWARE

def test_parallel_run_remove_path_refuses_the_top_directory_and_those_directly_in_it():
    removed = []
    savedRmtree, savedUnlink = shutil.rmtree, os.unlink
    shutil.rmtree = lambda path, *args, **kwargs: removed.append(path)
    os.unlink = lambda path, *args, **kwargs: removed.append(path)
    try:
        results = [parallel_run._remove_path(path)
                   for path in ("/", "/tmp", "/tmp/../tmp/x", "relative")]
    finally:
        shutil.rmtree, os.unlink = savedRmtree, savedUnlink

    assert results == [False] * 4 and removed == [], \
        "Expected nothing to be removed, got %s, removing %s" % (
            results, removed)


# NO HARDWARE

def test_parallel_run_remove_worker_leftovers_does_not_follow_links():
    with tempfile.TemporaryDirectory() as root:
        with _worker_leftovers(root, 3):
            target = os.path.join(root, "target")
            _touch(os.path.join(target, "keep"))
            link = os.path.join(root, "link.3")
            os.symlink(target, link)
            parallel_run.record_worker_path(link)

            parallel_run._remove_worker_leftovers([3])

            assert not os.path.lexists(link)
            assert os.path.exists(os.path.join(target, "keep")), \
                "Expected the target of a removed link to stay"


# NO HARDWARE

def test_parallel_run_run_passed_is_false_if_any_test_or_worker_failed():
    passed = {"ok": 5, "failed": 0, "failureLogged": 0, "waived": 2}
    assert parallel_run._run_passed(passed, [])
    assert not parallel_run._run_passed(dict(passed, failed=1), [])
    assert not parallel_run._run_passed(dict(passed, failureLogged=1), [])
    assert not parallel_run._run_passed(passed, ["worker 2 exited"])


# NO HARDWARE

def test_parallel_run_acknowledge_interrupt_has_a_second_interrupt_exit_at_once():
    code = ("import sys, time\n"
            f"sys.path[:0] = {sys.path!r}\n"
            "import option_parser, test_utils, parallel_run\n"
            "sys.argv = ['main.py', '--no-hw']\n"
            "option_parser.parse_options()\n"
            "parallel_run.acknowledge_interrupt('testing')\n"
            "print('ready', flush=True)\n"
            f"time.sleep({PROCESS_LIFETIME_SEC})\n")
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, universal_newlines=True)
    try:
        output = ""
        while "ready" not in output:
            line = process.stdout.readline()
            assert line, "Expected the interrupt to be acknowledged without an error"
            output += line
        assert "Press ^C again" in output, \
            "Expected the interrupt to be acknowledged with how to exit at once"
        process.send_signal(signal.SIGINT)
        assert process.wait(PROCESS_WAIT_SEC) == 130, \
            "Expected an interrupt after the first to end the process at once"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
