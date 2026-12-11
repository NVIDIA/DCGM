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
Tests written for fast_run_utils.py
'''
import contextlib
import sys
import types

import dcgm_structs
import fast_run_utils
import logger
import option_parser
import parallel_run
import progress_printer
import TestData
import test_utils

connectionNotValid = dcgm_structs.dcgmExceptionClass(
    dcgm_structs.DCGM_ST_CONNECTION_NOT_VALID)


class _NeedsLiveHandle(fast_run_utils.StateManager):
    '''
    Like a manager that resets state through kwargs['handle'].
    '''

    def __init__(self, deadHandle):
        self.deadHandle = deadHandle
        self.handles = []

    def reset(self, kwargs, itemKwargs):
        self.handles.append(kwargs['handle'])
        if kwargs['handle'] == self.deadHandle:
            raise connectionNotValid


class _Reconnects(fast_run_utils.StateManager):
    '''
    Like the manager that restarts a stopped hostengine and sets a new handle.
    '''

    def __init__(self, newHandle):
        self.newHandle = newHandle

    def reset(self, kwargs, itemKwargs):
        kwargs['handle'] = self.newHandle


class _Breaks(fast_run_utils.StateManager):
    def reset(self, kwargs, itemKwargs):
        raise ValueError("unrelated")


@contextlib.contextmanager
def _managers(*named):
    '''
    Replaces the registered managers with named, (name, manager) pairs in
    registration order, then restores them.
    '''
    saved = fast_run_utils.Managers.items
    fast_run_utils.Managers.items = {}
    try:
        for name, manager in named:
            fast_run_utils.Managers.Add(name, manager, {})
        yield
    finally:
        fast_run_utils.Managers.items = saved


# NO HARDWARE

def test_managers_reset_retries_a_manager_that_ran_before_the_handle_was_replaced():
    needsHandle = _NeedsLiveHandle(deadHandle=1)
    kwargs = {'handle': 1}

    with _managers(("needsHandle", needsHandle), ("connection", _Reconnects(2))):
        fast_run_utils.Managers.Reset(kwargs)

    assert kwargs['handle'] == 2
    assert needsHandle.handles == [1, 2], \
        "Expected the manager to be tried with the dead handle, then retried with the new one, got %s" % needsHandle.handles


# NO HARDWARE

def test_managers_reset_resets_managers_after_a_failing_one_before_retrying():
    order = []

    class _Records(fast_run_utils.StateManager):
        def reset(self, kwargs, itemKwargs):
            order.append(kwargs['handle'])

    kwargs = {'handle': 1}

    with _managers(("needsHandle", _NeedsLiveHandle(deadHandle=1)),
                   ("connection", _Reconnects(2)),
                   ("records", _Records())):
        fast_run_utils.Managers.Reset(kwargs)

    assert order == [2], \
        "Expected the manager after the failing one to see the new handle, got %s" % order


# NO HARDWARE

def test_managers_reset_raises_if_the_connection_is_still_not_valid_on_retry():
    failures = []

    class _CountsFailures(fast_run_utils.StateManager):
        def reset(self, kwargs, itemKwargs):
            failures.append(1)
            raise connectionNotValid

    raised = False

    with _managers(("alwaysFails", _CountsFailures())):
        try:
            fast_run_utils.Managers.Reset({'handle': 1})
        except connectionNotValid:
            raised = True

    assert raised, "Expected the second failure to propagate"
    assert len(failures) == 2, \
        "Expected 2 failed reset attempts, the first and its retry, got %d" % len(
            failures)


# NO HARDWARE

def test_managers_reset_does_not_retry_other_errors():
    calls = []

    class _Breaks(fast_run_utils.StateManager):
        def reset(self, kwargs, itemKwargs):
            calls.append(1)
            raise ValueError("unrelated")

    raised = False

    with _managers(("breaks", _Breaks())):
        try:
            fast_run_utils.Managers.Reset({'handle': 1})
        except ValueError:
            raised = True

    assert raised and calls == [1], \
        "Expected an unrelated error to propagate without a retry, got %s" % calls


@contextlib.contextmanager
def _group_of_tests(*tests):
    '''
    Registers a module with the tests, each a function name to function, that
    a serial run of an amortized group would run, and yields the group's
    entries. The results of those tests, which the group reports as the tests
    of the suite, are removed from the running test's own when it is done, as a
    failure the test provokes must not fail the test. They are not printed
    either: their banners, which count tests, would not match the running
    test's, and the failure would look like a real one in the log.
    '''
    module = types.ModuleType("fake_amortized_group")
    for name, function in tests:
        setattr(module, name, function)

    sys.modules["fake_amortized_group"] = module
    sys.modules["fake_amortized_group.tests"] = module
    options = option_parser.options
    saved = (options.worker_shared_dir, parallel_run._running,
             test_utils.progress_printer)
    options.worker_shared_dir, parallel_run._running = None, None
    logger.info(
        "Running a fake group of tests, whose results are not printed. The "
        "framework warnings and errors logged until it is done are provoked "
        "on purpose by the test, and expected.")
    test_utils.progress_printer = progress_printer.ProgressPrinter()
    parent = test_utils.SubTest._stack[-1]
    parentSubtests = list(parent.subtests) if parent else None
    logged = len(test_utils.SubTest._log)
    try:
        yield [("fake_amortized_group/tests", name) for name, _ in tests]
    finally:
        if parent:
            parent.subtests[:] = parentSubtests
        del test_utils.SubTest._log[logged:]
        options.worker_shared_dir, parallel_run._running, test_utils.progress_printer = saved
        del sys.modules["fake_amortized_group"]
        del sys.modules["fake_amortized_group.tests"]
        logger.info("Done with the fake group of tests.")


def _messages(testData):
    '''
    Returns what testData recorded for the tests of a fake group that failed or
    did not succeed, by test name, as the group's output is not printed.
    '''
    return {name: runs["runData"][-1].get("message")
            for tests in testData.dataMap.values()
            for name, runs in tests.items()
            if runs["runData"][-1].get("message")}


# NO HARDWARE

def test_with_amortized_decorators_reports_the_tests_it_cannot_run_when_the_shared_state_cannot_be_reset():
    ran = []

    def one():
        ran.append("test_one")

    def two():
        ran.append("test_two")

    def three():
        ran.append("test_three")

    testData = TestData.TestData()

    with _group_of_tests(("test_one", one), ("test_two", two),
                         ("test_three", three)) as functions:
        with _managers(("breaks", _Breaks())):
            test_utils.with_amortized_decorators(
                testData, None, functions, True)

    assert ran == ["test_one"], \
        "Expected the group to stop after the reset failed, got %s, with %s" % (
            ran, _messages(testData))

    statuses = {name: runs["runData"][-1]["status"]
                for tests in testData.dataMap.values()
                for name, runs in tests.items()}
    assert statuses == {"one": "SUCCESS", "test_two": "FAILED",
                        "test_three": "FAILED"}, \
        "Expected the tests that could not run to be reported as failed, got %s, with %s" % (
            statuses, _messages(testData))


# NO HARDWARE

def test_with_amortized_decorators_does_not_fail_the_last_test_when_the_state_cannot_be_reset_after_it():
    ran = []

    def one():
        ran.append("test_one")

    testData = TestData.TestData()
    warnings = logger.messages_level_counts[logger.WARNING]

    with _group_of_tests(("test_one", one)) as functions:
        with _managers(("breaks", _Breaks())):
            test_utils.with_amortized_decorators(
                testData, None, functions, True)

    assert ran == ["test_one"], "Expected the test to run, got %s, with %s" % (
        ran, _messages(testData))
    assert logger.messages_level_counts[logger.WARNING] == warnings + 1, \
        "Expected the failed cleanup to be one framework warning, which the summary counts"

    statuses = {name: runs["runData"][-1]["status"]
                for tests in testData.dataMap.values()
                for name, runs in tests.items()}
    assert statuses == {"one": "SUCCESS"}, \
        "Expected the last test to stay successful, as it is the cleanup that failed, got %s, with %s" % (
        statuses, _messages(testData))


# NO HARDWARE

def test_with_amortized_decorators_runs_every_test_when_the_shared_state_resets():
    ran = []

    def one():
        ran.append("test_one")

    def two():
        ran.append("test_two")

    testData = TestData.TestData()

    with _group_of_tests(("test_one", one),
                         ("test_two", two)) as functions:
        with _managers():
            test_utils.with_amortized_decorators(
                testData, None, functions, True)

    assert ran == ["test_one", "test_two"], \
        "Expected every test of the group to run, got %s, with %s" % (
            ran, _messages(testData))


# NO HARDWARE

def test_xid_history_reset_says_how_to_enable_clearing_when_the_hostengine_refuses():
    noPermission = dcgm_structs.dcgmExceptionClass(
        dcgm_structs.DCGM_ST_NO_PERMISSION)

    def refuse(handle, gpuIds):
        raise noPermission

    saved = (test_utils.get_live_gpu_ids,
             test_utils.dcgm_agent_internal.dcgmHealthClearXidHistory)
    test_utils.get_live_gpu_ids = lambda handle: [0]
    test_utils.dcgm_agent_internal.dcgmHealthClearXidHistory = refuse
    errors = logger.messages_level_counts[logger.ERROR]
    try:
        raised = False
        try:
            test_utils.runHealthXidHistoryState.reset({'handle': 1}, {})
        except noPermission:
            raised = True
    finally:
        test_utils.get_live_gpu_ids, test_utils.dcgm_agent_internal.dcgmHealthClearXidHistory = saved

    assert raised, "Expected the refusal to still be raised, so the failure is not hidden"
    assert logger.messages_level_counts[logger.ERROR] == errors + 1, \
        "Expected one error saying DCGM_ENABLE_TEST_FUNCTIONALITY is needed in the hostengine's environment"
