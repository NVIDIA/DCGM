# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed1 on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys
import re
import dcgm_structs
import dcgm_agent
import utils
import test_utils
import initialDiag
import logger
import option_parser
import time
import subprocess
import nvidia_smi_utils
import parallel_run
from sys import version as python_version
from TestData import TestData
from test_utils import TestSkipped


def log_environment_info():
    if utils.is_linux() and not option_parser.options.no_hw:
        logger.info("Xorg running:        %s" % test_utils.is_xorg_running())
    logger.info("Python version:      %s" % python_version.split(None, 1)[0])
    logger.info("Platform identifier: %s" % utils.platform_identifier)
    logger.info("Bare metal:          %s" % utils.is_bare_metal_system())
    logger.info("Running as user:     %s" % utils.get_current_user_name())

    rawVersionInfo = dcgm_agent.dcgmVersionInfo()
    logger.info("Build info:          %s" % rawVersionInfo.rawBuildInfoString)
    if utils.is_linux() and not option_parser.options.no_hw:
        logger.info("Mig:                 %s" %
                    test_utils.is_mig_mode_enabled())
    logger.debug("ENV : %s" % "\n".join(
        list(map(str, sorted(os.environ.items())))))

##########################################################################
# Kills the specified processes. If murder is specified, then they are kill -9'ed
# instead of nicely killed.
##########################################################################


def kill_process_ids(process_ids, murder):
    running = False
    for pid in process_ids:
        if not pid:
            break
        running = True
        if murder:
            cmd = 'kill -9 %s' % pid
        else:
            cmd = 'kill %s' % pid
            runner = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=True)
            output, error = runner.communicate()

    return running

##########################################################################
# Cleans up the hostengine if needed. If we can't clean it up, then we will
# abort the testing framework.
##########################################################################


def kill_hostengine_if_needed():
    running = False
    need_to_validate = False
    for i in range(0, 2):
        process_ids = test_utils.check_for_running_hostengine_and_log_details(
            True)
        running = kill_process_ids(process_ids, False)

        if not running:
            break
        need_to_validate = True
        time.sleep(.5)

    if running:
        for i in range(0, 2):
            process_ids = test_utils.check_for_running_hostengine_and_log_details(
                True)
            running = kill_process_ids(process_ids, True)

        msg = "Cannot run test! An instance of nv-hostengine is running and cannot be killed."
        msg += " Ensure nv-hostengine is stopped before running the tests."
        pids = test_utils.check_for_running_hostengine_and_log_details(False)
        assert not pids, msg


def runInitialDiag(handle):
    with test_utils.SubTest("Initial Diagnostic"):
        initialDiag.runInitialDiag(handle)


class WithWrapper:
    """
    This wraps an item in a class to be used in a with clause.
    """

    def __init__(self, hostgengine=None, handle=None):
        self.handle = handle

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, trace):
        pass

    def Handle(self):
        return self.handle


def run_tests():
    '''
    testDir: Subdirectory to look for tests in. For example: "tests" for NVML

    '''
    with test_utils.SubTest("Main", count=False, dvssc_log=False, propagate_system_exit=True):
        # ----------------------------------------------
        # init the test data stats map
        testDataObj = TestData()
        # ----------------------------------------------

        log_environment_info()

        test_utils.RestoreDefaultEnvironment.restore_env()
        try:
            dcgm_structs._dcgmInit(utils.get_testing_framework_library_path())

        except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_LIBRARY_NOT_FOUND):
            logger.warning(
                "DCGM Library hasn't been found in the system, is the driver correctly installed?")

            if utils.is_linux() and utils.is_32bit() and utils.is_system_64bit():
                # 32bit test on 64bit system
                logger.warning(
                    "Make sure that you've installed driver with both 64bit and 32bit binaries (e.g. not -internal.run or -no-compact32.run)")
            raise

        dcgmGpuCount = 0

        if option_parser.options.no_hw:
            logger.info(
                "Skipping initial hardware discovery because --no-hw is "
                "enabled.")
            test_utils.nvmlNotLoaded = False
            test_utils.save_current_skus_env("")
            test_utils.save_gpu_count(0)
        else:
            if option_parser.options.use_running_hostengine:
                hostengineFn = test_utils.RunStandaloneHostEngine
            else:
                hostengineFn = test_utils.RunEmbeddedHostEngine

            with hostengineFn() as hostengine:
                if option_parser.options.use_running_hostengine:
                    initFn = test_utils.RunClientInitShutdown
                    handle = None
                else:
                    handle = hostengine.Handle()
                    initFn = WithWrapper

                with initFn(hostengine, handle=handle) as wrapper:
                    handle = wrapper.Handle()

                    try:
                        dcgmGpuCount = test_utils.log_gpu_information(handle)
                    except dcgm_structs.dcgmExceptionClass(
                            dcgm_structs.DCGM_ST_NVML_NOT_LOADED):
                        logger.debug('NVML not loaded')
                        test_utils.nvmlNotLoaded = True

                    # We do this to cache it for tests/test_dcgm_mndiag.py
                    # decorator.
                    currentSkusEnv = test_utils.get_current_skus_env(handle)
                    test_utils.save_current_skus_env(currentSkusEnv)

                    if not test_utils.nvmlNotLoaded and dcgmGpuCount > 0:
                        # Persistence mode is required
                        (_, error) = nvidia_smi_utils.enable_persistence_mode()
                        if error:
                            logger.error(error)
                            return

                    test_utils.save_gpu_count(dcgmGpuCount)

                    try:
                        runInitialDiag(handle)
                    except TestSkipped as tse:
                        logger.info(str(tse))

        with test_utils.SubTest("restore state", quiet=True):
            test_utils.RestoreDefaultEnvironment.restore()  # restore the nvml settings

        run_compiled_flag = option_parser.options.fast_run

        if run_compiled_flag:
            test_content = test_utils.get_test_content(run_compiled_flag)
            if len(test_content) == 0 and option_parser.options.filter_tests:
                logger.info(
                    "Filtered test is not be present in compiled file (--fast-run). Please run without --fast-run for filtered tests")
        else:
            test_content = test_utils.get_test_content()

        try:
            # ----------------------------------------------
            testDataObj.addTestSuiteStartTime()
            # ----------------------------------------------

            for module in test_content:
                # ----------------------------------------------
                # Parse the func names and add to a list.
                # Add module and its functions to map (this is done in the
                # called amortized decorated functions for compiled tests).
                #
                # A parallel worker records only the tests it claims. Listing
                # them all would overwrite those run by other workers when the
                # parent merges the results.
                if run_compiled_flag or option_parser.options.worker_shared_dir is not None:
                    testDataObj.addModuleName(module[0].__name__)
                else:
                    nameList = []
                    for f in module[1]:
                        nameList.append(f.__name__)

                    testDataObj.addModule(module[0].__name__, nameList)

                # ----------------------------------------------

                # Attempt to clean up stranded processes instead of aborting
                kill_hostengine_if_needed()

                with test_utils.SubTest("module %s" % module[0].__name__, count=False, dvssc_log=False):
                    if run_compiled_flag:
                        functions = module[1]
                        if option_parser.options.worker_shared_dir is not None:
                            # Run the groups of tests this worker claims.
                            functions = parallel_run.claim_groups(functions)

                        for f in functions:
                            testDataObj.addName(f.__name__)
                            testDataObj.addStartTime()

                            """
                                We can have a failure in the decorators around
                                function f (which calls back to the actual
                                function which runs the tests under the common
                                amortized decorator, or in the test function
                                itself. If we have an error in the decorators,
                                then we catch it here before ANY test function
                                is actually called.

                                We count the individual tests as skipped or
                                failed in that case, as that is what happens
                                with non-amortized decorator testing.

                            """

                            try:
                                f(testDataObj,
                                  test_utils.with_amortized_decorators)
                            except Exception as ex:
                                test_utils.unwrap(f)(
                                    testDataObj, test_utils.with_amortized_exception_decorators, exception=ex)
                    else:
                        functions = module[1]
                        if option_parser.options.worker_shared_dir is not None:
                            # Run the tests this worker claims.
                            functions = parallel_run.claim_groups(
                                functions,
                                key=lambda f: parallel_run.test_entry_name(module[0], f))

                        for function in functions:
                            try:
                                # run test
                                test_utils.run_subtest(function, testDataObj)
                            except AssertionError as e:
                                # capture the assert, if any
                                testDataObj.addMessage(
                                    "Assertion Error: %s" % str(e))
                                testDataObj.addTestStatus("FAILED")
                            except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_NVML_NOT_LOADED):
                                testDataObj.addMessage(
                                    "Test %s cannot run since NVML isn't present on this machine" %
                                    str(function))
                                testDataObj.addTestStatus("FAILED")
                                logger.info(
                                    "Test %s cannot run since NVML isn't present on this machine" %
                                    str(function))

                                with test_utils.SubTest("%s - restore state" % (function.__name__), quiet=True):
                                    test_utils.RestoreDefaultEnvironment.restore()

                # ----------------------------------------------
                # save the json after every module of tests run
                testDataObj.saveMapToJson(intermediate=1)
                # ----------------------------------------------

            # ----------------------------------------------
            testDataObj.addTestSuiteEndTime()
            testDataObj.addSummary()
            testDataObj.saveMapToJson()
            # ----------------------------------------------

        finally:
            # SubTest might return KeyboardInterrupt exception. We should try to restore
            # state before closing
            if (sys.exc_info()[0] is KeyboardInterrupt
                    and option_parser.options.worker_slot is None):
                parallel_run.acknowledge_interrupt(
                    "stopping the host engine and restoring the state the tests changed")
            with test_utils.SubTest("restore state", quiet=True):
                test_utils.RestoreDefaultEnvironment.restore()
            # dcgm_structs.dcgmShutdown()

            if option_parser.options.sort_by_time:
                # ----------------------------------------------
                # sort the json in desc order with maximum time of run
                testDataObj.sortDataMap()
                # ----------------------------------------------


# Matches empty line that separates short from long version of function_doc
_test_info_split_non_verbose = re.compile(r"\n *\n")
_test_info_split_verbose_first_newlines = re.compile(
    r"^[\n ]*\n")  # Matches empty lines at the beginning of string
_test_info_split_verbose_last_newlines = re.compile(
    r"[\n ]*$")  # Matches empty lines at the end of the string


def print_test_info():
    """
    testDir: Subdirectory to look for tests in
    """
    # Convert module subdirectory into module dot path like tests/nvvs/x =>
    # tests.nvvs.x
    testDirsWithDots = sorted(
        [d.replace("/", ".") for d in test_utils.test_directories],
        key=len, reverse=True)

    test_content = test_utils.get_test_content()
    for module in test_content:
        module_name = module[0].__name__
        # all tests are in one of the test directories; no use in printing that prefix
        for testDirWithDots in testDirsWithDots:
            prefix = "%s." % testDirWithDots
            if module_name.startswith(prefix):
                module_name = module_name[len(prefix):]
                break
        for function in module[1]:
            function_name = function.__name__
            function_doc = function.__doc__
            if function_doc is None:
                # verbose output uses indentation of the original string
                function_doc = "    Missing doc"

            if option_parser.options.verbose:
                # remove new lines at the beginning and end of the function_doc
                function_doc = _test_info_split_verbose_first_newlines.sub(
                    "", function_doc)
                function_doc = _test_info_split_verbose_last_newlines.sub(
                    "", function_doc)
                print("%s.%s:\n%s\n" %
                      (module_name, function_name, function_doc))
            else:
                # It's non verbose output so just take the first part of the
                # description (up to first double empty line)
                function_doc = _test_info_split_non_verbose.split(function_doc)[
                    0]
                # remove spaces at beginning of each line (map strip), remove
                # empty lines (filter bool) and make it one line (string join)
                function_doc = " ".join(
                    list(filter(bool, list(map(str.strip, function_doc.split("\n"))))))
                print("%s.%s:\n\t%s" %
                      (module_name, function_name, function_doc))
