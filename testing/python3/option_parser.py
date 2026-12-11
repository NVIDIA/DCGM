# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
from optparse import OptionParser, OptionGroup, SUPPRESS_HELP
import apps
import utils
import sys
import test_globals
import test_utils
import logger
import os
import re


def parse_options():
    """
    Parses command line options but doesn't perform error checking of them.
    For the entire process to be completed run later_parse next (after logging is initalized).

    """
    global options
    global args
    parser = OptionParser()

    parser.add_option(
        "--test-info",
        dest="test_info",
        action="store_true",
        help="Prints to list of all tests available in the testing framework (can be combined with --verbose)"
    )
    parser.add_option(
        "--no-process-check",
        dest="no_process_check",
        action="store_true",
        default=False,
        help="Does not check if GPUs are being used by other processes"
    )
    parser.add_option(
        "--no-env-check",
        dest="no_env_check",
        action="store_true",
        default=False,
        help="Skips test environment checks for debugging"
    )
    parser.add_option(
        "-v", "--verbose",
        dest="verbose",
        action="store_true",
        help="Prints additional information to stdout"
    )
    parser.add_option(
        "--burn",
        dest="burn",
        action="store_true",
        help="Runs a single iteration of the burn_in_stress.py test for sanity check"
    )
    parser.add_option(
        "--eris",
        dest="eris",
        action="store_true",
        default=False,
        help="Prints additional Eris-formatted summary of results"
    )
    parser.add_option(
        "--log-dir",
        dest="log_dir",
        help="Creates all logging files in the specified directory"
    )
    parser.add_option(
        "--test-dirs",
        dest="test_dirs",
        default="tests",
        help="Overrides tests test directory. Comma separated list. Useful for tests.mock tests."
    )
    parser.add_option(
        "--dev-mode",
        dest="developer_mode",
        action="store_true",
        help="Run the test framework in developer mode. This mode runs additional tests " +
        "that should only be run by DCGM developers, either due to intermittency " +
        "or heavy reliance on environmental conditions.")
    parser.add_option(
        "--no-lint",
        dest="lint",
        action="store_false",
        default=True,
        help="[deprecated] noop preserved to avoid breaking script invocations"

    )
    parser.add_option(
        "--no-hw",
        dest="no_hw",
        action="store_true",
        default=False,
        help="Run mocked hardware *_mock tests and don't initially validate hardware."
    )
    parser.add_option(
        "--fail-on-test-failure",
        dest="fail_on_test_failure",
        action="store_true",
        default=False,
        help="Exit with a non-zero status code when one or more tests fail."
    )
    parser.add_option(
        "-c", "--clear-lint-artifacts",
        dest="clear_lint_artifacts",
        action="store_true",
        default=False,
        help="Delete any files in your development environment that are a product of " +
        "running the test linter.  This will cause test linting to re-lint ALL python " +
        "files instead of just those that have changed since their last successful lint.")
    parser.add_option(
        "--profile",
        dest="profile",
        choices=apps.nv_hostengine_app.NvHostEngineApp.supported_profile_tools,
        help="Can be one of: %s " %
        apps.nv_hostengine_app.NvHostEngineApp.supported_profile_tools +
        "Turns on profiling of nv-hostengine while tests are running.  " +
        "This only works for tests that run a standalone hostengine (not embedded).  " +
        "Valgrind must also be installed.  The selected tool will profile nv-hostengine and " +
        "generate files for each test that runs.  These files can then be examined using " +
        "other tools (like KCachegrind for callgrind files).  " +
        "The tests will output the directory where these files can be found.")

    parser.add_option(
        "--use-running-hostengine",
        dest="use_running_hostengine",
        action="store_true",
        default=False,
        help="Can be used to run the test framework against a remote host engine that is already running on the system." +
        "This option is useful for debugging the stand-alone host engine, which can be started separately inside of" +
        "valgrind or gdb. This will skip embedded-only tests due to the host engine already being running. " +
        "The host engine must be started with DCGM_ENABLE_INJECTION_APIS=1 and DCGM_ENABLE_TEST_FUNCTIONALITY=1 " +
        "in its environment, as it is when the test framework starts it, or tests that use them will fail.")
    parser.add_option(
        "--coverage",
        dest="coverage",
        action="store_true",
        default=False,
        help="Informs the framework that this is a coverage build of DCGM and we want to aggregate coverage numbers for the files"
    )
    parser.add_option(
        "--dvssc-testing",
        dest="dvssc_testing",
        action="store_true",
        help="Tests run in DVS-SC"
    )

    test_group = OptionGroup(parser, "Testing modifiers")
    test_group.add_option(
        "-d", "--device",
        dest="device",
        help="Run only on target device (DEVICE_NVML_ID) + global tests"
    )
    test_group.add_option(
        "--cuda-gpus",
        dest="cuda_gpus",
        help="Run dcgmi diag tests only on specified GPUs"
    )
    test_group.add_option(
        "-f", "--filter-tests",
        dest="filter_tests",
        help="Runs module.test_fn tests that match provided regular expression"
    )
    test_group.add_option(
        "-u", "--non-root-user",
        dest="non_root_user",
        help="User name that can be used to run tests that should be run as non-root." +
        " Without this option some test will not be run. Can be used ONLY when current user is root." +
        " (Linux only)")
    parser.add_option_group(test_group)

    debug_group = OptionGroup(parser, "Debugging options")
    debug_group.add_option(
        "--debug",
        action="store_true",
        help="Disables some of the features as to not interfere with debugging session"
    )
    debug_group.add_option(
        "-b", "--break-at-failure",
        dest="break_at_failure",
        action="store_true",
        help="Start debugger if test fails"
    )
    debug_group.add_option(
        "--force-logging",
        dest="force_logging",
        action="store_true",
        help="Force logging even for actions that have logging disabled by default")
    parser.add_option_group(debug_group)

    parser.add_option(
        "--no-library-check",
        dest="no_library_check",
        action="store_true",
        default=False,
        help="Skips the test which verifies that all modules are present."
    )
    parser.add_option(
        "--no-root-check",
        dest="no_root_check",
        action="store_true",
        default=False,
        help="Skips the check that the test framework is being run as root."
    )
    parser.add_option(
        "--capture-nvml-environment-to",
        dest="capture_nvml_environment_to",
        default=None,
        help="Capture the current NVML state can be used for reporducuig testing environment later."
    )

    parser.add_option(
        "-t",
        dest="sort_by_time",
        action="store_true",
        default=False,
        help="Sorts the output test_data.json by time of run of each test per module"
    )

    parser.add_option(
        "--ignore-dmesg-checks",
        dest="ignore_dmesg_checks",
        action="store_true",
        default=False,
        help="Ignores result of dmesg checks for healthy hardware and software"
    )

    parser.add_option(
        "--ignore-mem-checks",
        dest="ignore_mem_checks",
        action="store_true",
        default=False,
        help="Ignores result of checks for memory and swap pressure"
    )

    parser.add_option(
        "--ignore-loadavg-checks",
        dest="ignore_loadavg_checks",
        action="store_true",
        default=False,
        help="Ignores result of checks for CPU load"
    )

    parser.add_option(
        "--ignore-conflicting-procs",
        dest="ignore_conflicting_procs",
        action="store_true",
        default=False,
        help="Ignore result of check for any potentially conflicting processes at startup"
    )

    parser.add_option(
        "--slow-run",
        dest="fast_run",
        action="store_false",
        help="Runs test modules individually. (Legacy mode.)"
    )

    parser.add_option(
        "--fast-run",
        dest="fast_run",
        action="store_true",
        default=True,
        help="Runs test modules under shared decorators."
    )

    parser.add_option(
        "--procs",
        dest="procs",
        type="int",
        default=1,
        help="Runs the --fast-run groups of tests sharing decorators, or with --slow-run the tests, in up to this many " +
        "parallel worker processes, starting the next group as each one finishes. " +
        "0 uses all available CPUs, and a negative value all available CPUs less that many. " +
        "Requires --no-hw, as workers run on injected GPUs. [default = 1]"
    )
    # Set by the parent process on the workers it starts.
    parser.add_option(
        "--worker-slot",
        dest="worker_slot",
        type="int",
        default=None,
        help=SUPPRESS_HELP
    )
    parser.add_option(
        "--worker-shared-dir",
        dest="worker_shared_dir",
        default=None,
        help=SUPPRESS_HELP
    )

    parser.add_option(
        "--ignore-init-diag",
        dest="ignore_init_diag",
        action="store_true",
        default=False,
        help="Ignores result of the initial diagnostic check"
    )

    (options, args) = parser.parse_args()

    if options.debug:
        logger.stdout_loglevel = logger.DEBUG

    # by default some actions shouldn't generate any log
    if options.test_info:
        test_utils.noLogging = True

    # unless force log is specified
    if options.force_logging:
        test_utils.noLogging = False

    # Enable logging for DVS-SC testing by default
    if options.dvssc_testing:
        test_utils.noLogging = False

    # Change the backup value as well
    test_utils.noLoggingBackup = test_utils.noLogging

    test_utils.loggingLevel = "DEBUG"


class OptionParserStub():
    def __init__(self):
        self.profile = False
        self.eris = False
        self.break_at_failure = False
        self.force_logging = False
        self.test_info = False
        self.non_root_user = None
        self.lint = False
        self.no_hw = False
        self.fail_on_test_failure = False
        self.clear_lint_artifacts = False
        self.burn = False
        self.log_dir = None
        self.test_dirs = "tests"
        self.verbose = False
        self.use_running_hostengine = False
        self.no_process_check = False
        self.developer_mode = False
        self.no_env_check = False
        self.coverage = ''
        self.dvssc_testing = False
        self.no_root_check = False
        self.capture_nvml_environment_to = None
        self.sort_by_time = False
        self.fast_run = False
        self.ignore_conflicting_procs = False
        self.ignore_dmesg_checks = False
        self.ignore_loadavg_checks = False
        self.ignore_mem_checks = False
        self.ignore_init_diag = False
        self.procs = 1
        self.worker_slot = None
        self.worker_shared_dir = None
        self.cuda_gpus = None

        self.test_dir_list = ["tests"]


def initialize_as_stub():
    """
    Initialize the values of this library as a stub module. This is so we can call DCGM framework classes
    from outside the DCGM framework
    """
    global options
    options = OptionParserStub()


def validate():
    """
    Should be run after logging is enabled.

    """
    logger.debug("Running script with argv: " + str(sys.argv))
    logger.debug("Parsed options: " + str(options))
    logger.debug("Unparsed args: " + str(args))

    if args:
        logger.fatal("Unrecognized command line arguments: " + " ".join(args))

    if options.non_root_user:
        try:
            utils.get_user_idinfo(options.non_root_user)
        except KeyError:
            logger.fatal("User '%s' doesn't exist" % options.non_root_user)

    if options.non_root_user and not utils.is_root():
        logger.fatal(
            "[-u | --non-root-user] flags are invalid when current user is not root")

    options.test_dir_list = options.test_dirs.split(",")

    if options.no_hw:
        for idx, _ in enumerate(options.test_dir_list):
            # In practice this shouldn't happen: If we are specifying explicit
            # --test-dirs, we may have _mock and non-_mock directories and would
            # not provide a blanket --no-hw unless none of the --test-dirs had
            # _mock suffixes and we wanted ALL of them to get them.
            #
            # But, with this change, we would just suffix _mock to those
            # that don't have them, so ALL tests come from hardware mocking
            # directories with is what --no-hw means.
            if not options.test_dir_list[idx].endswith("_mock"):
                options.test_dir_list[idx] += "_mock"

    for test_dir in options.test_dir_list:
        full_path = os.path.join(utils.script_dir, test_dir)
        normalized_path = os.path.abspath(full_path)

        if not normalized_path.startswith(os.path.abspath(utils.script_dir + os.path.sep)):
            logger.fatal(
                f"--test-dirs {test_dir} is not under {utils.script_dir}")

        if not os.path.isdir(normalized_path):
            logger.fatal(
                f"--test-dirs {test_dir} does not exist or is not a directory")

    if options.procs <= 0:
        requested = options.procs

        # Only some platforms can tell which CPUs this process may run on.
        if hasattr(os, "sched_getaffinity"):
            options.procs += len(os.sched_getaffinity(0))
        else:
            cpu_count = os.cpu_count()

            if cpu_count == None:
                logger.warning("CPU count not available, assuming 1.")
                cpu_count = 1

            options.procs += cpu_count

        if options.procs < 1:
            logger.fatal(
                f"--procs {requested} leaves no CPUs of the {options.procs - requested} available")

    if options.procs > 1:
        if options.procs > test_globals.MAX_PARALLEL_WORKERS:
            logger.fatal(
                f"--procs {options.procs} exceeds the {test_globals.MAX_PARALLEL_WORKERS} workers "
                "that the TCP port space allows, as each worker's ports are offset by "
                f"{test_globals.DCGM_TEST_PORT_STRIDE}")
        if not options.no_hw:
            logger.fatal("--procs requires --no-hw")
        if options.use_running_hostengine or options.break_at_failure or options.profile:
            logger.fatal(
                "--procs cannot be used with --use-running-hostengine, --break-at-failure or --profile")

    if options.break_at_failure:
        options.debug = True

    if options.filter_tests:
        options.filter_tests = re.compile(options.filter_tests)

    logger.debug("Preprocessed options: " + str(options))
