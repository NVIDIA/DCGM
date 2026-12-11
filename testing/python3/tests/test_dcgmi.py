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
import pydcgm
import dcgm_structs
import dcgm_agent_internal
import dcgm_agent
import logger
import test_utils
from test_globals import DCGM_ALT_PORT_A
import dcgm_fields
import dcgm_errors
import apps
import dcgmvalue
import DcgmSystem
import DcgmDiag
from dcgm_structs import dcgmExceptionClass, DCGM_ST_NOT_CONFIGURED
import dcgm_structs_internal
import dcgm_internal_helpers
import utils
import threading
import option_parser
import shutil
import string
import time
import tempfile
from ctypes import *
import sys
import os
import pprint
from subprocess import Popen, PIPE
from sys import stdout
import json
import subprocess
import glob
from contextlib import closing
import ctypes
from _test_helpers import skip_test_if_no_dcgm_nvml
from dcgm_field_injection_helpers import inject_nvml_value, inject_value
import dcgm_field_helpers
import nvml_injection
import nvml_injection_structs
import dcgm_nvml
import re


@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('A100x4-and-DGX.yaml')
def test_dcgm_diag_relative_hostengine_log_path_survives_cwd_change():
    module_dir = os.path.dirname(os.path.abspath(dcgm_structs.__file__))
    library_dir = os.path.abspath(utils.get_testing_framework_library_path())
    script = r"""
import os
import sys
sys.path.insert(0, sys.argv[1])
import dcgm_structs
dcgm_structs._dcgmInit(sys.argv[2])
import dcgm_agent
import DcgmDiag

dcgm_agent.dcgmInit()
try:
    handle = dcgm_agent.dcgmStartEmbedded_v2(
        dcgm_structs.DCGM_OPERATION_MODE_AUTO,
        logFile="hostengine.log",
        severity=dcgm_structs.DcgmLoggingSeverityDebug)
    assert os.path.isfile(os.path.join(sys.argv[3], "hostengine.log"))
    os.chdir(sys.argv[4])
    diag = DcgmDiag.DcgmDiag(
        gpuIds=[dcgm_agent.dcgmGetAllDevices(handle)[0]], testNamesStr="1")
    diag.SetDebugLogFile("cwd-stable.log")
    diag.SetDebugLevel(5)
    try:
        diag.Execute(handle)
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_NVVS_ERROR):
        pass
finally:
    dcgm_agent.dcgmShutdown()

expected = os.path.join(sys.argv[3], "nvvs", "cwd-stable.log")
assert os.path.isfile(expected), "Diagnostic log missing at " + expected
for wrong in (os.path.join(sys.argv[4], "cwd-stable.log"),
              os.path.join(sys.argv[4], "nvvs", "cwd-stable.log"),
              os.path.join(sys.argv[4], "hostengine.log")):
    assert not os.path.exists(wrong), "Log followed changed cwd: " + wrong
"""
    with tempfile.TemporaryDirectory(prefix="dcgm_diag_cwd_") as workdir:
        initial_dir = os.path.join(workdir, "initial")
        later_dir = os.path.join(workdir, "later")
        os.mkdir(initial_dir)
        os.mkdir(later_dir)
        env = os.environ.copy()
        env["DCGM_HOME_DIR"] = initial_dir
        for name in ("__DCGM_DBG_FILE", "__DCGM_DBG_LVL"):
            env.pop(name, None)
        env["NVVS_BIN_PATH"] = os.path.abspath(env.get(
            "NVVS_BIN_PATH", os.path.join(module_dir, "apps", "nvvs")))
        result = subprocess.run(
            [sys.executable, "-c", script, module_dir, library_dir,
             initial_dir, later_dir],
            cwd=initial_dir, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr


@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('A100x4-and-DGX.yaml')
def test_dcgm_diag_console_hostengine_log_destinations():
    module_dir = os.path.dirname(os.path.abspath(dcgm_structs.__file__))
    library_dir = os.path.abspath(utils.get_testing_framework_library_path())
    script = r"""
import os
import sys
sys.path.insert(0, sys.argv[1])
import dcgm_structs
dcgm_structs._dcgmInit(sys.argv[2])
import dcgm_agent
import DcgmDiag

dcgm_agent.dcgmInit()
try:
    handle = dcgm_agent.dcgmStartEmbedded_v2(
        dcgm_structs.DCGM_OPERATION_MODE_AUTO,
        logFile="-", severity=dcgm_structs.DcgmLoggingSeverityDebug)
    gpu_id = dcgm_agent.dcgmGetAllDevices(handle)[0]
    filename = sys.argv[3]
    diag = DcgmDiag.DcgmDiag(gpuIds=[gpu_id], testNamesStr="1")
    diag.SetDebugLogFile(filename)
    diag.SetDebugLevel(5)
    if filename == "console-disk.log":
        try:
            diag.Execute(handle)
        except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_BADPARAM):
            pass
        else:
            raise AssertionError("Console hostengine accepted a disk filename")
    else:
        response = diag.Execute(handle)
        assert response.numTests > 0, filename
finally:
    dcgm_agent.dcgmShutdown()

assert not os.path.exists("console-disk.log")
assert not os.path.exists(os.path.join("nvvs", "console-disk.log"))
"""
    with tempfile.TemporaryDirectory(prefix="dcgm_diag_console_") as workdir:
        env = os.environ.copy()
        env["DCGM_HOME_DIR"] = workdir
        for name in ("__DCGM_DBG_FILE", "__DCGM_DBG_LVL",
                     "__NVVS_DBG_FILE", "__NVVS_DBG_LVL"):
            env.pop(name, None)
        env["NVVS_BIN_PATH"] = os.path.abspath(env.get(
            "NVVS_BIN_PATH", os.path.join(module_dir, "apps", "nvvs")))
        for index, filename in enumerate(("", "-", "console-disk.log")):
            case_dir = os.path.join(workdir, str(index))
            os.mkdir(case_dir)
            env["DCGM_HOME_DIR"] = case_dir
            result = subprocess.run(
                [sys.executable, "-c", script, module_dir, library_dir, filename],
                cwd=case_dir, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
            output = result.stdout + result.stderr
            assert result.returncode == 0, (filename, output)
            if filename == "-":
                assert "Initialized NVVS logger, version:" in result.stdout, output
            elif filename == "console-disk.log":
                assert "Launched external command" not in result.stdout, output


@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('A100x4-and-DGX.yaml')
def test_dcgm_diag_rejects_invalid_nvvs_log_directory():
    module_dir = os.path.dirname(os.path.abspath(dcgm_structs.__file__))
    library_dir = os.path.abspath(utils.get_testing_framework_library_path())
    script = r"""
import sys
sys.path.insert(0, sys.argv[1])
import dcgm_structs
dcgm_structs._dcgmInit(sys.argv[2])
import dcgm_agent
import DcgmDiag

dcgm_agent.dcgmInit()
try:
    handle = dcgm_agent.dcgmStartEmbedded_v2(
        dcgm_structs.DCGM_OPERATION_MODE_AUTO,
        logFile=sys.argv[3], severity=dcgm_structs.DcgmLoggingSeverityDebug)
    gpu_id = dcgm_agent.dcgmGetAllDevices(handle)[0]
    for filename in ("", "blocked.log"):
        diag = DcgmDiag.DcgmDiag(gpuIds=[gpu_id], testNamesStr="1")
        diag.SetDebugLogFile(filename)
        diag.SetDebugLevel(5)
        try:
            diag.Execute(handle)
        except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_GENERIC_ERROR):
            pass
        else:
            raise AssertionError("Invalid log directory accepted: " + filename)
finally:
    dcgm_agent.dcgmShutdown()
"""
    with tempfile.TemporaryDirectory(prefix="dcgm_diag_invalid_log_") as workdir:
        for obstacle in ("file", "symlink"):
            case_dir = os.path.join(workdir, obstacle)
            log_dir = os.path.join(case_dir, "logs")
            home_dir = os.path.join(case_dir, "home")
            cwd_dir = os.path.join(case_dir, "cwd")
            target_dir = os.path.join(case_dir, "target")
            for directory in (log_dir, home_dir, cwd_dir, target_dir):
                os.makedirs(directory)
            nvvs_dir = os.path.join(log_dir, "nvvs")
            if obstacle == "file":
                with open(nvvs_dir, "w") as obstruction:
                    obstruction.write("blocked diagnostic directory")
            else:
                os.symlink(target_dir, nvvs_dir)
            log_path = os.path.join(log_dir, "hostengine.log")
            env = os.environ.copy()
            env["DCGM_HOME_DIR"] = home_dir
            for name in ("__DCGM_DBG_FILE", "__DCGM_DBG_LVL",
                         "__NVVS_DBG_FILE", "__NVVS_DBG_LVL"):
                env.pop(name, None)
            env["NVVS_BIN_PATH"] = os.path.abspath(env.get(
                "NVVS_BIN_PATH", os.path.join(module_dir, "apps", "nvvs")))
            result = subprocess.run(
                [sys.executable, "-c", script, module_dir, library_dir, log_path],
                cwd=cwd_dir, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
            output = result.stdout + result.stderr
            assert result.returncode == 0, (obstacle, output)
            with open(log_path) as hostengine_log:
                log_content = hostengine_log.read()
            assert log_content, (obstacle, output)
            assert "Launched external command" not in log_content, log_content
            target_entries = os.listdir(target_dir)
            assert not target_entries, (obstacle, target_entries)
            for directory in (home_dir, cwd_dir):
                for filename in ("nvvs.log", "blocked.log"):
                    assert not os.path.exists(
                        os.path.join(directory, filename))
                    assert not os.path.exists(
                        os.path.join(directory, "nvvs", filename))
            if obstacle == "file":
                assert os.path.isfile(nvvs_dir), nvvs_dir
                with open(nvvs_dir) as obstruction:
                    assert obstruction.read() == "blocked diagnostic directory"
            else:
                assert os.path.islink(nvvs_dir), nvvs_dir
                assert os.readlink(nvvs_dir) == target_dir, nvvs_dir


def _is_eris_diag_inforom_failure(args, stdout_lines):
    INFOROM_FAILURE_STRING = 'nvmlDeviceValidateInforom for nvml device'
    if not option_parser.options.eris:
        # This is used to skip diag tests. We only want to do that on Eris
        return False
    if len(
            args) > 0 and args[0] == 'diag' and INFOROM_FAILURE_STRING in stdout_lines:
        return True
    return False


def test_dcgm_diag_supported_run_versions():
    versions = (
        (dcgm_structs.dcgmRunDiag_version7, dcgm_structs.c_dcgmRunDiag_v7),
        (dcgm_structs.dcgmRunDiag_version8, dcgm_structs.c_dcgmRunDiag_v8),
        (dcgm_structs.dcgmRunDiag_version9, dcgm_structs.c_dcgmRunDiag_v9),
        (dcgm_structs.dcgmRunDiag_version10, dcgm_structs.c_dcgmRunDiag_v10),
        (dcgm_structs.dcgmRunDiag_version11, dcgm_structs.c_dcgmRunDiag_v10),
        (dcgm_structs.dcgmRunDiag_version12, dcgm_structs.c_dcgmRunDiag_v12),
    )
    for version, structure in versions:
        diagnostic = DcgmDiag.DcgmDiag(version=version)
        assert diagnostic.version == version
        assert isinstance(diagnostic.GetStruct(), structure)


def test_dcgm_diag_stats_filename():
    for version in (dcgm_structs.dcgmRunDiag_version7,
                    dcgm_structs.dcgmRunDiag_version8,
                    dcgm_structs.dcgmRunDiag_version9):
        diagnostic = DcgmDiag.DcgmDiag(version=version)
        original = diagnostic.GetStruct()
        originalBytes = bytes(original)
        try:
            diagnostic.SetStatsFilename('stats')
        except ValueError as error:
            assert str(
                error) == "Statistics filenames require dcgmRunDiag version 10 or newer"
        else:
            raise AssertionError(
                "Legacy request accepted a statistics filename")
        assert diagnostic.version == version
        assert diagnostic.GetStruct() is original
        assert bytes(diagnostic.GetStruct()) == originalBytes
    diagnostic = DcgmDiag.DcgmDiag()
    for name in ('a', 'ab', 'job-123_stats', 'stats.json', 'a' * 126, 'a' * 127):
        diagnostic.SetStatsFilename(name)
        assert diagnostic.version == dcgm_structs.dcgmRunDiag_version12
        assert diagnostic.GetStruct().statsPrefix == name
    for name in ('', '.', '..', '-', '-bad', '.hidden', 'a..b', '/tmp/stats',
                 'sub/stats', 'sub\\stats', 'a b', 'a\x00b', 'caf\u00e9', 'a' * 128, 'a' * 129):
        with test_utils.assert_raises(ValueError):
            diagnostic.SetStatsFilename(name)
        assert diagnostic.version == dcgm_structs.dcgmRunDiag_version12
        assert diagnostic.GetStruct().statsPrefix == "a" * 127
    with test_utils.assert_raises(ValueError):
        diagnostic.SetStatsPath('/tmp')
    assert diagnostic.version == dcgm_structs.dcgmRunDiag_version12
    assert diagnostic.GetStruct().statsPrefix == 'a' * 127
    for version in (dcgm_structs.dcgmRunDiag_version10,
                    dcgm_structs.dcgmRunDiag_version11,
                    dcgm_structs.dcgmRunDiag_version12):
        for statsFirst in (False, True):
            diagnostic = DcgmDiag.DcgmDiag(version=version, gpuIds=[1], testNamesStr='memtest',
                                           paramsStr='memtest.test_duration=5', timeout=10)
            if statsFirst:
                diagnostic.SetStatsFilename('stats')
                diagnostic.SetDebugLogFile('diag.log')
            else:
                diagnostic.SetDebugLogFile('diag.log')
                diagnostic.SetStatsFilename('stats')
            assert diagnostic.version == dcgm_structs.dcgmRunDiag_version12
            assert diagnostic.GetStruct().statsPrefix == 'stats'
            assert diagnostic.GetStruct().debugLogFile == 'diag.log'
            assert diagnostic.GetStruct().entityIds == '1'
            assert bytes(diagnostic.GetStruct().testNames[0]).rstrip(
                b'\0') == b'memtest'
            assert bytes(diagnostic.GetStruct().testParms[0]).rstrip(
                b'\0') == b'memtest.test_duration=5'
            assert diagnostic.GetStruct().flags == dcgm_structs.DCGM_RUN_FLAGS_VERBOSE
            assert diagnostic.GetStruct().timeoutSeconds == 10


def _assert_valid_dcgmi_results(args, retValue, stdout_lines, stderr_lines):
    if (len(stdout_lines) == 0) and (len(stderr_lines) > 0):
        logger.error('stderr: "%s"' % (stderr_lines))
    assert (len(stdout_lines) >
            0), 'No output detected for args "%s"' % ' '.join(args[1:])

    if _is_eris_diag_inforom_failure(args, stdout_lines):
        # If we see inforom corruption, the test should not fail
        test_utils.skip_test('Detected corrupt inforom for diag test')
        return

    if retValue != c_ubyte(dcgm_structs.DCGM_ST_OK).value:
        logger.error('Valid test - Function returned error code: %s . Args used: "%s"' %
                     (retValue, ' '.join(args[1:])))
        logger.error('Stdout:')
        for line in stdout_lines:
            logger.error('\t' + line)
        logger.error('Stderr:')
        for line in stderr_lines:
            logger.error('\t' + line)
        assert False, "See errors above."

    errLines = _lines_with_errors(stdout_lines)
    assert len(
        errLines) == 0, "Found errors in output.  Offending lines: \n%s" % '\n'.join(errLines)


def _assert_invalid_dcgmi_results(args, retValue, stdout_lines, stderr_lines):
    assert retValue != c_ubyte(dcgm_structs.DCGM_ST_OK).value, \
        'Invalid test - Function returned error code: %s . Args used: "%s"' \
        % (retValue, ', '.join(args[0:]))

    assert len(_lines_with_errors(stderr_lines + stdout_lines)) >= 1, \
        'Function did not display error message for args "%s". Returned: %s\nstdout: %s\nstderr: %s' \
        % (' '.join(args[1:]), retValue, '\n'.join(stdout_lines), '\n'.join(stderr_lines))


def _lines_with_errors(lines):
    errorLines = []

    errorStrings = [
        'error',
        'invalid',
        'incorrect',
        'unexpected',
        'bad parameter',
    ]
    exceptionStrings = [
        'nvlink error',
        'flit error',
        'data error',
        'replay error',
        'recovery error',
        'ecc error',
        'xid error',
        '| error detail',
        'malformed packet error',
        'buffer overrun error',
        'rx error',
        'rx remote error',
        'rx general error',
        'link integrity error',
        'rx symbol error',
        'effective error'
    ]

    for line in lines:
        lineLower = line.lower()

        for errorString in errorStrings:
            if errorString not in lineLower:
                continue

            wasExcepted = False
            for exceptionString in exceptionStrings:
                if exceptionString in lineLower:
                    wasExcepted = True
                    break
            if wasExcepted:
                continue

            errorLines.append(line)

    return errorLines


def _test_valid_args(argsList):
    for args in argsList:
        retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
            args)
        _assert_valid_dcgmi_results(args, retValue, stdout_lines, stderr_lines)


def _test_invalid_args(argsList):
    for args in argsList:
        retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=True)
        _assert_invalid_dcgmi_results(
            args, retValue, stdout_lines, stderr_lines)


def _assert_valid_dcgmi_help_results(
        args, retValue, stdout_lines, stderr_lines):
    if (len(stdout_lines) == 0) and (len(stderr_lines) > 0):
        logger.error('stderr: "%s"' % (stderr_lines))
    assert (len(stdout_lines) >
            0), 'No output detected for args "%s"' % ' '.join(args[1:])

    if retValue != c_ubyte(dcgm_structs.DCGM_ST_OK).value:
        logger.error('Valid test - Function returned error code: %s . Args used: "%s"' %
                     (retValue, ' '.join(args[1:])))
        logger.error('Stdout:')
        for line in stdout_lines:
            logger.error('\t' + line)
        logger.error('Stderr:')
        for line in stderr_lines:
            logger.error('\t' + line)
        assert False, "See errors above."

    # expected lines in help output -
    combined_output = ' '.join(stdout_lines + stderr_lines).lower()
    required_elements = [
        "usage:",
        "-h",
        "--help",
    ]

    if len(args) > 0:
        subsystem_name = args[0].lower()
        required_elements.append(subsystem_name)

    # Validate each required element
    missing_elements = []
    for element in required_elements:
        if element not in combined_output:
            missing_elements.append(element)

    assert len(
        missing_elements) == 0, f"Help output missing required elements: {missing_elements}. Full output:\n{combined_output}"
    logger.info(
        f"Successfully validated dcgmi help output contains all "
        f"required elements for args: {' '.join(args)}")

# NO HARDWARE


@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine(20)
# Injecting compute instances only works with live ampere or injected GPUs
@test_utils.run_with_injection_gpus(2)
@test_utils.run_with_injection_gpu_instances(2)
@test_utils.run_with_injection_gpu_compute_instances(2)
def test_dcgmi_group(handle, gpuIds, instanceIds, ciIds):
    """
    Test DCGMI group
    """

    DCGM_ALL_GPUS = dcgm_structs.DCGM_GROUP_ALL_GPUS

    groupId = str(test_utils.create_dcgmi_group())

    try:
        # keep args in this order. Changing it may break the test
        _test_valid_args([
            ["group", "-l", ""],                            # list groups
            # get info on created group
            ["group", "-g", groupId, "-i"],
            ["group", "-g", groupId, "-a", str(gpuIds[0])],  # add gpu to group
            # remove that gpu from the group
            ["group", "-g", groupId, "-r", str(gpuIds[0])],
            ["group", "-g", groupId, "-a", "instance:" +
             str(instanceIds[0])],  # add instance to group
            ["group", "-g", groupId, "-r", "instance:" +
             str(instanceIds[0])],  # remove instance from group
            ["group", "-g", groupId, "-a", "ci:" +
             str(ciIds[0])],  # add CI to group
            ["group", "-g", groupId, "-r", "ci:" +
             str(ciIds[0])],  # remove CI from group
            # add gpu to group with gpu tag
            ["group", "-g", groupId, "-a", "gpu:" + str(gpuIds[0])],
            # remove that gpu from the group with gpu tag
            ["group", "-g", groupId, "-r", "gpu:" + str(gpuIds[0])],
            # add instance to group with instance tag
            ["group", "-g", groupId, "-a", "instance:" + str(instanceIds[0])],
            # remove instance from the group with instance tag
            ["group", "-g", groupId, "-r", "instance:" + str(instanceIds[0])],
            # add CI to group with compute instance tag
            ["group", "-g", groupId, "-a", "ci:" + str(instanceIds[0])],
            # remove CI from the group with compute instace tag
            ["group", "-g", groupId, "-r", "ci:" + str(instanceIds[0])],
            # Testing Cuda/MIG formats for entity ids.
            # Fake GPUs have GPU-00000000-0000-0000-0000-000000000000 UUID
            # add a GPU to the group
            ["group", "-g", groupId, "-a", "00000000-0000-0000-0000-000000000000"],
            # remove the GPU from the group
            ["group", "-g", groupId, "-r", "00000000-0000-0000-0000-000000000000"],
            # add a GPU to the group
            ["group", "-g", groupId, "-a", "GPU-00000000-0000-0000-0000-000000000000"],
            # remove the GPU from the group
            ["group", "-g", groupId, "-r", "GPU-00000000-0000-0000-0000-000000000000"],
            # add a GPU to the group
            ["group", "-g", groupId, "-a",
             "MIG-GPU-00000000-0000-0000-0000-000000000000"],
            # remove the GPU from the group
            ["group", "-g", groupId, "-r",
             "MIG-GPU-00000000-0000-0000-0000-000000000000"],
            # add a GPU Instance to the group
            ["group", "-g", groupId, "-a",
             "GPU-00000000-0000-0000-0000-000000000000/0"],
            # remove the GPU Instance from the group
            ["group", "-g", groupId, "-r",
             "GPU-00000000-0000-0000-0000-000000000000/0"],
            ["group", "-g", groupId, "-a", "GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (0, 0)],  # add a CI to the group
            ["group", "-g", groupId, "-r", "GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (0, 0)],  # remove the CI from the group
            ["group", "-g", groupId, "-a", "GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (1, 0)],  # add another CI to the group
            ["group", "-g", groupId, "-r", "GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (1, 0)],  # remove the CI from the group
            ["group", "-g", groupId, "-a", "MIG-GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (0, 0)],  # add a CI to the group
            ["group", "-g", groupId, "-r", "MIG-GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (0, 0)],  # remove the CI from the group
            ["group", "-g", groupId, "-a", "MIG-GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (1, 0)],  # add another CI to the group
            ["group", "-g", groupId, "-r", "MIG-GPU-00000000-0000-0000-0000-000000000000/%d/%d" %
             (1, 0)],  # remove the CI from the group
            # add all CIs for InstanceId_0
            ["group", "-g", groupId, "-a",
             "MIG-GPU-00000000-0000-0000-0000-000000000000/0/*"],
            ["group", "-g", groupId, "-r",
             "MIG-GPU-00000000-0000-0000-0000-000000000000/0/0"],  # remove CI_0
            # This one disabled as the run_with_injection_gpu_compute_instances decorator does not inject hierarchy for now.
            # ["group", "-g", groupId, "-r", "MIG-GPU-00000000-0000-0000-0000-000000000000/0/1"],  # remove CI_1
            # add all CI_0 for Instances 0 and 1
            ["group", "-g", groupId, "-a",
             "MIG-GPU-00000000-0000-0000-0000-000000000000/*/0"],
            # remove CI_0 for Instance 0
            ["group", "-g", groupId, "-r",
             "MIG-GPU-00000000-0000-0000-0000-000000000000/0/0"],
            # remove CI_0 for Instance 1
            ["group", "-g", groupId, "-r",
             "MIG-GPU-00000000-0000-0000-0000-000000000000/1/0"],
            ["group", "-g", groupId, "-a", "*"],  # add all GPUs
            ["group", "-g", groupId, "-r", "*"],  # remove all GPUs
            ["group", "-g", groupId, "-a", "*/*"],  # add all GPU instances
            ["group", "-g", groupId, "-r", "*/*"],  # remove all GPU instances
            ["group", "-g", groupId, "-a", "*/*/*"],  # add all CIs
            ["group", "-g", groupId, "-r", "*/*/*"],  # remove all CIs
            ["group", "-g", groupId, "-a", "*,*/*/*"],  # add all GPUs and CIs
            ["group", "-g", groupId, "-r", "*,*/*/*"],  # remove all GPUs and CIs
            ["group", "-d", groupId, ],                     # delete the group
            # Default group can be fetched by ID as long as group IDs start at 0
            ["group", "-g", "0", "-i"],
        ])

        nonExistentGroupId = str(int(groupId) + 10)
        groupId = str(test_utils.create_dcgmi_group())

        # keep args in this order. Changing it may break the test
        _test_invalid_args([
            # Can't create a group called --default
            ["group", "-c", "--default"],
            # Can't create a group called --add
            ["group", "-c", "--add"],
            # Can't create a group called -a
            ["group", "-c", "-a"],
            # Can't add to a group that doesn't exist
            ["group", "-g", nonExistentGroupId, "-a", str(gpuIds[0])],
            # Can't add a GPU that doesn't exist
            ["group", "-g", groupId, "-a", "129"],
            # Can't remove a GPU that doesn't exist
            ["group", "-g", groupId, "-r", "129"],
            # Can't add an instance that doesn't exist
            ["group", "-g", groupId, "-a", "instance:2000"],
            # Can't remove an instance that doesn't exist
            ["group", "-g", groupId, "-r", "instance:2000"],
            # Can't add a CI that doesn't exist
            ["group", "-g", groupId, "-a", "ci:2000"],
            # Can't remove a CI that doesn't exist
            ["group", "-g", groupId, "-r", "ci:2000"],
            # Can't remove from a group that does't exist
            ["group", "-g", nonExistentGroupId, "-r", str(gpuIds[0])],
            # Can't remove from the default group (ID 0)
            ["group", "-g", "0", "-r", "0"],
            # Can't remove from the default group w/ handle
            ["group", "-g", str(DCGM_ALL_GPUS), "-r", str(gpuIds[0])],
            # Can't delete the default group (ID 0)
            ["group", "-d", "0"],
            # Can't delete the default group w/ handle
            ["group", "-d", str(DCGM_ALL_GPUS)],
            # Can't delete a group that doesnt exist
            ["group", "-d", nonExistentGroupId],
            # add a GPU to the group
            ["group", "-g", groupId, "-a", "11111111-1111-1111-1111-111111111111"],
            # remove the GPU from the group
            ["group", "-g", groupId, "-r", "11111111-1111-1111-1111-111111111111"],
            # add a GPU to the group
            ["group", "-g", groupId, "-a", "GPU-11111111-1111-1111-1111-111111111111"],
            # remove the GPU from the group
            ["group", "-g", groupId, "-r", "GPU-11111111-1111-1111-1111-111111111111"],
            # add a GPU to the group
            ["group", "-g", groupId, "-a",
             "MIG-GPU-11111111-1111-1111-1111-111111111111"],
            # remove the GPU from the group
            ["group", "-g", groupId, "-r",
             "MIG-GPU-11111111-1111-1111-1111-111111111111"],
            # Can't add an instance that doesn't exits
            ["group", "-g", groupId, "-a", "%d/%d" % (129, instanceIds[0])],
            # Can't remove an instance that doesn't exist
            ["group", "-g", groupId, "-r", "%d/%d" % (129, instanceIds[0])],
            # Can't add a CI that doesn't exist
            ["group", "-g", groupId, "-a", "%d/%d/%d" %
             (129, instanceIds[0], ciIds[0])],
            # Can't remove a CI that doesn't exist
            ["group", "-g", groupId, "-r", "%d/%d/%d" %
             (129, instanceIds[0], ciIds[0])],
        ])
    finally:
        test_utils.delete_dcgmi_group(int(groupId))


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_with_live_cpus()
def test_dcgmi_cpu_group(handle, gpuIds, cpuIds):
    gpuStr = ''
    cpuStr = ''
    for gpuId in gpuIds:
        if gpuStr == '':
            gpuStr = str(gpuId)
        else:
            gpuStr = gpuStr + ",%s" % str(gpuId)

    for cpuId in cpuIds:
        if cpuStr == '':
            cpuStr = "cpu:%s" % str(cpuId)
        else:
            cpuStr = cpuStr + ",cpu:%s" % str(cpuId)
    entityStr = "%s,%s" % (gpuStr, cpuStr)
    createGroupArgs = ["group", "-c", "cpu_test_group", "-a", entityStr]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        createGroupArgs, validate=True)
    _assert_valid_dcgmi_results(
        createGroupArgs, retValue, stdout_lines, stderr_lines)

    try:
        groupId = int(stdout_lines[0].strip().split()[-1])
    except (IndexError, ValueError) as e:
        raise AssertionError(
            f"Failed to parse group ID from dcgmi output (exit code {retValue}, stderr: {stderr_lines}): {stdout_lines}") from e

    test_utils.delete_dcgmi_group(groupId)


# NO HARDWARE

@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_with_injection_nvswitches(2)
def test_dcgmi_group_nvswitch(handle, switchIds):

    groupId = str(test_utils.create_dcgmi_group(
        groupType=dcgm_structs.DCGM_GROUP_DEFAULT_NVSWITCHES))

    try:
        # keep args in this order. Changing it may break the test
        _test_valid_args([
            # get info on created group
            ["group", "-g", groupId, "-i"],
            ["group", "-g", groupId, "-r", "nvswitch:%s" %
             str(switchIds[0])],  # remove a switch from the group
            ["group", "-g", groupId, "-a", "nvswitch:%s" %
             str(switchIds[0])],  # add a switch to group
            ["group", "-g", groupId, "-r", "nvswitch:%s" %
             str(switchIds[1])],  # remove a 2nd switch from the group
            ["group", "-g", groupId, "-a", "nvswitch:%s" %
             str(switchIds[1])],  # add a 2nd switch to group
            ["group", "-g", groupId, "-r", "nvswitch:%s,nvswitch:%s" %
             # remove both switches at once
             (str(switchIds[0]), str(switchIds[1]))],
            ["group", "-g", groupId, "-a", "nvswitch:%s,nvswitch:%s" %
             # add both switches at once
             (str(switchIds[0]), str(switchIds[1]))],
        ])

        nonExistantGroupId = str(int(groupId) + 10)

        # keep args in this order. Changing it may break the test
        _test_invalid_args([
            # remove a switch from an invalid entityGroupId
            ["group", "-g", groupId, "-r", "taco:%s" % str(switchIds[0])],
            # add a switch to an invalid entityGroupId
            ["group", "-g", groupId, "-a", "taco:%s" % str(switchIds[0])],
        ])
    finally:
        test_utils.delete_dcgmi_group(int(groupId))


def helper_dcgmi_config(handle, gpuIds):
    """
    Test DCGMI config
    """
    assert len(gpuIds) > 0, "Failed to get devices from the node"

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    # Getting GPU power limits
    for gpuId in gpuIds:
        gpuAttrib = dcgmSystem.discovery.GetGpuAttributes(gpuId)
        dft_pwr = str(gpuAttrib.powerLimits.defaultPowerLimit)
        max_pwr = str(gpuAttrib.powerLimits.maxPowerLimit)

    groupId = str(test_utils.create_dcgmi_group())

    try:
        # Keep args in order in all dcgmi command sequence arrays below.

        # This is the list of dcgmi command arguments that are valid as root
        # and non-root, and effect setup for additional tests. We use a list in
        # case we want to add more than one.
        setupArgsTestList = [
            # add gpu to group
            ["group", "-g", groupId, "-a", str(gpuIds[0])],
        ]

        _test_valid_args(setupArgsTestList)

        # This is the list of dcgmi command arguments that are valid as root,
        # and invalid as non-root.
        validArgsTestList = [
            # get default group configuration
            ["config", "--get", "-g", groupId],
            # get default group configuration by ID. This will work as long as
            # group IDs start at 0
            ["config", "--get", "-g", "0"],
            ["config", "-g", groupId, "--set", "-P",
             dft_pwr],     # set default power limit
            ["config", "-g", groupId, "--set", "-P",
             max_pwr],     # set max power limit
            # get verbose default group configuration
            ["config", "--get", "-g", groupId, "--verbose"],
            # enforce default group configuration
            ["config", "--enforce", "-g", groupId],
            # enforce group configuration on default group by ID
            ["config", "--enforce", "-g", "0"]
        ]

        # Setting the compute mode is only supported when MIG mode is not
        # enabled.
        if not test_utils.is_mig_mode_enabled():
            # set group configuration on default group by ID
            validArgsTestList.append(["config", "--set", "-c", "0", "-g", "0"])

        # Injection-backed config management does not access real hardware and
        # is also supported when the host engine is running as non-root.
        if utils.is_root() or os.getenv(test_utils.INJECTION_MODE_VAR) is not None:
            _test_valid_args(validArgsTestList)
        else:
            _test_invalid_args(validArgsTestList)

        # This is the list of invalid dcgmi command arguments.
        _test_invalid_args([
            # Can't get config of group that doesn't exist
            ["config", "--get", "-g", "9999"],
            # Can't get config of group that doesn't exist
            ["config", "--get", "-g", "9999", "--verbose"],
            # Can't set group configuration to nothing
            ["config", "--set", ""],
            # Can't set an invalid compute mode
            ["config", "--set", "-c", "5"],
            # Can't enforce a configuration of group that doesn't exist
            ["config", "--enforce", "-g", "9999"]
        ])
    finally:
        test_utils.delete_dcgmi_group(int(groupId))


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_config(handle, gpuIds):
    helper_dcgmi_config(handle, gpuIds)


# NO HARDWARE

@test_utils.run_with_standalone_host_engine(20)
# Use injected GPUs for policy so this doesn't fail on GeForce and Quadro
@test_utils.run_with_injection_gpus()
def test_dcgmi_policy(handle, gpuIds):
    """
     Test DCGMI policy
    """
    dcgmHandle = pydcgm.DcgmHandle(handle)
    dcgmSystem = dcgmHandle.GetSystem()
    groupObj = dcgmSystem.GetGroupWithGpuIds("testgroup", gpuIds)
    groupIdStr = str(groupObj.GetId().value)

    DCGM_ALL_GPUS = dcgm_structs.DCGM_GROUP_ALL_GPUS

    # dcgmSystem.GetGroupWithGpuIds will have the group auto delete
    # after the test runs.

    # keep args in this order. Changing it may break the test
    _test_valid_args([
        # get default group policy
        ["policy", "--get", "", "-g", groupIdStr],
        # get default group policy by ID. this will fail if groupIds ever start
        # from > 0
        ["policy", "--get", "-g", "0"],
        # get verbose default group policy
        ["policy", "--get", "--verbose", "-g", groupIdStr],
        ["policy", "--set", "0,0", "-p", "-e", "-g",
         groupIdStr],  # set default group policy
        ["policy", "--set", "1,2", "-p", "-e", "-g",
         groupIdStr],  # set default group policy
        # set monitoring of xid errors
        ["policy", "--set", "1,0", "-x", "-g", groupIdStr],
        # set monitoring of xid errors and nvlink errors
        ["policy", "--set", "1,0", "-x", "-n", "-g", groupIdStr],
        # ["policy", "--reg", ""]                                   # register default group policy (causes timeout)
    ])

    # keep args in this order. Changing it may break the test
    _test_invalid_args([
        # Can't get policy of group that doesn't exist
        ["policy", "--get", "-g", "1000"],
        # Can't get policy of group that doesn't exist
        ["policy", "--get", "-g", "1000", "--verbose"],
        # Can't set group policy w/ no action/validaion
        ["policy", "--set", "-p"],
        # Can't set group policy w/ no watches
        ["policy", "--set", "0,0"],
        # Can't set group policy on group that doesn't exist
        ["policy", "--set", "0,0", "-p", "-g", "1000"],
        # Can't register a policy of group that doesn't exist
        ["policy", "--reg", "-g", "1000"]
    ])


def helper_dcgmi_health(handle, gpuIds):
    """
      Test DCGMI Health
    """

    # keep args in this order. Changing it may break the test
    _test_valid_args([
        ["health", "--fetch", ""],                  # get default group health
        ["health", "--set", "pmit"],                # set group health
        # clear group health watches
        ["health", "--clear", ""]
    ])

    # Create group for testing
    groupId = str(test_utils.create_dcgmi_group())
    nonExistantGroupId = str(int(groupId) + 10)

    try:
        # keep args in this order. Changing it may break the test
        _test_invalid_args([
            # Can't get health of group that doesn't exist
            ["health", "--fetch", "-g", nonExistantGroupId],
            # Can't get health of group that doesn't exist
            ["health", "--set", "a", "-g", nonExistantGroupId],
            # Can't set health of group with multiple of same tag
            ["health", "--set", "pp"],
            # Can't set health to all plus another tag
            ["health", "--get", "ap"],
            # Can't set group health w/ no arguments
            ["health", "--set", ""],
            # Can't check health of group that doesn't exist
            ["health", "--check", "-g", nonExistantGroupId],
            # Can't check health of group that has no watches enabled
            ["health", "--check", "-g", groupId]
        ])
    finally:
        test_utils.delete_dcgmi_group(int(groupId))


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgmi_health(handle, gpuIds):
    helper_dcgmi_health(handle, gpuIds)


def helper_dcgmi_discovery(handle, gpuIds):
    """
    Test DCGMI discovery
    """
    # keep args in this order. Changing it may break the test
    _test_valid_args([
        ["discovery", "--list", ""],                   # list gpus
        ["discovery", "-l"],                           # list gpus (short form)
        # list all gpus with status
        ["discovery", "-l", "-a"],
        # list all gpus with status (long form)
        ["discovery", "-l", "--all"],
        # list all gpus with status (mixed form)
        ["discovery", "--list", "-a"],
        # list all gpus with status (both long form)
        ["discovery", "--list", "--all"],
        ["discovery", "--info", "aptc"],               # check group info
        # checl group info verbose
        ["discovery", "--info", "aptc", "--verbose"]
    ])

    # keep args in this order. Changing it may break the test
    _test_invalid_args([
        # Cant check info on group that doesn't exist
        ["discovery", "--info", "a", "-g", "2"],
        # Cant check info on gpu that doesn't exist
        ["discovery", "--info", "a", "--gpuid", "123"]
    ])


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgmi_discovery(handle, gpuIds):
    helper_dcgmi_discovery(handle, gpuIds)


@test_utils.run_only_on_numa_systems()
@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_with_live_cpus()
def test_dcgmi_discovery_cpus(handle, gpuIds, cpuIds):
    """
    Test DCGMI discovery
    """
    # keep args in this order. Changing it may break the test
    _test_valid_args([
        ["discovery", "--list", ""],
        # check cpu can be specified
        ["discovery", "--info", "a", "--cpuid", "0"]
    ])


def helper_dcgmi_discovery_can_list_cx(numCxCards):
    expectedStr = f"{numCxCards} ConnectX found."
    _, stdoutLines, _ = test_utils.run_dcgmi_command(
        ["discovery", "--list"], validate=True)
    found = False
    for line in stdoutLines:
        if expectedStr in line:
            found = True
            break
    assert found, f"Cannot find expected output: [{expectedStr}]"


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_cx()
def test_dcgmi_discovery_can_list_cx_live(handle, cxIds):
    helper_dcgmi_discovery_can_list_cx(len(cxIds))


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_cx.yaml")
@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_with_nvsdm_mocked_cx()
def test_dcgmi_discovery_can_list_cx_mocked(handle, cxIds):
    helper_dcgmi_discovery_can_list_cx(len(cxIds))


def get_nvidia_cpu_count():
    try:
        with open("/sys/devices/soc0/soc_id") as f:
            socId = f.read()
    except BaseException:
        return 0

    if not socId.startswith("jep106:036b:"):
        return 0

    coreSiblingsSet = set()
    coreSiblingsPaths = glob.iglob(
        "/sys/devices/system/cpu/cpu*/topology/core_siblings")
    for coreSiblingsPath in coreSiblingsPaths:
        try:
            with open(coreSiblingsPath) as f:
                coreSiblings = f.read()
                coreSiblingsSet.add(coreSiblings)
        except BaseException:
            return 0

    return len(coreSiblingsSet)


@test_utils.run_with_persistence_mode_on()
@test_utils.run_with_standalone_host_engine(320)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_diag(handle, gpuIds):
    """
    Test DCGMI diagnostics
    """
    allGpusCsv = ",".join(map(str, gpuIds))
    # keep args in this order. Changing it may break the test

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    createdGroup = dcgmSystem.GetGroupWithGpuIds("capoo_as_group_name", gpuIds)
    createdGroupId = createdGroup.GetId().value
    gpu0Info = dcgmSystem.discovery.GetGpuAttributes(gpuIds[0])
    nvidiaCpuCount = get_nvidia_cpu_count()

    pciTestParameters = "pcie.h2d_d2h_single_unpinned.min_pci_width=1"
    pciTestParameters += ";pcie.h2d_d2h_single_pinned.min_pci_width=1"
    # Need to skip checks for down NvLinks or QA will file bugs
    if test_utils.are_any_nvlinks_down:
        pciTestParameters += ";pcie.test_nvlink_status=false"

    pciTestCmdLineArgs = ["diag", "--run", "pcie",
                          "-p", pciTestParameters, "-i", str(gpuIds[0])]

    # dcgmSystem.GetGroupWithGpuIds groups will auto-delete at the end
    # of the test.

    validArgsTestList = [
        # run diagnostic other settings currently run for too long
        ["diag", "--run", "1", "-i", allGpusCsv],
        # Test that we can pass a long log filename
        ["diag", "--run", "1", "-i",
            str(gpuIds[0]), "--log-filename", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.txt"],
        # verifies that --throttle-mask with SW_THERMAL reason to be ignored
        ["diag", "--run", "1", "-i", allGpusCsv,
         "--throttle-mask", "SW_THERMAL"],
        # verifies that --throttle-mask with HW_POWER_BRAKE reason to be
        # ignored
        ["diag", "--run", "1", "-i", allGpusCsv, "--throttle-mask",
         "SW_THERMAL,HW_THERMAL,HW_SLOWDOWN"],
        # verifies that --clocksevent-mask with HW_POWER_BRAKE reason to be
        # ignored
        ["diag", "--run", "1", "-i", allGpusCsv, "--clocksevent-mask",
         "HW_SLOWDOWN,SW_THERMAL,HW_POWER_BRAKE"],
        # verifies that --clocksevent-mask with ALL reasons to be ignored
        ["diag", "--run", "1", "-i", allGpusCsv, "--clocksevent-mask", "232"],

        # verifies --gpuList option accepts and validates list of GPUs passed
        # in
        ["diag", "--run", "1", "--gpuList",
         ",".join(str(x) for x in gpuIds)],
        # verifies --entity-id option accepts GPU UUID
        ["diag", "--run", "1", "--entity-id", gpu0Info.identifiers.uuid],
        # verifies --group can work
        ["diag", "--run", "1", "-g", str(createdGroupId)],
        # This is a valid global parameter
        ["diag", "--run", "1", "-i", allGpusCsv, "-p", "generic_mode=true"],
        # verifies that --enable-heartbeat works
        ["diag", "--run", "1", "-i", allGpusCsv, "--enable-heartbeat"],
        pciTestCmdLineArgs,
    ]

    # Far-off group id that no test creates
    nonExistentGroupId = str(2**32 - 2)

    # keep args in this order. Changing it may break the test
    invalidArgsTestList = [
        # Can't run on group that doesn't exist
        ["diag", "--run", "1", "-g", nonExistentGroupId],
        # Can't run a non-existent test name
        ["diag", "--run", "\"roshar stress\""],
        # Can't run an existing test but not for CPU
        ["diag", "--run", "\"pcie\"", "--entity-id", "cpu:0"],
        ["diag", "--run", "3", "--parameters", "dianarstic.test_duration=40"],
        ["diag", "--run", "1", "-i", allGpusCsv, "--parameters", "diagnostic.test_duration=30",
         "--fail-early 10"],  # verifies --fail-early does not accept parameters
        # Make sure -i is a comma-separated list of integers
        ["diag", "--run", "1", "-i", "0-1-2-3-4"],
        # verifies --plugin-path no longer works (removed)
        ["diag", "--run", "1", "-i", allGpusCsv,
         "--plugin-path", "./apps/nvvs/plugins"],
        # We cannot run negative iterations
        ["diag", "--run", "1", "--iterations", r"\-1"],
        # Test --entity-id with invalid GPU UUID
        ["diag", "--run", "1", "--entity-id",
         "GPU-00000000-0000-0000-0000-000000000000"],
        # Test --entity-id with duplicated CPU entities
        ["diag", "--run", "1", "--entity-id", "cpu:0,cpu:0"],
        # Test --expectedNumEntities option with invalid num gpus
        ["diag", "--run", "1", "--expectedNumEntities", "gpu:{0"],
        # Make sure we fail with an invalid global parameter
        ["diag", "--run", "1", "-p", "funMode=true"],
    ]

    if nvidiaCpuCount != 0:
        entityIdArg = f"gpu:{str(gpuIds[0])}"
        for cpuId in range(nvidiaCpuCount):
            entityIdArg += f",cpu:{cpuId}"
        # Test --entity-id with GPU and CPU entity
        # Since Grace EUD lacks an option to exclude the CPU in testing scenarios,
        # it becomes necessary to enumerate and indicate all processors within the system to initiating test.
        # Skip testing this case if we fail to find out the number of physical
        # CPUs.
        validArgsTestList.append(
            ["diag", "--run", "1", "--entity-id", f"{entityIdArg}"])

        # Test --entity-id with non-existed CPU entity
        # The presence of a CPU is only verified within Nvidia environment.
        invalidArgsTestList.append(
            ["diag", "--run", "1", "--entity-id", "cpu:5566"])
    else:
        # Test --entity-id with non Nvidia CPU entity
        invalidArgsTestList.append(
            ["diag", "--run", "1", "--entity-id", "cpu:0"])

    # for_all_same_sku_gpus() protected us from running on heterogeneous GPUs in a single diag run.
    # We can detect that this decorator is in effect by comparing the gpuIds we're running against vs all of the gpuIds in the system
    # Don't test the --entity-id * if it will just return
    # DCGM_ST_GROUP_INCOMPATIBLE

    allGpusInSystem = dcgmSystem.discovery.GetAllGpuIds()

    homogeneousSystemTestList = [
        # verifies --entity-id option accepts all GPUs via wildcard
        ["diag", "--run", "1", "--entity-id", "*"],
        # verifies --expectedNumEntities works when all GPUs are present
        ["diag", "--run", "1", "--expectedNumEntities", f"gpu:{len(gpuIds)}"],
        # verifies --expectedNumEntities works with the DCGM_GROUP_ALL_GPUS
        # groupId
        ["diag", "--run", "1", "-g",
            str(dcgm_structs.DCGM_GROUP_ALL_GPUS), "--expectedNumEntities", f"gpu:{len(gpuIds)}"],
        # verifies --expectedNumEntities with value 0 is ignored and does not
        # error
        ["diag", "--run", "1", "--expectedNumEntities", f"gpu:0"],
    ]

    if len(allGpusInSystem) == len(gpuIds):
        validArgsTestList.extend(homogeneousSystemTestList)
    else:
        invalidArgsTestList.extend(homogeneousSystemTestList)

    _test_valid_args(validArgsTestList)
    _test_invalid_args(invalidArgsTestList)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_persistence_mode_on()
@test_utils.run_with_injection_nvml_using_specific_sku('A100x4-and-DGX.yaml')
@test_utils.run_with_standalone_host_engine(320)
@test_utils.run_with_nvml_injected_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_diag_invalid_test_specified(handle, gpuIds):

    def verifyCliOutput(testNames):
        testNames = ','.join(testNames)
        cliArgs = ['diag', '--run', testNames,
                   '-i', ','.join(map(str, gpuIds))]
        _, stdoutLines, stderrLines = test_utils.run_dcgmi_command(
            cliArgs, validate=True)
        combinedResult = '\n'.join(stdoutLines + stderrLines)
        assert 'Unable to complete diagnostic' in combinedResult
        assert 'Error: requested test(s)' in combinedResult and 'were not found' in combinedResult
        for testName in testNames.split(','):
            assert testName in combinedResult, f'{testName} not found in {combinedResult}'

    def verifyJsonOutput(testNames):
        testNames = ','.join(testNames)
        jsonArgs = ['diag', '--run', testNames, '-j',
                    '-v', '-i', ','.join(map(str, gpuIds))]
        _, stdoutLines, stderrLines = test_utils.run_dcgmi_command(
            jsonArgs, validate=True)
        combinedResult = '\n'.join(stdoutLines + stderrLines)
        jsondata = json.loads(combinedResult)
        assert 'DCGM Diagnostic' in jsondata
        assert 'runtime_error' in jsondata['DCGM Diagnostic']
        runtimeError = jsondata['DCGM Diagnostic']['runtime_error']
        assert 'Unable to complete diagnostic' in runtimeError
        assert 'Error: requested test(s)' in runtimeError and 'were not found' in runtimeError
        for testName in testNames.split(','):
            assert testName in runtimeError, f'{testName} not found in {runtimeError}'

    verifyCliOutput(['roshar_stress'])
    verifyCliOutput(['roshar_stress', 'targeted_moash'])

    verifyJsonOutput(['capoo_power'])
    verifyJsonOutput(['capoo_power', 'dogdog_stress'])


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('A100x4-and-DGX.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_diag_on_heterogeneous_env(handle, gpuIds):
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    allGpusInSystem = dcgmSystem.discovery.GetAllGpuIds()

    # for_all_same_sku_gpus() protected us from running on heterogeneous GPUs
    # in a single diag run.
    validArgsTestList = [
        ["diag", "--run", "1", "--gpuList", ",".join(str(x) for x in gpuIds)],
        ["diag", "--run", "1", "--entity-id",
            ",".join(str(x) for x in gpuIds)],
    ]
    for args in validArgsTestList:
        _, stdoutLines, stderrLines = test_utils.run_dcgmi_command(
            args, validate=True)
        allOutput = (' '.join(stdoutLines + stderrLines)).lower()
        hasError = "error" in allOutput
        hasHomogeneous = "homogeneous" in allOutput
        assert (
            not hasError or not hasHomogeneous), "Should work in homogeneous group of GPUs."

    invalidArgsTestList = [
        ["diag", "--run", "1", "--gpuList",
            ",".join(str(x) for x in allGpusInSystem)],
        ["diag", "--run", "1", "--entity-id",
            ",".join(str(x) for x in allGpusInSystem)],
        ["diag", "--run", "1", "--entity-id", "*"],
        ["diag", "--run", "1"],
    ]
    for args in invalidArgsTestList:
        _, stdoutLines, stderrLines = test_utils.run_dcgmi_command(
            args, validate=True)
        # expected allOutput: error: diagnostic can only be performed on a
        # homogeneous group of gpus.
        allOutput = (' '.join(stdoutLines + stderrLines)).lower()
        hasError = "error" in allOutput
        hasHomogeneous = "homogeneous" in allOutput
        assert (
            hasError and hasHomogeneous), "Should not work in heterogeneous group of GPUs."


@test_utils.run_with_persistence_mode_on()
@test_utils.run_with_standalone_host_engine(320)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_multiple_iterations(handle, gpuIds):
    allGpusCsv = ",".join(map(str, gpuIds))
    args = ["diag", "-r", "1", "-j", "-i", allGpusCsv, "--iterations", "3"]
    retValue, stdout_lines, _ = test_utils.run_dcgmi_command(
        args, validate=True)

    assert retValue == 0, "Expected successful execution, but got %d" % retValue
    rawtext = ""
    for line in stdout_lines:
        rawtext = rawtext + line + "\n"

    try:
        jsondict = json.loads(rawtext)
        overallResult = jsondict["Overall Result"]
        assert overallResult is not None, "Didn't find a populated value for the overall result!"
        iterationArray = jsondict["iterations"]
        for i in range(0, 2):
            assert iterationArray[i] is not None, "Didn't find a populated result for run %d" % i + 1
    except ValueError as e:
        assert False, ("Couldn't parse json from '%s'" % rawtext)


def helper_dcgmi_stats(handle, gpuIds):
    """
     Test DCGMI Stats
    """
    # keep args in this order. Changing it may break the test
    _test_valid_args([
        ["stats", "--enable"],                  # Enable watches
        # ["stats", "--pid", "100"],                  # check pid
        # ["stats", "--pid", "100", "--verbose"],     # check pid verbose (run test process and enable these if wanted)

        ["stats", "--jstart", "1"],  # start a job with Job ID 1
        ["stats", "--jstop", "1"],  # Stop the job
        ["stats", "--job", "1"],  # Print stats for the job
        ["stats", "--jremove", "1"],  # Remove the job the job
        ["stats", "--jremoveall"],  # Remove all jobs
        ["stats", "--disable"],  # disable watches

        # start another job with Job ID 1. This should work due to jremove above. Also, setup the jstart failure below
        ["stats", "--jstart", "1"],
    ])

    # Create group for testing
    groupId = str(test_utils.create_dcgmi_group())
    nonExistantGroupId = str(int(groupId) + 10)

    try:
        # keep args in this order. Changing it may break the test
        _test_invalid_args([
            # Can't view stats with out watches enabled
            ["stats", "--pid", "100", "-g", groupId],
            # Can't enable watches on group that doesn't exist
            ["stats", "enable", "-g", nonExistantGroupId],
            # Can't disable watches on group that doesn't exist
            ["stats", "disable", "-g", nonExistantGroupId],
            # Cant start the job with a job ID which is being used
            ["stats", "--jstart", "1"],
            # Stop an invalid job id
            ["stats", "--jstop", "3"],
            # Remove an invalid job id
            ["stats", "--jremove", "3"],
            # Get stats for an invalid job id
            ["stats", "--job", "3"]
        ])
    finally:
        test_utils.delete_dcgmi_group(int(groupId))


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_as_root()
def test_dcgmi_stats(handle, gpuIds):
    helper_dcgmi_stats(handle, gpuIds)


# NO HARDWARE

@test_utils.run_with_standalone_host_engine(
    20, f"127.0.0.1:{DCGM_ALT_PORT_A}", ["--port", str(DCGM_ALT_PORT_A)])
def test_dcgmi_port(handle):
    """
    Test DCGMI port - does dcgmi group testing using an alternate port
    """

    # keep args in this order. Changing it may break the test
    _test_valid_args([
        # list groups
        ["group", "--host", f"localhost:{DCGM_ALT_PORT_A}", "-l", ""],
    ])

    # keep args in this order. Changing it may break the test
    _test_invalid_args([
        # Can't create a group called --default
        ["group", "--host", f"localhost:{DCGM_ALT_PORT_A}", "-c", "--default"],
    ])


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine()
@test_utils.run_only_with_nvml()
def test_dcgmi_field_groups(handle):
    """
    Test DCGMI field groups - test the dcgmi commands under "fieldgroup"
    """

    _test_valid_args([
        ["fieldgroup", "-l"],
        # show internal field group
        ["fieldgroup", "-i", "-g", "1"],
        ["fieldgroup", "-c", "my_group", "-f", "1,2,3"],    # Add a field group
    ])

    _test_invalid_args([
        ["fieldgroup", "-c", "my_group", "-f",
            "1,2,3"],      # Add a duplicate group
        ["fieldgroup", "-c", "bad_fieldids", "-f", "999999"],  # Pass bad fieldIds
        # Delete internal group. Bad
        ["introspect", "-d", "-g", "1"],
        # Info for invalid group
        ["introspect", "-i", "-g", "100000"],
    ])


# NO HARDWARE

@test_utils.run_with_standalone_host_engine()
def test_dcgmi_introspect(handle):
    """
    Test DCGMI introspection - test the dcgmi commands under "introspection"
    """

    _test_valid_args([
        ["introspect", "--show", "--hostengine"],           # show hostengine
        ["introspect", "-s", "-H"],                         # short form
    ])

    _test_invalid_args([
        # "show" without "--hostengine" should fail
        ["introspect", "--show"],
    ])


def helper_dcgmi_nvlink(handle, gpuIds):
    """
    Test dcgmi to display nvlink error counts
    """

    # keep args in this order. Changing it may break the test
    _test_valid_args([
        # run the working nvlink command for gpuId[0]
        ["nvlink", "-e", "-g", str(gpuIds[0])],
        # Link status should work without parameters
        ["nvlink", "-s"]
    ])

    _test_invalid_args([
        ["nvlink", "-e"],                         # -e option requires -g option
        # -e and -s are mutually exclusive
        ["nvlink", "-e -s"]
    ])


@test_utils.run_with_standalone_host_engine(320)
@test_utils.run_only_with_live_gpus()
def test_dcgmi_nvlink(handle, gpuIds):
    helper_dcgmi_nvlink(handle, gpuIds)


def _is_nvlink_active(handle, gpu_id, link_index):
    """Return True if the given NVLink is in active state (NVML_NVLINK_STATE_ACTIVE=1)."""
    link_t = dcgm_structs.c_dcgm_link_t()
    link_t.type = dcgm_fields.DCGM_FE_GPU
    link_t.id = gpu_id
    link_t.index = link_index
    entity = dcgm_structs.c_dcgmGroupEntityPair_t()
    entity.entityGroupId = dcgm_fields.DCGM_FE_LINK
    entity.entityId = link_t.raw
    try:
        values = dcgm_agent.dcgmEntitiesGetLatestValues(
            handle, [entity], [dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS],
            dcgm_structs.DCGM_FV_FLAG_LIVE_DATA)
        if not values:
            return False
        val = values[0].value.i64
        return not dcgmvalue.DCGM_INT64_IS_BLANK(val) and val == 1
    except dcgm_structs.DCGMError:
        return False


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_with_minimum_gpu_architecture(dcgm_structs.DCGM_CHIP_ARCH_BLACKWELL)
def test_dcgmi_dmon_gpu_link_per_link(handle, gpuIds):
    """
    Test dcgmi dmon with gpu_link:<gpuId>:<linkIndex> entity format.

    Per-link NVLink COUNT queries require NVLink5+ (Blackwell+).
    The gpu_link format allows querying individual NVLink port statistics.

    Also verifies the entity label is printed as "GPU <gpuId> LINK <linkIndex>"
    and not the raw encoded dcgm_link_t integer.

    Wrong (raw dcgm_link_t integer):
        LINK 1          9943475587
        LINK 257        9944687209
        LINK 1281       9947415957

    Expected (decoded with GPU/link prefix):
        GPU 0 LINK 0        9943475587
        GPU 0 LINK 1        9944687209
        GPU 0 LINK 5        9947415957
    """
    gpuId = gpuIds[0]

    tx_packets = dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL  # 1200
    tx_bytes = dcgm_fields.DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL    # 1201
    rx_packets = dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL  # 1202
    rx_bytes = dcgm_fields.DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL    # 1203
    link_index = 0

    # Verify link is active via DCGM before asserting a numeric value is present.
    # A broken implementation that always returns N/A would otherwise go unnoticed.
    if not _is_nvlink_active(handle, gpuId, link_index):
        test_utils.skip_test(
            f"NVLink5+ link {link_index} on GPU {gpuId} is not active; cannot validate per-link field value")

    # Test basic per-link query and validate output values
    args = ["dmon", "-e", str(tx_packets), "-i",
            f"gpu_link:{gpuId}:{link_index}", "-c", "1"]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=False)
    _assert_valid_dcgmi_results(args, retValue, stdout_lines, stderr_lines)

    assert len(
        stdout_lines) >= 3, f"Expected at least 3 lines (header, units, data), got: {stdout_lines}"
    data_line = stdout_lines[2]
    logger.debug(f"Data line: {data_line}")

    expected_label = f"GPU {gpuId} LINK {link_index}"
    assert data_line.startswith(expected_label), (
        f"Expected entity label '{expected_label}' at start of data line, "
        f"got: '{data_line}'. "
        f"Raw dcgm_link_t integer was likely printed instead of decoded gpuId:linkIndex.")

    # Extract field value — link is confirmed active so a numeric value is required
    parts = data_line.split()
    assert len(
        parts) >= 2, f"Expected entity + value in data line: {data_line}"
    field_value = parts[-1]

    assert field_value.lstrip('-').replace('.', '', 1).isdigit(), \
        f"NVLink5+: Expected numeric value for active link {link_index}, got: {field_value}"
    logger.debug(
        f"NVLink5+ per-link value for link {link_index}: {field_value}")

    # Test other valid gpu_link formats - syntax acceptance
    _test_valid_args([
        # Multiple NVLink COUNT fields
        ["dmon", "-e", f"{tx_packets},{tx_bytes},{rx_packets},{rx_bytes}",
            "-i", f"gpu_link:{gpuId}:0", "-c", "1"],
        # Different link indices
        ["dmon", "-e", str(tx_packets), "-i",
         f"gpu_link:{gpuId}:5", "-c", "1"],
        # Multiple gpu_link entities
        ["dmon", "-e", str(tx_packets), "-i",
            f"gpu_link:{gpuId}:0,gpu_link:{gpuId}:1", "-c", "1"],
        # Range syntax - link index range
        ["dmon", "-e", str(tx_packets), "-i",
         f"gpu_link:{gpuId}:{{0-3}}", "-c", "1"],
        # Range syntax - GPU range {N-N} combined with link index range
        ["dmon", "-e", str(tx_packets), "-i",
            f"gpu_link:{{{gpuId}-{gpuId}}}:{{0-2}}", "-c", "1"],
        # Range syntax mixed with plain scalar
        ["dmon", "-e", str(tx_packets), "-i",
            f"gpu_link:{gpuId}:{{0-1}},gpu_link:{gpuId}:5", "-c", "1"],
    ])


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus(1)
def test_dcgmi_dmon_gpu_link_entity_label_injection(handle, gpuIds):
    """
    Injection-based regression test: dcgmi dmon must print "GPU <gpuId> LINK <linkIndex>"
    not the raw dcgm_link_t integer. Runs without live GPU hardware.
    """
    gpuId = gpuIds[0]
    tx_packets = dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL

    field = dcgm_structs_internal.c_dcgmInjectFieldValue_v1()
    field.version = dcgm_structs_internal.dcgmInjectFieldValue_version1
    field.fieldId = tx_packets
    field.status = 0
    field.fieldType = ord(dcgm_fields.DCGM_FT_INT64)
    field.ts = int((time.time() - 5) * 1000000.0)
    field.value.i64 = 42

    link_t = dcgm_structs.c_dcgm_link_t()
    link_t.type = dcgm_fields.DCGM_FE_GPU
    link_t.id = gpuId

    for link_index in [0, 1, 5]:
        link_t.index = link_index
        dcgm_agent_internal.dcgmInjectEntityFieldValue(
            handle, dcgm_fields.DCGM_FE_LINK, link_t.raw, field)

        args = ["dmon", "-e", str(tx_packets), "-i",
                f"gpu_link:{gpuId}:{link_index}", "-c", "1"]
        retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=False)
        _assert_valid_dcgmi_results(args, retValue, stdout_lines, stderr_lines)

        assert len(stdout_lines) >= 3, \
            f"Expected at least 3 output lines, got: {stdout_lines}"

        logger.debug(f"[link_index={link_index}] Full dmon output:")
        for i, line in enumerate(stdout_lines):
            logger.debug(f"  [{i}] {repr(line)}")

        data_line = stdout_lines[2]
        logger.debug(f"[link_index={link_index}] data_line: {repr(data_line)}")

        expected_label = f"GPU {gpuId} LINK {link_index}"
        logger.debug(
            f"[link_index={link_index}] expected_label: {repr(expected_label)}")
        assert data_line.startswith(expected_label), (
            f"Expected entity label '{expected_label}' at start of data line, "
            f"got: '{data_line}'. "
            f"Raw dcgm_link_t integer was likely printed instead of decoded gpuId:linkIndex.")


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus(1)
def test_dcgmi_dmon_prm_link_boundary_injection(handle, gpuIds):
    gpuId = gpuIds[0]
    field = dcgm_structs_internal.c_dcgmInjectFieldValue_v1()
    field.version = dcgm_structs_internal.dcgmInjectFieldValue_version1
    field.status = 0
    field.fieldType = ord(dcgm_fields.DCGM_FT_INT64)
    field.ts = int((time.time() - 5) * 1000000.0)

    link_t = dcgm_structs.c_dcgm_link_t()
    link_t.type = dcgm_fields.DCGM_FE_GPU
    link_t.id = gpuId

    test_cases = [
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_TOTAL,
         17, 1234, f"gpu_link:{gpuId}:17"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL,
         18, 5678, f"gpu_link:{gpuId}:18"),
    ]

    for field_id, link_index, expected_value, entity_arg in test_cases:
        field.fieldId = field_id
        field.value.i64 = expected_value
        link_t.index = link_index

        dcgm_agent_internal.dcgmInjectEntityFieldValue(
            handle, dcgm_fields.DCGM_FE_LINK, link_t.raw, field)

        if entity_arg is None:
            entity_arg = f"l:{link_t.raw}"

        args = ["dmon", "-e", str(field_id), "-i", entity_arg, "-c", "1"]
        retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=False)
        _assert_valid_dcgmi_results(args, retValue, stdout_lines, stderr_lines)

        assert len(stdout_lines) >= 3, \
            f"Expected at least 3 output lines, got: {stdout_lines}"

        data_line = stdout_lines[2]
        expected_label = f"GPU {gpuId} LINK {link_index}"
        assert data_line.startswith(expected_label), (
            f"Expected entity label '{expected_label}' at start of data line, got: '{data_line}'")

        field_value = data_line.split()[-1]
        assert field_value == str(expected_value), (
            f"Expected field value {expected_value} for {entity_arg}, got {field_value}")


def _run_dcgmi_dmon_gpu_link_value(gpuId, field_id, link_index):
    args = ["dmon", "-i", f"gpu_link:{gpuId}:{link_index}",
            "-e", str(field_id), "-c", "1"]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=False)
    _assert_valid_dcgmi_results(args, retValue, stdout_lines, stderr_lines)

    assert len(stdout_lines) >= 3, \
        f"Expected at least 3 output lines for {args}, got: {stdout_lines}"

    data_line = stdout_lines[2]
    expected_label = f"GPU {gpuId} LINK {link_index}"
    assert data_line.startswith(expected_label), (
        f"Expected entity label '{expected_label}' at start of data line, got: '{data_line}'")

    return data_line.split()[-1]


def _get_gpu_max_supported_link_index(handle, gpuId):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    linkStatus = handleObj.GetSystem().discovery.GetNvLinkLinkStatus()

    for i in range(linkStatus.numGpus):
        entry = linkStatus.gpus[i]
        if entry.entityId != gpuId:
            continue

        max_supported_link = -1
        for link_index in range(dcgm_structs.DCGM_NVLINK_MAX_LINKS_PER_GPU):
            if entry.linkState[link_index] != dcgm_structs.DcgmNvLinkLinkStateNotSupported:
                max_supported_link = link_index

        if max_supported_link < 0:
            test_utils.skip_test(
                f"GPU {gpuId} has no supported NvLink ports in discovery")

        return max_supported_link

    test_utils.skip_test(f"GPU {gpuId} not found in NvLink discovery")


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_with_minimum_gpu_architecture(dcgm_structs.DCGM_CHIP_ARCH_BLACKWELL)
@test_utils.run_only_with_nvml()
@test_utils.run_only_with_live_nvlinks()
def test_dcgmi_dmon_live_prm_api_link_boundary_behavior(handle, gpuIds):
    """
    Live dcgmi dmon coverage for DCGM API PRM port limits.

    Non-IB PRM fields reject entity port DCGM_NVLINK_MAX_LINKS_PER_GPU.
    IB PRM fields reject entity port DCGM_NVLINK_MAX_LINKS_PER_GPU + 1.
    """
    gpuId = gpuIds[0]
    max_link = dcgm_structs.DCGM_NVLINK_MAX_LINKS_PER_GPU

    not_supported_cases = [
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPRM_OPER_RECOVERY, max_link),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL, max_link + 1),
    ]

    for field_id, link_index in not_supported_cases:
        value = _run_dcgmi_dmon_gpu_link_value(gpuId, field_id, link_index)
        assert value == "N/A", (
            f"Expected N/A for API-out-of-range field {field_id} link {link_index}, got {value}")


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_with_minimum_gpu_architecture(dcgm_structs.DCGM_CHIP_ARCH_BLACKWELL)
@test_utils.run_only_with_nvml()
@test_utils.run_only_with_live_nvlinks()
def test_dcgmi_dmon_live_prm_gpu_link_boundary_behavior(handle, gpuIds):
    """
    Live dcgmi dmon coverage at the discovered per-GPU NvLink port count.

    Uses the highest NvLink port index reported by discovery for this GPU.
    Non-IB PRM fields are checked at ports 0 and N; IB PRM fields at 1 and N+1.
    """
    gpuId = gpuIds[0]
    max_supported_link = _get_gpu_max_supported_link_index(handle, gpuId)

    numeric_cases = [
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPRM_OPER_RECOVERY, 0),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPRM_OPER_RECOVERY, max_supported_link),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL, 1),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL,
         max_supported_link + 1),
    ]

    for field_id, link_index in numeric_cases:
        value = _run_dcgmi_dmon_gpu_link_value(gpuId, field_id, link_index)
        assert value.lstrip('-').isdigit(), (
            f"Expected numeric value for field {field_id} link {link_index}, got {value}")

    # On the B200 system used for manual validation, IB link 0 is accepted by
    # the public surface but reports N/A from hardware. Keep this as a smoke
    # check that the query remains reachable without requiring a numeric value.
    _run_dcgmi_dmon_gpu_link_value(
        gpuId, dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL, 0)


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus(1)
@test_utils.run_with_injection_nvswitches(1)
def test_dcgmi_nvlink_show_entity_ids_nvswitch(handle, gpuIds, switchIds):
    """
    Test dcgmi nvlink -s --show-entity-ids formats NvSwitch entity IDs.
    Validates multiline output with proper indentation and port:entityID
    format for switches with many links (256 ports).
    """
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        ["nvlink", "-s", "--show-entity-ids"])

    _assert_valid_dcgmi_results(
        ["nvlink", "-s", "--show-entity-ids"],
        retValue, stdout_lines, stderr_lines)

    output = "\n".join(stdout_lines)

    assert "NvSwitches:" in output, (
        "Expected 'NvSwitches:' section in output")

    in_nvswitch_section = False
    found_continuation = False
    for i, line in enumerate(stdout_lines):
        if "NvSwitches:" in line:
            in_nvswitch_section = True
        elif "Key:" in line:
            in_nvswitch_section = False
        elif in_nvswitch_section and "Link Entities:" in line:
            if i + 1 < len(stdout_lines):
                next_line = stdout_lines[i + 1]
                if next_line.startswith(" " * 19):
                    found_continuation = True
                    break

    assert found_continuation, (
        "Expected multiline formatting in NvSwitches section")

    entity_pattern = re.compile(r'\d+:\d+')
    matches = entity_pattern.findall(output)
    assert len(matches) > 0, (
        "Expected port:entityID format in output")

    logger.debug(f"Found {len(matches)} entity ID pairs in output")


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_dcgmi_nvlink_show_entity_ids(handle, gpuIds):
    """
    Test dcgmi nvlink -s --show-entity-ids formats entity IDs correctly.
    Validates multiline output with proper indentation and port:entityID
    format. Uses NVML injection to provide realistic NvLink topology.
    """
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        ["nvlink", "-s", "--show-entity-ids"])

    _assert_valid_dcgmi_results(
        ["nvlink", "-s", "--show-entity-ids"],
        retValue, stdout_lines, stderr_lines)

    output = "\n".join(stdout_lines)

    assert "Link Entities:" in output, (
        "Expected 'Link Entities:' in output")

    found_continuation = False
    for i, line in enumerate(stdout_lines):
        if "Link Entities:" in line and i + 1 < len(stdout_lines):
            next_line = stdout_lines[i + 1]
            if next_line.startswith(" " * 19):
                found_continuation = True
                break

    assert found_continuation, (
        "Expected multiline formatting with continuation lines")

    entity_pattern = re.compile(r'\d+:\d+')
    matches = entity_pattern.findall(output)
    assert len(matches) > 0, (
        "Expected port:entityID format in output")

    logger.debug(f"Found {len(matches)} entity ID pairs in output")


def helper_make_switch_string(switchId):
    return "nvswitch:" + str(switchId)


# NO HARDWARE

@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus(2)
def test_dcgmi_dmon_xid_summary(handle, gpuIds):
    xids_by_gpu = {
        gpuIds[0]: [31, 43, 43],
        gpuIds[1]: [79, 94],
    }
    base_timestamp = int((time.time() - 5) * 1000000.0)

    for gpuId, xids in xids_by_gpu.items():
        for index, xid in enumerate(xids):
            field = dcgm_structs_internal.c_dcgmInjectFieldValue_v1()
            field.version = dcgm_structs_internal.dcgmInjectFieldValue_version1
            field.fieldId = dcgm_fields.DCGM_FI_DEV_XID_ERROR
            field.status = dcgm_structs.DCGM_ST_OK
            field.fieldType = ord(dcgm_fields.DCGM_FT_INT64)
            field.ts = base_timestamp + index
            field.value.i64 = xid
            dcgm_agent_internal.dcgmInjectEntityFieldValue(
                handle, dcgm_fields.DCGM_FE_GPU, gpuId, field)

    gpuId = gpuIds[0]
    xids = xids_by_gpu[gpuId]
    args = ["dmon", "--summary", "-e",
            str(dcgm_fields.DCGM_FI_DEV_XID_ERROR), "-i", f"gpu:{gpuId}"]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=False)
    _assert_valid_dcgmi_results(
        args, retValue, stdout_lines, stderr_lines)
    output = "\n".join(stdout_lines)
    logger.debug(f"Single-GPU XID summary output:\n{output}")
    assert "Total samples: 3" in output, f"Unexpected summary output: {output}"
    assert "Unique XIDs: 31 43" in output, f"Unexpected unique XID output: {output}"

    json_args = args + ["--json"]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        json_args, validate=False)
    _assert_valid_dcgmi_results(
        json_args, retValue, stdout_lines, stderr_lines)
    summary = json.loads("\n".join(stdout_lines))
    assert summary["field_id"] == dcgm_fields.DCGM_FI_DEV_XID_ERROR
    assert summary["gpus"][0]["gpu_id"] == gpuId
    assert summary["gpus"][0]["sample_count"] == len(xids)
    assert summary["gpus"][0]["unique_xids"] == [31, 43]

    multi_args = ["dmon", "--summary", "-e",
                  str(dcgm_fields.DCGM_FI_DEV_XID_ERROR), "-i",
                  ",".join(f"gpu:{gpuId}" for gpuId in gpuIds)]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        multi_args, validate=False)
    _assert_valid_dcgmi_results(
        multi_args, retValue, stdout_lines, stderr_lines)
    output = "\n".join(stdout_lines)
    logger.debug(f"Multi-GPU XID summary output:\n{output}")
    for gpuId in gpuIds:
        assert f"GPU {gpuId} XID history:" in output, (
            f"GPU {gpuId} missing from summary output: {output}")

    multi_json_args = multi_args + ["--json"]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        multi_json_args, validate=False)
    _assert_valid_dcgmi_results(
        multi_json_args, retValue, stdout_lines, stderr_lines)
    output = "\n".join(stdout_lines)
    logger.debug(f"Multi-GPU JSON XID summary output:\n{output}")
    summaries_by_gpu = {
        gpu_summary["gpu_id"]: gpu_summary
        for gpu_summary in json.loads(output)["gpus"]
    }
    assert set(summaries_by_gpu) == set(gpuIds)
    for gpuId, expected_xids in xids_by_gpu.items():
        assert summaries_by_gpu[gpuId]["sample_count"] == len(expected_xids)
        assert summaries_by_gpu[gpuId]["unique_xids"] == sorted(
            set(expected_xids))


@test_utils.run_with_standalone_host_engine(120)
# Injecting compute instances only works with live ampere or injected GPUs
@test_utils.run_with_injection_gpus(2)
@test_utils.run_with_injection_nvswitches(2)
@test_utils.run_with_injection_gpu_instances(2)
@test_utils.run_with_injection_gpu_compute_instances(2)
@test_utils.run_with_injection_cpus(1)
@test_utils.run_with_injection_cpu_cores(1)
def test_dcgmi_dmon(
        handle,
        gpuIds,
        switchIds,
        instanceIds,
        ciIds,
        cpuIds,
        coreIds):
    """
    Test dcgmi to display dmon values
    """
    gpuGroupId = str(test_utils.create_dcgmi_group(
        groupType=dcgm_structs.DCGM_GROUP_DEFAULT))
    switchGroupId = str(test_utils.create_dcgmi_group(
        groupType=dcgm_structs.DCGM_GROUP_DEFAULT_NVSWITCHES))

    logger.info("Injected switch IDs:" + str(switchIds))

    try:
        # Creates a comma separated list of gpus
        allGpusCsv = ",".join(map(str, gpuIds))
        allInstancesCsv = ",".join([("instance:" + str(x))
                                   for x in instanceIds])
        # All compute instances
        allCisCsv = ",".join([("ci:" + str(x)) for x in ciIds])
        # Same for switches but predicate each one with nvswitch
        allSwitchesCsv = ",".join(map(helper_make_switch_string, switchIds))

        switchFieldId = dcgm_fields.DCGM_FI_DEV_NVSWITCH_TEMP_CELSIUS
        cpuFields = dcgm_fields.DCGM_FI_DEV_CPU_UTIL_USER_RATIO

        # Inject a value for a field for each switch so we can retrieve it
        field = dcgm_structs_internal.c_dcgmInjectFieldValue_v1()
        field.version = dcgm_structs_internal.dcgmInjectFieldValue_version1
        field.fieldId = switchFieldId
        field.status = 0
        field.fieldType = ord(dcgm_fields.DCGM_FT_INT64)
        field.ts = int((time.time() - 5) * 1000000.0)  # 5 seconds ago
        field.value.i64 = 0
        for switchId in switchIds:
            linkId = (dcgm_fields.DCGM_FE_SWITCH << 0) | (
                switchId << 40) | (1 << 8)
            ret = dcgm_agent_internal.dcgmInjectEntityFieldValue(
                handle, dcgm_fields.DCGM_FE_LINK, linkId, field)

        _test_valid_args([
            # run the dmon for default gpu group.
            ["dmon", "-e", "150,155", "-c", "1"],
            # run the dmon for a specified gpu group
            ["dmon", "-e", "150,155", "-c", "1", "-g", gpuGroupId],
            # run the dmon for a specified group
            ["dmon", "-e", "150,155", "-c", "1", "-g", 'all_gpus'],
            # run the dmon for a specified group - Reenable after DCGM-413 is
            # fixed
            ["dmon", "-e", str(switchFieldId), "-c", "1",
             "-g", 'all_nvswitches'],
            # run the dmon for a specified group
            ["dmon", "-e", str(switchFieldId), "-c", "1", "-g", switchGroupId],
            # run the dmon for delay mentioned and default gpu group.
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000"],
            # run the dmon for devices mentioned and mentioned delay.
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000", "-i", allGpusCsv],
            ["dmon", "-e", "150,155", "-c", "1",
                "-d", "2000", "-i", allInstancesCsv],
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000", "-i", allCisCsv],
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000", "-i",
             allGpusCsv + "," + allInstancesCsv + "," + allCisCsv],
            # run the dmon for all GPUs via wildcard
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000", "-i", "*"],
            # run the dmon for all GPU Instances via wildcards
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000", "-i", "*/*"],
            # run the dmon for all Compute Instances via wildcards
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000", "-i", "*/*/*"],
            # run the dmon for all entities via wildcards
            ["dmon", "-e", "150,155", "-c", "1",
                "-d", "2000", "-i", "*,*/*,*/*/*"],
            # run the dmon for devices mentioned and mentioned delay.
            ["dmon", "-e", str(switchFieldId), "-c", "1", "-d",
             "2000", "-i", allSwitchesCsv],
        ])

        # Run tests that take a gpuId as an argument
        for gpu in gpuIds:
            _test_valid_args([
                # run the dmon for one gpu.
                ["dmon", "-e", "150", "-c", "1", "-i", str(gpu)],
                # run the dmon for one gpu, tagged as gpu:.
                ["dmon", "-e", "150", "-c", "1", "-i", 'gpu:' + str(gpu)],
                # run the dmon for mentioned devices and count value.
                ["dmon", "-e", "150", "-c", "1", "-i", str(gpu)],
                # run the dmon for devices mentioned, default delay and field
                # values that are provided.
                ["dmon", "-e", "150,155", "-c", "1", "-i", str(gpu)],
            ])

        # Run tests that take a nvSwitch as an argument
        for switchId in switchIds:
            _test_valid_args([
                # run the dmon for one nvswitch, tagged as nvswitch:.
                ["dmon", "-e", str(switchFieldId), "-c", "1",
                 "-i", 'nvswitch:' + str(switchId)],
            ])

        hugeGpuCsv = ",".join(
            map(str, list(range(0, dcgm_structs.DCGM_MAX_NUM_DEVICES * 2, 1))))

        _test_invalid_args([
            # run without required fields.
            ["dmon", "-c", "1"],
            # run with invalid field id.
            ["dmon", "-e", "-150", "-c", "1", "-i", "1"],
            # run with invalid gpu id.
            ["dmon", "-e", "150", "-c", "1", "-i", "-2"],
            # run with invalid gpu id.
            ["dmon", "-e", "150", "-c", "1", "-i", "gpu:999"],
            # run with invalid group id.
            ["dmon", "-e", "150", "-c", "1", "-g", "999"],
            # run with invalid number of devices.
            ["dmon", "-i", hugeGpuCsv, "-e", "150", "-c", "1"],
            ["dmon", "-i", "instance:2000", "-e", "150", "-c",
             "1"],              # run with invalid gpu_i
            # run with invalid gpu_ci
            ["dmon", "-i", "ci:2000", "-e", "150", "-c", "1"],
            # run with invalid device id (non existing id).
            ["dmon", "-e", "150", "f", "0", "-c", "1", "-i", "0,1,765"],
            # run with invalid count value.
            ["dmon", "-e", "150", "-c", "-1", "-i", "1"],
            # run with invalid delay (negative value).
            ["dmon", "-e", "150", "-c", "1", "-i", "1", "-d", "-1"],
            # run with invalid field Id.
            ["dmon", "-f", "-9", "-c", "1", "-i", "1", "-d", "10000"],
            # run with invalid delay value.
            ["dmon", "-f", "150", "-c", "1", "-i", "0", "-d", "99"],
            # run dmon for CPUs and a group
            ["dmon", "-e", str(cpuFields), "-i", "cpu:0",
             "-g", "0", "-c", "1"],
            # run with invalid and obsolete --gpu-id arg.
            ["dmon", "--gpu-id", "1"],
            # run with both group id and entity id
            ["dmon", "--group-id", "1", "--entity-id", "1", "--field-id", "1"],
        ])

        # Run tests that take several entities
        entityStr = "%d,nvswitch:%d,cpu:%d,core:%d" % (
            gpuIds[0], switchIds[0], cpuIds[0], coreIds[0])
        _test_valid_args([
            # run dmon for CPUs and a group
            ["dmon", "-e", "150,%s" %
             str(cpuFields), "-i", entityStr, "-c", "1"],
        ])
    finally:
        test_utils.delete_dcgmi_group(int(gpuGroupId))
        test_utils.delete_dcgmi_group(int(switchGroupId))


# NO HARDWARE

@test_utils.run_only_on_numa_systems()
@test_utils.run_with_standalone_host_engine()
# Injecting compute instances only works with live ampere or injected GPUs
@test_utils.run_with_injection_gpus(2)
@test_utils.run_only_with_live_cpus()
def test_dcgmi_dmon_cpu(handle, gpuIds, cpuIds):
    cpuFields = dcgm_fields.DCGM_FI_DEV_CPU_UTIL_USER_RATIO

    allGpusCsv = ",".join(map(str, gpuIds))
    cpuGpuCsv = ",".join(["cpu:0", allGpusCsv])

    _test_valid_args([
        ["dmon", "-e", str(cpuFields), "-i", "cpu:0", "-c",
         "1"],   # run dmon for CPUs
        ["dmon", "-e", str(cpuFields), "-i", cpuGpuCsv, "-c",
         "1"],  # run dmon for CPUs and GPUs
    ])


def helper_dcgmi_nvlink_nvswitches(handle, gpuIds, switchIds):
    """
    Test dcgmi to display dmon values
    """
    gpuGroupId = str(test_utils.create_dcgmi_group(
        groupType=dcgm_structs.DCGM_GROUP_DEFAULT))
    switchGroupId = str(test_utils.create_dcgmi_group(
        groupType=dcgm_structs.DCGM_GROUP_DEFAULT_NVSWITCHES))

    logger.info("Injected switch IDs:" + str(switchIds))

    _test_valid_args([
        # Link status should work without parameters
        ["nvlink", "-s"]
    ])

    try:
        # Creates a comma separated list of gpus
        allGpusCsv = ",".join(map(str, gpuIds))
        # Same for switches but predicate each one with nvswitch
        allSwitchesCsv = ",".join(map(helper_make_switch_string, switchIds))

        switchFieldId = dcgm_fields.DCGM_FI_DEV_NVSWITCH_LINK_THROUGHPUT_RX

        # Inject a value for a field for each switch so we can retrieve it
        field = dcgm_structs_internal.c_dcgmInjectFieldValue_v1()
        field.version = dcgm_structs_internal.dcgmInjectFieldValue_version1
        field.fieldId = switchFieldId
        field.status = 0
        field.fieldType = ord(dcgm_fields.DCGM_FT_INT64)
        field.ts = int((time.time() - 5) * 1000000.0)  # 5 seconds ago
        field.value.i64 = 0
        for switchId in switchIds:
            ret = dcgm_agent_internal.dcgmInjectEntityFieldValue(
                handle, dcgm_fields.DCGM_FE_SWITCH, switchId, field)

        _test_valid_args([
            # run the dmon for default gpu group.
            ["dmon", "-e", "150,155", "-c", "1"],
            # run the dmon for a specified gpu group
            ["dmon", "-e", "150,155", "-c", "1", "-g", gpuGroupId],
            # run the dmon for a specified group
            ["dmon", "-e", "150,155", "-c", "1", "-g", 'all_gpus'],
            # run the dmon for a specified group - Reenable after DCGM-413 is
            # fixed
            ["dmon", "-e", str(switchFieldId), "-c", "1",
             "-g", 'all_nvswitches'],
            # run the dmon for a specified group
            ["dmon", "-e", str(switchFieldId), "-c", "1", "-g", switchGroupId],
            # run the dmon for delay mentioned and default gpu group.
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000"],
            # run the dmon for devices mentioned and mentioned delay.
            ["dmon", "-e", "150,155", "-c", "1", "-d", "2000", "-i", allGpusCsv],
            # run the dmon for devices mentioned and mentioned delay.
            ["dmon", "-e", str(switchFieldId), "-c", "1", "-d",
             "2000", "-i", allSwitchesCsv]
        ])
    finally:
        test_utils.delete_dcgmi_group(int(gpuGroupId))
        test_utils.delete_dcgmi_group(int(switchGroupId))


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.run_with_injection_nvswitches(2)
def test_dcgmi_nvlink_nvswitches(handle, gpuIds, switchIds):
    helper_dcgmi_nvlink_nvswitches(handle, gpuIds, switchIds)


def helper_dcgmi_modules(handle, gpuIds):
    """
    Test DCGMI modules
    """

    # keep args in this order. Changing it may break the test
    _test_valid_args([
        ["modules", "--list"],
        ["modules", "--denylist", "5"],
        ["modules", "--denylist", "policy"],
    ])

    # keep args in this order. Changing it may break the test
    _test_invalid_args([
        ["modules", "--list", "4"],
        ["modules", "--denylist", "20"],
        ["modules", "--denylist", "notamodule"],
    ])


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgmi_modules(handle, gpuIds):
    helper_dcgmi_modules(handle, gpuIds)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_profile(handle, gpuIds):
    """
    Test DCGMI "profile" subcommand
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    dcgmGroup = dcgmSystem.GetGroupWithGpuIds('mygroup', gpuIds)

    # Creates a comma separated list of gpus
    allGpusCsv = ",".join(map(str, gpuIds))

    # See if these GPUs even support profiling. This will bail out for
    # non-Tesla or Pascal or older SKUs
    try:
        supportedMetrics = dcgmGroup.profiling.GetSupportedMetricGroups()
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_PROFILING_NOT_SUPPORTED) as e:
        test_utils.skip_test(
            "Profiling is not supported for gpuIds %s" % str(gpuIds))
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_MODULE_NOT_LOADED) as e:
        test_utils.skip_test("The profiling module could not be loaded")
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_NOT_SUPPORTED) as e:
        test_utils.skip_test("The profiling module is not supported")

    # keep args in this order. Changing it may break the test
    _test_valid_args([
        ["profile", "--list", "-i", allGpusCsv],
        ["profile", "--list", "-g", str(dcgmGroup.GetId().value)],
    ])

    # keep args in this order. Changing it may break the test
    _test_invalid_args([
        ["profile", "--list", "--pause", "--resume"],  # mutually exclusive flags
        ["profile", "--pause", "--resume"],  # mutually exclusive flags
        ["profile", "--list", "-i", "999"],  # Invalid gpuID
        ["profile", "--list", "-i", allGpusCsv + ",taco"],  # Invalid gpu at end
        ["profile", "--list", "-g", "999"],  # Invalid group
        ["profile", "--gpu-id", "1"],  # Invalid and obsolete --gpu-id
        # Both group id and entity id together
        ["profile", "--group-id", "1", "--entity-id", "1", "--list"],
    ])


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.skip_on_gpm_non_gpm_hybrid_system()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_profile_affected_by_gpm(handle, gpuIds):
    """
    Test DCGMI "profile" subcommands that are affected by if GPM works or not
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    dcgmGroup = dcgmSystem.GetGroupWithGpuIds('mygroup', gpuIds)

    # See if these GPUs even support profiling. This will bail out for
    # non-Tesla or Pascal or older SKUs
    try:
        supportedMetrics = dcgmGroup.profiling.GetSupportedMetricGroups()
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_PROFILING_NOT_SUPPORTED) as e:
        test_utils.skip_test(
            "Profiling is not supported for gpuIds %s" % str(gpuIds))
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_MODULE_NOT_LOADED) as e:
        test_utils.skip_test("The profiling module could not be loaded")
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_NOT_SUPPORTED) as e:
        test_utils.skip_test("The profiling module is not supported")

    # keep args in this order. Changing it may break the test
    pauseResumeArgs = [
        ["profile", "--pause"],  # Pause followed by resume
        ["profile", "--resume"],
        ["profile", "--pause"],  # Double pause and double resume should be fine
        ["profile", "--pause"],
        ["profile", "--resume"],
        ["profile", "--resume"],
    ]

    # GPM GPUs don't support pause/resume since monitoring and profiling
    # aren't mutually exclusive anymore
    if test_utils.gpu_supports_gpm(handle, gpuIds[0]):
        _test_invalid_args(pauseResumeArgs)
    else:
        _test_valid_args(pauseResumeArgs)


def helper_dcgmi_test_introspect(handle, gpuIds):
    """
    Test "dcgmi test --introspect"
    """
    oneGpuIdStr = str(gpuIds[0])
    gpuGroupId = test_utils.create_dcgmi_group(
        groupType=dcgm_structs.DCGM_GROUP_DEFAULT)
    gpuGroupIdStr = str(gpuGroupId)

    # Use this field because it's watched by default in the host engine
    fieldIdStr = str(dcgm_fields.DCGM_FI_DEV_ECC_MODE)

    try:
        # keep args in this order. Changing it may break the test
        _test_valid_args([
            ["test", "--introspect", "--gpuid", oneGpuIdStr, "--field", fieldIdStr],
            ["test", "--introspect", "-g", gpuGroupIdStr, "--field", fieldIdStr],
            ["test", "--introspect", "-g", gpuGroupIdStr, "--field", fieldIdStr],
        ])

        # keep args in this order. Changing it may break the test
        _test_invalid_args([
            ["test", "--introspect", "--inject"],  # mutually exclusive flags
            ["test", "--introspect", "--gpuid", oneGpuIdStr],  # Missing --field
            ["test", "--introspect", "-g", gpuGroupIdStr, "--gpuid", oneGpuIdStr],
            ["test", "--introspect", "--gpuid", "11001001"],
            ["test", "--introspect", "-g", "11001001"],
            ["test", "--introspect", "--group", "11001001"],
            ["test", "--introspect", "-g", gpuGroupIdStr,
             "--field", "10000000"],  # Bad fieldId
        ])
    finally:
        test_utils.delete_dcgmi_group(gpuGroupId)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgmi_test_introspect(handle, gpuIds):
    helper_dcgmi_test_introspect(handle, gpuIds)


def helper_dcgmi_test_inject(handle, gpuIds):
    """
    Test "dcgmi test --inject"
    """
    oneGpuIdStr = str(gpuIds[0])
    gpuGroupId = test_utils.create_dcgmi_group(
        groupType=dcgm_structs.DCGM_GROUP_DEFAULT)
    gpuGroupIdStr = str(gpuGroupId)

    fieldIdStr = str(dcgm_fields.DCGM_FI_DEV_GPU_TEMP_CELSIUS)

    try:
        # keep args in this order. Changing it may break the test
        _test_valid_args([
            ["test", "--inject", "--gpuid", oneGpuIdStr,
             "--field", fieldIdStr, "-v", '45'],
            ["test", "--inject", "--gpuid", oneGpuIdStr,
             "--field", fieldIdStr, "--value", '45'],
        ])

        # keep args in this order. Changing it may break the test
        _test_invalid_args([
            ["test", "--inject", "--introspect"],  # mutually exclusive flags
            # group ID is not supported
            ["test", "--inject", "-g", gpuGroupIdStr],
            ["test", "--inject", "--gpuid", oneGpuIdStr],  # Missing --field
            ["test", "--inject", "--gpuid", oneGpuIdStr,
             "--field", fieldIdStr],  # Missing --value
            ["test", "--inject", "-g", gpuGroupIdStr, "--gpuid", oneGpuIdStr],
            ["test", "--inject", "--gpuid", "11001001", "--field",
             fieldIdStr, "--value", '45'],  # Bad gpuId
            ["test", "--inject", "-g", "11001001"],
            ["test", "--inject", "--group", "11001001"],
            ["test", "--inject", "--gpuid", oneGpuIdStr, "--field",
             "10000000", "--value", '45'],  # Bad fieldId
        ])
    finally:
        test_utils.delete_dcgmi_group(gpuGroupId)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgmi_test_inject(handle, gpuIds):
    helper_dcgmi_test_inject(handle, gpuIds)


# NO HARDWARE

@test_utils.run_with_standalone_host_engine(20)
def test_dcgmi_dmon_pause_resume(handle):
    _test_valid_args([
        ['test', '--pause'],
        ['test', '--resume'],
    ])


# NO HARDWARE

@test_utils.run_with_logging_on()
def test_dcgmi_settings_logging_severity():
    if test_utils.loggingLevel != 'DEBUG':
        test_utils.skip_test(
            "Detected logLevel != DEBUG. This test requires DEBUG. Likely cause: --eris option")

    # Env var is automatically set in NvHostEngineApp
    app = apps.NvHostEngineApp()
    app.start(timeout=10)

    contents = None

    # Try for 5 seconds
    for i in range(25):
        time.sleep(0.2)
        with closing(open(app.dcgm_trace_fname, encoding='utf-8')) as f:
            # pylint: disable=no-member
            contents = f.read()
            logger.debug("Read %d bytes from %s" %
                         (len(contents), app.dcgm_trace_fname))
            if 'DEBUG' in contents:
                break

    set_severity_args = ['set', '--logging-severity', 'VERB']
    retValue, stdout_lines, _ = test_utils.run_dcgmi_command(
        set_severity_args, validate=True)

    assert retValue == 0, f'retValue = {retValue}, stdout={stdout_lines}'

    passed = False

    for i in range(25):
        time.sleep(0.2)
        with closing(open(app.dcgm_trace_fname, encoding='utf-8')) as f:
            # pylint: disable=no-member
            contents = f.read()
            logger.debug("Read %d bytes from %s" %
                         (len(contents), app.dcgm_trace_fname))
            if 'VERB' in contents:
                passed = True
                break

    # Cleaning up
    app.terminate()
    app.validate()

    assert passed, "Unable to find 'VERB' in log file"


# NO HARDWARE

@test_utils.run_with_standalone_host_engine(20)
def test_dcgmi_set(handle):
    _test_invalid_args([
        ['set'],
        ['set', '--attach-driver', '--detach-driver'],
    ])


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine(20)
# Injecting compute instances only works with live ampere or injected GPUs
@test_utils.run_with_injection_gpus(5)
@test_utils.run_with_injection_gpu_instances(2, 1)
@test_utils.run_with_injection_gpu_instances(2, 3)
@test_utils.run_with_injection_gpu_compute_instances(2)
@test_utils.run_with_injection_gpu_compute_instances(2, 2)
@test_utils.run_with_injection_nvswitches(2)
def test_dcgmi_global_and_others(
        handle,
        gpuIds,
        instanceIds,
        ciIds,
        switchIds):
    """
    Test DCGMI group

    This tests the retrieval of field metrics for both GPU MIG and non-MIG entities, as well as globals.

    Historically, dcgmi would ignore non-MIG entities when a MIG Hierarchy existed.
    """
    # Creates a comma separated list of all gpus
    allGpusCsv = ",".join(map(str, gpuIds))
    # Creates a comma separated list of all GPU instances
    allInstancesCsv = ",".join([("instance:" + str(x)) for x in instanceIds])
    # Creates a comma separated list of all compute instances
    allCisCsv = ",".join([("ci:" + str(x)) for x in ciIds])
    # Creates a comma separated list of all nvswitches
    allNvSwitchCsv = ",".join([("nvswitch:" + str(x)) for x in switchIds])

    # Create a field object to insert into globals, GPUs, GIs, and CIs

    field = dcgm_structs_internal.c_dcgmInjectFieldValue_v1()
    field.version = dcgm_structs_internal.dcgmInjectFieldValue_version1
    field.status = 0
    field.ts = int((time.time() - 5) * 1000000.0)  # 5 seconds ago

    # Insert GLOBALS into a single GPU -- will appear in all of them

    globalData = []

    globalData.append({"type": ord(dcgm_fields.DCGM_FT_STRING),
                       "fieldId": dcgm_fields.DCGM_FI_SYSTEM_DRIVER_VERSION,
                       "value": "535.27"})

    globalData.append({"type": ord(dcgm_fields.DCGM_FT_STRING),
                       "fieldId": dcgm_fields.DCGM_FI_SYSTEM_NVML_VERSION,
                       "value": "12.535.27"})

    globalData.append({"type": ord(dcgm_fields.DCGM_FT_STRING),
                       "fieldId": dcgm_fields.DCGM_FI_SYSTEM_PROCESS_NAME,
                       "value": "./apps/amd64/nv-hostengine"})

    globalData.append({"type": ord(dcgm_fields.DCGM_FT_INT64),
                       "fieldId": dcgm_fields.DCGM_FI_SYSTEM_GPU_QUANTITY,
                       "value": 8})

    globalData.append({"type": ord(dcgm_fields.DCGM_FT_INT64),
                       "fieldId": dcgm_fields.DCGM_FI_CUDA_DRIVER_VERSION,
                       "value": 12020})

    for data in globalData:
        field.fieldType = data["type"]
        field.fieldId = data["fieldId"]

        if field.fieldType == ord(dcgm_fields.DCGM_FT_STRING):
            field.value.str = data["value"]

        if field.fieldType == ord(dcgm_fields.DCGM_FT_INT64):
            field.value.i64 = data["value"]

        ret = dcgm_agent_internal.dcgmInjectEntityFieldValue(
            handle, dcgm_fields.DCGM_FE_NONE, gpuIds[0], field)

    # Insert non-GLOBAL data into non-MIG GPUs

    nonGlobalData = []

    """
    We have commented nonGlobalData stuff out since these fields are not
    supported on all GPUs, and may want to selectively add them later for
    those GPUs.

    nonGlobalData.append({ "type" : ord(dcgm_fields.DCGM_FT_DOUBLE),
                           "fieldId" : dcgm_fields.DCGM_FI_PROF_DRAM_UTIL_RATIO,
                           "value" : 50.000 })

    nonGlobalData.append({ "type" : ord(dcgm_fields.DCGM_FT_INT64),
                           "fieldId" : dcgm_fields.DCGM_FI_DEV_GPU_COMPUTE_MODE,
                           "value" : 0 })

    nonGlobalData.append({ "type" : ord(dcgm_fields.DCGM_FT_DOUBLE),
                           "fieldId" : dcgm_fields.DCGM_FI_PROF_SM_UTIL_RATIO,
                           "value" : 90.000 })

    for gpu in [gpuIds[0], gpuIds[2], gpuIds[4]]:
        for data in nonGlobalData:
            field.fieldType = data["type"]
            field.fieldId = data["fieldId"]

            if field.fieldType == ord(dcgm_fields.DCGM_FT_DOUBLE):
                field.value.dbl = data["value"]

            if field.fieldType == ord(dcgm_fields.DCGM_FT_INT64):
                field.value.i64 = data["value"]

            ret = dcgm_agent_internal.dcgmInjectEntityFieldValue(handle, dcgm_fields.DCGM_FE_GPU, gpu, field)
    """

    gpuArg = str(gpuIds[0])
    gpuArg += "," + str(gpuIds[1])
    gpuArg += "," + str(gpuIds[2])
    gpuArg += "," + str(gpuIds[3])
    gpuArg += "," + str(gpuIds[4])
    gpuArg += "," + str(gpuIds[1]) + "/*"
    gpuArg += "," + str(gpuIds[1]) + "/*/*"
    gpuArg += "," + str(gpuIds[3]) + "/*"
    gpuArg += "," + str(gpuIds[3]) + "/*/*"
    gpuArg += "," + allNvSwitchCsv

    fieldArg = str(dcgm_fields.DCGM_FI_SYSTEM_DRIVER_VERSION)
    fieldArg += "," + str(dcgm_fields.DCGM_FI_SYSTEM_NVML_VERSION)
    fieldArg += "," + str(dcgm_fields.DCGM_FI_SYSTEM_PROCESS_NAME)
    fieldArg += "," + str(dcgm_fields.DCGM_FI_SYSTEM_GPU_QUANTITY)
    fieldArg += "," + str(dcgm_fields.DCGM_FI_CUDA_DRIVER_VERSION)
    """
    fieldArg += ","+str(dcgm_fields.DCGM_FI_PROF_DRAM_UTIL_RATIO)
    fieldArg += ","+str(dcgm_fields.DCGM_FI_DEV_GPU_COMPUTE_MODE)
    fieldArg += ","+str(dcgm_fields.DCGM_FI_PROF_SM_UTIL_RATIO)
    """

    cmdArgs = ["dmon", "-i", gpuArg, "-e", fieldArg, "-c", "1"]

    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        cmdArgs, validate=True)
    _assert_valid_dcgmi_results(cmdArgs, retValue, stdout_lines, stderr_lines)

    for line in stdout_lines:
        logger.info("stdout: " + line)

    for line in stderr_lines:
        logger.info("stderr: " + line)

    assert len(stderr_lines) == 0, "stderr is not empty"

    lastMatchPosition = stdout_lines[0].find("#Entity")
    assert lastMatchPosition == 0, "#Entity not found starting header"

    outputFormat = dcgm_fields.c_dcgm_field_output_format_t()

    defaultFieldPosition = 16  # should match dcgmi dmon
    outputPadding = 8  # should match dcgmi dmon
    fieldPosition = defaultFieldPosition

    for data in globalData + nonGlobalData:
        fieldId = data["fieldId"]
        fieldMeta = dcgm_fields.DcgmFieldGetById(fieldId)
        memmove(addressof(outputFormat),
                fieldMeta.valueFormat, sizeof(outputFormat))
        columnWidth = outputFormat.width + outputPadding
        assert stdout_lines[0][fieldPosition:fieldPosition + columnWidth] == str(fieldId).ljust(columnWidth), \
            "Field " + str(fieldId) + " not in proper place on header"
        assert stdout_lines[1][fieldPosition:].find(
            outputFormat.unit) == 0, "Field " + str(fieldId) + " unit not in proper place on header"
        fieldPosition += outputFormat.width + outputPadding

    lineHeaders = ["GPU " + str(gpuIds[0]),
                   "GPU " + str(gpuIds[1]),
                   "GPU-I " + str(instanceIds[0]),
                   "GPU-CI " + str(ciIds[0]),
                   "GPU-I " + str(instanceIds[1]),
                   "GPU-CI " + str(ciIds[1]),
                   "GPU " + str(gpuIds[2]),
                   "GPU " + str(gpuIds[3]),
                   "GPU-I " + str(instanceIds[2]),
                   "GPU-CI " + str(ciIds[2]),
                   "GPU-I " + str(instanceIds[3]),
                   "GPU-CI " + str(ciIds[3]),
                   "GPU " + str(gpuIds[4]),
                   "Switch " + str(switchIds[0]),
                   "Switch " + str(switchIds[1])

                   ]

    assert len(stdout_lines) == (len(lineHeaders) + 2), "Should have " + \
        str(len(lineHeaders) + 2) + \
        " output lines, have " + str(len(stdout_lines))

    for index in range(len(lineHeaders)):
        assert stdout_lines[index + 2].find(lineHeaders[index]
                                            ) == 0, lineHeaders[index] + " not present"

    #  Match MIG GPU data

    firstDataLine = stdout_lines[2]
    fieldPosition = defaultFieldPosition

    for data in globalData:
        fieldId = data["fieldId"]
        fieldMeta = dcgm_fields.DcgmFieldGetById(fieldId)
        memmove(addressof(outputFormat),
                fieldMeta.valueFormat, sizeof(outputFormat))
        assert firstDataLine[fieldPosition:].find(str(data["value"])[
                                                  :outputFormat.width]) == 0, "Field " + str(fieldId) + " has wrong value"
        fieldPosition += outputFormat.width + outputPadding

    for data in nonGlobalData:
        type = data["type"]

        if type == ord(dcgm_fields.DCGM_FT_DOUBLE):
            matchValue = "0.000"
        elif type == ord(dcgm_fields.DCGM_FT_INT64):
            matchValue = "0"
        else:
            raise ValueError(f"Unsupported data type ({type})")

        fieldId = data["fieldId"]
        fieldMeta = dcgm_fields.DcgmFieldGetById(fieldId)
        memmove(addressof(outputFormat),
                fieldMeta.valueFormat, sizeof(outputFormat))
        assert firstDataLine[fieldPosition:].find(
            matchValue) == 0, "Field " + str(fieldId) + " has wrong value"
        fieldPosition += outputFormat.width + outputPadding

    fieldPosition = defaultFieldPosition

    for line in [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]:
        assert firstDataLine[fieldPosition:] == stdout_lines[line][fieldPosition:], "line " + \
            str(line) + " does not match other MIG GPUs"

    firstDataLine = stdout_lines[3]
    fieldPosition = defaultFieldPosition

    # Match non-MIG GPU data.

    for data in globalData:
        fieldId = data["fieldId"]
        fieldMeta = dcgm_fields.DcgmFieldGetById(fieldId)
        memmove(addressof(outputFormat),
                fieldMeta.valueFormat, sizeof(outputFormat))
        assert firstDataLine[fieldPosition:].find(str(data["value"])[
                                                  :outputFormat.width]) == 0, "Field " + str(fieldId) + " has wrong value"
        fieldPosition += outputFormat.width + outputPadding

    for data in nonGlobalData:
        fieldId = data["fieldId"]
        fieldMeta = dcgm_fields.DcgmFieldGetById(fieldId)
        memmove(addressof(outputFormat),
                fieldMeta.valueFormat, sizeof(outputFormat))
        assert firstDataLine[fieldPosition:].find(str(data["value"])[
                                                  :outputFormat.width]) == 0, "Field " + str(fieldId) + " has wrong value"
        fieldPosition += outputFormat.width + outputPadding

    fieldPosition = defaultFieldPosition

    for line in [9, 15]:
        assert firstDataLine[fieldPosition:] == stdout_lines[line][fieldPosition:], "line " + \
            str(line) + " does not match other non-MIG GPUs"


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_embedded_host_engine()
@test_utils.run_with_nvml_injected_gpus()
def test_dcgmi_diag_expected_num_entities(handle, gpuIds):
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    allGpusInSystem = dcgmSystem.discovery.GetAllGpuIds()

    def create_dcgmi_group_with_entities(entityIds):
        dcgmSystem = dcgmHandle.GetSystem()
        # This will autodelete when the test ends.
        groupObj = dcgmSystem.GetGroupWithGpuIds("testgroup", entityIds)
        return str(groupObj.GetId().value)

    def run_diag_with_args(args, expectError=False, errorString=""):
        _, stdoutLines, stderrLines = test_utils.run_dcgmi_command(
            args, validate=True)
        allOutput = (' '.join(stdoutLines + stderrLines)).lower()
        if not expectError:
            assert "successfully ran diagnostic" in allOutput, f"Output of diag command '{args}': {allOutput}"
            return
        hasErrorString = errorString in allOutput
        assert hasErrorString, f"Output of diag command '{args}': {allOutput}"

    newAllGpusGroupId = create_dcgmi_group_with_entities(allGpusInSystem)
    expectedNumEntitiesStr = f"gpu:{str(len(newAllGpusGroupId))}"
    invalidArgsTestList = [
        ["diag", "--run", "1", "--entity-id", "0,1",
            "--expectedNumEntities", "gpu:2"],
        ["diag", "--run", "1", "--entity-id", "0,1,2,3,4,5,6,7",
            "--expectedNumEntities", "gpu:8"],
        ["diag", "--run", "1", "--entity-id", "*",
            "--expectedNumEntities", "gpu:8"],
        ["diag", "--run", "1", "--group", newAllGpusGroupId,
            "--expectedNumEntities", "gpu:9"],
        ["diag", "--run", "1", "--group", newAllGpusGroupId,
            "--expectedNumEntities", "gpu:3"],
        ["diag", "--run", "1", "--group", newAllGpusGroupId,
            "--expectedNumEntities", expectedNumEntitiesStr]
    ]

    for args in invalidArgsTestList:
        run_diag_with_args(
            args, "error occurred trying to parse the command line")


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_embedded_host_engine()
@test_utils.run_with_nvml_injected_gpus()
def test_dcgmi_diag_missing_gpu_expected_num_entities(handle, gpuIds):
    """
    This test removes and restores injected nvml GPUs, and verifies that
    - blank field values are inserted when a GPU goes missing
    - expectedNumEntities errors when a GPU goes missing
    """
    fakeCurrentTemperature = 1000
    injectionOffset = 1
    removeGpuId = gpuIds[1]
    updateFreq = 1000000
    maxKeepAge = 600.0  # 10 minutes
    maxKeepEntries = 0  # no limit
    fieldId = dcgm_fields.DCGM_FI_DEV_THERMAL_VIOLATION
    expectedAllGpusStr = "gpu:" + str(len(gpuIds))
    handleObj = pydcgm.DcgmHandle(handle=handle)
    dcgmDiscovery = DcgmSystem.DcgmSystemDiscovery(handleObj)

    # Devices in the H200 YAML are indexed from 0-7
    dev1Uuid = "GPU-1ae4048a-9b19-f6c5-a7ed-1160943cdd18"
    dev6Uuid = "GPU-8c52e150-ab3b-77f7-34c0-107fb2163182"

    def _run_diag_with_expected_entities(
            expectedEntities,
            expectError=False,
            error=dcgm_structs.DCGM_ST_OK):
        runDiagInfo = dcgm_structs.c_dcgmRunDiag_v10()
        runDiagInfo.version = dcgm_structs.dcgmRunDiag_version10
        runDiagInfo.groupId = dcgm_structs.DCGM_GROUP_NULL
        runDiagInfo.entityIds = "*,cpu:*"
        runDiagInfo.expectedNumEntities = expectedEntities
        runDiagInfo.validate = 1

        if expectError:
            with test_utils.assert_raises(dcgm_structs.dcgmExceptionClass(error)):
                response = test_utils.action_validate_wrapper(
                    runDiagInfo, handle, dcgm_structs.dcgmRunDiag_version10)
        else:
            response = test_utils.action_validate_wrapper(
                runDiagInfo, handle, dcgm_structs.dcgmRunDiag_version10)
            assert response, "Should have received a response"
            assert response.tests[0].name == "software", \
                f"The response should have contained the 'software' plugin result, instead got {response.tests[0].name}"

    def _wait_for_gpu_status_change(gpuId, expectedGpuStatus):
        maxWait = 2
        checkInterval = 0.1
        currentGpuStatus = dcgm_structs_internal.DcgmEntityStatusUnknown
        start = time.time()
        while (time.time() - start) < maxWait:
            currentGpuStatus = dcgmDiscovery.GetGpuStatus(gpuId)
            if currentGpuStatus == expectedGpuStatus:
                return
            time.sleep(checkInterval)
        assert False, f"Timeout waiting for GPU {gpuId} status to update to {expectedGpuStatus}. Last GPU status was {currentGpuStatus}"

    def _wait_for_field_value_update(gpuId, fieldId, expectedValue):
        maxWait = 10
        checkInterval = 0.25
        lastValue = 0
        start = time.time()
        while (time.time() - start) < maxWait:
            dcgm_agent.dcgmUpdateAllFields(handle, 1)
            values = dcgm_agent_internal.dcgmGetLatestValuesForFields(handle, gpuId, [
                                                                      fieldId])
            lastValue = values[0].value.i64
            if lastValue == expectedValue:
                return
            time.sleep(checkInterval)
        assert False, f"Timeout waiting for GPU {gpuId} field value to update to {expectedValue}. Last GPU status was {lastValue}"

    # Verify injection before removing GPU
    inject_nvml_value(handle, removeGpuId, fieldId,
                      fakeCurrentTemperature, injectionOffset)
    dcgm_agent_internal.dcgmWatchFieldValue(
        handle, removeGpuId, fieldId, updateFreq, maxKeepAge, maxKeepEntries)
    _wait_for_field_value_update(removeGpuId, fieldId, fakeCurrentTemperature)

    # Verify blank value for the field after removing the GPU
    dcgm_agent_internal.dcgmRemoveNvmlInjectedGpu(handle, dev1Uuid)
    _wait_for_gpu_status_change(1, dcgm_structs_internal.DcgmEntityStatusLost)
    _run_diag_with_expected_entities(
        expectedAllGpusStr, True, dcgm_structs.DCGM_ST_BADPARAM)
    _wait_for_field_value_update(
        removeGpuId, fieldId, dcgmvalue.DCGM_INT64_BLANK)

    # Inject the temperature value again, and verify that the blank values
    # are replaced by the injected values now that the GPU is back online.
    dcgm_agent_internal.dcgmRestoreNvmlInjectedGpu(handle, dev1Uuid)
    _wait_for_gpu_status_change(1, dcgm_structs_internal.DcgmEntityStatusOk)
    _run_diag_with_expected_entities(expectedAllGpusStr)
    inject_nvml_value(handle, removeGpuId, fieldId,
                      fakeCurrentTemperature, injectionOffset)
    _wait_for_field_value_update(removeGpuId, fieldId, fakeCurrentTemperature)

    dcgm_agent_internal.dcgmRemoveNvmlInjectedGpu(handle, dev6Uuid)
    _wait_for_gpu_status_change(6, dcgm_structs_internal.DcgmEntityStatusLost)
    _run_diag_with_expected_entities(
        expectedAllGpusStr, True, dcgm_structs.DCGM_ST_BADPARAM)
    dcgm_agent_internal.dcgmRestoreNvmlInjectedGpu(handle, dev6Uuid)
    _wait_for_gpu_status_change(6, dcgm_structs_internal.DcgmEntityStatusOk)
    _run_diag_with_expected_entities(expectedAllGpusStr)

    dcgm_agent_internal.dcgmRemoveNvmlInjectedGpu(handle, dev1Uuid)
    dcgm_agent_internal.dcgmRemoveNvmlInjectedGpu(handle, dev6Uuid)
    _wait_for_gpu_status_change(1, dcgm_structs_internal.DcgmEntityStatusLost)
    _wait_for_gpu_status_change(6, dcgm_structs_internal.DcgmEntityStatusLost)
    _run_diag_with_expected_entities("gpu:" + str(len(gpuIds) - 2))
    dcgm_agent_internal.dcgmRestoreNvmlInjectedGpu(handle, dev1Uuid)
    dcgm_agent_internal.dcgmRestoreNvmlInjectedGpu(handle, dev6Uuid)
    _wait_for_gpu_status_change(1, dcgm_structs_internal.DcgmEntityStatusOk)
    _wait_for_gpu_status_change(6, dcgm_structs_internal.DcgmEntityStatusOk)
    _run_diag_with_expected_entities(expectedAllGpusStr)


TEST_NAME_TO_RESULT_FIELD_ID = {
    "memory": dcgm_fields.DCGM_FI_DEV_DIAG_MEMORY_RESULT,
    "diagnostic": dcgm_fields.DCGM_FI_DEV_DIAG_DIAGNOSTIC_RESULT,
    "pcie": dcgm_fields.DCGM_FI_DEV_DIAG_PCIE_RESULT,
    "targeted_stress": dcgm_fields.DCGM_FI_DEV_DIAG_TARGETED_STRESS_RESULT,
    "targeted_power": dcgm_fields.DCGM_FI_DEV_DIAG_TARGETED_POWER_RESULT,
    "memory_bandwidth": dcgm_fields.DCGM_FI_DEV_DIAG_MEMORY_BANDWIDTH_RESULT,
    "memtest": dcgm_fields.DCGM_FI_DEV_DIAG_MEMTEST_RESULT,
    "pulse_test": dcgm_fields.DCGM_FI_DEV_DIAG_PULSE_TEST_RESULT,
    "eud": dcgm_fields.DCGM_FI_DEV_DIAG_EUD_RESULT,
    "cpu_eud": dcgm_fields.DCGM_FI_DEV_DIAG_CPU_EUD_RESULT,
    "software": dcgm_fields.DCGM_FI_DEV_DIAG_SOFTWARE_RESULT,
    "nvbandwidth": dcgm_fields.DCGM_FI_DEV_DIAG_NVBANDWIDTH_RESULT,
    "nccl_tests": dcgm_fields.DCGM_FI_DEV_DIAG_NCCL_TESTS_RESULT,
    "cpu_sdc": dcgm_fields.DCGM_FI_DEV_DIAG_CPU_SDC_RESULT,
    "nic_eud": dcgm_fields.DCGM_FI_DEV_DIAG_NIC_EUD_RESULT,
}


def get_diag_status_struct(blob):
    diagStatus = dcgm_structs.c_dcgmDiagStatus_v1()
    ctypes.memmove(ctypes.addressof(diagStatus),
                   blob, diagStatus.FieldsSizeof())
    return diagStatus


def helper_dcgmi_diag_status(
        handle,
        dcgmiArgs,
        dcgmiTimeout,
        tests,
        errorCodes={}):
    dcgmi = apps.DcgmiApp(dcgmiArgs)
    start = time.time()
    dcgmi.start(dcgmiTimeout)
    dcgmi.wait()
    dcgmi.validate()
    logger.debug(f"The dcgmi output is {dcgmi.stdout_lines}")

    fields = []
    summaryResultFieldId = dcgm_fields.DCGM_FI_DEV_DIAG_STATUS
    fields.append(summaryResultFieldId)
    for test in tests:
        testResultFieldId = TEST_NAME_TO_RESULT_FIELD_ID[test]
        fields.append(testResultFieldId)

    startTs = int(start * 1000000)  # start time of dcgmi in us
    endTs = 0
    totalTestCount = len(tests)
    order = dcgm_structs.DCGM_ORDER_ASCENDING
    fvFetched = {}
    for field in fields:
        expectedValuesCount = 1
        if field == dcgm_fields.DCGM_FI_DEV_DIAG_STATUS:
            expectedValuesCount = totalTestCount
        fvFetched[field] = dcgm_agent_internal.dcgmGetMultipleValuesForField(
            handle, 0, field, totalTestCount, startTs, endTs, order)
        assert len(
            fvFetched[field]) == expectedValuesCount, (
            f"Expected {expectedValuesCount} values for field {field}. "
            f"Got {len(fvFetched[field])}")

    # For each test, verify that the diag status field updates with the
    # result of the test. Also, verify that the test result field is
    # updated with the same values.
    for i in range(totalTestCount):
        diagStatus = get_diag_status_struct(
            fvFetched[dcgm_fields.DCGM_FI_DEV_DIAG_STATUS][i].value.blob)
        testResult = fvFetched[TEST_NAME_TO_RESULT_FIELD_ID[tests[i]]][0].value.i64

        assert diagStatus.totalTests == totalTestCount, (
            f"Actual value of totalTests is {diagStatus.totalTests}, "
            f"expected {totalTestCount}")
        assert diagStatus.testName == tests[i], (
            f"Actual test name is {diagStatus.testName}, "
            f"expected {tests[i]}")
        assert diagStatus.errorCode == testResult, (
            f"diagStatus error code for test {diagStatus.testName} is "
            f"{diagStatus.errorCode}, test result field value is "
            f"{testResult}")
        assert diagStatus.completedTests == i + \
            1, f"Actual value of completedTests is {diagStatus.completedTests}, expected {i + 1}"
        # Verify the error codes for the tests if provided
        if diagStatus.testName in errorCodes:
            assert diagStatus.errorCode == errorCodes[
                diagStatus.testName], (
                f"Actual error code for test {diagStatus.testName} is "
                f"{diagStatus.errorCode}, expected "
                f"{errorCodes[diagStatus.testName]}")

        logger.debug(f"Verified status of test {tests[i]}")


@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_status_r1(handle, gpuIds):
    """
    This test validates the diag status field and the individual plugin result
    fields as the test progresses.
    """
    args = ["diag", "-i", str(gpuIds[0]), "--run", "1"]
    helper_dcgmi_diag_status(handle, args, 10, ["software"], {
                             "software": dcgm_errors.DCGM_FR_OK})


@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_with_live_gpus()
@test_utils.run_with_cuda_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_status_r2(handle, gpuIds):
    # Skip the memory and pcie tests to reduce test time, and to verify the
    # new skipped error code
    args = ["diag", "-i", str(gpuIds[0]), "--run", "2",
            "-p", "memory.is_allowed=0;pcie.is_allowed=0"]
    helper_dcgmi_diag_status(handle,
                             args,
                             60,
                             ["software",
                              "memory",
                              "pcie"],
                             {"software": dcgm_errors.DCGM_FR_OK,
                                 "pcie": dcgm_errors.DCGM_FR_TEST_SKIPPED,
                                 "memory": dcgm_errors.DCGM_FR_TEST_SKIPPED})


@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_status_r_memory(handle, gpuIds):
    args = ["diag", "-i", str(gpuIds[0]), "--run",
            "memory", "-p", "memory.is_allowed=0"]
    helper_dcgmi_diag_status(handle, args, 60, ["software", "memory"], {
                             # the software plugin is always run
                             "software": dcgm_errors.DCGM_FR_OK, "memory": dcgm_errors.DCGM_FR_TEST_SKIPPED})


@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_with_live_gpus()
@test_utils.run_with_cuda_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_status_r_memory_error(handle, gpuIds):
    inject_value(
        handle,
        gpuIds[0],
        dcgm_fields.DCGM_FI_DEV_ECC_MODE,
        0,
        0,
        repeatCount=5)
    args = ["diag", "-i", str(gpuIds[0]), "--run",
            "memory", "-p", "memory.is_allowed=true"]
    helper_dcgmi_diag_status(handle, args, 120, ["software", "memory"], {
                             "software": dcgm_errors.DCGM_FR_OK, "memory": dcgm_errors.DCGM_FR_TEST_SKIPPED})


@skip_test_if_no_dcgm_nvml()
@test_utils.run_only_with_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_nvml_injected_gpus()
def test_dcgmi_diag_status_with_injected_gpu_r1(handle, gpuIds):
    """
    This test verifies the plugin error codes in the plugin result fields
    on diag error.
    """
    # Inject fabric manager error.
    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_ERROR_UNKNOWN
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_GPUFABRICINFOV
    injectedRet.values[0].value.GpuFabricInfoV.state = dcgm_nvml.NVML_GPU_FABRIC_STATE_COMPLETED
    injectedRet.values[0].value.GpuFabricInfoV.status = dcgm_nvml.NVML_SUCCESS
    injectedRet.valueCount = 1
    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuIds[0], "GpuFabricInfoV", None, 0, injectedRet)
    assert (ret == dcgm_structs.DCGM_ST_OK)

    args = ["diag", "-i", str(gpuIds[0]), "--run", "1"]
    # Assume that the software plugin will error with the Fabric Manager
    # error on every run with the injected GPUs.
    # Note that the error code may need to be updated when a new test is added
    # to the software test suite, and the first error code is from that test
    # instead.
    helper_dcgmi_diag_status(
        handle, args, 10, ["software"], {
            "software": dcgm_errors.DCGM_FR_FABRIC_MANAGER_TRAINING_ERROR})


def _run_diag_with_ignore_error_codes(handle, ignoreErrorCodes, error=None):
    dd = DcgmDiag.DcgmDiag(ignoreErrorCodesStr=ignoreErrorCodes)

    if error:
        with test_utils.assert_raises(dcgm_structs.dcgmExceptionClass(error)):
            response = test_utils.diag_execute_wrapper(dd, handle)
    else:
        response = test_utils.diag_execute_wrapper(dd, handle)
        assert response, "Should have received a response"
        assert response.tests[0].name == "software", \
            f"The response should have contained the 'software' plugin result, instead got {response.tests[0].name}"


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_only_with_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_nvml_injected_gpus()
def test_dcgmi_diag_ignore_error_codes_with_injected_gpus(handle, gpuIds):
    ignoreErrorCodes = "*:*"
    _run_diag_with_ignore_error_codes(handle, ignoreErrorCodes)

    ignoreErrorCodes = "gpu0:101"
    _run_diag_with_ignore_error_codes(handle, ignoreErrorCodes)

    ignoreErrorCodes = "gpu3:0"
    _run_diag_with_ignore_error_codes(
        handle, ignoreErrorCodes, dcgm_structs.DCGM_ST_NVVS_ERROR)

    ignoreErrorCodes = "gpu:*"
    _run_diag_with_ignore_error_codes(
        handle, ignoreErrorCodes, dcgm_structs.DCGM_ST_NVVS_ERROR)


def _get_run_diag_info(gpuIds, ignoreErrorCodes, testNameStr):
    runDiagInfo = dcgm_structs.c_dcgmRunDiag_v10()
    runDiagInfo.version = dcgm_structs.dcgmRunDiag_version10
    runDiagInfo.groupId = dcgm_structs.DCGM_GROUP_NULL
    runDiagInfo.entityIds = ",".join(map(str, gpuIds))
    runDiagInfo.ignoreErrorCodes = ignoreErrorCodes

    # The following is to ensure that the tests return as early as
    # possible, and do not take too long to run.
    runDiagInfo.flags = dcgm_structs.DCGM_RUN_FLAGS_FAIL_EARLY
    runDiagInfo.failCheckInterval = 1  # 1s
    testDurationStr = None
    if testNameStr not in ["nvbandwidth", "memory_bandwidth"]:
        testDurationStr = f"{testNameStr}.test_duration=2"

    # The memory plugin's device-memory test ignores test_duration (that
    # parameter only bounds the l1tag subtest, which is disabled by
    # default) and instead scans nearly all free framebuffer memory by
    # default. Cap the allocation so the test doesn't scan the entire
    # framebuffer, matching the size NVVS itself uses for its small
    # frame buffer fast-test mode.
    testParms = [testDurationStr] if testDurationStr else []
    if testNameStr == "memory":
        testParms.append("memory.max_free_memory_mb=256")

    index = 0
    for c in testNameStr:
        runDiagInfo.testNames[0][index] = ord(c)
        index += 1

    for parmIndex, parmStr in enumerate(testParms):
        index = 0
        for c in parmStr:
            runDiagInfo.testParms[parmIndex][index] = ord(c)
            index += 1

    return runDiagInfo


def _assert_diag_result_with_error_check(
        resultObj,
        expectedResults,
        entityId,
        errorsList,
        errorCode):
    if resultObj.result not in expectedResults:
        # Check if the failure is due to the specific error code
        errorFound = False
        for err in errorsList:
            if err.code == errorCode and err.entity.entityId == entityId:
                errorFound = True
                break

        if not errorFound:
            # If the failure is not due to the expected error, then we can skip
            # the test
            test_utils.skip_test(
                f"Test failed with unexpected result "
                f"{resultObj.result} and does not contain the expected "
                f"{errorCode} error, skipping test.")
        else:
            # If the expected error is found, then the test should have had
            # expected results.
            assert False, (
                f"Expected result {expectedResults}, got "
                f"{resultObj.result}.")


def _run_diag_with_ignore_error_codes_error_check(
        handle,
        runDiagInfo,
        gpuId,
        expectedResults,
        testNameStr,
        errorCode=None):
    inject_value(handle, gpuId, dcgm_fields.DCGM_FI_DEV_XID_ERROR,
                 97, 0, repeatCount=3, repeatOffset=5)

    response = test_utils.action_validate_wrapper(
        runDiagInfo, handle, dcgm_structs.dcgmRunDiag_version10)
    assert response.numTests == 2
    assert response, "Should have received a response"
    assert response.tests[0].name == "software", \
        f"The response should have contained the 'software' plugin result, instead got {response.tests[0].name}"
    assert response.tests[1].name == testNameStr, \
        f"The response should have contained the '{testNameStr}' plugin result, instead got {response.tests[1].name}"

    assert response.numResults == 2

    # Skip checking software test results
    assert response.results[1].entity.entityId == gpuId, (
        f"Expected GPU ID {gpuId}, got "
        f"{response.results[1].entity.entityId}")
    errorFound = False
    if errorCode:
        assert response.results[1].result in expectedResults, (
            f"Expected result in {expectedResults}, got "
            f"{response.results[1].result}")
    else:
        _assert_diag_result_with_error_check(
            response.results[1],
            expectedResults,
            gpuId,
            response.errors,
            dcgm_errors.DCGM_FR_XID_ERROR)
        errorFound = True
        assert response.numErrors == 0, (
            f"Expected 0 errors, got {response.numErrors} errors")
        # Verify that the ignored error is in the info array
        assert response.numInfo > 0
        infoFound = False
        for i in range(response.numInfo):
            if response.info[i].msg.startswith("Suppressed error:"):
                infoFound = True
        assert infoFound

    for i in range(response.numErrors):
        if response.errors[i].code == errorCode:
            errorFound = True
        logger.debug(f"Error {response.errors[i].code} found.")
    assert errorFound, f"Expected error code {errorCode} in response."


@test_utils.run_with_standalone_host_engine(360)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_ignore_error_codes(handle, gpuIds):
    testNames = ["memory"]
    for test in testNames:
        logger.debug(
            f"Running {test} test with injected error - blank ignoreErrorCodes")
        ignoreErrorCodes = ""
        runDiagInfo = _get_run_diag_info([gpuIds[0]], ignoreErrorCodes, test)
        _run_diag_with_ignore_error_codes_error_check(
            handle, runDiagInfo, gpuIds[0], [
                dcgm_structs.DCGM_DIAG_RESULT_FAIL], test, dcgm_errors.DCGM_FR_XID_ERROR)

        logger.debug(
            f"Running {test} test with injected error - ignoreErrorCodes set to different error code")
        ignoreErrorCodes = (
            f"gpu{gpuIds[0]}:"
            f"{dcgm_errors.DCGM_FR_THERMAL_VIOLATIONS}")
        runDiagInfo = _get_run_diag_info([gpuIds[0]], ignoreErrorCodes, test)
        _run_diag_with_ignore_error_codes_error_check(
            handle, runDiagInfo, gpuIds[0], [
                dcgm_structs.DCGM_DIAG_RESULT_FAIL], test, dcgm_errors.DCGM_FR_XID_ERROR)

        logger.debug(
            f"Running {test} test with injected error - ignoreErrorCodes set to all possible gpus and error codes")
        ignoreErrorCodes = "*:*"
        runDiagInfo = _get_run_diag_info([gpuIds[0]], ignoreErrorCodes, test)
        _run_diag_with_ignore_error_codes_error_check(
            handle, runDiagInfo, gpuIds[0], [
                dcgm_structs.DCGM_DIAG_RESULT_PASS, dcgm_structs.DCGM_DIAG_RESULT_SKIP], test)

        logger.debug(
            f"Running {test} test with injected error - ignoreErrorCodes set to same gpu and error code")
        ignoreErrorCodes = f"gpu{gpuIds[0]}:{dcgm_errors.DCGM_FR_XID_ERROR}"
        runDiagInfo = _get_run_diag_info([gpuIds[0]], ignoreErrorCodes, test)
        _run_diag_with_ignore_error_codes_error_check(
            handle, runDiagInfo, gpuIds[0], [
                dcgm_structs.DCGM_DIAG_RESULT_PASS, dcgm_structs.DCGM_DIAG_RESULT_SKIP], test)


@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_ignore_error_codes_multiple_gpus_only_one_passes(
        handle,
        gpuIds):
    if len(gpuIds) <= 1:
        test_utils.skip_test(
            "This test can be run only when there is more than 1 GPU.")

    test = "memory"
    # Inject error in both GPUs, but ignore error only on one GPU
    ignoreErrorCodes = f"gpu{gpuIds[0]}:{dcgm_errors.DCGM_FR_XID_ERROR}"
    runDiagInfo = _get_run_diag_info(
        [gpuIds[0], gpuIds[1]], ignoreErrorCodes, test)
    inject_value(handle, gpuIds[0], dcgm_fields.DCGM_FI_DEV_XID_ERROR,
                 97, 0, repeatCount=3, repeatOffset=5)
    inject_value(handle, gpuIds[1], dcgm_fields.DCGM_FI_DEV_XID_ERROR,
                 97, 0, repeatCount=3, repeatOffset=5)

    response = test_utils.action_validate_wrapper(
        runDiagInfo, handle, dcgm_structs.dcgmRunDiag_version10)
    assert response.numTests == 2, f"Expected 2 tests, got {response.numTests}"
    assert response, "Should have received a response"
    assert response.tests[0].name == "software", \
        f"The response should have contained the 'software' plugin result, instead got {response.tests[0].name}"
    assert response.tests[1].name == test, \
        f"The response should have contained the '{test}' plugin result, instead got {response.tests[0].name}"

    assert response.numResults == 4, (
        f"Expected 4 results, got {response.numResults}")

    # Skip checking software test results
    assert response.results[2].entity.entityId == gpuIds[0], (
        f"Expected GPU ID {gpuIds[0]}, got "
        f"{response.results[2].entity.entityId}")
    _assert_diag_result_with_error_check(
        response.results[2],
        [
            dcgm_structs.DCGM_DIAG_RESULT_PASS,
            dcgm_structs.DCGM_DIAG_RESULT_SKIP],
        gpuIds[0],
        response.errors,
        dcgm_errors.DCGM_FR_XID_ERROR)

    assert response.results[3].entity.entityId == gpuIds[1], (
        f"Expected GPU ID {gpuIds[1]}, got "
        f"{response.results[3].entity.entityId}")
    assert response.results[3].result in [
        dcgm_structs.DCGM_DIAG_RESULT_FAIL], (
        f"Got result {response.results[3].result}")

    errorFound = False
    for i in range(response.numErrors):
        if response.errors[i].code == dcgm_errors.DCGM_FR_XID_ERROR and response.errors[i].entity.entityId == gpuIds[1]:
            errorFound = True
        logger.debug(
            f"Error {response.errors[i].code} for entity "
            f"{response.errors[i].entity.entityId} found.")
    assert errorFound, (
        f"Expected error code {dcgm_errors.DCGM_FR_XID_ERROR} in response "
        f"for entity {gpuIds[1]}.")


def helper_dcgmi_diag_ignore_error_codes_multiple_gpus_all_pass(handle, gpuIds):
    if len(gpuIds) <= 1:
        test_utils.skip_test(
            "This test can be run only when there is more than 1 GPU.")

    test = "pcie"
    # Inject error and ignore error on both GPUs
    inject_value(handle, gpuIds[0], dcgm_fields.DCGM_FI_DEV_XID_ERROR,
                 97, 0, repeatCount=3, repeatOffset=5)
    inject_value(handle, gpuIds[1], dcgm_fields.DCGM_FI_DEV_XID_ERROR,
                 97, 0, repeatCount=3, repeatOffset=5)

    ignoreErrorCodes = (
        f"gpu{gpuIds[0]}:{dcgm_errors.DCGM_FR_XID_ERROR};"
        f"gpu{gpuIds[1]}:{dcgm_errors.DCGM_FR_XID_ERROR}")
    runDiagInfo = _get_run_diag_info(
        [gpuIds[0], gpuIds[1]], ignoreErrorCodes, test)
    response = test_utils.action_validate_wrapper(
        runDiagInfo, handle, dcgm_structs.dcgmRunDiag_version10)
    assert response.numTests == 2, f"Expected 2 tests, got {response.numTests}"
    assert response, "Should have received a response"
    assert response.tests[0].name == "software", \
        f"The response should have contained the 'software' plugin result, instead got {response.tests[0].name}"
    assert response.tests[1].name == test, \
        f"The response should have contained the '{test}' plugin result, instead got {response.tests[0].name}"

    assert response.numResults == 4, (
        f"Expected 4 results, got {response.numResults}")

    # Skip checking software test results
    assert response.results[2].entity.entityId == gpuIds[0], (
        f"Expected GPU ID {gpuIds[0]}, got "
        f"{response.results[2].entity.entityId}")
    _assert_diag_result_with_error_check(
        response.results[2],
        [
            dcgm_structs.DCGM_DIAG_RESULT_PASS,
            dcgm_structs.DCGM_DIAG_RESULT_SKIP],
        gpuIds[0],
        response.errors,
        dcgm_errors.DCGM_FR_XID_ERROR)
    assert response.results[3].entity.entityId == gpuIds[1], (
        f"Expected GPU ID {gpuIds[1]}, got "
        f"{response.results[3].entity.entityId}")
    _assert_diag_result_with_error_check(
        response.results[3],
        [
            dcgm_structs.DCGM_DIAG_RESULT_PASS,
            dcgm_structs.DCGM_DIAG_RESULT_SKIP],
        gpuIds[1],
        response.errors,
        dcgm_errors.DCGM_FR_XID_ERROR)


@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_ignore_error_codes_multiple_gpus_all_pass(handle, gpuIds):
    helper_dcgmi_diag_ignore_error_codes_multiple_gpus_all_pass(handle, gpuIds)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(320)
@test_utils.run_with_nvml_injected_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_diag_ignore_error_codes_software(handle, gpuIds):
    runDiagInfo = dcgm_structs.c_dcgmRunDiag_v10()
    runDiagInfo.version = dcgm_structs.dcgmRunDiag_version10
    runDiagInfo.groupId = dcgm_structs.DCGM_GROUP_NULL
    runDiagInfo.entityIds = str(gpuIds[0])
    runDiagInfo.ignoreErrorCodes = (
        f"gpu{gpuIds[0]}:"
        f"{dcgm_errors.DCGM_FR_ROW_REMAP_FAILURE}")
    runDiagInfo.validate = 1

    fieldId = dcgm_fields.DCGM_FI_DEV_ROW_REMAP_FAILED
    injected_value = 20  # random non-zero number
    inject_nvml_value(handle, gpuIds[0], fieldId, injected_value, 0)

    response = test_utils.action_validate_wrapper(
        runDiagInfo, handle, dcgm_structs.dcgmRunDiag_version10)

    suppressedErrorFound = False
    for i in range(response.numInfo):
        if response.info[i].msg.startswith(
                f"Suppressed error:  Page Retirement/Row Remap: GPU "
                f"{gpuIds[0]} had uncorrectable memory errors and row "
                f"remapping failed"):
            suppressedErrorFound = True
            break
        logger.debug(f"Info msg: {response.info[i].msg}")

    assert suppressedErrorFound, (
        f"Suppressed error info message not found for error code "
        f"{dcgm_errors.DCGM_FR_ROW_REMAP_FAILURE}")


def extract_line(output, line_to_extract):
    for line in output:
        if line_to_extract in line:
            return line
    return None


def helper_memory_max_free_memory_test(
        handle,
        args,
        max_free_memory_param,
        invalid=False):
    # Run the diagnostic
    dcgmi = apps.DcgmiApp(args)
    dcgmi.start(120)
    dcgmi.wait()
    if invalid:
        dcgmi.validate()

    if not invalid:
        allocated_line = extract_line(dcgmi.stdout_lines, "Allocated")
        allocated_memory_bytes = None
        if allocated_line and "bytes" in allocated_line:
            # Parse: "Allocated 265751046 bytes (6.7%)"
            import re
            match = re.search(r'Allocated (\d+) bytes', allocated_line)
            if match:
                allocated_memory_bytes = int(match.group(1))

        # Convert bytes to MB for comparison
        allocated_memory_mb = allocated_memory_bytes // (
            1024 * 1024) if allocated_memory_bytes else 0

        # Validate that allocated memory matches the max_free_memory parameter
        tolerance_mb = 1  # 1MB tolerance
        validation_passed = abs(allocated_memory_mb -
                                max_free_memory_param) <= tolerance_mb

        if not validation_passed:
            logger.info("dcgmi.stdout_lines:\n" +
                        "\n".join(dcgmi.stdout_lines))
        assert validation_passed, (
            f"Memory allocation ({allocated_memory_mb:.2f} MB) should match "
            f"requested limit ({max_free_memory_param} MB) within tolerance "
            f"({tolerance_mb} MB)")
        logger.info(
            f"Memory test passed: allocated {allocated_memory_mb:.2f} MB "
            f"(requested: {max_free_memory_param} MB)")
    else:
        expected = "Caught an exception"
        failure_line = extract_line(
            dcgmi.stdout_lines, expected)
        failure_message_found = failure_line is not None
        assert failure_message_found, (
            "Expected failure message not found in dcgmi "
            f"output: '{expected}'")
        logger.info(
            "Verified failure message for invalid max_free_memory parameter")


@test_utils.run_with_standalone_host_engine(240)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_only_with_ecc()
def test_dcgmi_diag_memory_max_free_memory_parameter(handle, gpuIds):
    # Following uses default memory size -> 97% on normal and 256MB on __DCGM_DIAG_SMALL_FB_MODE - manually tested, disabled for automation
    # ["-5", "999999", "0"]

    # Valid behaviour
    for max_free_memory_param in [0.1, 5, 100]:
        args = ["diag",
                "-i",
                str(gpuIds[0]),
                "--run",
                "memory",
                "-p",
                "memory.is_allowed=true",
                "-p",
                f"memory.max_free_memory_mb={max_free_memory_param}",
                "-v"]
        logger.info(
            f"Testing memory plugin with max_free_memory={max_free_memory_param}")
        helper_memory_max_free_memory_test(handle, args, max_free_memory_param)

    # Invalid behaviour
    for max_free_memory_param in ["abc", "ab51"]:
        args = ["diag",
                "-i",
                str(gpuIds[0]),
                "--run",
                "memory",
                "-p",
                "memory.is_allowed=true",
                "-p",
                f"memory.max_free_memory_mb={max_free_memory_param}",
                "-v"]
        logger.info(
            f"Testing failure cases with invalid max_free_memory parameters: {max_free_memory_param}")
        helper_memory_max_free_memory_test(
            handle, args, max_free_memory_param, invalid=True)


def helper_dcgmi_diag_env_var_warning_hostengine_set(handle, gpuIds):
    """
    Test that the diag command shows a warning when the CUDA_VISIBLE_DEVICES environment variable is set.
    """
    original = os.environ.get('CUDA_VISIBLE_DEVICES')

    try:
        args = ["diag", "--run", "1", "-i", str(gpuIds[0])]

        # Case 1: dcgmi=0,2, hostengine=1,2,3
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"
        _, _, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=True)
        err = "\n".join(stderr_lines)
        assert "Hostengine Process Value: 1,2,3" in err
        assert "Dcgmi Process Value: 0,2" in err
        assert "Status: Values differ between local process and hostengine" in err
        logger.info(
            "Warning message correctly displayed when CUDA_VISIBLE_DEVICES mismatch detected")

        # Case 2: dcgmi=1,2,3, hostengine=1,2,3
        os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"
        _, _, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=True)
        err = "\n".join(stderr_lines)
        assert "Hostengine Process Value: 1,2,3" in err
        assert "Dcgmi Process Value: 1,2,3" in err
        assert "Status: Values are consistent" in err
        logger.info(
            "Warning message correctly displayed when CUDA_VISIBLE_DEVICES is set and matches hostengine")

        # Case 3: unset dcgmi, hostengine=1,2,3
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        _, _, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=True)
        err = "\n".join(stderr_lines)
        assert "Environment Variable Information:" not in err
        logger.info(
            "Warning message correctly not displayed when CUDA_VISIBLE_DEVICES is unset")
    finally:
        # cleanup
        if original is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = original


@test_utils.run_with_standalone_host_engine(120,
                                            heEnv={"CUDA_VISIBLE_DEVICES": "1,2,3"})
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_env_var_warning_hostengine_set(handle, gpuIds):
    helper_dcgmi_diag_env_var_warning_hostengine_set(handle, gpuIds)


def helper_dcgmi_diag_env_var_warning_hostengine_not_set(handle, gpuIds):
    """
    Test that the diag command shows a warning when the CUDA_VISIBLE_DEVICES environment variable is not set on hostengine.
    """
    original = os.environ.get('CUDA_VISIBLE_DEVICES')

    try:
        args = ["diag", "--run", "1", "-i", str(gpuIds[0])]

        # Case 1: dcgmi=0,2, hostengine not set
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"
        _, _, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=True)
        err = "\n".join(stderr_lines)
        assert "Hostengine Process Value: (not set)" in err
        assert "Dcgmi Process Value: 0,2" in err
        assert "Status: Failed to get hostengine environment variable" in err
        logger.info(
            "Warning message correctly displayed when CUDA_VISIBLE_DEVICES mismatch detected")

        # Case 2: unset dcgmi, hostengine not set
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        _, _, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=True)
        err = "\n".join(stderr_lines)
        assert "Environment Variable Information:" not in err
        logger.info(
            "Warning message correctly not displayed when CUDA_VISIBLE_DEVICES is unset")
    finally:
        # cleanup
        if original is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = original


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_env_var_warning_hostengine_not_set(handle, gpuIds):
    helper_dcgmi_diag_env_var_warning_hostengine_not_set(handle, gpuIds)


def helper_dcgmi_diag_h(handle, gpuIds):
    '''
    Test that dcgmi diag -h command line argument works.
    '''
    args = ["diag", "-h"]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=True)
    _assert_valid_dcgmi_help_results(
        args, retValue, stdout_lines, stderr_lines)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_diag_h(handle, gpuIds):
    helper_dcgmi_diag_h(handle, gpuIds)


def helper_dcgmi_diag_help(handle, gpuIds):
    '''
    Test that dcgmi diag --help command line argument works.
    '''
    args = ["diag", "--help"]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=True)
    _assert_valid_dcgmi_help_results(
        args, retValue, stdout_lines, stderr_lines)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
def test_dcgmi_diag_help(handle, gpuIds):
    helper_dcgmi_diag_help(handle, gpuIds)


def helper_extract_warning_message(stderr_lines):
    warning_found = False
    for line in stderr_lines:
        if "WARNING: You are using a DCGM installation with limited functionality that does not offer diagnostic capabilities." in line:
            warning_found = True
            break
    return warning_found


def helper_dcgmi_diag_removed_env_var_negative(handle, gpuIds):
    """
    Test DCGM_DIAG_REMOVED env var not set
    """
    args = ["diag", "--run", "1", "-i", str(gpuIds[0])]
    _, _, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=True)

    # Check that the warning message does NOT appear in stderr
    warning_found = helper_extract_warning_message(stderr_lines)

    assert not warning_found, f"Unexpected warning message found in stderr when DCGM_DIAG_REMOVED is not set. stderr: {stderr_lines}"
    logger.info(
        "No warning message displayed when DCGM_DIAG_REMOVED is not set, as expected")


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_removed_env_var_negative(handle, gpuIds):
    helper_dcgmi_diag_removed_env_var_negative(handle, gpuIds)


def helper_dcgmi_diag_removed_env_var_positive(handle, gpuIds):
    """
    Test DCGM_DIAG_REMOVED env var set (should show warning)
    """
    args = ["diag", "--run", "1", "-i", str(gpuIds[0])]
    _, _, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=True)

    # Check that the warning message DOES appear in stderr
    warning_found = helper_extract_warning_message(stderr_lines)

    assert warning_found, f"Expected warning message not found in stderr when DCGM_DIAG_REMOVED is set. stderr: {stderr_lines}"
    logger.info(
        "Warning message correctly displayed when DCGM_DIAG_REMOVED is set")


@test_utils.run_with_standalone_host_engine(120,
                                            heEnv={"DCGM_DIAG_REMOVED": "1"})
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_diag_removed_env_var_positive(handle, gpuIds):
    helper_dcgmi_diag_removed_env_var_positive(handle, gpuIds)


@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_dcgmi_diag_software_memory_health(handle, gpuIds):
    """
    Test dcgmi diag software test detects unrepairable memory flag using NVML injection.
    """
    gpuId = gpuIds[3]
    fieldId = dcgm_fields.DCGM_FI_DEV_MEMORY_UNREPAIRABLE

    memory_health_str = "Memory Health"
    faulty_memory_str = "faulty memory"

    # Software test should not have memory error (it might have other errors)
    args = ["diag", "--run", "1", "-i", str(gpuId)]
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=True)

    all_output = stdout_lines + stderr_lines
    memory_health_line = extract_line(all_output, memory_health_str)
    faulty_memory_line = extract_line(all_output, faulty_memory_str)

    if memory_health_line is not None or faulty_memory_line is not None:
        assert False, f"Did not expect {memory_health_str} or {faulty_memory_str} error without injection. Line found: {memory_health_line}, {faulty_memory_line}"

    # Inject unrepairable memory present (value = 1)
    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_UNREPAIRABLEMEMORYSTATUS
    injectedRet.values[0].value.UnrepairableMemoryStatus.version = 0x1000008
    injectedRet.values[0].value.UnrepairableMemoryStatus.bUnrepairableMemory = 1
    injectedRet.valueCount = 1

    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuId, "UnrepairableMemoryFlag", None, 0, injectedRet)
    assert ret == dcgm_structs.DCGM_ST_OK, f"NVML injection failed with status {ret}"

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    dcgm_agent_internal.dcgmWatchFieldValue(
        dcgmHandle.handle, gpuId, fieldId, 60000000, 3600.0, 0)
    dcgmSystem.UpdateAllFields(1)

    # Validate injection
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        dcgmHandle.handle, gpuId, [fieldId])
    logger.info(
        f"Unrepairable memory flag value: {values[0].value.i64} (expected 1)")

    # Software test should have memory health error (it might have other error
    # also)
    retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
        args, validate=True)
    assert retValue != 0, f"Expected dcgmi diag to fail due to unrepairable memory flag, but it passed. stdout: {stdout_lines}"

    all_output = stdout_lines + stderr_lines
    memory_health_line = extract_line(all_output, memory_health_str)
    faulty_memory_line = extract_line(all_output, faulty_memory_str)

    assert memory_health_line and faulty_memory_line, f"Expected to find both {memory_health_str} and {faulty_memory_str} error in dcgmi output. stdout: {stdout_lines}, stderr: {stderr_lines}"


def inject_value_and_wait(
        handle,
        gpuId,
        fieldId,
        value,
        max_wait=2.0,
        poll_interval=0.1):
    """Inject a value and wait for it to be readable with timeout."""
    inject_value(handle, gpuId, fieldId, value, 0, verifyInsertion=True)

    start_time = time.time()
    while (time.time() - start_time) < max_wait:
        dcgm_agent.dcgmUpdateAllFields(handle, 1)
        fieldValues = dcgm_agent_internal.dcgmGetLatestValuesForFields(handle, gpuId, [
                                                                       fieldId])
        if fieldValues[0].status == dcgm_structs.DCGM_ST_OK and fieldValues[0].value.i64 == value:
            return True
        time.sleep(poll_interval)

    return False


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_if_mig_is_disabled()
def test_dcgmi_pcie_with_gemm_failure(handle, gpuIds):
    """
    Test that PCIe correctable errors occurring during GEMM execution are detected
    and cause failure when aer_threshold is exceeded.

    Injects errors every 200ms during a 5-second GEMM test with aer_threshold=1.
    The high injection rate is needed to win the race against the plugin's
    5-second field watch interval that overwrites injected values with real
    driver values.
    """
    if len(gpuIds) < 1:
        test_utils.skip_test("At least 1 GPU is required")

    gpuId = gpuIds[0]
    fieldId = dcgm_fields.DCGM_FI_DEV_PCIE_CORRECTABLE_ERROR_TOTAL

    # Watch field and check if supported.
    # Use a long update interval (600s) to avoid the host engine's periodic
    # driver updates from overwriting our injected values. The PCIe plugin's
    # own watch uses a 5s interval; injecting faster than that (every 200ms)
    # ensures injected values dominate the cache.
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgm_agent_internal.dcgmWatchFieldValue(
        dcgmHandle.handle, gpuId, fieldId, 600000000, 3600.0, 0)
    dcgmHandle.GetSystem().UpdateAllFields(1)

    fieldValues = dcgm_agent_internal.dcgmGetLatestValuesForFields(handle, gpuId, [
                                                                   fieldId])
    if fieldValues[0].status == dcgm_structs.DCGM_ST_NOT_SUPPORTED:
        test_utils.skip_test(
            f"GPU {gpuId} does not support DCGM_FI_DEV_PCIE_CORRECTABLE_ERROR_TOTAL")
    if fieldValues[0].status == dcgm_structs.DCGM_ST_OK and fieldValues[0].value.i64 > 0:
        test_utils.skip_test(
            f"GPU {gpuId} has {fieldValues[0].value.i64} pre-existing "
            f"correctable errors")

    # Start with 0 errors and wait for injection to be processed
    if not inject_value_and_wait(handle, gpuId, fieldId, 0):
        logger.warning(f"Could not verify injection for field {fieldId}")

    # Background thread to inject errors continuously
    injection_active = threading.Event()
    injection_active.set()
    error_counter = [0]

    def inject_errors_continuously():
        while injection_active.is_set():
            error_counter[0] += 1
            inject_value(handle, gpuId, fieldId,
                         error_counter[0], 0, verifyInsertion=True)
            if error_counter[0] % 5 == 0:
                logger.debug(f"Injected error #{error_counter[0]}")
            time.sleep(0.2)

    injection_thread = threading.Thread(
        target=inject_errors_continuously, daemon=True)
    injection_thread.start()

    try:
        args = [
            "diag",
            "--run",
            "pcie",
            "-i",
            str(gpuId),
            "-p",
            "pcie.aer_threshold=1;pcie.test_duration=5;pcie.is_allowed=true;pcie.test_with_gemm=true"]

        retValue, stdout_lines, stderr_lines = test_utils.run_dcgmi_command(
            args, validate=True)

        # Stop injection and print results
        injection_active.clear()
        injection_thread.join(timeout=2)

        logger.debug("=" * 80)
        logger.debug(
            f"Test completed. Return code: {retValue}, Errors injected: "
            f"{error_counter[0]}")
        for line in stdout_lines:
            logger.debug(line)
        logger.debug("=" * 80)

        # Validate test failed due to AER threshold violation
        assert retValue != 0, (
            f"Test should FAIL with aer_threshold=1 and "
            f"{error_counter[0]} injected errors")

        all_output = ' '.join(stdout_lines + stderr_lines).lower()
        assert any(
            keyword in all_output for keyword in [
                "pcie", "replay", "correctable", "aer"]), "Expected PCIe/AER error in output"

    finally:
        if injection_active.is_set():
            injection_active.clear()
            injection_thread.join(timeout=2)

        if not inject_value_and_wait(handle, gpuId, fieldId, 0):
            logger.warning(
                f"Could not verify cleanup injection for field {fieldId}")
