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

import os
import tempfile
import uuid

import apps
import DcgmDiag
import dcgm_errors
import dcgm_field_injection_helpers
import dcgm_fields
import dcgm_structs
import logger
import pydcgm
import test_utils
import test_helpers.helper_error_thresholds


def _start_hostengine_expecting_failure(thresholdsFile):
    """Start a host engine against thresholdsFile and check why it refused to start."""
    hostEngine = apps.NvHostEngineApp(
        heEnv=test_helpers.helper_error_thresholds.HE_Env_File(thresholdsFile))

    try:
        hostEngine.start(timeout=15)
    except RuntimeError:
        output = "\n".join(hostEngine.stdout_lines + hostEngine.stderr_lines)

        assert test_helpers.helper_error_thresholds.LOAD_FAILURE_MESSAGE in output, \
            "The host engine failed for another reason: %s" % output
        assert thresholdsFile in output, \
            "The reported failure names another file: %s" % output

        return output

    hostEngine.terminate()
    hostEngine.validate()
    raise AssertionError(
        "The host engine started with error-threshold file %s" % thresholdsFile)


def _reset_retired_pages(handle, gpuId):
    """Clear both retired page counts so the total is only what a test injects."""
    for fieldId in (dcgm_fields.DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL,
                    dcgm_fields.DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL):
        dcgm_field_injection_helpers.inject_value(
            handle, gpuId, fieldId, 0, -30, verifyInsertion=True)


def _memory_health_group(handle, gpuId):
    """A group watching memory health for one GPU, with no retired pages recorded."""
    handleObj = pydcgm.DcgmHandle(handle=handle)
    groupObj = handleObj.GetSystem().GetEmptyGroup("error-thresholds")
    groupObj.AddGpu(gpuId)
    groupObj.health.Set(dcgm_structs.DCGM_HEALTH_WATCH_MEM)

    _reset_retired_pages(handle, gpuId)

    return groupObj


def _retired_pages_limit_reported(handle, groupObj, gpuId, retiredPages):
    """Inject a retired page count and report whether the limit was reported."""
    dcgm_field_injection_helpers.inject_value(
        handle, gpuId, dcgm_fields.DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL,
        retiredPages, -30, verifyInsertion=True)

    response = groupObj.health.Check(dcgm_structs.dcgmHealthResponse_version5)

    for i in range(response.incidentCount):
        if response.incidents[i].error.code == dcgm_errors.DCGM_FR_RETIRED_PAGES_LIMIT:
            return True
    return False


def _check_threshold_boundary(handle, gpuId, threshold):
    """Check the boundary of a retired pages threshold."""
    groupObj = _memory_health_group(handle, gpuId)

    assert not _retired_pages_limit_reported(handle, groupObj, gpuId, threshold - 1), \
        "A count below the threshold of %d was reported" % threshold

    assert _retired_pages_limit_reported(handle, groupObj, gpuId, threshold), \
        "A count reaching the threshold of %d was not reported" % threshold


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus()
def test_error_thresholds_default_file_is_used(handle, gpuIds):
    """
    Test that a host engine started without an override compares against the value the
    default file declares, on both sides of the threshold.
    """
    _check_threshold_boundary(
        handle, gpuIds[0],
        test_helpers.helper_error_thresholds.value_of(
            test_helpers.helper_error_thresholds.MAX_RETIRED_PAGES))


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(
    120, heEnv=test_helpers.helper_error_thresholds.HE_Env("tuned"))
@test_utils.run_with_injection_gpus()
def test_error_thresholds_env_var_overrides_default_file(handle, gpuIds):
    """
    Test that DCGM_ERROR_THRESHOLDS_FILE selects the file the host engine loads, using a
    count that the default file would report but the override does not.
    """
    defaultValue = test_helpers.helper_error_thresholds.value_of(
        test_helpers.helper_error_thresholds.MAX_RETIRED_PAGES)
    tuned = test_helpers.helper_error_thresholds.TUNED_MAX_RETIRED_PAGES
    assert defaultValue < tuned, \
        "The tuned value must be above the default one for this test to mean anything"

    gpuId = gpuIds[0]
    groupObj = _memory_health_group(handle, gpuId)

    assert not _retired_pages_limit_reported(handle, groupObj, gpuId, defaultValue), \
        "A count of %d was reported against the overridden threshold of %d" % (
            defaultValue, tuned)


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(
    120, heEnv=test_helpers.helper_error_thresholds.HE_Env("tuned"))
@test_utils.run_with_injection_gpus()
def test_error_thresholds_health_uses_the_loaded_value(handle, gpuIds):
    """
    Test that the health module compares against the loaded value by checking both
    sides of the tuned threshold.
    """
    _check_threshold_boundary(
        handle, gpuIds[0],
        test_helpers.helper_error_thresholds.TUNED_MAX_RETIRED_PAGES)


# NO HARDWARE

def test_error_thresholds_missing_file_exits_hostengine():
    """
    Test that the host engine refuses to start when the error-threshold file the
    environment names does not exist.
    """
    missingPath = os.path.join(
        tempfile.gettempdir(),
        "dcgm_error_thresholds_missing_%s.yaml" % uuid.uuid4().hex)

    logger.info("Host engine output: %s" %
                _start_hostengine_expecting_failure(missingPath))


# NO HARDWARE

def test_error_thresholds_malformed_file_exits_hostengine():
    """
    Test that the host engine refuses to start when the error-threshold file cannot be
    parsed.
    """
    malformed = test_helpers.helper_error_thresholds.write_file(
        "spec: dcgm-error-thresholds-v1\ncommon_thresholds: [\n",
        "dcgm_error_thresholds_malformed.yaml")
    try:
        logger.info("Host engine output: %s" %
                    _start_hostengine_expecting_failure(malformed))
    finally:
        os.remove(malformed)


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(
    120, heEnv=test_helpers.helper_error_thresholds.HE_Env("checksum"))
@test_utils.run_with_injection_gpus()
def test_error_thresholds_checksum_mismatch_aborts_nvvs(handle, gpuIds):
    """
    Test that nvvs refuses to run when the error-threshold file changed after the host
    engine computed its checksum.
    """
    tunedFile = test_helpers.helper_error_thresholds.mode_file("checksum")
    with open(tunedFile, "a", encoding="utf-8") as thresholdsFile:
        thresholdsFile.write("\n# changed after the host engine loaded it\n")

    dd = DcgmDiag.DcgmDiag(gpuIds=[gpuIds[0]], testNamesStr="software")
    dd.UseFakeGpus()

    try:
        test_utils.diag_execute_wrapper(dd, handle)
    except dcgm_structs.DCGMError as e:
        assert test_helpers.helper_error_thresholds.CHECKSUM_FAILURE_MESSAGE in str(e), \
            "The diagnostic failed for another reason: %s" % e
        return

    raise AssertionError(
        "The diagnostic ran with a stale error-threshold checksum")
