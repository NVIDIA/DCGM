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

# These tests run on physical hardware GPUs: they have no trampoline()
# counterpart under tests_mock (they are either unmocked, or mocked there with
# injection decorators). They trampoline to the versions under tests.

from test_utils import trampoline


def test_dcgmi_diag_reuses_existing_nvvs_directory_for_service_account():
    trampoline()


def test_dcgmi_cpu_group():
    trampoline()


def test_dcgmi_config():
    trampoline()


def test_dcgmi_health():
    trampoline()


def test_dcgmi_discovery():
    trampoline()


def test_dcgmi_discovery_cpus():
    trampoline()


def test_dcgmi_discovery_can_list_cx_live():
    trampoline()


def test_dcgmi_diag():
    trampoline()


def test_dcgmi_diag_multiple_iterations():
    trampoline()


def test_dcgmi_stats():
    trampoline()


def test_dcgmi_nvlink():
    trampoline()


def test_dcgmi_dmon_gpu_link_per_link():
    trampoline()


def test_dcgmi_dmon_prm_link_boundary_injection():
    trampoline()


def test_dcgmi_dmon_live_prm_api_link_boundary_behavior():
    trampoline()


def test_dcgmi_dmon_live_prm_gpu_link_boundary_behavior():
    trampoline()


def test_dcgmi_nvlink_nvswitches():
    trampoline()


def test_dcgmi_modules():
    trampoline()


def test_dcgmi_profile():
    trampoline()


def test_dcgmi_profile_affected_by_gpm():
    trampoline()


def test_dcgmi_test_introspect():
    trampoline()


def test_dcgmi_test_inject():
    trampoline()


def test_dcgmi_diag_status_r1():
    trampoline()


def test_dcgmi_diag_status_r2():
    trampoline()


def test_dcgmi_diag_status_r_memory():
    trampoline()


def test_dcgmi_diag_status_r_memory_error():
    trampoline()


def test_dcgmi_diag_status_with_injected_gpu_r1():
    trampoline()


def test_dcgmi_diag_ignore_error_codes():
    trampoline()


def test_dcgmi_diag_ignore_error_codes_multiple_gpus_only_one_passes():
    trampoline()


def test_dcgmi_diag_ignore_error_codes_multiple_gpus_all_pass():
    trampoline()


def test_dcgmi_diag_memory_max_free_memory_parameter():
    trampoline()


def test_dcgmi_diag_env_var_warning_hostengine_set():
    trampoline()


def test_dcgmi_diag_env_var_warning_hostengine_not_set():
    trampoline()


def test_dcgmi_diag_h():
    trampoline()


def test_dcgmi_diag_help():
    trampoline()


def test_dcgmi_diag_memory_bw_memory_size_test():
    trampoline()


def test_dcgmi_diag_removed_env_var_negative():
    trampoline()


def test_dcgmi_diag_removed_env_var_positive():
    trampoline()


def test_dcgmi_pcie_with_gemm_failure():
    trampoline()
