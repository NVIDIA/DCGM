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


def test_multiple_xid_errors():
    trampoline()


def test_thermal_violations_standalone():
    trampoline()


def test_silent_thermal_violations_standalone():
    trampoline()


def test_dcgm_diag_clocks_event_mask_fail_hw_slowdown():
    trampoline()


def test_run_injection():
    trampoline()


def test_dcgm_diag_clocks_event_mask_ignore_hw_slowdown():
    trampoline()


def test_dcgm_diag_clocks_event_mask_ignore_hw_slowdown_string():
    trampoline()


def test_dcgm_diag_clocks_event_mask_fail_double_inject_ignore_one():
    trampoline()


def test_dcgm_diag_context_create():
    trampoline()


def test_dcgm_diag_pcie_failure():
    trampoline()


def test_dcgm_diag_pcie_failure_symbol_errors():
    trampoline()


def test_dcgm_diag_clocks_event_mask_fail_double_inject_ignore_one_string():
    trampoline()


def test_dcgm_diag_clocks_event_mask_fail_ignore_different_clocks_event():
    trampoline()


def test_dcgm_diag_clocks_event_mask_fail_ignore_different_clocks_event_string():
    trampoline()


def test_dcgm_diag_clocks_event_mask_pass_no_clocks_event():
    trampoline()


def test_dcgm_diag_stop_on_signal_standalone():
    trampoline()


def test_dcgm_diag_stop_on_interrupt_signals_dcgmi_embedded_itself():
    trampoline()


def test_dcgm_diag_verify_log_file_creation_standalone():
    trampoline()


def test_dcgm_diag_clocks_event_masking_failures_standalone():
    trampoline()


def test_dcgm_diag_handle_concurrency_standalone():
    trampoline()


def test_dcgm_diag_per_gpu_responses_standalone_api():
    trampoline()


def test_dcgm_diag_per_gpu_responses_standalone_dcgmi():
    trampoline()


def test_dcgm_diag_memtest_fails_standalone_dcgmi():
    trampoline()


def test_diagnostic_config_usage_standalone():
    trampoline()


def test_memtest_failures_standalone():
    trampoline()


def test_dcgm_short_memtest_run():
    trampoline()


def test_dcgm_diag_output():
    trampoline()


def test_dcgm_short_diagnostic_run():
    trampoline()


def test_dcgm_diag_hbm_temperature_fail():
    trampoline()


def test_dcgm_diag_hbm_temperature_pass():
    trampoline()


def test_dcgm_diag_timing_out():
    trampoline()


def test_dcgm_diag_will_fill_cpu_serials():
    trampoline()


def test_dcgm_diag_will_display_num_cpu():
    trampoline()


def test_dcgm_diag_nvbandwidth_env_var_restoration():
    trampoline()


def test_dcgm_nvbandwidth_log_file_creation():
    trampoline()


def test_dcgm_diag_stop_when_dcgmi_gets_killed():
    trampoline()


def test_dcgm_diag_when_already_running():
    trampoline()


def test_dcgm_diag_heartbeat_timeout():
    trampoline()


def test_dcgm_diag_pcie_correctable_errors_default_threshold():
    trampoline()


def test_dcgm_diag_pcie_correctable_errors_positive_threshold():
    trampoline()


def test_dcgm_diag_pcie_correctable_errors_negative_threshold():
    trampoline()
