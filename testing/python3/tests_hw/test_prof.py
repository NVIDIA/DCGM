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


def test_dcgm_prof_get_supported_metric_groups_sanity():
    trampoline()


def test_dcgm_prof_watch_fields_sanity():
    trampoline()


def test_dcgm_prof_requires_root_privileges():
    trampoline()


def test_dcgm_prof_all_supported_fields_watchable():
    trampoline()


def test_dcgm_prof_watch_multipass():
    trampoline()


def test_dcgm_prof_watch_fields_multi_user():
    trampoline()


def test_dcgm_prof_with_dcgmreader():
    trampoline()


def test_dcgm_prof_initial_valid_record():
    trampoline()


def test_dcgm_prof_multi_pause_resume():
    trampoline()


def test_dcgm_prof_pause_resume_values():
    trampoline()


def test_dcgmproftester_non_validation():
    trampoline()


def test_dcgmproftester_gr_active():
    trampoline()


def test_dcgmproftester_h():
    trampoline()


def test_dcgmproftester_help():
    trampoline()


def test_dcgmproftester_sm_active():
    trampoline()


def test_dcgmproftester_sm_occupancy():
    trampoline()


def test_dcgmproftester_tensor_active():
    trampoline()


def test_dcgmproftester_fp64_active():
    trampoline()


def test_dcgmproftester_fp32_active():
    trampoline()


def test_dcgmproftester_fp32_active_cublas():
    trampoline()


def test_dcgmproftester_fp16_active():
    trampoline()


def test_dcgmproftester_pcie_rx():
    trampoline()


def test_dcgmproftester_pcie_tx():
    trampoline()


def test_dcgmproftester_nvlink_rx():
    trampoline()


def test_dcgmproftester_nvlink_tx():
    trampoline()


def test_dcgmproftester_nvlink_and_other():
    trampoline()


def test_dcgmproftester_parallel_gpus():
    trampoline()


def test_dcgm_prof_global_pause_resume_values():
    trampoline()
