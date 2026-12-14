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


def test_dcgm_action_stats_file_present_standalone_with_service_account():
    trampoline()


def test_dcgm_action_stats_file_present_standalone():
    trampoline()


def test_dcgm_action_string_stats_file_present_standalone_with_service_account():
    trampoline()


def test_dcgm_action_string_stats_file_present_standalone():
    trampoline()


def test_dcgm_action_stats_basics_targeted_power_standalone_with_service_account():
    trampoline()


def test_dcgm_action_stats_basics_targeted_power_standalone():
    trampoline()


def test_dcgm_action_stats_basics_targeted_stress_standalone_with_service_account():
    trampoline()


def test_dcgm_action_stats_basics_targeted_stress_standalone():
    trampoline()


def test_dcgm_action_stats_basics_pcie_standalone_with_service_account():
    trampoline()


def test_dcgm_action_stats_basics_pcie_standalone():
    trampoline()


def test_dcgm_action_stats_basics_nvbandwidth_standalone_with_service_account():
    trampoline()


def test_dcgm_action_stats_basics_nvbandwidth_standalone():
    trampoline()


def test_diag_stats_bad_statspath_standalone_with_service_account():
    trampoline()


def test_diag_stats_bad_statspath_standalone():
    trampoline()
