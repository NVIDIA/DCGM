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


def test_nvvs_plugin_fail_early_diagnostic_standalone():
    trampoline()


def test_nvvs_plugin_fail_early_targeted_stress_standalone():
    trampoline()


def test_nvvs_plugin_fail_early_targeted_power_standalone():
    trampoline()


def test_nvvs_plugin_fail_early_two_tests_standalone():
    trampoline()


def test_nvvs_plugin_software_inforom_embedded():
    trampoline()


def test_software_on_fabric_manager():
    trampoline()


def test_nvvs_plugin_skip_memtest_if_pre_defined_errors_present():
    trampoline()


def test_nvvs_plugin_skip_memtest_if_all_entities_have_pre_defined_errors_present():
    trampoline()


def test_nvvs_executes_directly():
    trampoline()


def test_software_parameters():
    trampoline()


def test_software_gpu_recovery_action_fail_nvml():
    trampoline()
