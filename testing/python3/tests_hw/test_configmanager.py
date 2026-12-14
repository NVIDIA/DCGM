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


def test_dcgm_config_standalone_get_devices():
    trampoline()


def test_dcgm_config_standalone_get_attributes():
    trampoline()


def test_dcgm_config_set_standalone():
    trampoline()


def test_dcgm_config_get_standalone():
    trampoline()


def test_dcgm_gpu_workload_power_profiles():
    trampoline()


def test_dcgm_config_enforce_standalone():
    trampoline()


def test_dcgm_config_powerbudget_standalone():
    trampoline()


def test_dcgm_config_power_enforce_standalone():
    trampoline()


def test_dcgm_default_status_handler():
    trampoline()


def test_dcgm_configure_ecc_mode():
    trampoline()


def test_dcgm_port_standalone():
    trampoline()


def test_dcgm_verify_sync_boost_single_gpu_standalone():
    trampoline()


def test_dcgm_verify_sync_boost_multi_gpu_standalone():
    trampoline()


def test_dcgm_error_code_propagation():
    trampoline()
