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


def test_dcgm_connect_validate():
    trampoline()


def test_dcgm_get_device_attributes_validate():
    trampoline()


def test_dcgm_group_get_info_validate():
    trampoline()


def test_dcgm_field_group_get_info_validate():
    trampoline()


def test_dcgm_field_group_get_all_validate():
    trampoline()


def test_dcgm_config_set_validate():
    trampoline()


def test_dcgm_config_get_validate():
    trampoline()


def test_dcgm_policy_get_validate():
    trampoline()


def test_dcgm_health_check_validate():
    trampoline()


def test_dcgm_run_diagnostic_validate():
    trampoline()


def test_dcgm_get_pid_info_validate():
    trampoline()


def test_dcgm_job_get_stats_validate():
    trampoline()


def test_dcgm_introspect_get_hostengine_memory_usage_validate():
    trampoline()


def test_dcgm_introspect_get_hostengine_cpu_utilization_validate():
    trampoline()


def test_dcgm_get_vgpu_device_attributes_validate():
    trampoline()


def test_dcgm_get_vgpu_instance_attributes_validate():
    trampoline()


def test_dcgm_vgpu_config_set_validate():
    trampoline()


def test_dcgm_vgpu_config_get_validate():
    trampoline()
