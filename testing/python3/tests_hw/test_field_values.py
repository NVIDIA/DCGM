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


def test_dcgm_values_since_agent():
    trampoline()


def test_dcgm_values_since_remote():
    trampoline()


def test_dcgm_values_since_entities_agent():
    trampoline()


def test_dcgm_values_since_entities_remote():
    trampoline()


def test_dcgm_entity_get_latest_values_embedded():
    trampoline()


def test_dcgm_entities_get_latest_values_embedded():
    trampoline()


def test_dcgm_live_accounting_data():
    trampoline()


def test_dcgm_values_pid_stats_embedded():
    trampoline()


def test_dcgm_live_pid_stats_remote():
    trampoline()


def test_dcgm_values_pid_stats_realtime_embedded():
    trampoline()


def test_dcgm_values_pid_stats_realtime_remote():
    trampoline()


def test_dcgm_values_job_stats_remove():
    trampoline()


def test_dcgm_values_job_stats_get():
    trampoline()


def test_dcgm_fields_all_fieldids_valid():
    trampoline()


def test_dcgm_verify_manual_mode_behavior():
    trampoline()


def test_dcgm_verify_auto_mode_behavior():
    trampoline()


def test_dcgm_device_attributes_v3():
    trampoline()


def test_dcgm_device_attributes_bad_gpuid():
    trampoline()


def test_dcgm_nvlink_throughput():
    trampoline()


def test_cx_monitoring_live():
    trampoline()


def test_nvlink_count_aggregate_behavior_real_hardware():
    trampoline()


def test_nvlink_count_perlink_real_hardware():
    trampoline()
