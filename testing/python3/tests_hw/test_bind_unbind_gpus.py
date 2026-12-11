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


def test_bind_unbind_gpu_status_live():
    trampoline()


def test_bind_unbind_gpu_index_order_remain_the_same_live():
    trampoline()


def test_dcgm_attach_driver_when_nvml_is_loaded():
    trampoline()


def test_dcgm_detach_driver_when_nvml_is_not_loaded():
    trampoline()


def test_dcgm_attach_detach_driver():
    trampoline()


def test_dcgm_add_inactive_gpu_to_group_will_fail_live():
    trampoline()


def test_dcgm_field_watch_inactive_to_active_live():
    trampoline()


def test_dcgm_field_watch_on_meta_group_will_affect_on_new_attached_gpus_live():
    trampoline()


def test_dcgm_field_watch_on_meta_group_will_not_add_to_new_attached_gpus_if_unwatch_is_called():
    trampoline()


def test_dcgm_field_watch_meta_group_when_existing_gpu_is_attached():
    trampoline()


def test_diag_should_only_run_on_active_gpus_live():
    trampoline()


def test_diag_should_be_stopped_when_gpu_is_attached():
    trampoline()


def test_diag_should_be_stopped_when_gpu_is_attached_live():
    trampoline()


def test_diag_should_be_stopped_when_detach_driver():
    trampoline()


def test_diag_should_be_stopped_when_gpu_is_detached():
    trampoline()


def test_diag_should_be_stopped_when_gpu_is_detached_live():
    trampoline()


def test_dcgm_health_watch_on_meta_group_will_affect_on_new_attached_gpus_live():
    trampoline()


def test_dcgm_health_will_not_report_incident_for_inactive_gpus_live():
    trampoline()


def test_dcgm_policy_on_meta_group_will_affect_on_new_attached_gpus_live():
    trampoline()


def test_dcgm_policy_will_affect_on_alive_gpus_live():
    trampoline()


def test_dcgm_policy_on_meta_group_will_not_affect_on_new_attached_gpus_after_unregister_live():
    trampoline()


def test_dcgm_policy_on_normal_group_will_not_affect_on_new_attached_gpus_live():
    trampoline()


def test_dcgm_gpu_index_and_nvml_index_mapping_live():
    trampoline()


def test_topology_device_with_detached_gpu_live():
    trampoline()


def test_select_gpus_by_topology_with_detached_gpu_live():
    trampoline()


def test_dcgm_field_bind_unbind_event_gpu_is_unbound_bound_live():
    trampoline()


def test_dcgm_field_bind_unbind_event_detach_attach_driver():
    trampoline()


def test_group_manager_will_remove_detached_gpu_from_group_live():
    trampoline()


def test_dcgm_load_module_when_gpu_is_detached():
    trampoline()


def test_diag_some_requested_gpus_detached_live():
    trampoline()


def test_diag_all_requested_gpus_detached_live():
    trampoline()


def test_dcgm_prof_gpu_watch_should_not_be_resumed_when_gpu_is_detached():
    trampoline()


def test_dcgm_prof_gpu_watch_should_not_be_resumed_when_gpu_is_detached_live():
    trampoline()


def test_dcgm_prof_gpu_watch_should_be_resumed_when_gpu_is_still_attached():
    trampoline()


def test_dcgm_prof_field_should_be_blank_when_gpu_is_detached():
    trampoline()


def test_dcgm_prof_on_all_gpus_should_be_resumed():
    trampoline()


def test_dcgm_prof_on_all_gpus_should_be_resumed_live():
    trampoline()


def test_dcgmi_diag_with_one_gpu_detached_live():
    trampoline()


def test_dcgmi_discovery_shows_detached_gpu_status_live():
    trampoline()


def test_dcgmi_discovery_detached_status_after_detach_driver():
    trampoline()


def test_get_nvlink_status_api_with_detached_gpu_live():
    trampoline()
