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

# All these tests are independent of hardware and trampoline to legacy versions
# of these tests under tests.

from tests.test_policy import helper_dcgm_policy_get_with_some_gpus_standalone

import test_utils
from test_utils import trampoline  # For introspection


def test_dcgm_policy_ecc_delta_detection():
    trampoline()


def test_dcgm_policy_nvlink_delta_detection():
    trampoline()


def test_dcgm_policy_pcie_delta_detection():
    trampoline()


def test_dcgm_policy_inject_thermalerror_standalone():
    trampoline()


def test_dcgm_policy_inject_powererror_standalone():
    trampoline()


def test_dcgm_policy_inject_retiredpages_standalone():
    trampoline()


def test_dcgm_policy_inject_pcierror_standalone():
    trampoline()


def test_dcgm_policy_inject_xiderror_standalone():
    trampoline()


def test_dcgm_policy_inject_nvlinkerror_standalone():
    trampoline()


def test_dcgm_policy_inject_eccerror_standalone():
    trampoline()


def test_dcgm_policy_set_get_violation_policy_standalone():
    trampoline()


def test_dcgm_policy_reg_unreg_for_policy_update_standalone():
    trampoline()


def test_dcgm_policy_negative_register_standalone():
    trampoline()


def test_dcgm_policy_negative_unregister_standalone():
    trampoline()


def test_dcgm_policy_get_with_no_gpus_standalone():
    trampoline()


def test_dcgm_field_policy_violation():
    trampoline()


def test_dcgm_field_policy_disabled():
    trampoline()


def test_dcgm_field_policy_wrong_gpu():
    trampoline()


def test_dcgm_field_policy_callback():
    trampoline()


def test_dcgm_field_policy_callback_delivers_each_entity():
    trampoline()


def test_dcgm_field_policy_rate_limit_is_preserved():
    trampoline()


def test_dcgm_field_policy_enable_disable_and_delete():
    trampoline()


def test_dcgm_field_policy_modify_and_get_all():
    trampoline()


def test_dcgm_field_policy_import():
    trampoline()


def test_dcgm_field_policy_import_exposes_parse_counts_on_reject():
    trampoline()


def test_dcgmi_field_policy_import_rejects_invalid_yaml():
    trampoline()


def test_dcgm_field_policy_writes_violation_file():
    trampoline()


def test_dcgm_field_policy_violation_file_rotates():
    trampoline()


def test_dcgmi_field_policy_writes_violation_file():
    trampoline()


@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine(40)
@test_utils.run_with_nvml_injected_gpus()
def test_dcgm_policy_get_with_some_gpus_standalone(handle, gpuIds):
    helper_dcgm_policy_get_with_some_gpus_standalone(handle, gpuIds)


def test_dcgm_field_policy_rate_limit_controls_violation_delivery():
    trampoline()


def test_dcgm_field_policy_zero_rate_limit_records_every_violation():
    trampoline()


def test_dcgmi_field_policy_all_gpus_watch_json():
    trampoline()


def test_dcgmi_field_policy_concurrent_creates_different_fields():
    trampoline()


def test_dcgmi_field_policy_concurrent_creates_same_field_duplicate_rejection():
    trampoline()


def test_dcgmi_field_policy_create_changed_without_threshold():
    trampoline()


def test_dcgmi_field_policy_create_disabled_then_enable():
    trampoline()


def test_dcgmi_field_policy_create_list_get_delete():
    trampoline()


def test_dcgmi_field_policy_disable_then_enable_controls_violations():
    trampoline()


def test_dcgmi_field_policy_explicit_gpu_entity_syntax():
    trampoline()


def test_dcgmi_field_policy_import_and_delete_all():
    trampoline()


def test_dcgmi_field_policy_import_failure():
    trampoline()


def test_dcgmi_field_policy_invalid_policy_id_failures():
    trampoline()


def test_dcgmi_field_policy_malformed_import_failure():
    trampoline()


def test_dcgmi_field_policy_modify_enable_disable():
    trampoline()


def test_dcgmi_field_policy_modify_name_and_entities():
    trampoline()


def test_dcgmi_field_policy_multiple_entity_violations():
    trampoline()


def test_dcgmi_field_policy_remaining_operator_violations():
    trampoline()


def test_dcgmi_field_policy_text_list_get_and_watch_once():
    trampoline()


def test_dcgmi_field_policy_validation_failures():
    trampoline()


def test_dcgmi_field_policy_watch_json():
    trampoline()


def test_dcgmi_field_policy_import_all_gpus_watch_json():
    trampoline()


def test_dcgmi_field_policy_watch_since_and_max_violations():
    trampoline()
