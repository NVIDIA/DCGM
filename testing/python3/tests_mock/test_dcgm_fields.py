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

from test_utils import trampoline


def test_deprecated_aliases_resolve_to_canonical_field_ids():
    trampoline()


def test_deprecated_alias_targets_exist():
    trampoline()


def test_unknown_attribute_raises():
    trampoline()


def test_deprecated_access_emits_warning():
    trampoline()


def test_deprecated_nvlink_field_ids_keep_historical_values():
    trampoline()


def test_deprecated_nvlink_field_access_emits_warning():
    trampoline()


def test_deprecated_nvlink_fields_can_be_disabled():
    trampoline()
