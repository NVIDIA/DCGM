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


def test_error_thresholds_missing_file_exits_hostengine():
    trampoline()


def test_error_thresholds_malformed_file_exits_hostengine():
    trampoline()


def test_error_thresholds_default_file_is_used():
    trampoline()


def test_error_thresholds_env_var_overrides_default_file():
    trampoline()


def test_error_thresholds_health_uses_the_loaded_value():
    trampoline()


def test_error_thresholds_checksum_mismatch_aborts_nvvs():
    trampoline()
