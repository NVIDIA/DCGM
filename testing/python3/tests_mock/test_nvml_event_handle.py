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

from test_utils import trampoline


# All these tests are independent of hardware and trampoline to legacy versions
# of these tests under tests.

def test_cache_manager_v3_xid_timestamps():
    trampoline()


def test_cache_manager_deduplicates_legacy_and_goe_xid_events():
    trampoline()


def test_cache_manager_falls_back_to_v2_events():
    trampoline()


def test_cache_manager_falls_back_when_goe_legacy_xid_accessor_not_supported():
    trampoline()


def test_cache_manager_falls_back_when_goe_legacy_xid_accessor_function_not_found():
    trampoline()


def test_cache_manager_falls_back_to_raw_goe_legacy_xid_context():
    trampoline()


def test_cache_manager_drains_queued_xid_events():
    trampoline()


def test_cache_manager_drains_queued_v2_xid_events():
    trampoline()
