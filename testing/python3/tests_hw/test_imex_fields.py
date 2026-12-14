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


def test_imex_fields_basic_retrieval():
    trampoline()


def test_imex_domain_status_values():
    trampoline()


def test_imex_daemon_status_values():
    trampoline()


def test_imex_fields_consistency():
    trampoline()


def test_imex_fields_update_frequency():
    trampoline()
