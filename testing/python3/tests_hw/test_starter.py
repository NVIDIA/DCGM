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


def test_dcgm_agent_get_values_for_fields():
    trampoline()


def test_dcgm_engine_watch_field_values():
    trampoline()


def test_dcgm_engine_unwatch_field_value():
    trampoline()


def test_dcgm_unwatch_field_values_public_embedded():
    trampoline()


def test_dcgm_unwatch_field_values_public_remote():
    trampoline()


def test_dcgm_promote_field_values_watch_public_embedded():
    trampoline()


def test_dcgm_promote_field_values_watch_public_remote():
    trampoline()


def test_dcgm_entity_api_sanity():
    trampoline()


def test_dcgm_hostengine_environment_variable_ok():
    trampoline()


def test_dcgm_hostengine_environment_variable_not_configured():
    trampoline()


def test_dcgm_hostengine_environment_variable_badparam_invalid():
    trampoline()


def test_dcgm_hostengine_environment_variable_badparam_empty():
    trampoline()


def test_dcgm_hostengine_environment_variable_ver_mismatch():
    trampoline()
