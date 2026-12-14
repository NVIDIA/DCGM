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


def test_connection_disconnect_error_after_shutdown():
    trampoline()


def test_dcgm_standalone_connection_disconnect_error_after_hostengine_terminate():
    trampoline()


def test_dcgm_standalone_connection_disconnect_error_after_hostengine_murder():
    trampoline()


def test_dcgm_connection_error_when_no_ip4_hostengine_exists():
    trampoline()


def test_dcgm_connection_error_when_no_ipv6_hostengine_exists():
    trampoline()


def test_dcgm_ipv6_loopback():
    trampoline()


def test_dcgm_connection_client_cleanup():
    trampoline()


def test_dcgm_connection_versions():
    trampoline()


def test_dcgm_connection_domain_socket():
    trampoline()


def test_dcgm_connection_domain_socket_default():
    trampoline()


def test_multiple_hostengine_connections():
    trampoline()


def test_dcgm_connect_v3_ip4():
    trampoline()


def test_dcgm_connect_v3_ip6():
    trampoline()


def test_dcgm_connect_v3_domain_socket():
    trampoline()
