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


def test_busgrind_no_errors():
    trampoline()


def test_busgrind_with_error():
    trampoline()


def test_constant_perf_no_errors():
    trampoline()


def test_constant_perf_with_error():
    trampoline()


def test_constant_power_no_errors():
    trampoline()


def test_constant_power_with_error():
    trampoline()


def test_context_create_no_errors():
    trampoline()


def test_gpuburn_no_errors():
    trampoline()


def test_gpuburn_with_error():
    trampoline()


def test_memory_no_errors():
    trampoline()


def test_memory_bandwidth_no_errors():
    trampoline()


def test_memory_bandwidth_with_error():
    trampoline()


def test_memtest_no_errors():
    trampoline()


def test_memtest_with_error():
    trampoline()


def test_nvbandwidth_no_errors():
    trampoline()


def test_nvbandwidth_with_error():
    trampoline()


def test_short_no_errors():
    trampoline()


def test_short_with_error():
    trampoline()


def test_medium_no_errors():
    trampoline()


def test_medium_with_error():
    trampoline()


def test_long_no_errors():
    trampoline()


def test_long_with_error():
    trampoline()
