# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
#
# This file contains globals shared between tests and the accelerated test
# wrapper produced by test_compile.py. When a test decorator refers to a symbol
# it must be available in the module where the decorator originally appears AND
# the generated test_compiled_all.py file. The easiest way to do this is to
# define the symbols in a common file, that both can include, hence
# test_globals.py.
#
# This does require that such globals be uniuque across ALL tests, but this is
# generally not a problem as there are few of them that appear in decorators.

import os as _os


DEV_MODE_MSG = "Manual test for verifying plugin output. Use developer mode to enable."

# The sample scripts can potentially take a long time to run since they perform
# a health check.
SAMPLE_SCRIPT_TIMEOUT = 120.0

DCGM_SUPPORT_NON_NVIDIA_CPU = "DCGM_SUPPORT_NON_NVIDIA_CPU"

# How long the mocked NIC EUD child sleeps in the stop-on-signal tests, in milliseconds. It must far
# exceed the tests' stop and cleanup bounds so only an NVVS stop request can end the run early.
STOP_TEST_CHILD_SLEEP_MS = 60000

# duration to gather data for when we limit the record count for DCGM to store
# This time needs to be long enough for memory usage to level off.
BOUNDED_TEST_DURATION = 40

# Alternate hostengine ports, for tests that verify a hostengine can listen on,
# and be reached at, a non-default port. Any free port serves that purpose, so
# each parallel test worker offsets them by its slot number
# (DCGM_TEST_WORKER, set by the parent process) to keep workers from colliding.
# Slot 0, which is also the non-parallel case, uses the historical port
# numbers. The offsets between these ports, and the default port 5555, are not
# multiples of the stride, so no two of them coincide for any pair of slots.
# Ports for the worker's own hostengines are allocated from a block of ports
# starting at 5555 + slot * stride (see test_utils.allocate_hostengine_port()),
# which skips any worker's alternate ports.
_WORKER_SLOT = int(_os.environ.get("DCGM_TEST_WORKER", "0"))
DCGM_TEST_PORT_STRIDE = 100
_ALT_PORT_BASES = (5545, 5546, 7777)

# Second port for connection, dcgmi --host, and IPv4/IPv6 tests.
DCGM_ALT_PORT_A = _ALT_PORT_BASES[0] + _WORKER_SLOT * DCGM_TEST_PORT_STRIDE

# Port for the test that talks to the hostengine over a raw socket.
DCGM_ALT_PORT_B = _ALT_PORT_BASES[1] + _WORKER_SLOT * DCGM_TEST_PORT_STRIDE

# Port for a second, concurrent hostengine started within a single test.
DCGM_ALT_PORT_C = _ALT_PORT_BASES[2] + _WORKER_SLOT * DCGM_TEST_PORT_STRIDE


# Slots are numbered from 0, and slot N's highest port is its largest alternate
# port base plus N * stride, which must be a valid port. This bounds the
# number of parallel test workers. A worker's block of hostengine ports is
# below that, as it is narrower than the stride.
MAX_PARALLEL_WORKERS = (65535 - max(_ALT_PORT_BASES)
                        ) // DCGM_TEST_PORT_STRIDE + 1


def is_any_worker_alt_port(port):
    """
    Returns True if port is an alternate port of any parallel test worker.
    """
    return any(port >= base and (port - base) % DCGM_TEST_PORT_STRIDE == 0
               for base in _ALT_PORT_BASES)
