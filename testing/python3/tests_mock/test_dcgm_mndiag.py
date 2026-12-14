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

# Explicit so trampoline introspection works.
from test_utils import trampoline


def test_dcgm_mndiag_basic_success():
    trampoline()


def test_dcgm_mndiag_basic_failure():
    trampoline()


def test_dcgm_mndiag_mixed_pass_fail_1():
    trampoline()


def test_dcgm_mndiag_mixed_pass_fail_2():
    trampoline()


def test_dcgm_mndiag_multinode_basic_success():
    trampoline()


def test_dcgm_mndiag_multinode_basic_failure_1():
    trampoline()


def test_dcgm_mndiag_multinode_basic_failure_2():
    trampoline()


def test_dcgm_mndiag_multinode_basic_failure_3():
    trampoline()


def test_dcgm_mndiag_multinode_headnode_pass_testnodes_fail():
    trampoline()


def test_dcgm_mndiag_multinode_headnode_fail_testnodes_pass():
    trampoline()


def test_dcgm_mndiag_multinode_mixed_pass_fail():
    trampoline()


def test_dcgm_mndiag_multinode_validate_mnubergemm_path():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_text_success():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_uses_required_defaults():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_gpu_pairs_all():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_text_testcase_failure():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_text_rank_failure():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_text_mpi_failure():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_multinode_remote_exit_failure():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_multinode_text_success():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_multinode_text_failure():
    trampoline()


def test_dcgm_nvloom_basic_success():
    trampoline()


def test_dcgm_nvloom_basic_failure():
    trampoline()


def test_dcgm_nvloom_multinode_basic_success():
    trampoline()


def test_dcgm_nvloom_multinode_basic_failure_1():
    trampoline()


def test_dcgm_nvloom_multinode_basic_failure_2():
    trampoline()


def test_dcgm_nvloom_multinode_basic_failure_3():
    trampoline()


def test_dcgm_nvloom_validate_duration():
    trampoline()


def test_dcgm_mndiag_mnnvbandwidth_forwards_boolean_flags():
    trampoline()
