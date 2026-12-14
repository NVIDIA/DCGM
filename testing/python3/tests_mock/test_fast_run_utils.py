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


def test_managers_reset_retries_a_manager_that_ran_before_the_handle_was_replaced():
    trampoline()


def test_managers_reset_resets_managers_after_a_failing_one_before_retrying():
    trampoline()


def test_managers_reset_raises_if_the_connection_is_still_not_valid_on_retry():
    trampoline()


def test_managers_reset_does_not_retry_other_errors():
    trampoline()


def test_with_amortized_decorators_reports_the_tests_it_cannot_run_when_the_shared_state_cannot_be_reset():
    trampoline()


def test_with_amortized_decorators_does_not_fail_the_last_test_when_the_state_cannot_be_reset_after_it():
    trampoline()


def test_with_amortized_decorators_runs_every_test_when_the_shared_state_resets():
    trampoline()


def test_xid_history_reset_says_how_to_enable_clearing_when_the_hostengine_refuses():
    trampoline()
