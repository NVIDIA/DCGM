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


def test_parallel_run_mark_orphans_done_marks_unfinished_groups_of_the_worker():
    trampoline()


def test_parallel_run_mark_orphans_done_leaves_other_workers_groups():
    trampoline()


def test_parallel_run_mark_orphans_done_ignores_claims_without_an_owner():
    trampoline()


def test_parallel_run_mark_orphans_done_with_nothing_claimed():
    trampoline()


def test_parallel_run_claim_tests_outside_a_worker_yields_all():
    trampoline()


def test_parallel_run_claim_tests_shares_the_tests_of_a_group_between_workers():
    trampoline()


def test_parallel_run_claim_tests_helper_with_a_failed_decorator_only_replays_its_test():
    trampoline()


def test_parallel_run_claim_groups_idle_worker_helps_the_group_with_most_tests_left():
    trampoline()


def test_parallel_run_claim_groups_does_not_help_without_sizes():
    trampoline()


def test_parallel_run_mark_orphans_done_removes_helpers_of_the_worker():
    trampoline()


def test_parallel_run_write_durations_shares_group_time_between_its_tests():
    trampoline()


def test_parallel_run_plan_groups_orders_longest_first_with_durations():
    trampoline()


def test_parallel_run_add_results_adds_the_warnings_of_the_workers():
    trampoline()


def test_parallel_run_acquire_single_instance_lock_is_not_taken_while_another_holds_it():
    trampoline()


def test_parallel_run_acquire_single_instance_lock_is_taken_again_once_released():
    trampoline()


def test_parallel_run_reap_earlier_workers_stops_the_workers_a_killed_run_left_running():
    trampoline()


def test_parallel_run_reap_earlier_workers_leaves_a_process_that_only_has_the_id_of_a_worker():
    trampoline()


def test_parallel_run_reap_earlier_workers_ignores_records_it_cannot_trust():
    trampoline()


def test_parallel_run_reap_earlier_workers_ignores_the_directory_of_a_user_it_does_not_belong_to():
    trampoline()


def test_parallel_run_reap_earlier_workers_does_not_stop_a_process_its_user_does_not_own():
    trampoline()


def test_parallel_run_reap_earlier_workers_does_nothing_when_no_run_was_killed():
    trampoline()


def test_parallel_run_record_hostengine_records_the_hostengine_of_a_run_with_no_workers():
    trampoline()


def test_parallel_run_reap_earlier_workers_stops_the_hostengines_of_a_killed_run_and_what_they_started():
    trampoline()


def test_parallel_run_forget_hostengines_keeps_the_record_while_one_is_running():
    trampoline()


def test_parallel_run_record_worker_path_records_absolute_paths_of_a_worker():
    trampoline()


def test_parallel_run_record_worker_path_records_a_path_again_after_a_failed_write():
    trampoline()


def test_parallel_run_remove_worker_leftovers_removes_what_the_workers_recorded():
    trampoline()


def test_parallel_run_remove_worker_leftovers_removes_those_of_slots_an_earlier_run_used():
    trampoline()


def test_parallel_run_remove_worker_leftovers_keeps_the_record_of_what_it_could_not_remove():
    trampoline()


def test_parallel_run_remove_worker_leftovers_does_not_remove_paths_that_are_not_a_workers():
    trampoline()


def test_parallel_run_remove_worker_leftovers_does_not_follow_a_link_in_place_of_the_record():
    trampoline()


def test_parallel_run_remove_worker_leftovers_does_not_remove_paths_outside_the_directories_of_tests():
    trampoline()


def test_parallel_run_make_leftovers_dir_makes_a_directory_only_the_user_can_use():
    trampoline()


def test_parallel_run_remove_worker_leftovers_ignores_records_in_a_directory_others_can_use():
    trampoline()


def test_parallel_run_remove_path_refuses_the_top_directory_and_those_directly_in_it():
    trampoline()


def test_parallel_run_remove_worker_leftovers_does_not_follow_links():
    trampoline()


def test_parallel_run_run_passed_is_false_if_any_test_or_worker_failed():
    trampoline()


def test_parallel_run_acknowledge_interrupt_has_a_second_interrupt_exit_at_once():
    trampoline()


def test_parallel_run_reap_earlier_workers_looks_for_what_an_ended_worker_left_running():
    trampoline()


def test_parallel_run_kill_stray_processes_leaves_those_the_user_does_not_own():
    trampoline()


def test_parallel_run_kill_stray_nvvs_finds_one_by_the_environment_of_its_worker():
    trampoline()


def test_parallel_run_kill_marked_processes_stops_those_another_run_left_running():
    trampoline()


def test_parallel_run_kill_hostengine_leaves_what_it_started_that_the_user_does_not_own():
    trampoline()


def test_parallel_run_reap_earlier_workers_does_not_wait_on_a_record_that_is_not_a_file():
    trampoline()


def test_parallel_run_reap_earlier_workers_keeps_the_record_if_some_could_not_be_stopped():
    trampoline()


def test_parallel_run_clean_up_after_workers_also_looks_for_what_earlier_runs_left():
    trampoline()


def test_parallel_run_clean_up_after_workers_keeps_the_record_while_a_worker_runs():
    trampoline()


def test_parallel_run_clean_up_after_workers_ignores_a_record_others_could_have_written():
    trampoline()
