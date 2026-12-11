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

import os

VIOLATION_FILE_DIR = os.path.abspath(os.path.join(
    "_out_runLogs", "policy-violation-file-test-%d" % os.getpid()))
VIOLATION_FILE_PATH = os.path.join(
    VIOLATION_FILE_DIR, "policy-violations.jsonl")


def HE_Env(maxBytes=1024 * 1024, maxBackups=2):
    """
    Return a callable that prepares host-engine env for FILE-channel violation tests.

    Log settings are resolved once at host-engine startup, so they must come from the
    environment. The scratch directory is added to the allowed dirs list because the
    log is otherwise restricted to production paths.

    The callable form matches run_with_standalone_host_engine, which invokes heEnv()
    when it is callable so directory setup runs at test start rather than import time.
    """

    def buildEnv():
        os.makedirs(VIOLATION_FILE_DIR, exist_ok=True)
        # Clear leftovers so a previous run's records cannot satisfy this run's assertions.
        for name in os.listdir(VIOLATION_FILE_DIR):
            os.remove(os.path.join(VIOLATION_FILE_DIR, name))
        return {
            # Added to, not replacing, the directories allowed for the policy file.
            "DCGM_POLICY_ALLOWED_DIRS": ":".join(
                filter(None, [os.environ.get("DCGM_POLICY_ALLOWED_DIRS"), VIOLATION_FILE_DIR])),
            "DCGM_POLICY_VIOLATION_FILE_PATH": VIOLATION_FILE_PATH,
            "DCGM_POLICY_VIOLATION_FILE_MAX_BYTES": str(maxBytes),
            "DCGM_POLICY_VIOLATION_FILE_MAX_BACKUPS": str(maxBackups),
        }

    return buildEnv


SERIALIZED_POLICY_DIR = os.path.abspath(os.path.join(
    "_out_runLogs", "policy-schema-serializer-%d" % os.getpid()))
SERIALIZED_POLICY_PATH = os.path.join(SERIALIZED_POLICY_DIR, "policies.yaml")


def SerializedPolicy_HE_Env():
    """
    Return a callable that points host-engine policy persistence at a scratch directory.

    Used to validate the file written by the production serializer against the published schema.
    """

    def buildEnv():
        os.makedirs(SERIALIZED_POLICY_DIR, exist_ok=True)
        for name in os.listdir(SERIALIZED_POLICY_DIR):
            os.remove(os.path.join(SERIALIZED_POLICY_DIR, name))
        return {
            "DCGM_POLICY_ALLOWED_DIRS": SERIALIZED_POLICY_DIR,
            "DCGM_POLICY_CONFIG_PATH": SERIALIZED_POLICY_PATH,
        }

    return buildEnv
