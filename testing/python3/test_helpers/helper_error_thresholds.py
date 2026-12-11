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
import tempfile

import logger
import utils
import yaml

ERROR_THRESHOLDS_ENV_VAR = "DCGM_ERROR_THRESHOLDS_FILE"

LOAD_FAILURE_MESSAGE = "Failed to load the DCGM error-threshold YAML file"

CHECKSUM_FAILURE_MESSAGE = "does not match the passed checksum"

MAX_RETIRED_PAGES = "max_retired_pages"

TUNED_MAX_RETIRED_PAGES = 200

_DEFAULT_FILE = os.path.join(
    utils.script_dir, "share", "datacenter-gpu-manager-4", "error_thresholds.yaml")

_SCHEMA_FILE = os.path.join(
    utils.script_dir, "share", "datacenter-gpu-manager-4", "error_thresholds.schema.yaml")


def default_file():
    """Path of the default error-threshold file in the test package."""
    if not os.path.isfile(_DEFAULT_FILE):
        raise AssertionError(
            "No default error-threshold file at %s" % _DEFAULT_FILE)
    return _DEFAULT_FILE


def schema_file():
    """Path of the error-threshold schema in the test package."""
    if not os.path.isfile(_SCHEMA_FILE):
        raise AssertionError(
            "No error-threshold schema at %s" % _SCHEMA_FILE)
    return _SCHEMA_FILE


def _load(path):
    """A YAML file, parsed."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_default():
    """The default error-threshold file, parsed."""
    return _load(default_file())


def load_schema():
    """The error-threshold schema, parsed."""
    return _load(schema_file())


def _condition(document, name):
    """The comparison block, holding the value, of a named threshold in a parsed file."""
    thresholds = document["common_thresholds"]
    if name not in thresholds:
        raise AssertionError("The file declares no '%s' threshold" % name)
    conditions = [condition for key, condition in thresholds[name].items()
                  if key != "metadata"]
    if len(conditions) != 1:
        raise AssertionError(
            "The '%s' threshold has no single comparison" % name)
    return conditions[0]


def write_file(contents, name):
    """Write contents to an error-threshold file and return its path.

    Written to the run's log directory when there is one, so the next run's cleanup
    removes it.
    """
    path = os.path.join(logger.log_dir or tempfile.gettempdir(), name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(contents)
    return path


def value_of(name):
    """Value the default file declares for a threshold."""
    return _condition(load_default(), name)["value"]


def file_with(name, value, fileName):
    """Copy the default file with one threshold set to value, and return its path."""
    document = load_default()
    _condition(document, name)["value"] = value
    return write_file(yaml.safe_dump(document), fileName)


_MODE_FILE_NAMES = {
    "tuned": "dcgm_error_thresholds_tuned.yaml",
    "checksum": "dcgm_error_thresholds_checksum.yaml",
}

_MODE_FILES = {}


def mode_file(mode):
    """The tuned error-threshold file a host engine mode points at.

    Each mode gets its own file so that a test which edits one does not disturb
    the tests using another.
    """
    if mode not in _MODE_FILES:
        _MODE_FILES[mode] = file_with(MAX_RETIRED_PAGES,
                                      TUNED_MAX_RETIRED_PAGES,
                                      _MODE_FILE_NAMES[mode])
    return _MODE_FILES[mode]


def HE_Env(env):
    """Host engine environment naming the error-threshold file for a mode."""
    return {ERROR_THRESHOLDS_ENV_VAR: mode_file(env)}


def HE_Env_File(thresholdsFile):
    """Host engine environment naming a specific error-threshold file."""
    return {ERROR_THRESHOLDS_ENV_VAR: thresholdsFile}
