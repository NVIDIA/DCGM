# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
from pathlib import Path

import dcgm_agent
import dcgm_fields
import dcgm_structs
import test_helpers.helper_policy
import test_utils
import yaml

SERIALIZED_POLICY_DIR = test_helpers.helper_policy.SERIALIZED_POLICY_DIR
SERIALIZED_POLICY_PATH = test_helpers.helper_policy.SERIALIZED_POLICY_PATH


def _policy_schema_path():
    testFile = Path(__file__).resolve()
    candidates = [
        testFile.parents[1] / "dcgm-policy.schema.yaml",
        testFile.parents[3] / "config-files" / "dcgm-policy.schema.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AssertionError(
        "dcgm-policy.schema.yaml was not found in expected locations: %s" %
        candidates)


def _load_policy_schema():
    with _policy_schema_path().open("r", encoding="utf-8") as schemaFile:
        return yaml.safe_load(schemaFile)


def _selected_gpu_policy_file():
    return {
        "schema_version": {"major": 2, "minor": 0},
        "policies": [{
            "fieldId": 150,
            "name": "GPU temperature warning",
            "operator": "GREATER_THAN",
            "threshold": 85.0,
            "entities": {
                "GPU": {
                    "componentUuids": [
                        "GPU-01234567-89ab-cdef-0123-456789abcdef",
                    ],
                },
            },
            "channels": ["CONSOLE", "FILE"],
            "status": "ENABLED",
            "rateLimitSeconds": 60,
        }],
    }


def _policy_schema_validator():
    try:
        import jsonschema
    except ImportError:
        test_utils.skip_test(
            "jsonschema is required to validate the policy schema")

    schema = _load_policy_schema()
    validatorClass = jsonschema.validators.validator_for(schema)
    validatorClass.check_schema(schema)
    return validatorClass(schema)


def test_dcgm_policy_schema_contract():
    validator = _policy_schema_validator()

    for example in validator.schema.get("examples", []):
        validator.validate(example)

    selectedGpuPolicy = _selected_gpu_policy_file()
    validator.validate(selectedGpuPolicy)

    allGpuPolicy = copy.deepcopy(selectedGpuPolicy)
    allGpuPolicy["policies"][0]["entities"] = {"GPU": {"all": True}}
    validator.validate(allGpuPolicy)

    legacyPolicy = copy.deepcopy(selectedGpuPolicy)
    legacyPolicy["policies"][0]["entities"] = [{
        "entityGroupId": 1,
        "componentUuid": "GPU-01234567-89ab-cdef-0123-456789abcdef",
    }]
    validator.validate(legacyPolicy)

    defaultedPolicy = copy.deepcopy(selectedGpuPolicy)
    del defaultedPolicy["schema_version"]
    del defaultedPolicy["policies"][0]["entities"]
    del defaultedPolicy["policies"][0]["rateLimitSeconds"]
    del defaultedPolicy["policies"][0]["status"]
    validator.validate(defaultedPolicy)

    violationFilePolicy = copy.deepcopy(selectedGpuPolicy)
    violationFilePolicy["violation_file"] = {
        "path": "/var/log/nvidia-dcgm/policy-violations.jsonl",
        "max_size_bytes": 1048576,
        "max_backups": 3,
    }
    validator.validate(violationFilePolicy)

    clampedBackupsPolicy = copy.deepcopy(violationFilePolicy)
    clampedBackupsPolicy["violation_file"]["max_backups"] = 101
    validator.validate(clampedBackupsPolicy)

    changedPolicy = copy.deepcopy(selectedGpuPolicy)
    changedPolicy["policies"][0]["operator"] = "CHANGED"
    del changedPolicy["policies"][0]["threshold"]
    validator.validate(changedPolicy)

    changedPolicyWithThreshold = copy.deepcopy(changedPolicy)
    changedPolicyWithThreshold["policies"][0]["threshold"] = 85.0
    validator.validate(changedPolicyWithThreshold)

    longestUuidPolicy = copy.deepcopy(selectedGpuPolicy)
    longestUuidPolicy["policies"][0]["entities"]["GPU"]["componentUuids"] = [
        "GPU-" + "a" * 91]
    validator.validate(longestUuidPolicy)

    invalidFiles = []

    tooLongUuid = copy.deepcopy(selectedGpuPolicy)
    tooLongUuid["policies"][0]["entities"]["GPU"]["componentUuids"] = [
        "GPU-" + "a" * 92]
    invalidFiles.append(
        ("component UUID longer than 95 characters", tooLongUuid))

    missingRequiredField = copy.deepcopy(selectedGpuPolicy)
    del missingRequiredField["policies"][0]["operator"]
    invalidFiles.append(("missing operator", missingRequiredField))

    unknownOperator = copy.deepcopy(selectedGpuPolicy)
    unknownOperator["policies"][0]["operator"] = "UNKNOWN"
    invalidFiles.append(("unknown operator", unknownOperator))

    comparisonWithoutThreshold = copy.deepcopy(selectedGpuPolicy)
    del comparisonWithoutThreshold["policies"][0]["threshold"]
    invalidFiles.append(
        ("comparison operator without threshold", comparisonWithoutThreshold))

    entityIdTarget = copy.deepcopy(selectedGpuPolicy)
    entityIdTarget["policies"][0]["entities"] = {
        "GPU": {
            "componentUuids": [
                "GPU-01234567-89ab-cdef-0123-456789abcdef",
            ],
            "entityId": 0,
        },
    }
    invalidFiles.append(("runtime entity ID target", entityIdTarget))

    negativeRateLimit = copy.deepcopy(selectedGpuPolicy)
    negativeRateLimit["policies"][0]["rateLimitSeconds"] = -1
    invalidFiles.append(("negative rate limit", negativeRateLimit))

    ambiguousSelector = copy.deepcopy(selectedGpuPolicy)
    ambiguousSelector["policies"][0]["entities"]["GPU"]["all"] = True
    invalidFiles.append(("ambiguous GPU selector", ambiguousSelector))

    emptyComponentUuids = copy.deepcopy(selectedGpuPolicy)
    emptyComponentUuids["policies"][0]["entities"]["GPU"]["componentUuids"] = []
    invalidFiles.append(("empty component UUIDs", emptyComponentUuids))

    duplicateComponentUuids = copy.deepcopy(selectedGpuPolicy)
    gpuSelector = duplicateComponentUuids["policies"][0]["entities"]["GPU"]
    gpuSelector["componentUuids"].append(gpuSelector["componentUuids"][0])
    invalidFiles.append(("duplicate component UUIDs", duplicateComponentUuids))

    falseAllSelector = copy.deepcopy(selectedGpuPolicy)
    falseAllSelector["policies"][0]["entities"] = {"GPU": {"all": False}}
    invalidFiles.append(("false all selector", falseAllSelector))

    unknownEntityGroup = copy.deepcopy(selectedGpuPolicy)
    unknownEntityGroup["policies"][0]["entities"] = {
        "NVSWITCH": {"all": True},
    }
    invalidFiles.append(("unknown entity group", unknownEntityGroup))

    emptyImport = copy.deepcopy(selectedGpuPolicy)
    emptyImport["policies"] = []
    invalidFiles.append(("empty import", emptyImport))

    unknownViolationFileKey = copy.deepcopy(selectedGpuPolicy)
    unknownViolationFileKey["violation_file"] = {"max_bytes": 1048576}
    invalidFiles.append(
        ("unknown violation_file setting", unknownViolationFileKey))

    scalarSchemaVersion = copy.deepcopy(selectedGpuPolicy)
    scalarSchemaVersion["schema_version"] = 2
    invalidFiles.append(("scalar schema version", scalarSchemaVersion))

    missingMinorVersion = copy.deepcopy(selectedGpuPolicy)
    del missingMinorVersion["schema_version"]["minor"]
    invalidFiles.append(("schema version without minor", missingMinorVersion))

    for description, invalidFile in invalidFiles:
        errors = list(validator.iter_errors(invalidFile))
        assert errors, "schema accepted invalid file: %s" % description


# NO HARDWARE


@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(40, heEnv=test_helpers.helper_policy.SerializedPolicy_HE_Env())
@test_utils.run_with_nvml_injected_gpus()
def test_dcgm_field_policy_schema_accepts_serialized_policies(handle, gpuIds):
    """
    Every importer-supported field round-trips through the production serializer, and both the
    imported document and the file hostengine writes must validate against the published schema.
    """
    validator = _policy_schema_validator()
    gpuUuid = dcgm_agent.dcgmGetDeviceAttributes(
        handle, gpuIds[0]).identifiers.uuid

    importDocument = {
        "schema_version": {"major": 2, "minor": 0},
        "violation_file": {
            "path": os.path.join(SERIALIZED_POLICY_DIR, "policy-violations.jsonl"),
            "max_size_bytes": 1048576,
            "max_backups": 3,
        },
        "policies": [{
            "fieldId": dcgm_fields.DCGM_FI_DEV_GPU_TEMP,
            "name": "schema_serializer_policy",
            "operator": "GREATER_THAN",
            "threshold": 70.0,
            "entities": [{
                "entityGroupId": dcgm_fields.DCGM_FE_GPU,
                "componentUuid": gpuUuid,
            }],
            "channels": ["CONSOLE", "FILE"],
            "status": "DISABLED",
            "rateLimitSeconds": 2,
        }],
    }
    validator.validate(importDocument)

    importPath = os.path.join(SERIALIZED_POLICY_DIR, "import.yaml")
    with open(importPath, "w") as importFile:
        yaml.safe_dump(importDocument, importFile)

    (ret, parsedCount, skippedCount) = dcgm_agent.dcgmPolicyImport_v2(
        handle, importPath)
    assert ret == dcgm_structs.DCGM_ST_OK
    assert (parsedCount, skippedCount) == (1, 0)

    with open(SERIALIZED_POLICY_PATH, "r") as savedFile:
        savedDocument = yaml.safe_load(savedFile)

    validator.validate(savedDocument)
    # The legacy entity array is imported for compatibility; the serializer writes the grouped GPU selector.
    expectedDocument = copy.deepcopy(importDocument)
    expectedDocument["policies"][0]["entities"] = {
        "GPU": {"componentUuids": [gpuUuid]}}
    # Value equality catches both dropped fields and semantic drift in the serializer.
    assert savedDocument == expectedDocument, savedDocument
