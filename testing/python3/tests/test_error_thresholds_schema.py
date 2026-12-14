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

import copy
import sys

import test_utils
import test_helpers.helper_error_thresholds


def _parent(document, path):
    """The container holding the last key of path."""
    for key in path[:-1]:
        document = document[key]
    return document


def _copy_with(document, path, value):
    """A copy of document with the value at path replaced."""
    copied = copy.deepcopy(document)
    _parent(copied, path)[path[-1]] = value
    return copied


def _copy_without(document, path):
    """A copy of document with the key at path removed."""
    copied = copy.deepcopy(document)
    del _parent(copied, path)[path[-1]]
    return copied


def _rules(errors):
    """Every schema rule behind the errors, including those nested under oneOf."""
    rules = []
    for error in errors:
        rules.append(error.validator)
        rules.extend(_rules(error.context))
    return rules


def _with_custom(document, comparison, condition):
    """A copy of document with a custom threshold added."""
    return _copy_with(document, ["common_thresholds", "custom_threshold"],
                      {comparison: condition,
                       "metadata": {"system": "memory", "severity": "isolate"}})


def _schema_validator():
    """A validator for the error-threshold schema, once the schema itself is checked."""
    try:
        import jsonschema
    except ImportError:
        test_utils.skip_test(
            "jsonschema is required to validate the error-threshold schema")

    schema = test_helpers.helper_error_thresholds.load_schema()
    validatorClass = jsonschema.validators.validator_for(schema)
    validatorClass.check_schema(schema)
    return validatorClass(schema)


# NO HARDWARE

def test_error_thresholds_schema_accepts_default_file():
    """
    Test that the shipped default error-threshold file validates against the schema.
    """
    validator = _schema_validator()
    validator.validate(test_helpers.helper_error_thresholds.load_default())


# NO HARDWARE

def test_error_thresholds_schema_accepts_valid_edits():
    """
    Test that the schema accepts edits a customer may make to the default file: values
    at the numeric limits, another valid severity, and custom thresholds.
    """
    validator = _schema_validator()
    defaultFile = test_helpers.helper_error_thresholds.load_default()
    volatileDbeGt = ["common_thresholds", "volatile_dbe", "GT"]
    volatileDbeMetadata = ["common_thresholds", "volatile_dbe", "metadata"]
    customFields = ["DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL",
                    "DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL"]

    validFiles = [
        ("largest finite value",
         _copy_with(defaultFile, volatileDbeGt + ["value"], sys.float_info.max)),
        ("lowest finite value",
         _copy_with(defaultFile, volatileDbeGt + ["value"], -sys.float_info.max)),
        ("severity none",
         _copy_with(defaultFile, volatileDbeMetadata + ["severity"], "none")),
        ("custom single-field threshold",
         _with_custom(defaultFile, "NOT_EQ", {"value": 0, "field_id": "DCGM_FI_DEV_ECC_MODE"})),
        ("custom multi-field threshold",
         _with_custom(defaultFile, "ANY_GTE", {"value": 1, "field_ids": customFields})),
    ]

    for description, validFile in validFiles:
        rules = _rules(validator.iter_errors(validFile))
        assert not rules, "schema rejected '%s' by %s" % (description, rules)


# NO HARDWARE

def test_error_thresholds_schema_rejects_invalid_files():
    """
    Test that each schema rule rejects a copy of the default file that breaks it, and
    that every shipped threshold is pinned to its comparison and fields.
    """
    validator = _schema_validator()
    defaultFile = test_helpers.helper_error_thresholds.load_default()
    volatileDbeCondition = defaultFile["common_thresholds"]["volatile_dbe"]["GT"]
    volatileDbe = ["common_thresholds", "volatile_dbe"]
    volatileDbeGt = volatileDbe + ["GT"]
    volatileDbeMetadata = volatileDbe + ["metadata"]
    maxRetiredPagesSum = ["common_thresholds", "max_retired_pages", "SUM_GTE"]
    customFields = ["DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL",
                    "DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL"]

    invalidFiles = [
        ("file not a mapping", "type", []),
        ("missing spec", "required",
         _copy_without(defaultFile, ["spec"])),
        ("missing common_thresholds", "required",
         _copy_without(defaultFile, ["common_thresholds"])),
        ("version not a string", "type",
         _copy_with(defaultFile, ["version"], 4)),
        ("unknown spec", "const",
         _copy_with(defaultFile, ["spec"], "dcgm-error-thresholds-v0")),
        ("missing version", "required",
         _copy_without(defaultFile, ["version"])),
        ("version not in major.minor.patch form", "pattern",
         _copy_with(defaultFile, ["version"], "4.7")),
        ("unknown top-level key", "additionalProperties",
         _copy_with(defaultFile, ["unknown"], 1)),
        ("thresholds given as a list", "type",
         _copy_with(defaultFile, ["common_thresholds"],
                    [dict(entry, name=name)
                     for name, entry in defaultFile["common_thresholds"].items()])),
        ("required threshold missing a field", "minItems",
         _copy_with(defaultFile, maxRetiredPagesSum + ["field_ids"], customFields[:1])),
        ("required threshold with an extra field", "maxItems",
         _copy_with(defaultFile, maxRetiredPagesSum + ["field_ids"],
                    customFields + ["DCGM_FI_DEV_ECC_MODE"])),
        ("missing comparison", "required",
         _copy_without(defaultFile, volatileDbeGt)),
        ("second comparison", "additionalProperties",
         _copy_with(defaultFile, volatileDbe + ["GTE"],
                    volatileDbeCondition)),
        ("unknown comparison", "oneOf",
         _with_custom(defaultFile, "LT", {"value": 0, "field_id": "DCGM_FI_DEV_ECC_MODE"})),
        ("missing metadata", "required",
         _copy_without(defaultFile, volatileDbeMetadata)),
        ("entry not a mapping", "type",
         _copy_with(defaultFile, volatileDbe, 0)),
        ("unknown entry key", "additionalProperties",
         _copy_with(defaultFile, volatileDbe + ["unknown"], 1)),
        ("missing value", "required",
         _copy_without(defaultFile, volatileDbeGt + ["value"])),
        ("non-numeric value", "type",
         _copy_with(defaultFile, volatileDbeGt + ["value"], "zero")),
        ("infinite value", "maximum",
         _copy_with(defaultFile, volatileDbeGt + ["value"], float("inf"))),
        ("negative infinite value", "minimum",
         _copy_with(defaultFile, volatileDbeGt + ["value"], float("-inf"))),
        ("comparison block not a mapping", "type",
         _copy_with(defaultFile, volatileDbeGt, 0)),
        ("unknown single-field condition key", "additionalProperties",
         _copy_with(defaultFile, volatileDbeGt + ["unknown"], 1)),
        ("unknown multi-field condition key", "additionalProperties",
         _copy_with(defaultFile, maxRetiredPagesSum + ["unknown"], 1)),
        ("single-field comparison given field_ids", "required",
         _copy_with(_copy_without(defaultFile, volatileDbeGt + ["field_id"]),
                    volatileDbeGt + ["field_ids"], customFields)),
        ("multi-field comparison given field_id", "required",
         _copy_with(_copy_without(defaultFile, maxRetiredPagesSum + ["field_ids"]),
                    maxRetiredPagesSum + ["field_id"], customFields[0])),
        ("unknown field identifier", "enum",
         _with_custom(defaultFile, "GT", {"value": 0, "field_id": "DCGM_FI_UNKNOWN"})),
        ("unknown field identifier in field_ids", "enum",
         _with_custom(defaultFile, "ANY_GT",
                      {"value": 0, "field_ids": [customFields[0], "DCGM_FI_UNKNOWN"]})),
        ("field_ids given as a string", "type",
         _with_custom(defaultFile, "ANY_GT", {"value": 0, "field_ids": customFields[0]})),
        ("field_ids with one field", "minItems",
         _with_custom(defaultFile, "ANY_GT", {"value": 0, "field_ids": customFields[:1]})),
        ("field_ids repeating a field", "uniqueItems",
         _with_custom(defaultFile, "ANY_GT",
                      {"value": 0, "field_ids": [customFields[0], customFields[0]]})),
        ("metadata not a mapping", "type",
         _copy_with(defaultFile, volatileDbeMetadata, 0)),
        ("missing system", "required",
         _copy_without(defaultFile, volatileDbeMetadata + ["system"])),
        ("missing severity", "required",
         _copy_without(defaultFile, volatileDbeMetadata + ["severity"])),
        ("comparison kept in metadata", "additionalProperties",
         _copy_with(defaultFile, volatileDbeMetadata + ["comparison"], "GT")),
        ("unknown system", "enum",
         _copy_with(defaultFile, volatileDbeMetadata + ["system"], "gpu")),
        ("unknown severity", "enum",
         _copy_with(defaultFile, volatileDbeMetadata + ["severity"], "fatal")),
    ]

    knownFields = validator.schema["$defs"]["fieldId"]["enum"]
    for name, entry in defaultFile["common_thresholds"].items():
        threshold = ["common_thresholds", name]
        (comparison, condition), = [(key, block) for key, block in entry.items()
                                    if key != "metadata"]
        isMultiField = "field_ids" in condition
        if isMultiField:
            fields = condition["field_ids"]
            otherComparison = "ANY_GT" if comparison != "ANY_GT" else "SUM_GTE"
        else:
            fields = [condition["field_id"]]
            otherComparison = "EQ" if comparison != "EQ" else "GT"
        otherField = next(f for f in knownFields if f not in fields)

        invalidFiles.append(
            ("missing %s" % name, "required", _copy_without(defaultFile, threshold)))
        invalidFiles.append(
            ("%s with %s instead of %s" % (name, otherComparison, comparison), "required",
             _copy_with(_copy_without(defaultFile, threshold + [comparison]),
                        threshold + [otherComparison], condition)))
        if isMultiField:
            invalidFiles.append(
                ("%s with a substituted field" % name, "enum",
                 _copy_with(defaultFile, threshold + [comparison, "field_ids"],
                            fields[:-1] + [otherField])))
        else:
            invalidFiles.append(
                ("%s with another field" % name, "const",
                 _copy_with(defaultFile, threshold + [comparison, "field_id"], otherField)))

    for description, expectedRule, invalidFile in invalidFiles:
        rules = _rules(validator.iter_errors(invalidFile))
        assert expectedRule in rules, \
            "schema did not reject '%s' by %s, rejected by %s" % (
                description, expectedRule, rules)
