/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <MockDcgmRecorder.h>

#include <catch2/catch_test_macros.hpp>
#include <dcgm_fields.h>
#include <string>

struct MockDcgmRecorderTestFixture
{
    static dcgmFieldValue_v2 Int64FieldValue(long long value, dcgmReturn_t status = DCGM_ST_OK)
    {
        dcgmFieldValue_v2 fieldValue {};
        fieldValue.fieldType = DCGM_FT_INT64;
        fieldValue.status    = status;
        fieldValue.value.i64 = value;
        return fieldValue;
    }

    MockDcgmRecorder recorder;
};

SCENARIO_METHOD(MockDcgmRecorderTestFixture,
                "DcgmRecorderBase: detects temperatures above the GPU maximum operating temperature")
{
    GIVEN("valid current and maximum operating temperatures")
    {
        recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_MAX_OP_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(85));
        DcgmError error { 1 };

        WHEN("the current temperature is above the maximum")
        {
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(86));

            THEN("the over-temperature condition is detected")
            {
                CHECK(recorder.IsGpuTemperatureAboveMaxOperatingTemperature(1, error));
                CHECK(error.GetCode() == DCGM_FR_TEMP_VIOLATION);
            }
        }

        WHEN("the current temperature equals the maximum")
        {
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(85));

            THEN("the GPU is not considered above the maximum")
            {
                CHECK_FALSE(recorder.IsGpuTemperatureAboveMaxOperatingTemperature(1, error));
            }
        }

        WHEN("the current temperature is below the maximum")
        {
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(84));

            THEN("the GPU is not considered above the maximum")
            {
                CHECK_FALSE(recorder.IsGpuTemperatureAboveMaxOperatingTemperature(1, error));
            }
        }
    }

    GIVEN("temperature telemetry that cannot be compared")
    {
        DcgmError error { 1 };

        WHEN("the current temperature query fails")
        {
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_TEMP_CELSIUS, DCGM_ST_GENERIC_ERROR, Int64FieldValue(90));
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_MAX_OP_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(85));

            THEN("an over-temperature condition is not inferred")
            {
                CHECK_FALSE(recorder.IsGpuTemperatureAboveMaxOperatingTemperature(1, error));
            }
        }

        WHEN("the maximum temperature has a field-level error")
        {
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(90));
            recorder.SetCurrentFieldValue(
                1, DCGM_FI_DEV_GPU_MAX_OP_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(85, DCGM_ST_NOT_SUPPORTED));

            THEN("an over-temperature condition is not inferred")
            {
                CHECK_FALSE(recorder.IsGpuTemperatureAboveMaxOperatingTemperature(1, error));
            }
        }

        WHEN("either temperature is blank")
        {
            recorder.SetCurrentFieldValue(
                1, DCGM_FI_DEV_GPU_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(DCGM_INT64_BLANK));
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_GPU_MAX_OP_TEMP_CELSIUS, DCGM_ST_OK, Int64FieldValue(85));

            THEN("an over-temperature condition is not inferred")
            {
                CHECK_FALSE(recorder.IsGpuTemperatureAboveMaxOperatingTemperature(1, error));
            }
        }
    }
}

SCENARIO_METHOD(MockDcgmRecorderTestFixture, "MockDcgmRecorder: GetCurrentFieldValue returns configured payloads")
{
    GIVEN("an unconfigured recorder")
    {
        dcgmFieldValue_v2 value {};
        value.value.i64 = 42;

        WHEN("an unknown GPU field is queried")
        {
            dcgmReturn_t const ret = recorder.GetCurrentFieldValue(0, DCGM_FI_DEV_GPU_PSTATE, value, 0);

            THEN("the base unsupported status is returned and the caller's value is unchanged")
            {
                CHECK(ret == DCGM_ST_NOT_SUPPORTED);
                CHECK(value.value.i64 == 42);
            }
        }
    }

    GIVEN("two configured GPU fields")
    {
        dcgmFieldValue_v2 gpu0Gen {};
        gpu0Gen.value.i64 = 3;
        dcgmFieldValue_v2 gpu1Gen {};
        gpu1Gen.value.i64 = 5;
        dcgmFieldValue_v2 gpu1Width {};
        gpu1Width.value.i64 = 16;
        recorder.SetCurrentFieldValue(0, DCGM_FI_DEV_PCIE_LINK_GEN, DCGM_ST_OK, gpu0Gen);
        recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_PCIE_LINK_GEN, DCGM_ST_OK, gpu1Gen);
        recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_PCIE_LINK_WIDTH, DCGM_ST_OK, gpu1Width);

        WHEN("each configured pair is queried")
        {
            dcgmFieldValue_v2 value0 {};
            dcgmFieldValue_v2 value1 {};
            dcgmFieldValue_v2 valueWidth {};
            dcgmReturn_t const ret0 = recorder.GetCurrentFieldValue(0, DCGM_FI_DEV_PCIE_LINK_GEN, value0, 0);
            dcgmReturn_t const ret1
                = recorder.GetCurrentFieldValue(1, DCGM_FI_DEV_PCIE_LINK_GEN, value1, DCGM_FV_FLAG_LIVE_DATA);
            dcgmReturn_t const retWidth = recorder.GetCurrentFieldValue(1, DCGM_FI_DEV_PCIE_LINK_WIDTH, valueWidth, 0);

            THEN("each pair returns its own payload")
            {
                CHECK(ret0 == DCGM_ST_OK);
                CHECK(value0.value.i64 == 3);
                CHECK(ret1 == DCGM_ST_OK);
                CHECK(value1.value.i64 == 5);
                CHECK(retWidth == DCGM_ST_OK);
                CHECK(valueWidth.value.i64 == 16);
            }
        }

        WHEN("a GPU/field pair that was not configured is queried")
        {
            dcgmFieldValue_v2 value {};
            value.value.i64        = 99;
            dcgmReturn_t const ret = recorder.GetCurrentFieldValue(0, DCGM_FI_DEV_PCIE_LINK_WIDTH, value, 0);

            THEN("the query is treated as unconfigured and the caller's value is unchanged")
            {
                CHECK(ret == DCGM_ST_NOT_SUPPORTED);
                CHECK(value.value.i64 == 99);
            }
        }

        WHEN("one pair is reconfigured as a failure with a distinctive payload")
        {
            dcgmFieldValue_v2 failed {};
            failed.value.i64 = 7;
            recorder.SetCurrentFieldValue(1, DCGM_FI_DEV_PCIE_LINK_GEN, DCGM_ST_UNKNOWN_FIELD, failed);

            dcgmFieldValue_v2 value {};
            dcgmFieldValue_v2 otherGen {};
            dcgmFieldValue_v2 otherWidth {};
            dcgmReturn_t const ret         = recorder.GetCurrentFieldValue(1, DCGM_FI_DEV_PCIE_LINK_GEN, value, 0);
            dcgmReturn_t const retOtherGen = recorder.GetCurrentFieldValue(0, DCGM_FI_DEV_PCIE_LINK_GEN, otherGen, 0);
            dcgmReturn_t const retOtherWidth
                = recorder.GetCurrentFieldValue(1, DCGM_FI_DEV_PCIE_LINK_WIDTH, otherWidth, 0);

            THEN("the later status and payload replace the earlier configuration")
            {
                CHECK(ret == DCGM_ST_UNKNOWN_FIELD);
                CHECK(value.value.i64 == 7);
                CHECK(retOtherGen == DCGM_ST_OK);
                CHECK(otherGen.value.i64 == 3);
                CHECK(retOtherWidth == DCGM_ST_OK);
                CHECK(otherWidth.value.i64 == 16);
            }
        }

        WHEN("a pair is configured as unsupported with a distinctive payload")
        {
            dcgmFieldValue_v2 stored {};
            stored.value.i64 = 11;
            recorder.SetCurrentFieldValue(0, DCGM_FI_DEV_GPU_PSTATE, DCGM_ST_NOT_SUPPORTED, stored);

            dcgmFieldValue_v2 value {};
            dcgmReturn_t const ret = recorder.GetCurrentFieldValue(0, DCGM_FI_DEV_GPU_PSTATE, value, 0);

            THEN("the configured status is returned and the payload is still copied")
            {
                CHECK(ret == DCGM_ST_NOT_SUPPORTED);
                CHECK(value.value.i64 == 11);
            }
        }
    }
}

SCENARIO_METHOD(MockDcgmRecorderTestFixture, "MockDcgmRecorder: GetFieldSummary returns configured summary values")
{
    GIVEN("an unconfigured recorder")
    {
        dcgmFieldSummaryRequest_t request {};
        request.response.values[0].fp64 = 1.5;
        request.response.values[1].fp64 = 2.5;

        WHEN("a field summary is requested")
        {
            dcgmReturn_t const ret = recorder.GetFieldSummary(request);

            THEN("the base unsupported status is returned and the request values are unchanged")
            {
                CHECK(ret == DCGM_ST_NOT_SUPPORTED);
                CHECK(request.response.values[0].fp64 == 1.5);
                CHECK(request.response.values[1].fp64 == 2.5);
            }
        }
    }

    GIVEN("a successful field summary configuration")
    {
        recorder.SetFieldSummary(DCGM_ST_OK, 125.0, 100.0);

        WHEN("field summaries are requested for two entities")
        {
            dcgmFieldSummaryRequest_t request0 {};
            request0.entityId = 9;
            dcgmFieldSummaryRequest_t request1 {};
            request1.entityId       = 3;
            dcgmReturn_t const ret0 = recorder.GetFieldSummary(request0);
            dcgmReturn_t const ret1 = recorder.GetFieldSummary(request1);

            THEN("both requests receive the same canned values and keep their entity IDs")
            {
                CHECK(ret0 == DCGM_ST_OK);
                CHECK(ret1 == DCGM_ST_OK);
                CHECK(request0.entityId == 9);
                CHECK(request1.entityId == 3);
                CHECK(request0.response.values[0].fp64 == 125.0);
                CHECK(request0.response.values[1].fp64 == 100.0);
                CHECK(request1.response.values[0].fp64 == 125.0);
                CHECK(request1.response.values[1].fp64 == 100.0);
            }
        }

        WHEN("the summary is replaced with a failure")
        {
            recorder.SetFieldSummary(DCGM_ST_GENERIC_ERROR, 0.0, 0.0);

            dcgmFieldSummaryRequest_t request {};
            request.response.values[0].fp64 = 1.5;
            request.response.values[1].fp64 = 2.5;
            dcgmReturn_t const ret          = recorder.GetFieldSummary(request);

            THEN("the later status is returned without writing summary values")
            {
                CHECK(ret == DCGM_ST_GENERIC_ERROR);
                CHECK(request.response.values[0].fp64 == 1.5);
                CHECK(request.response.values[1].fp64 == 2.5);
            }
        }

        WHEN("the summary is replaced with zeros")
        {
            recorder.SetFieldSummary(DCGM_ST_OK, 0.0, 0.0);

            dcgmFieldSummaryRequest_t request {};
            request.response.values[0].fp64 = 1.5;
            request.response.values[1].fp64 = 2.5;
            dcgmReturn_t const ret          = recorder.GetFieldSummary(request);

            THEN("the later configuration is written over the caller's prior values")
            {
                CHECK(ret == DCGM_ST_OK);
                CHECK(request.response.values[0].fp64 == 0.0);
                CHECK(request.response.values[1].fp64 == 0.0);
            }
        }
    }

    GIVEN("a failing field summary configuration")
    {
        recorder.SetFieldSummary(DCGM_ST_GENERIC_ERROR, 70.0, 65.0);

        WHEN("a field summary is requested")
        {
            dcgmFieldSummaryRequest_t request {};
            request.response.values[0].fp64 = 1.5;
            request.response.values[1].fp64 = 2.5;
            dcgmReturn_t const ret          = recorder.GetFieldSummary(request);

            THEN("the configured status is returned without writing summary values")
            {
                CHECK(ret == DCGM_ST_GENERIC_ERROR);
                CHECK(request.response.values[0].fp64 == 1.5);
                CHECK(request.response.values[1].fp64 == 2.5);
            }
        }
    }
}

SCENARIO_METHOD(MockDcgmRecorderTestFixture, "MockDcgmRecorder: GetGpuUtilizationNote returns the configured note")
{
    GIVEN("an unconfigured recorder")
    {
        WHEN("a utilization note is requested")
        {
            std::string const note = recorder.GetGpuUtilizationNote(0, 0);

            THEN("an empty note is returned")
            {
                CHECK(note.empty());
            }
        }
    }

    GIVEN("a configured utilization note")
    {
        recorder.SetGpuUtilizationNote(" GPU utilization was low.");

        WHEN("the note is requested for different GPUs and timestamps")
        {
            std::string const noteGpu0 = recorder.GetGpuUtilizationNote(0, 0);
            std::string const noteGpu3 = recorder.GetGpuUtilizationNote(3, 1000);

            THEN("the same configured note is returned")
            {
                CHECK(noteGpu0 == " GPU utilization was low.");
                CHECK(noteGpu3 == " GPU utilization was low.");
            }
        }

        WHEN("the note is replaced")
        {
            recorder.SetGpuUtilizationNote("");

            THEN("the later configuration is returned")
            {
                CHECK(recorder.GetGpuUtilizationNote(0, 0).empty());
            }
        }
    }
}
