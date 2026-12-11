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
#pragma once

#include <DcgmRecorder.h>

#include <map>
#include <string>
#include <utility>

/**
 * State-based fake of @ref DcgmRecorderBase for NVVS plugin unit tests.
 *
 * Unconfigured @ref GetCurrentFieldValue and @ref GetFieldSummary calls return
 * @c DCGM_ST_NOT_SUPPORTED, matching @ref DcgmRecorderBase. Tests configure
 * canned field values, field-summary results, and utilization notes through the
 * setters below.
 *
 * @ref GetCurrentFieldValue is keyed only by GPU ID and field ID; @p flags is
 * ignored. @ref GetFieldSummary returns one canned result for every request.
 * @ref GetGpuUtilizationNote is empty until set, then returns that string for
 * every GPU ID and timestamp.
 */
class MockDcgmRecorder : public DcgmRecorderBase
{
public:
    ~MockDcgmRecorder() override = default;

    dcgmReturn_t GetCurrentFieldValue(unsigned int gpuId,
                                      unsigned short fieldId,
                                      dcgmFieldValue_v2 &value,
                                      unsigned int flags) override;

    dcgmReturn_t GetFieldSummary(dcgmFieldSummaryRequest_t &request) override;

    std::string GetGpuUtilizationNote(unsigned int gpuId, timelib64_t startTime) override;

    /**
     * Configure the result of @ref GetCurrentFieldValue for one GPU field.
     *
     * @param[in] gpuId   GPU entity ID
     * @param[in] fieldId DCGM field ID
     * @param[in] ret     Status returned to the caller
     * @param[in] value   Field payload copied to the caller when this GPU/field pair is configured
     */
    void SetCurrentFieldValue(unsigned int gpuId,
                              unsigned short fieldId,
                              dcgmReturn_t ret,
                              dcgmFieldValue_v2 value = {});

    /**
     * Configure the result of @ref GetFieldSummary.
     *
     * On success, @c request.response.values[0] receives @p maxValue and
     * @c values[1] receives @p avgValue, matching how NVVS plugins read
     * @c DCGM_SUMMARY_MAX | @c DCGM_SUMMARY_AVG summaries.
     *
     * @param[in] ret      Status returned to the caller
     * @param[in] maxValue Summary maximum written on success
     * @param[in] avgValue Summary average written on success
     */
    void SetFieldSummary(dcgmReturn_t ret, double maxValue = 0.0, double avgValue = 0.0);

    /**
     * Configure the string returned by @ref GetGpuUtilizationNote.
     *
     * @param[in] note Utilization note copied to the caller
     */
    void SetGpuUtilizationNote(std::string note);

private:
    std::map<std::pair<unsigned int, unsigned short>, std::pair<dcgmReturn_t, dcgmFieldValue_v2>> m_fieldValues;
    dcgmReturn_t m_fieldSummaryReturn { DCGM_ST_NOT_SUPPORTED };
    double m_fieldSummaryMax { 0.0 };
    double m_fieldSummaryAvg { 0.0 };
    std::string m_utilizationNote;
};
