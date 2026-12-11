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

#include "MockDcgmRecorder.h"

#include <utility>

dcgmReturn_t MockDcgmRecorder::GetCurrentFieldValue(unsigned int gpuId,
                                                    unsigned short fieldId,
                                                    dcgmFieldValue_v2 &value,
                                                    unsigned int /* flags */)
{
    auto const it = m_fieldValues.find({ gpuId, fieldId });
    if (it == m_fieldValues.end())
    {
        return DCGM_ST_NOT_SUPPORTED;
    }

    value = it->second.second;
    return it->second.first;
}

dcgmReturn_t MockDcgmRecorder::GetFieldSummary(dcgmFieldSummaryRequest_t &request)
{
    if (m_fieldSummaryReturn != DCGM_ST_OK)
    {
        return m_fieldSummaryReturn;
    }

    request.response.values[0].fp64 = m_fieldSummaryMax;
    request.response.values[1].fp64 = m_fieldSummaryAvg;
    return DCGM_ST_OK;
}

std::string MockDcgmRecorder::GetGpuUtilizationNote(unsigned int /* gpuId */, timelib64_t /* startTime */)
{
    return m_utilizationNote;
}

void MockDcgmRecorder::SetCurrentFieldValue(unsigned int gpuId,
                                            unsigned short fieldId,
                                            dcgmReturn_t ret,
                                            dcgmFieldValue_v2 value)
{
    m_fieldValues[{ gpuId, fieldId }] = { ret, value };
}

void MockDcgmRecorder::SetFieldSummary(dcgmReturn_t ret, double maxValue, double avgValue)
{
    m_fieldSummaryReturn = ret;
    m_fieldSummaryMax    = maxValue;
    m_fieldSummaryAvg    = avgValue;
}

void MockDcgmRecorder::SetGpuUtilizationNote(std::string note)
{
    m_utilizationNote = std::move(note);
}
