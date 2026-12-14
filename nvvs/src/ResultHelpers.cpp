/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "ResultHelpers.h"

#include <DcgmLogging.h>

#include <json/value.h>

#include <algorithm>
#include <array>

dcgmDiagResult_t GetOverallDiagResult(dcgmDiagEntityResults_v2 const &entityResults)
{
    if (entityResults.numErrors > 0)
    {
        return DCGM_DIAG_RESULT_FAIL;
    }

    unsigned int const numResults = std::min(static_cast<unsigned int>(std::size(entityResults.results)),
                                             static_cast<unsigned int>(entityResults.numResults));
    unsigned int warnCount        = 0;
    unsigned int skipCount        = 0;
    unsigned int passCount        = 0;
    for (unsigned int i = 0; i < numResults; ++i)
    {
        if (entityResults.results[i].result == DCGM_DIAG_RESULT_FAIL)
        {
            return DCGM_DIAG_RESULT_FAIL;
        }
        warnCount += (entityResults.results[i].result == DCGM_DIAG_RESULT_WARN);
        skipCount += (entityResults.results[i].result == DCGM_DIAG_RESULT_SKIP);
        passCount += (entityResults.results[i].result == DCGM_DIAG_RESULT_PASS);
    }

    if (warnCount > 0)
    {
        return DCGM_DIAG_RESULT_WARN;
    }
    if (passCount > 0)
    {
        return DCGM_DIAG_RESULT_PASS;
    }
    if (skipCount > 0)
    {
        return DCGM_DIAG_RESULT_SKIP;
    }
    return DCGM_DIAG_RESULT_NOT_RUN;
}

std::optional<dcgmDiagResult_t> GetNicEudAuxResult(Json::Value const &auxData)
{
    if (!auxData.isObject())
    {
        return std::nullopt;
    }

    auto const &result = auxData["result"];
    if (!result.isString())
    {
        return std::nullopt;
    }

    auto const resultString = result.asString();
    if (resultString == "SKIP")
    {
        return DCGM_DIAG_RESULT_SKIP;
    }
    if (resultString == "PASS")
    {
        return DCGM_DIAG_RESULT_PASS;
    }
    if (resultString == "FAIL")
    {
        return DCGM_DIAG_RESULT_FAIL;
    }

    return std::nullopt;
}

dcgmDiagResult_t CombineDiagResults(dcgmDiagResult_t standardResult, dcgmDiagResult_t auxiliaryResult)
{
    constexpr std::array<dcgmDiagResult_t, 5> resultPriorityArray {
        DCGM_DIAG_RESULT_NOT_RUN, DCGM_DIAG_RESULT_SKIP, DCGM_DIAG_RESULT_PASS,
        DCGM_DIAG_RESULT_WARN,    DCGM_DIAG_RESULT_FAIL,
    };

    auto const standardIt  = std::find(resultPriorityArray.begin(), resultPriorityArray.end(), standardResult);
    auto const auxiliaryIt = std::find(resultPriorityArray.begin(), resultPriorityArray.end(), auxiliaryResult);
    if (standardIt == resultPriorityArray.end() || auxiliaryIt == resultPriorityArray.end())
    {
        log_error("Cannot combine unexpected diagnostic results [{}] and [{}].", standardResult, auxiliaryResult);
        return standardResult;
    }

    return standardIt < auxiliaryIt ? auxiliaryResult : standardResult;
}
