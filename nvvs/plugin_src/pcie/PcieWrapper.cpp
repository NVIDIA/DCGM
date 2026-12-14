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
#include "Pcie.h"
#include "PciePluginInfo.h"

#include <DcgmOps.h>
#include <DcgmOpsAnyUniquePtr.hpp>
#include <PluginCommon.h>
#include <PluginInterface.h>

#include <CublasOps.hpp>
#include <CublasOpsAnyUniquePtr.hpp>
#include <CudaCommon.h>
#include <CudaCommonAnyUniquePtr.hpp>
#include <CudaOps.hpp>
#include <CudaOpsAnyUniquePtr.hpp>
#include <algorithm>
#include <memory>

extern "C" {

dcgmReturn_t InitializePlugin(dcgmHandle_t handle,
                              dcgmDiagPluginStatFieldIds_t *statFieldIds,
                              void **userData,
                              DcgmLoggingSeverity_t loggingSeverity,
                              hostEngineAppenderCallbackFp_t loggingCallback,
                              dcgmDiagPluginAttr_v1 const *pluginAttr,
                              NvvsCommonPtr nvvsCommon,
                              HangDetectMonitor *monitor)
{
    if (userData == nullptr)
    {
        log_error("InitializePlugin called with null userData");
        return DCGM_ST_BADPARAM;
    }

    if (statFieldIds != nullptr)
    {
        size_t fieldCount;
        unsigned int const *fieldIds = GetFieldIds(fieldCount);

        statFieldIds->numFieldIds = fieldCount;
        std::copy(fieldIds, fieldIds + fieldCount, statFieldIds->fieldIds);
    }

    CudaOpsAnyUniquePtr cudaOps       = std::make_unique<CudaOps>();
    CudaCommonAnyUniquePtr cudaCommon = std::make_unique<CudaCommon>(cudaOps.AsAnyRef());
    auto bg                           = std::make_unique<BusGrind>(handle,
                                                                   std::make_unique<DcgmNs::DcgmOps>(),
                                                                   std::move(cudaOps),
                                                                   std::make_unique<CublasOps>(),
                                                                   std::move(cudaCommon),
                                                                   *nvvsCommon);

    bg->SetPluginAttr(pluginAttr);
    bg->SetHangDetectMonitor(monitor);
    InitializeLoggingCallbacks(loggingSeverity, loggingCallback, bg->GetDisplayName());
    *userData = bg.release();

    return DCGM_ST_OK;
}

dcgmReturn_t RunTest(char const *testName,
                     unsigned int /* timeout */,
                     unsigned int numParameters,
                     const dcgmDiagPluginTestParameter_t *testParameters,
                     dcgmDiagPluginEntityList_v1 const *entityInfo,
                     void *userData)
{
    auto const ret
        = DcgmNs::Nvvs::ValidateRunTestParameters(testName, numParameters, testParameters, entityInfo, userData);
    if (ret != DCGM_ST_OK)
    {
        return ret;
    }
    auto *bg = static_cast<BusGrind *>(userData);
    bg->Go(testName, entityInfo, numParameters, testParameters);
    return DCGM_ST_OK;
}


dcgmReturn_t RetrieveCustomStats(char const *testName, dcgmDiagCustomStats_t *customStats, void *userData)
{
    if (testName != nullptr && customStats != nullptr && userData != nullptr)
    {
        auto *bg = static_cast<BusGrind *>(userData);
        return bg->PopulateCustomStats(testName, *customStats);
    }
    return DCGM_ST_BADPARAM;
}

dcgmReturn_t RetrieveResults(char const *testName, dcgmDiagEntityResults_v2 *entityResults, void *userData)
{
    if (testName == nullptr || entityResults == nullptr || userData == nullptr)
    {
        return DCGM_ST_BADPARAM;
    }
    auto *bg = static_cast<BusGrind *>(userData);
    return bg->GetResults(testName, entityResults);
}

} // END extern "C"
