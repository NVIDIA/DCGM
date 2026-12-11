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
#include "ContextCreatePlugin.h"
#include "DcgmStringHelpers.h"
#include "dcgm_fields.h"

#include <CudaCommon.h>
#include <CudaCommonAnyUniquePtr.hpp>
#include <CudaOps.hpp>
#include <CudaOpsAnyUniquePtr.hpp>
#include <DcgmOps.h>
#include <DcgmOpsAnyUniquePtr.hpp>
#include <PluginCommon.h>
#include <PluginInterface.h>
#include <PluginLib.h>
#include <PluginStrings.h>

#include <memory>

extern "C" {

unsigned int GetPluginInterfaceVersion(void)
{
    return DCGM_DIAG_PLUGIN_INTERFACE_VERSION;
}

dcgmReturn_t GetPluginInfo(unsigned int /* pluginInterfaceVersion */, dcgmDiagPluginInfo_t *info)
{
    // TODO: Add a version check
    // parameterNames must be null terminated
    const char *parameterNames[]         = { CTXCREATE_IS_ALLOWED, CTXCREATE_IGNORE_EXCLUSIVE, nullptr };
    char const *description              = "This plugin will create a context on one of a given list of GPUs.";
    const dcgmPluginValue_t paramTypes[] = { DcgmPluginParamBool, DcgmPluginParamBool, DcgmPluginParamNone };
    DCGM_CASSERT(sizeof(parameterNames) / sizeof(const char *) == sizeof(paramTypes) / sizeof(const dcgmPluginValue_t),
                 1);

    unsigned int paramCount = 0;

    info->numTests = 1;
    for (; parameterNames[paramCount] != nullptr; paramCount++)
    {
        SafeCopyTo(info->tests[0].validParameters[paramCount].parameterName, parameterNames[paramCount]);
        info->tests[0].validParameters[paramCount].parameterType = paramTypes[paramCount];
    }

    info->tests[0].numValidParameters = paramCount;

    SafeCopyTo(info->pluginName, static_cast<char const *>(CTXCREATE_PLUGIN_NAME));
    SafeCopyTo(info->description, description);
    SafeCopyTo(info->tests[0].testName, static_cast<char const *>(CTXCREATE_PLUGIN_NAME));
    SafeCopyTo(info->tests[0].description, description);
    SafeCopyTo(info->tests[0].testCategory, CTXCREATE_PLUGIN_CATEGORY);
    info->tests[0].targetEntityGroup = DCGM_FE_GPU;

    return DCGM_ST_OK;
}

dcgmReturn_t InitializePlugin(dcgmHandle_t handle,
                              dcgmDiagPluginStatFieldIds_t * /* statFieldIds */,
                              void **userData,
                              DcgmLoggingSeverity_t loggingSeverity,
                              hostEngineAppenderCallbackFp_t loggingCallback,
                              dcgmDiagPluginAttr_v1 const *pluginAttr,
                              NvvsCommonPtr /* nvvsCommon */,
                              HangDetectMonitor * /* monitor */)
{
    CudaOpsAnyUniquePtr cudaOps       = std::make_unique<CudaOps>();
    CudaCommonAnyUniquePtr cudaCommon = std::make_unique<CudaCommon>(cudaOps.AsAnyRef());
    auto ctx                          = std::make_unique<ContextCreatePlugin>(
        handle, std::make_unique<DcgmNs::DcgmOps>(), std::move(cudaOps), std::move(cudaCommon));

    ctx->SetPluginAttr(pluginAttr);
    InitializeLoggingCallbacks(loggingSeverity, loggingCallback, ctx->GetDisplayName());
    *userData = ctx.release();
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
    auto *ctx = static_cast<ContextCreatePlugin *>(userData);
    ctx->Go(testName, entityInfo, numParameters, testParameters);
    return DCGM_ST_OK;
}


dcgmReturn_t RetrieveCustomStats(char const *testName, dcgmDiagCustomStats_t *customStats, void *userData)
{
    if (testName != nullptr && customStats != nullptr && userData != nullptr)
    {
        auto *ctx = static_cast<ContextCreatePlugin *>(userData);
        return ctx->PopulateCustomStats(testName, *customStats);
    }
    return DCGM_ST_BADPARAM;
}

dcgmReturn_t RetrieveResults(char const *testName, dcgmDiagEntityResults_v2 *entityResults, void *userData)
{
    if (testName == nullptr || entityResults == nullptr || userData == nullptr)
    {
        return DCGM_ST_BADPARAM;
    }
    auto *ctx = static_cast<ContextCreatePlugin *>(userData);
    return ctx->GetResults(testName, entityResults);
}

} // END extern "C"
