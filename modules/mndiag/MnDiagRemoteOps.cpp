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

#include "MnDiagRemoteOps.hpp"

#include <DcgmLogging.h>
#include <DcgmMutex.h>

#include <atomic>
#include <tuple>
#include <vector>

namespace DcgmNs::MnDiag
{

dcgmReturn_t FanOutMultinodeRequest(ConnectionMap const &connections,
                                    DcgmNs::DcgmOpsAnyRef &dcgmOps,
                                    std::size_t batchSize,
                                    dcgmMultinodeTestType_t testType,
                                    MnDiagRequestType requestType,
                                    RequestSetupFn const &setupRequest,
                                    ResultCallbackFn const &onResult,
                                    dcgmReturn_t defaultError,
                                    std::atomic<bool> *anyFailure)
{
    if (batchSize == 0)
    {
        log_error("FanOutMultinodeRequest called with batchSize=0");
        return DCGM_ST_BADPARAM;
    }

    DcgmMutex resultMutex(0);
    std::vector<std::tuple<std::string, dcgmReturn_t, dcgmReturn_t>> results; // hostname, rpcResult, effectiveResult
    std::atomic<bool> internalFailure { false };

    // Use the caller's flag when provided; otherwise track failures internally.
    std::atomic<bool> &failureFlag = anyFailure != nullptr ? *anyFailure : internalFailure;

    BatchedFanOut(
        connections,
        batchSize,
        [&](std::string const &hostname, ConnectionInfo const &connInfo) {
            dcgmMultinodeRequest_t request {};
            request.version     = dcgmMultinodeRequest_version;
            request.testType    = testType;
            request.requestType = requestType;

            setupRequest(hostname, request);

            dcgmReturn_t rpcResult = dcgmOps.dcgmMultinodeRequest(connInfo.handle, &request);

            // Evaluate business logic outside the mutex so that callbacks may
            // log and touch caller-owned state without holding the result lock.
            dcgmReturn_t effectiveResult = rpcResult;
            if (onResult)
            {
                effectiveResult = onResult(hostname, request, rpcResult);
            }

            // Only the results vector and failure flag need mutex protection.
            {
                DcgmLockGuard lg(&resultMutex);
                results.emplace_back(hostname, rpcResult, effectiveResult);
                if (rpcResult != DCGM_ST_OK || effectiveResult != DCGM_ST_OK)
                {
                    failureFlag.store(true, std::memory_order_relaxed);
                }
            }
        },
        &failureFlag);

    if (!failureFlag.load(std::memory_order_relaxed))
    {
        return DCGM_ST_OK;
    }

    // Two-pass extraction: transport errors take precedence over callback-
    // derived failures so that an RPC failure is never masked by a business-
    // logic error from a different host that happened to complete first.
    for (auto const &[hostname, rpc, eff] : results)
    {
        if (rpc != DCGM_ST_OK)
        {
            return rpc;
        }
    }
    for (auto const &[hostname, rpc, eff] : results)
    {
        if (eff != DCGM_ST_OK)
        {
            return eff;
        }
    }
    return defaultError;
}

} // namespace DcgmNs::MnDiag
