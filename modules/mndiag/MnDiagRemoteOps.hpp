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

#include "DcgmMnDiagManager.h"

#include <DcgmLogging.h>
#include <DcgmOpsAnyRef.hpp>
#include <dcgm_multinode_internal.h>

#include <atomic>
#include <concepts>
#include <functional>
#include <thread>
#include <vector>

namespace DcgmNs::MnDiag
{

/**
 * Executes a callable on each non-loopback connection in batches of at most @p batchSize concurrent threads.
 *
 * @param[in] connections  The hostname-to-ConnectionInfo map.
 * @param[in] batchSize    Maximum number of concurrent jthreads per batch.
 * @param[in] func         Callable invoked as func(hostname, connInfo) in each thread.
 * @param[in] anyFailure   Optional pointer to an atomic flag checked between batches. When non-null
 *                          and the pointed-to value is true after a batch completes, remaining batches
 *                          are skipped. Atomic because writers may be on threads outside this function's
 *                          own batches (e.g. a concurrent headNodeThread).
 */
template <std::invocable<std::string const &, ConnectionInfo const &> Func>
void BatchedFanOut(ConnectionMap const &connections,
                   std::size_t batchSize,
                   Func &&func,
                   std::atomic<bool> const *anyFailure = nullptr)
{
    if (batchSize == 0)
    {
        log_error("BatchedFanOut called with batchSize=0");
        return;
    }

    std::vector<std::pair<std::string, ConnectionInfo>> remoteHosts;
    for (auto const &[hostname, connInfo] : connections)
    {
        if (!connInfo.isLoopback)
        {
            remoteHosts.emplace_back(hostname, connInfo);
        }
    }

    for (std::size_t i = 0; i < remoteHosts.size(); i += batchSize)
    {
        if (anyFailure != nullptr && anyFailure->load(std::memory_order_relaxed))
        {
            log_warning("BatchedFanOut: early termination due to failure at batch starting at node {}/{}",
                        i,
                        remoteHosts.size());
            break;
        }

        std::size_t const end = std::min(i + batchSize, remoteHosts.size());
        std::vector<std::jthread> threads;
        threads.reserve(end - i);

        for (std::size_t j = i; j < end; ++j)
        {
            threads.emplace_back([&func, hostname = remoteHosts[j].first, connInfo = remoteHosts[j].second]() {
                func(hostname, connInfo);
            });
        }
    }
}

/** Callback invoked before each RPC to populate request-specific fields.
 *
 *  Called from a worker thread. The request's @c version, @c testType, and
 *  @c requestType fields are already set.
 */
using RequestSetupFn = std::function<void(std::string const &hostname, dcgmMultinodeRequest_t &request)>;

/** Callback invoked after each RPC to evaluate the per-host outcome.
 *
 *  Called from a worker thread **without** a mutex. When the callback touches
 *  shared caller state (e.g. populating a node-info map), it must provide its
 *  own synchronization.
 *
 *  @return @c DCGM_ST_OK to mark the host as successful, or a non-OK code to
 *          mark it as failed. Both the raw RPC code and the callback return
 *          are stored; transport errors take precedence during first-error
 *          extraction (see @ref FanOutMultinodeRequest).
 *          When empty, the RPC return code is used directly.
 */
using ResultCallbackFn
    = std::function<dcgmReturn_t(std::string const &hostname, dcgmMultinodeRequest_t &request, dcgmReturn_t rpcResult)>;

/** Send a @c dcgmMultinodeRequest to every non-loopback connection in parallel batches.
 *
 * The helper manages mutex-guarded result collection, per-batch early-abort on
 * failure, and first-error extraction so callers do not repeat that boilerplate.
 *
 * @param[in] connections      Hostname-to-ConnectionInfo map.
 * @param[in] dcgmOps          DCGM operations handle for making the RPC.
 * @param[in] batchSize         Maximum concurrent threads per batch.
 * @param[in] testType          Test type field for the request.
 * @param[in] requestType       Request type field for the request.
 * @param[in] setupRequest      Called before the RPC for each host. Not under a mutex.
 * @param[in] onResult          Called after the RPC for each host. Not under a mutex;
 *                               callers that touch shared state must synchronize.
 *                               Returns the effective result for the host. Both the
 *                               raw RPC code and the effective result are recorded;
 *                               during first-error extraction transport errors (non-OK
 *                               RPC codes) are checked first, then callback-derived
 *                               errors, then @p defaultError.
 *                               When empty, the RPC return code is used as-is.
 * @param[in] defaultError      Returned when at least one host failed but every stored
 *                               @c dcgmReturn_t is @c DCGM_ST_OK.
 * @param[in,out] anyFailure    Optional bidirectional atomic flag. The helper sets it to
 *                               @c true on failure; it is also checked between batches for
 *                               early abort. Pass @c nullptr if no external sharing is needed.
 *
 * @return @c DCGM_ST_OK if all hosts succeeded. Otherwise, the first non-OK
 *         per-host @c dcgmReturn_t, or @p defaultError.
 */
dcgmReturn_t FanOutMultinodeRequest(ConnectionMap const &connections,
                                    DcgmNs::DcgmOpsAnyRef &dcgmOps,
                                    std::size_t batchSize,
                                    dcgmMultinodeTestType_t testType,
                                    MnDiagRequestType requestType,
                                    RequestSetupFn const &setupRequest,
                                    ResultCallbackFn const &onResult = {},
                                    dcgmReturn_t defaultError        = DCGM_ST_GENERIC_ERROR,
                                    std::atomic<bool> *anyFailure    = nullptr);

} // namespace DcgmNs::MnDiag
