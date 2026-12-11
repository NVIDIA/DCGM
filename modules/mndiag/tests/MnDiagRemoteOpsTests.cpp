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

#include <MnDiagRemoteOps.hpp>

#include <DcgmOpsAnyRef.hpp>
#include <MockDcgmOps.h>
#include <dcgm_structs.h>

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <mutex>
#include <set>
#include <string>
#include <vector>

using DcgmNs::MnDiag::BatchedFanOut;
using DcgmNs::MnDiag::FanOutMultinodeRequest;

namespace
{

ConnectionMap MakeConnections(std::size_t count, dcgmHandle_t firstHandle = 1)
{
    ConnectionMap connections;
    for (std::size_t i = 0; i < count; ++i)
    {
        std::string const hostname = "host-" + std::to_string(i);
        connections[hostname]      = ConnectionInfo {
            .handle           = static_cast<dcgmHandle_t>(firstHandle + i),
            .remotePort       = 5555,
            .isLoopback       = false,
            .uid              = 0,
            .remoteSocketPath = "",
        };
    }
    return connections;
}

ConnectionMap MakeConnectionsWithLoopback(std::size_t remoteCount, dcgmHandle_t firstHandle = 1)
{
    ConnectionMap connections = MakeConnections(remoteCount, firstHandle);
    connections["localhost"]  = ConnectionInfo {
        .handle           = 0,
        .remotePort       = 0,
        .isLoopback       = true,
        .uid              = 0,
        .remoteSocketPath = "",
    };
    return connections;
}

} // namespace

// ---------------------------------------------------------------------------
// BatchedFanOut tests
// ---------------------------------------------------------------------------

class BatchedFanOutTestFixture
{
protected:
    std::mutex visitedMutex;
    std::set<std::string> visitedHosts;
};

SCENARIO_METHOD(BatchedFanOutTestFixture, "BatchedFanOut: visits all non-loopback hosts")
{
    GIVEN("a connection map with remote and loopback entries")
    {
        ConnectionMap connections = MakeConnectionsWithLoopback(3);

        WHEN("BatchedFanOut is called with batch size larger than host count")
        {
            BatchedFanOut(connections, 10, [this](std::string const &hostname, ConnectionInfo const &) {
                std::lock_guard lg(visitedMutex);
                visitedHosts.insert(hostname);
            });

            THEN("only non-loopback hosts are visited")
            {
                CHECK(visitedHosts.size() == 3);
                CHECK(visitedHosts.contains("host-0"));
                CHECK(visitedHosts.contains("host-1"));
                CHECK(visitedHosts.contains("host-2"));
                CHECK_FALSE(visitedHosts.contains("localhost"));
            }
        }
    }
}

SCENARIO_METHOD(BatchedFanOutTestFixture, "BatchedFanOut: respects batch size")
{
    GIVEN("4 remote connections and batch size 2")
    {
        ConnectionMap connections = MakeConnections(4);

        WHEN("BatchedFanOut is called")
        {
            BatchedFanOut(connections, 2, [this](std::string const &hostname, ConnectionInfo const &) {
                std::lock_guard lg(visitedMutex);
                visitedHosts.insert(hostname);
            });

            THEN("all hosts are visited across batches")
            {
                CHECK(visitedHosts.size() == 4);
            }
        }
    }
}

SCENARIO_METHOD(BatchedFanOutTestFixture, "BatchedFanOut: aborts on external failure flag")
{
    GIVEN("4 remote connections and a pre-set failure flag")
    {
        ConnectionMap connections = MakeConnections(4);
        std::atomic<bool> anyFailure { true };

        WHEN("BatchedFanOut is called with the failure flag already set")
        {
            BatchedFanOut(
                connections,
                1,
                [this](std::string const &hostname, ConnectionInfo const &) {
                    std::lock_guard lg(visitedMutex);
                    visitedHosts.insert(hostname);
                },
                &anyFailure);

            THEN("no hosts are visited because early abort triggered before the first batch")
            {
                CHECK(visitedHosts.empty());
            }
        }
    }
}

SCENARIO_METHOD(BatchedFanOutTestFixture, "BatchedFanOut: handles zero batch size gracefully")
{
    GIVEN("connections and batch size 0")
    {
        ConnectionMap connections = MakeConnections(2);

        WHEN("BatchedFanOut is called")
        {
            BatchedFanOut(connections, 0, [this](std::string const &hostname, ConnectionInfo const &) {
                std::lock_guard lg(visitedMutex);
                visitedHosts.insert(hostname);
            });

            THEN("no hosts are visited")
            {
                CHECK(visitedHosts.empty());
            }
        }
    }
}

SCENARIO_METHOD(BatchedFanOutTestFixture, "BatchedFanOut: handles empty connection map")
{
    GIVEN("an empty connection map")
    {
        ConnectionMap connections;

        WHEN("BatchedFanOut is called")
        {
            BatchedFanOut(connections, 10, [this](std::string const &hostname, ConnectionInfo const &) {
                std::lock_guard lg(visitedMutex);
                visitedHosts.insert(hostname);
            });

            THEN("no hosts are visited")
            {
                CHECK(visitedHosts.empty());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FanOutMultinodeRequest tests
// ---------------------------------------------------------------------------

class FanOutMultinodeRequestTestFixture
{
protected:
    DcgmNs::MockDcgmOps mockOps;
    DcgmNs::DcgmOpsAnyRef dcgmOpsRef { mockOps };

    FanOutMultinodeRequestTestFixture()
    {
        mockOps.SetMultinodeRequestResult(DCGM_ST_OK);
    }
};

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: all hosts succeed")
{
    GIVEN("3 remote connections and a mock that returns OK")
    {
        ConnectionMap connections = MakeConnections(3);

        WHEN("FanOutMultinodeRequest is called")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(connections,
                                                         dcgmOpsRef,
                                                         64,
                                                         dcgmMultinodeTestType_t::mnubergemm,
                                                         MnDiagRequestType::ReserveResources,
                                                         [](std::string const &, dcgmMultinodeRequest_t &request) {
                                                             request.requestData.resource.headNodeId = 42;
                                                         });

            THEN("the result is DCGM_ST_OK")
            {
                CHECK(result == DCGM_ST_OK);
            }

            THEN("the mock received 3 RPC calls")
            {
                CHECK(mockOps.GetMultinodeRequestCallCount() == 3);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: propagates RPC failure")
{
    GIVEN("connections where the mock returns an error")
    {
        ConnectionMap connections = MakeConnections(2);
        mockOps.SetMultinodeRequestResult(DCGM_ST_TIMEOUT);

        WHEN("FanOutMultinodeRequest is called without a result callback")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(connections,
                                                         dcgmOpsRef,
                                                         64,
                                                         dcgmMultinodeTestType_t::mnubergemm,
                                                         MnDiagRequestType::ReserveResources,
                                                         [](std::string const &, dcgmMultinodeRequest_t &) {});

            THEN("the result is the RPC error code")
            {
                CHECK(result == DCGM_ST_TIMEOUT);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture,
                "FanOutMultinodeRequest: callback-only failure returns the callback error code")
{
    GIVEN("connections where the RPC succeeds but the callback reports failure")
    {
        ConnectionMap connections = MakeConnections(1);

        WHEN("the result callback returns a non-OK code")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(
                connections,
                dcgmOpsRef,
                64,
                dcgmMultinodeTestType_t::mnubergemm,
                MnDiagRequestType::ReserveResources,
                [](std::string const &, dcgmMultinodeRequest_t &) {},
                [](std::string const &, dcgmMultinodeRequest_t &, dcgmReturn_t) -> dcgmReturn_t {
                    return DCGM_ST_IN_USE;
                });

            THEN("the callback's error code is returned")
            {
                CHECK(result == DCGM_ST_IN_USE);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture,
                "FanOutMultinodeRequest: returns defaultError when callback flags failure but stores OK")
{
    GIVEN("a result callback that stores OK but the failure flag is set externally")
    {
        ConnectionMap connections = MakeConnections(1);
        std::atomic<bool> anyFailure { false };

        WHEN("the external failure flag is set by the callback thread")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(
                connections,
                dcgmOpsRef,
                64,
                dcgmMultinodeTestType_t::mnubergemm,
                MnDiagRequestType::DetectProcess,
                [](std::string const &, dcgmMultinodeRequest_t &) {},
                [&anyFailure](std::string const &, dcgmMultinodeRequest_t &, dcgmReturn_t) -> dcgmReturn_t {
                    // Simulate: RPC was OK but we set the external flag for some other reason.
                    // The callback itself returns OK.
                    anyFailure.store(true, std::memory_order_relaxed);
                    return DCGM_ST_OK;
                },
                DCGM_ST_CHILD_SPAWN_FAILED,
                &anyFailure);

            THEN("defaultError is returned because the failure flag is set but all stored results are OK")
            {
                CHECK(result == DCGM_ST_CHILD_SPAWN_FAILED);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture,
                "FanOutMultinodeRequest: first error is returned among multiple failures")
{
    GIVEN("3 connections with per-handle error handlers")
    {
        ConnectionMap connections = MakeConnections(3);

        // Make host-1 fail with DCGM_ST_TIMEOUT and host-2 fail with DCGM_ST_IN_USE.
        // All use the same request type; we vary the error by handle.
        mockOps.SetMultinodeRequestHandler(2, // handle for host-1
                                           MnDiagRequestType::ReserveResources,
                                           [](dcgmHandle_t, dcgmMultinodeRequest_t *) { return DCGM_ST_TIMEOUT; });
        mockOps.SetMultinodeRequestHandler(3, // handle for host-2
                                           MnDiagRequestType::ReserveResources,
                                           [](dcgmHandle_t, dcgmMultinodeRequest_t *) { return DCGM_ST_IN_USE; });

        WHEN("FanOutMultinodeRequest is called with batch size 64 (all in one batch)")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(connections,
                                                         dcgmOpsRef,
                                                         64,
                                                         dcgmMultinodeTestType_t::mnubergemm,
                                                         MnDiagRequestType::ReserveResources,
                                                         [](std::string const &, dcgmMultinodeRequest_t &) {});

            THEN("the result is one of the failure codes")
            {
                CHECK((result == DCGM_ST_TIMEOUT || result == DCGM_ST_IN_USE));
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture,
                "FanOutMultinodeRequest: RPC errors take precedence over callback-only failures")
{
    GIVEN("2 hosts: one with RPC failure, one with callback-only failure")
    {
        ConnectionMap connections = MakeConnections(2);

        // host-0 (handle 1) succeeds at RPC but callback says IN_USE
        // host-1 (handle 2) fails at RPC with TIMEOUT
        mockOps.SetMultinodeRequestHandler(2,
                                           MnDiagRequestType::ReserveResources,
                                           [](dcgmHandle_t, dcgmMultinodeRequest_t *) { return DCGM_ST_TIMEOUT; });

        WHEN("FanOutMultinodeRequest is called")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(
                connections,
                dcgmOpsRef,
                64,
                dcgmMultinodeTestType_t::mnubergemm,
                MnDiagRequestType::ReserveResources,
                [](std::string const &, dcgmMultinodeRequest_t &) {},
                [](std::string const &, dcgmMultinodeRequest_t &, dcgmReturn_t rpcResult) -> dcgmReturn_t {
                    if (rpcResult != DCGM_ST_OK)
                    {
                        return rpcResult;
                    }
                    return DCGM_ST_IN_USE; // business-logic failure
                },
                DCGM_ST_IN_USE);

            THEN("the RPC transport error is returned, not the callback-derived error")
            {
                CHECK(result == DCGM_ST_TIMEOUT);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: setup callback populates request fields")
{
    GIVEN("a single connection and a setup callback that sets headNodeId")
    {
        ConnectionMap connections      = MakeConnections(1);
        std::size_t capturedHeadNodeId = 0;

        mockOps.SetMultinodeRequestHandler(MnDiagRequestType::AuthorizeConnection,
                                           [&capturedHeadNodeId](dcgmHandle_t, dcgmMultinodeRequest_t *request) {
                                               capturedHeadNodeId = request->requestData.authorization.headNodeId;
                                               return DCGM_ST_OK;
                                           });

        WHEN("FanOutMultinodeRequest is called with a setup that sets headNodeId=99")
        {
            FanOutMultinodeRequest(connections,
                                   dcgmOpsRef,
                                   64,
                                   dcgmMultinodeTestType_t::mnubergemm,
                                   MnDiagRequestType::AuthorizeConnection,
                                   [](std::string const &, dcgmMultinodeRequest_t &request) {
                                       request.requestData.authorization.headNodeId = 99;
                                   });

            THEN("the mock received the configured headNodeId")
            {
                CHECK(capturedHeadNodeId == 99);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: request fields are set correctly")
{
    GIVEN("a single connection")
    {
        ConnectionMap connections = MakeConnections(1);
        dcgmMultinodeTestType_t capturedTestType {};
        dcgmMultinodeRequestType_t capturedRequestType {};
        unsigned int capturedVersion = 0;

        mockOps.SetMultinodeRequestHandler(MnDiagRequestType::GetNodeInfo,
                                           [&](dcgmHandle_t, dcgmMultinodeRequest_t *request) {
                                               capturedVersion     = request->version;
                                               capturedTestType    = request->testType;
                                               capturedRequestType = request->requestType;
                                               return DCGM_ST_OK;
                                           });

        WHEN("FanOutMultinodeRequest is called")
        {
            FanOutMultinodeRequest(connections,
                                   dcgmOpsRef,
                                   64,
                                   dcgmMultinodeTestType_t::nvloom,
                                   MnDiagRequestType::GetNodeInfo,
                                   [](std::string const &, dcgmMultinodeRequest_t &) {});

            THEN("the request has the correct version, testType, and requestType")
            {
                CHECK(capturedVersion == dcgmMultinodeRequest_version);
                CHECK(capturedTestType == dcgmMultinodeTestType_t::nvloom);
                CHECK(capturedRequestType == MnDiagRequestType::GetNodeInfo);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: skips loopback entries")
{
    GIVEN("connections with 2 remote hosts and 1 loopback host")
    {
        ConnectionMap connections = MakeConnectionsWithLoopback(2);

        WHEN("FanOutMultinodeRequest is called")
        {
            FanOutMultinodeRequest(connections,
                                   dcgmOpsRef,
                                   64,
                                   dcgmMultinodeTestType_t::mnubergemm,
                                   MnDiagRequestType::ReserveResources,
                                   [](std::string const &, dcgmMultinodeRequest_t &) {});

            THEN("only 2 RPC calls are made (loopback skipped)")
            {
                CHECK(mockOps.GetMultinodeRequestCallCount() == 2);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: rejects zero batch size")
{
    GIVEN("connections and batch size 0")
    {
        ConnectionMap connections = MakeConnections(2);

        WHEN("FanOutMultinodeRequest is called with batchSize=0")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(connections,
                                                         dcgmOpsRef,
                                                         0,
                                                         dcgmMultinodeTestType_t::mnubergemm,
                                                         MnDiagRequestType::ReserveResources,
                                                         [](std::string const &, dcgmMultinodeRequest_t &) {});

            THEN("the result is DCGM_ST_BADPARAM")
            {
                CHECK(result == DCGM_ST_BADPARAM);
            }

            THEN("no RPC calls were made")
            {
                CHECK(mockOps.GetMultinodeRequestCallCount() == 0);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: empty connection map succeeds")
{
    GIVEN("an empty connection map")
    {
        ConnectionMap connections;

        WHEN("FanOutMultinodeRequest is called")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(connections,
                                                         dcgmOpsRef,
                                                         64,
                                                         dcgmMultinodeTestType_t::mnubergemm,
                                                         MnDiagRequestType::ReserveResources,
                                                         [](std::string const &, dcgmMultinodeRequest_t &) {});

            THEN("the result is DCGM_ST_OK")
            {
                CHECK(result == DCGM_ST_OK);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture, "FanOutMultinodeRequest: early abort via external failure flag")
{
    GIVEN("4 connections with batch size 1 and a pre-set external failure flag")
    {
        ConnectionMap connections = MakeConnections(4);
        std::atomic<bool> anyFailure { true };

        WHEN("FanOutMultinodeRequest is called")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(
                connections,
                dcgmOpsRef,
                1,
                dcgmMultinodeTestType_t::mnubergemm,
                MnDiagRequestType::ReserveResources,
                [](std::string const &, dcgmMultinodeRequest_t &) {},
                {},
                DCGM_ST_GENERIC_ERROR,
                &anyFailure);

            THEN("the helper aborts early and returns the default error")
            {
                CHECK(result == DCGM_ST_GENERIC_ERROR);
                CHECK(mockOps.GetMultinodeRequestCallCount() == 0);
            }
        }
    }
}

SCENARIO_METHOD(FanOutMultinodeRequestTestFixture,
                "FanOutMultinodeRequest: result callback can perform side effects with its own synchronization")
{
    GIVEN("3 connections and a result callback that collects hostnames")
    {
        ConnectionMap connections = MakeConnections(3);
        std::mutex hostsMutex;
        std::vector<std::string> collectedHosts;

        WHEN("FanOutMultinodeRequest is called")
        {
            dcgmReturn_t result = FanOutMultinodeRequest(
                connections,
                dcgmOpsRef,
                64,
                dcgmMultinodeTestType_t::mnubergemm,
                MnDiagRequestType::GetNodeInfo,
                [](std::string const &, dcgmMultinodeRequest_t &) {},
                [&collectedHosts,
                 &hostsMutex](std::string const &hostname, dcgmMultinodeRequest_t &, dcgmReturn_t) -> dcgmReturn_t {
                    std::lock_guard lg(hostsMutex);
                    collectedHosts.push_back(hostname);
                    return DCGM_ST_OK;
                });

            THEN("all hostnames were collected")
            {
                CHECK(result == DCGM_ST_OK);
                CHECK(collectedHosts.size() == 3);
            }
        }
    }
}
