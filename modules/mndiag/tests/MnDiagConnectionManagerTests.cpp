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

#include <MnDiagConnectionManager.h>
#include <MockDcgmCoreProxy.h>
#include <MockDcgmOps.h>
#include <MockTcpSSHTunnelManager.h>
#include <MockUdsSSHTunnelManager.h>

#include <catch2/catch_test_macros.hpp>

#include <fmt/format.h>

#include <atomic>

static constexpr uid_t TEST_EFFECTIVE_UID = 0;

class MnDiagConnectionManagerTestFixture
{
protected:
    MnDiagConnectionManagerTestFixture()
        : m_localHostInfo { .hostname      = "test-host.example.com",
                            .ipv4Addresses = { "10.0.0.1" },
                            .shortHostname = "test-host" }
        , m_connectionManager(m_mockDcgmOps, m_mockCoreProxy, m_localHostInfo)
    {
        m_mockDcgmOps.UseGeneratedConnectHandles();
        m_mockDcgmOps.SetConnectV3Result(DCGM_ST_OK);
    }

    void InstallMockTcpTunnelManager()
    {
        auto mock = std::make_unique<MockTcpSSHTunnelManager>();
        mock->SetDefaultRemotePort(12345);
        mock->SetStartSessionResult(DcgmNs::Common::RemoteConn::detail::TunnelState::Active);
        m_connectionManager.SetTcpSSHTunnelManager(std::move(mock));
    }

    void InstallMockUdsTunnelManager()
    {
        auto mock = std::make_unique<MockUdsSSHTunnelManager>();
        mock->SetDefaultRemoteSocketPath("/tmp/local_socket");
        mock->SetStartSessionResult(DcgmNs::Common::RemoteConn::detail::TunnelState::Active);
        m_connectionManager.SetUdsSSHTunnelManager(std::move(mock));
    }

    MockTcpSSHTunnelManager *GetTcpMock()
    {
        return static_cast<MockTcpSSHTunnelManager *>(m_connectionManager.GetTcpSSHTunnelManager());
    }

    MockUdsSSHTunnelManager *GetUdsMock()
    {
        return static_cast<MockUdsSSHTunnelManager *>(m_connectionManager.GetUdsSSHTunnelManager());
    }

    HostInfo m_localHostInfo;
    DcgmNs::MockDcgmOps m_mockDcgmOps;
    MockDcgmCoreProxy m_mockCoreProxy;
    MnDiagConnectionManager m_connectionManager;
};

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — TCP
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes handles TCP connections correctly")
{
    GIVEN("a TCP tunnel manager that succeeds")
    {
        InstallMockTcpTunnelManager();

        WHEN("two TCP hosts are connected")
        {
            std::vector<std::string> hostList = { "node1:5555", "node2:6666" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK")
            {
                CHECK(result == DCGM_ST_OK);
            }

            THEN("the tunnel manager received calls for both hosts")
            {
                auto const &calls = GetTcpMock()->GetStartSessionCalls();
                CHECK(calls.size() == 2);

                bool foundNode1 = false;
                bool foundNode2 = false;
                for (auto const &call : calls)
                {
                    if (std::get<0>(call) == "node1" && std::get<1>(call) == 5555)
                    {
                        CHECK(std::get<2>(call).value() == TEST_EFFECTIVE_UID);
                        foundNode1 = true;
                    }
                    else if (std::get<0>(call) == "node2" && std::get<1>(call) == 6666)
                    {
                        CHECK(std::get<2>(call).value() == TEST_EFFECTIVE_UID);
                        foundNode2 = true;
                    }
                }
                CHECK(foundNode1);
                CHECK(foundNode2);
            }

            THEN("DCGM connect was called twice")
            {
                CHECK(m_mockDcgmOps.GetConnectV3CallCount() == 2);
            }

            THEN("connections are stored in the map with correct addresses")
            {
                for (dcgmHandle_t handle = 1; handle <= 2; handle++)
                {
                    REQUIRE(m_mockDcgmOps.HasConnection(handle));
                    auto connInfoOpt = m_mockDcgmOps.GetConnectionInfo(handle);
                    REQUIRE(connInfoOpt.has_value());
                    CHECK(connInfoOpt.value().connectionString == "tcp://127.0.0.1:12345");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — UDS
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes handles UDS connections correctly")
{
    GIVEN("a UDS tunnel manager that succeeds")
    {
        InstallMockUdsTunnelManager();

        WHEN("two UDS hosts are connected")
        {
            std::vector<std::string> hostList
                = { "node1:unix:///var/run/dcgm.socket", "node2:unix:///tmp/dcgm.socket" };
            dcgmReturn_t result = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK")
            {
                CHECK(result == DCGM_ST_OK);
            }

            THEN("the tunnel manager received calls for both hosts")
            {
                auto const &calls = GetUdsMock()->GetStartSessionCalls();
                CHECK(calls.size() == 2);

                bool foundNode1 = false;
                bool foundNode2 = false;
                for (auto const &call : calls)
                {
                    if (std::get<0>(call) == "node1" && std::get<1>(call) == "/var/run/dcgm.socket")
                    {
                        CHECK(std::get<2>(call).value() == TEST_EFFECTIVE_UID);
                        foundNode1 = true;
                    }
                    else if (std::get<0>(call) == "node2" && std::get<1>(call) == "/tmp/dcgm.socket")
                    {
                        CHECK(std::get<2>(call).value() == TEST_EFFECTIVE_UID);
                        foundNode2 = true;
                    }
                }
                CHECK(foundNode1);
                CHECK(foundNode2);
            }

            THEN("DCGM connect was called twice")
            {
                CHECK(m_mockDcgmOps.GetConnectV3CallCount() == 2);
            }

            THEN("connections use local socket path from tunnel manager")
            {
                for (dcgmHandle_t handle = 1; handle <= 2; handle++)
                {
                    REQUIRE(m_mockDcgmOps.HasConnection(handle));
                    auto connInfoOpt = m_mockDcgmOps.GetConnectionInfo(handle);
                    REQUIRE(connInfoOpt.has_value());
                    CHECK(connInfoOpt.value().connectionString == "unix:///tmp/local_socket");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — mixed TCP and UDS
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes handles mixed connections")
{
    GIVEN("both TCP and UDS tunnel managers that succeed")
    {
        InstallMockTcpTunnelManager();
        InstallMockUdsTunnelManager();

        WHEN("one TCP and one UDS host are connected")
        {
            std::vector<std::string> hostList = { "node1:5555", "node2:unix:///tmp/dcgm.socket" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK")
            {
                CHECK(result == DCGM_ST_OK);
            }

            THEN("TCP tunnel manager received one call")
            {
                auto const &tcpCalls = GetTcpMock()->GetStartSessionCalls();
                REQUIRE(tcpCalls.size() == 1);
                CHECK(std::get<0>(tcpCalls[0]) == "node1");
                CHECK(std::get<1>(tcpCalls[0]) == 5555);
            }

            THEN("UDS tunnel manager received one call")
            {
                auto const &udsCalls = GetUdsMock()->GetStartSessionCalls();
                REQUIRE(udsCalls.size() == 1);
                CHECK(std::get<0>(udsCalls[0]) == "node2");
                CHECK(std::get<1>(udsCalls[0]) == "/tmp/dcgm.socket");
            }

            THEN("DCGM connect was called twice")
            {
                CHECK(m_mockDcgmOps.GetConnectV3CallCount() == 2);
            }

            THEN("one connection is TCP and one is UDS")
            {
                REQUIRE(m_mockDcgmOps.HasConnection(1));
                REQUIRE(m_mockDcgmOps.HasConnection(2));

                auto info1 = m_mockDcgmOps.GetConnectionInfo(1);
                auto info2 = m_mockDcgmOps.GetConnectionInfo(2);
                REQUIRE(info1.has_value());
                REQUIRE(info2.has_value());

                int tcpCount = 0;
                int udsCount = 0;
                for (auto const &info : { info1.value(), info2.value() })
                {
                    if (info.connectionString.starts_with("unix://"))
                    {
                        udsCount++;
                        CHECK(info.connectionString == "unix:///tmp/local_socket");
                    }
                    else
                    {
                        tcpCount++;
                        CHECK(info.connectionString == "tcp://127.0.0.1:12345");
                    }
                }
                CHECK(tcpCount == 1);
                CHECK(udsCount == 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — tunnel creation failure
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes handles tunnel creation failure")
{
    GIVEN("a TCP tunnel manager that fails")
    {
        auto mock = std::make_unique<MockTcpSSHTunnelManager>();
        mock->SetStartSessionResult(DcgmNs::Common::RemoteConn::detail::TunnelState::GenericFailure);
        m_connectionManager.SetTcpSSHTunnelManager(std::move(mock));

        WHEN("a connection is attempted")
        {
            std::vector<std::string> hostList = { "node1:5555" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result indicates SSH failure")
            {
                CHECK(result == DCGM_ST_REMOTE_SSH_CONNECTION_FAILED);
            }

            THEN("the tunnel manager was called")
            {
                CHECK(GetTcpMock()->GetStartSessionCalls().size() == 1);
            }

            THEN("DCGM connect was not called after tunnel failure")
            {
                CHECK(m_mockDcgmOps.GetConnectV3CallCount() == 0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — DCGM connection failure
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes handles DCGM connection failure")
{
    GIVEN("a TCP tunnel manager that succeeds but DCGM connect fails")
    {
        InstallMockTcpTunnelManager();
        m_mockDcgmOps.SetConnectV3Result(DCGM_ST_CONNECTION_NOT_VALID);

        WHEN("a connection is attempted")
        {
            std::vector<std::string> hostList = { "node1:5555" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result indicates connection failure")
            {
                CHECK(result == DCGM_ST_CONNECTION_NOT_VALID);
            }

            THEN("the tunnel was started")
            {
                CHECK(GetTcpMock()->GetStartSessionCalls().size() == 1);
            }

            THEN("DCGM connect was attempted")
            {
                CHECK(m_mockDcgmOps.GetConnectV3CallCount() == 1);
            }

            THEN("the tunnel session was cleaned up")
            {
                CHECK(GetTcpMock()->GetEndSessionCalls().size() == 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — loopback detection
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes detects loopback entries")
{
    GIVEN("a host list containing a loopback address")
    {
        InstallMockTcpTunnelManager();

        WHEN("localhost is in the host list along with a remote node")
        {
            std::vector<std::string> hostList = { "localhost", "remote-node:5555" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK")
            {
                CHECK(result == DCGM_ST_OK);
            }

            THEN("the connection map has two entries")
            {
                CHECK(m_connectionManager.GetConnections().size() == 2);
            }

            THEN("the loopback entry is marked as loopback")
            {
                auto const &connections = m_connectionManager.GetConnections();
                auto it                 = connections.find("localhost");
                REQUIRE(it != connections.end());
                CHECK(it->second.isLoopback);
                CHECK(it->second.handle == 0);
            }

            THEN("the remote entry is not loopback")
            {
                auto const &connections = m_connectionManager.GetConnections();
                auto it                 = connections.find("remote-node");
                REQUIRE(it != connections.end());
                CHECK_FALSE(it->second.isLoopback);
            }

            THEN("only one tunnel was created for the remote node")
            {
                CHECK(GetTcpMock()->GetStartSessionCalls().size() == 1);
                CHECK(m_mockDcgmOps.GetConnectV3CallCount() == 1);
            }
        }

        WHEN("the local hostname is in the host list")
        {
            std::vector<std::string> hostList = { "test-host.example.com" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK")
            {
                CHECK(result == DCGM_ST_OK);
            }

            THEN("the entry is marked as loopback")
            {
                auto const &connections = m_connectionManager.GetConnections();
                auto it                 = connections.find("test-host.example.com");
                REQUIRE(it != connections.end());
                CHECK(it->second.isLoopback);
            }

            THEN("no tunnel was created")
            {
                CHECK(GetTcpMock()->GetStartSessionCalls().empty());
                CHECK(m_mockDcgmOps.GetConnectV3CallCount() == 0);
            }
        }

        WHEN("the short hostname is in the host list")
        {
            std::vector<std::string> hostList = { "test-host" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK and the entry is loopback")
            {
                CHECK(result == DCGM_ST_OK);
                auto const &connections = m_connectionManager.GetConnections();
                auto it                 = connections.find("test-host");
                REQUIRE(it != connections.end());
                CHECK(it->second.isLoopback);
            }
        }

        WHEN("a local IP address is in the host list")
        {
            std::vector<std::string> hostList = { "10.0.0.1" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK and the entry is loopback")
            {
                CHECK(result == DCGM_ST_OK);
                auto const &connections = m_connectionManager.GetConnections();
                auto it                 = connections.find("10.0.0.1");
                REQUIRE(it != connections.end());
                CHECK(it->second.isLoopback);
            }
        }

        WHEN("127.x.x.x addresses are in the host list")
        {
            std::vector<std::string> hostList = { "127.0.0.1" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is OK and the entry is loopback")
            {
                CHECK(result == DCGM_ST_OK);
                auto const &connections = m_connectionManager.GetConnections();
                auto it                 = connections.find("127.0.0.1");
                REQUIRE(it != connections.end());
                CHECK(it->second.isLoopback);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — duplicate host rejection
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes rejects duplicate hosts")
{
    GIVEN("a host list with duplicate entries")
    {
        InstallMockTcpTunnelManager();

        WHEN("duplicate hostnames are provided")
        {
            std::vector<std::string> hostList = { "node1:5555", "node1:6666" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result is BADPARAM")
            {
                CHECK(result == DCGM_ST_BADPARAM);
            }

            THEN("no connections were established")
            {
                CHECK(m_connectionManager.GetConnections().empty());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConnectRemoteNodes — batch connect failure rollback
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: ConnectRemoteNodes rolls back on batch failure")
{
    GIVEN("a tunnel manager that fails on the second host")
    {
        std::atomic<int> callCount { 0 };
        auto mock = std::make_unique<MockTcpSSHTunnelManager>();
        mock->SetStartSessionCallback(
            [&callCount](std::string_view, uint16_t const &, uint16_t &localPort, std::optional<uid_t>) {
                int const callIndex = callCount.fetch_add(1, std::memory_order_relaxed);
                if (callIndex == 0)
                {
                    localPort = 12345;
                    return DcgmNs::Common::RemoteConn::detail::TunnelState::Active;
                }
                return DcgmNs::Common::RemoteConn::detail::TunnelState::GenericFailure;
            });
        m_connectionManager.SetTcpSSHTunnelManager(std::move(mock));

        WHEN("two hosts are connected and the second fails")
        {
            std::vector<std::string> hostList = { "node1:5555", "node2:6666" };
            dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);

            THEN("the result indicates failure")
            {
                CHECK(result == DCGM_ST_REMOTE_SSH_CONNECTION_FAILED);
            }

            THEN("connections are cleaned up (empty after rollback)")
            {
                CHECK(m_connectionManager.GetConnections().empty());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CleanupConnections
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture,
                "MnDiagConnectionManager: CleanupConnections properly cleans up all connections")
{
    GIVEN("established TCP and UDS connections")
    {
        InstallMockTcpTunnelManager();
        InstallMockUdsTunnelManager();

        std::vector<std::string> hostList = { "node1:5555", "node2:unix:///tmp/dcgm.socket" };
        dcgmReturn_t result               = m_connectionManager.ConnectRemoteNodes(hostList, TEST_EFFECTIVE_UID);
        REQUIRE(result == DCGM_ST_OK);

        // Reset counters for cleanup phase
        m_mockDcgmOps.ResetApiState();
        GetTcpMock()->Reset();
        GetUdsMock()->Reset();

        WHEN("CleanupConnections is called")
        {
            result = m_connectionManager.CleanupConnections();

            THEN("the result is OK")
            {
                CHECK(result == DCGM_ST_OK);
            }

            THEN("DCGM disconnect was called for each connection")
            {
                CHECK(m_mockDcgmOps.GetDisconnectCallCount() == 2);
            }

            THEN("tunnel end sessions were called for both connection types")
            {
                auto tcpEndCalls = GetTcpMock()->GetEndSessionCalls();
                auto udsEndCalls = GetUdsMock()->GetEndSessionCalls();
                CHECK(tcpEndCalls.size() == 1);
                CHECK(udsEndCalls.size() == 1);

                CHECK(std::get<0>(tcpEndCalls[0]) == "node1");
                CHECK(std::get<1>(tcpEndCalls[0]) == 5555);
                CHECK(std::get<0>(udsEndCalls[0]) == "node2");
                CHECK(std::get<1>(udsEndCalls[0]) == "/tmp/dcgm.socket");
            }

            THEN("the connection map is empty")
            {
                CHECK(m_connectionManager.GetConnections().empty());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ResetSSHTunnelManagers
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagConnectionManagerTestFixture, "MnDiagConnectionManager: ResetSSHTunnelManagers destroys managers")
{
    GIVEN("installed tunnel managers")
    {
        InstallMockTcpTunnelManager();
        InstallMockUdsTunnelManager();
        REQUIRE(m_connectionManager.GetTcpSSHTunnelManager() != nullptr);
        REQUIRE(m_connectionManager.GetUdsSSHTunnelManager() != nullptr);

        WHEN("ResetSSHTunnelManagers is called")
        {
            m_connectionManager.ResetSSHTunnelManagers();

            THEN("both managers are null")
            {
                CHECK(m_connectionManager.GetTcpSSHTunnelManager() == nullptr);
                CHECK(m_connectionManager.GetUdsSSHTunnelManager() == nullptr);
            }
        }
    }
}
