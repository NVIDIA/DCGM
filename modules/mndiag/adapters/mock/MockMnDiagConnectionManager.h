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

#include <MnDiagConnectionManagerBase.h>
#include <MnDiagConnectionTypes.h>

#include <functional>

/**
 * Mock implementation of MnDiagConnectionManagerBase for testing.
 *
 * Records calls and returns configurable results. The connection map
 * can be pre-populated for scenarios that need established connections.
 */
class MockMnDiagConnectionManager : public MnDiagConnectionManagerBase
{
public:
    using ConnectCallback = std::function<dcgmReturn_t(std::vector<std::string> const &, uid_t)>;

    MockMnDiagConnectionManager()           = default;
    ~MockMnDiagConnectionManager() override = default;

    MockMnDiagConnectionManager(MockMnDiagConnectionManager const &)            = delete;
    MockMnDiagConnectionManager &operator=(MockMnDiagConnectionManager const &) = delete;
    MockMnDiagConnectionManager(MockMnDiagConnectionManager &&)                 = delete;
    MockMnDiagConnectionManager &operator=(MockMnDiagConnectionManager &&)      = delete;

    dcgmReturn_t ConnectRemoteNodes(std::vector<std::string> const &hostList, uid_t effectiveUid) override
    {
        m_connectCallCount++;
        m_lastHostList     = hostList;
        m_lastEffectiveUid = effectiveUid;

        if (m_connectCallback)
        {
            return m_connectCallback(hostList, effectiveUid);
        }

        // If auto-populate is enabled, create fake connection entries
        if (m_autoPopulateConnections)
        {
            for (auto const &host : hostList)
            {
                // Extract hostname before ':' to match production ParseConnectionParams behavior
                auto colonPos        = host.find(':');
                std::string hostname = (colonPos != std::string::npos) ? host.substr(0, colonPos) : host;

                ConnectionInfo info {};
                info.handle             = m_nextHandle++;
                info.remotePort         = 5555;
                info.isLoopback         = false;
                info.uid                = effectiveUid;
                info.remoteSocketPath   = "";
                m_connections[hostname] = std::move(info);
            }
        }

        return m_connectResult;
    }

    dcgmReturn_t CleanupConnections() override
    {
        m_cleanupCallCount++;
        m_connections.clear();
        return m_cleanupResult;
    }

    ConnectionMap const &GetConnections() const override
    {
        return m_connections;
    }

    void InitializeSSHTunnelManagers() override
    {
        m_initTunnelManagersCallCount++;
    }

    void ResetSSHTunnelManagers() override
    {
        m_resetTunnelManagersCallCount++;
    }

    // Configuration methods

    void SetConnectResult(dcgmReturn_t result)
    {
        m_connectResult = result;
    }

    void SetCleanupResult(dcgmReturn_t result)
    {
        m_cleanupResult = result;
    }

    void SetConnectCallback(ConnectCallback callback)
    {
        m_connectCallback = std::move(callback);
    }

    void SetAutoPopulateConnections(bool enabled)
    {
        m_autoPopulateConnections = enabled;
    }

    /**
     * Pre-populate mock connections for testing.
     *
     * @param[in] numConnections Number of connections to create.
     * @param[in] effectiveUid UID for the connection info entries.
     */
    void SetupMockConnections(int numConnections, uid_t effectiveUid = 0)
    {
        for (int i = 0; i < numConnections; i++)
        {
            std::string hostname = "test-node-" + std::to_string(i);
            dcgmHandle_t handle  = i + 10;

            ConnectionInfo connInfo {};
            connInfo.handle           = handle;
            connInfo.remotePort       = static_cast<uint16_t>(5555 + i);
            connInfo.isLoopback       = false;
            connInfo.uid              = effectiveUid;
            connInfo.remoteSocketPath = "";

            m_connections[hostname] = std::move(connInfo);
        }
    }

    /**
     * Add a loopback connection entry.
     *
     * @param[in] hostname Hostname for the loopback entry.
     * @param[in] effectiveUid UID for the connection info entry.
     */
    void SetupLoopbackConnection(std::string const &hostname = "localhost", uid_t effectiveUid = 0)
    {
        ConnectionInfo connInfo {};
        connInfo.handle           = 0;
        connInfo.remotePort       = 0;
        connInfo.isLoopback       = true;
        connInfo.uid              = effectiveUid;
        connInfo.remoteSocketPath = "";

        m_connections[hostname] = std::move(connInfo);
    }

    // Inspection methods

    int GetConnectCallCount() const
    {
        return m_connectCallCount;
    }

    int GetCleanupCallCount() const
    {
        return m_cleanupCallCount;
    }

    int GetInitTunnelManagersCallCount() const
    {
        return m_initTunnelManagersCallCount;
    }

    int GetResetTunnelManagersCallCount() const
    {
        return m_resetTunnelManagersCallCount;
    }

    std::vector<std::string> const &GetLastHostList() const
    {
        return m_lastHostList;
    }

    uid_t GetLastEffectiveUid() const
    {
        return m_lastEffectiveUid;
    }

    void Reset()
    {
        m_connectCallCount             = 0;
        m_cleanupCallCount             = 0;
        m_initTunnelManagersCallCount  = 0;
        m_resetTunnelManagersCallCount = 0;
        m_connectResult                = DCGM_ST_OK;
        m_cleanupResult                = DCGM_ST_OK;
        m_connectCallback              = nullptr;
        m_autoPopulateConnections      = false;
        m_nextHandle                   = 100;
        m_lastHostList.clear();
        m_lastEffectiveUid = 0;
        m_connections.clear();
    }

private:
    int m_connectCallCount             = 0;
    int m_cleanupCallCount             = 0;
    int m_initTunnelManagersCallCount  = 0;
    int m_resetTunnelManagersCallCount = 0;
    dcgmReturn_t m_connectResult       = DCGM_ST_OK;
    dcgmReturn_t m_cleanupResult       = DCGM_ST_OK;
    ConnectCallback m_connectCallback;
    bool m_autoPopulateConnections = false;
    dcgmHandle_t m_nextHandle      = 100;
    std::vector<std::string> m_lastHostList;
    uid_t m_lastEffectiveUid = 0;
    ConnectionMap m_connections;
};
