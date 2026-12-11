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

#include "MnDiagConnectionManagerBase.h"
#include "MnDiagConnectionTypes.h"

#include "DcgmCoreProxyBase.h"
#include "TcpSSHTunnelManagerBase.h"
#include "UdsSSHTunnelManagerBase.h"

#include <DcgmOpsAnyRef.hpp>
#include <SSHTunnelManager.hpp>

#include <expected>
#include <memory>

/**
 * Manages SSH tunnel and DCGM connection lifecycle for multi-node diagnostics.
 *
 * Owns the TCP and UDS SSH tunnel managers and the connection map. Provides
 * connect, disconnect, and tunnel session operations extracted from DcgmMnDiagManager.
 */
class MnDiagConnectionManager : public MnDiagConnectionManagerBase
{
public:
    /**
     * Creates a connection manager.
     *
     * @param[in] dcgmOps Borrowed DCGM operations implementation. The caller must keep it alive for the manager
     *                     lifetime.
     * @param[in] coreProxy Borrowed core proxy for child process management. The caller must keep it alive for the
     *                      manager lifetime.
     * @param[in] localHostInfo Local host information for loopback detection.
     */
    MnDiagConnectionManager(DcgmNs::DcgmOpsAnyRef const &dcgmOps,
                            DcgmCoreProxyBase &coreProxy,
                            HostInfo const &localHostInfo);

    ~MnDiagConnectionManager() override = default;

    MnDiagConnectionManager(MnDiagConnectionManager const &)            = delete;
    MnDiagConnectionManager &operator=(MnDiagConnectionManager const &) = delete;
    MnDiagConnectionManager(MnDiagConnectionManager &&)                 = delete;
    MnDiagConnectionManager &operator=(MnDiagConnectionManager &&)      = delete;

    /**
     * Connects to all remote nodes in the host list.
     *
     * Parses connection parameters, detects loopback entries, creates SSH tunnels,
     * and establishes DCGM connections for remote hosts. On failure, cleans up
     * any partial connections.
     *
     * @note Not thread-safe. The caller must serialize access to the connection manager.
     *
     * @param[in] hostList List of host strings (`hostname:port` or `hostname:unix://path`).
     * @param[in] effectiveUid Effective user ID for SSH tunnel authentication.
     * @return DCGM_ST_OK on success.
     * @return DCGM_ST_NO_PERMISSION when the effective UID cannot be resolved to a username.
     * @return DCGM_ST_BADPARAM when the host list contains duplicates or an unparseable host string.
     * @return DCGM_ST_REMOTE_SSH_CONNECTION_FAILED when an SSH tunnel cannot be established.
     * @return Other DCGM_ST_* codes propagated from dcgmConnect_v3.
     */
    dcgmReturn_t ConnectRemoteNodes(std::vector<std::string> const &hostList, uid_t effectiveUid) override;

    /**
     * Disconnects all DCGM handles and ends all tunnel sessions.
     *
     * Remote connections are cleaned up concurrently in batches. Loopback entries
     * are skipped. The connection map is cleared on return.
     *
     * @note Not thread-safe. The caller must serialize access to the connection manager.
     *
     * @return DCGM_ST_OK unconditionally.
     */
    dcgmReturn_t CleanupConnections() override;

    /**
     * @copydoc MnDiagConnectionManagerBase::GetConnections() const
     * @note Not thread-safe. The caller must serialize access to the connection manager.
     */
    ConnectionMap const &GetConnections() const override;

    /**
     * Creates the TCP and UDS SSH tunnel managers and binds child-process callbacks.
     *
     * Must be called before ConnectRemoteNodes. Requires that the core proxy
     * passed at construction is still alive.
     */
    void InitializeSSHTunnelManagers() override;

    /**
     * Destroys the TCP and UDS SSH tunnel managers.
     */
    void ResetSSHTunnelManagers() override;

    /** @name Test seam setters — allow tests to inject mock state. */
    ///@{

    /**
     * Replaces the TCP SSH tunnel manager.
     *
     * @param[in] mgr Tunnel manager to install. Ownership is transferred.
     */
    void SetTcpSSHTunnelManager(std::unique_ptr<TcpSSHTunnelManagerBase> mgr);

    /**
     * Replaces the UDS SSH tunnel manager.
     *
     * @param[in] mgr Tunnel manager to install. Ownership is transferred.
     */
    void SetUdsSSHTunnelManager(std::unique_ptr<UdsSSHTunnelManagerBase> mgr);

    /**
     * Inserts or replaces a connection entry in the connection map.
     *
     * @param[in] hostname Key for the connection map entry.
     * @param[in] info Connection info to store.
     */
    void AddConnection(std::string hostname, ConnectionInfo info);
    ///@}

    /** @name Inspection accessors for tests. */
    ///@{

    /**
     * Returns the current TCP SSH tunnel manager, or nullptr if not initialized.
     *
     * @return Raw pointer to the TCP tunnel manager. The caller must not delete it.
     */
    TcpSSHTunnelManagerBase *GetTcpSSHTunnelManager();

    /**
     * Returns the current UDS SSH tunnel manager, or nullptr if not initialized.
     *
     * @return Raw pointer to the UDS tunnel manager. The caller must not delete it.
     */
    UdsSSHTunnelManagerBase *GetUdsSSHTunnelManager();
    ///@}

private:
    static constexpr std::size_t c_maxConcurrentHostRequests = 64;

    bool IsLoopback(std::string_view host) const;
    ConnectionParams ParseConnectionParams(std::string const &host, uid_t effectiveUid);
    DcgmNs::Common::RemoteConn::detail::TunnelState StartTunnelSession(ConnectionParams &params);
    void EndTunnelSession(ConnectionParams const &params);
    dcgmReturn_t CreateDcgmConnection(ConnectionParams const &params, dcgmHandle_t &handle);
    ConnectionInfo CreateConnectionInfo(ConnectionParams const &params, dcgmHandle_t handle);
    std::expected<ConnectionInfo, dcgmReturn_t> ConnectSingleNode(ConnectionParams params);

    ConnectionMap m_connections;
    std::unique_ptr<TcpSSHTunnelManagerBase> m_tcpSSHTunnelManager;
    std::unique_ptr<UdsSSHTunnelManagerBase> m_udsSSHTunnelManager;
    DcgmNs::DcgmOpsAnyRef m_dcgmOps;
    DcgmCoreProxyBase &m_coreProxy;
    HostInfo const &m_localHostInfo;
};
