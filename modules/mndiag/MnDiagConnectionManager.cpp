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

#include "MnDiagConnectionManager.h"

#include "TcpSSHTunnelManagerAdapter.h"
#include "UdsSSHTunnelManagerAdapter.h"

#include <DcgmLogging.h>
#include <DcgmStringHelpers.h>
#include <DcgmUtilities.h>
#include <dcgm_agent.h>

#include "DcgmMutex.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <expected>
#include <optional>
#include <pwd.h>
#include <thread>
#include <unordered_set>

namespace
{

std::optional<std::string> GetUsernameFromUid(uid_t uid)
{
    auto *pwStruct = getpwuid(uid);
    if (pwStruct)
    {
        return pwStruct->pw_name;
    }
    return std::nullopt;
}

} // namespace

MnDiagConnectionManager::MnDiagConnectionManager(DcgmNs::DcgmOpsAnyRef const &dcgmOps,
                                                 DcgmCoreProxyBase &coreProxy,
                                                 HostInfo const &localHostInfo)
    : m_dcgmOps(dcgmOps)
    , m_coreProxy(coreProxy)
    , m_localHostInfo(localHostInfo)
{}

dcgmReturn_t MnDiagConnectionManager::ConnectRemoteNodes(std::vector<std::string> const &hostList, uid_t effectiveUid)
{
    // Get the username from the effective UID
    {
        std::optional<std::string> username;
        username = GetUsernameFromUid(effectiveUid);
        if (!username.has_value())
        {
            log_error("Failed to get username for uid: {}, error: {}", effectiveUid, strerror(errno));
            return DCGM_ST_NO_PERMISSION;
        }
    }
    // Parse all connection parameters once and validate for duplicates
    std::vector<ConnectionParams> allConnectionParams;
    std::unordered_set<std::string> uniqueHosts;

    for (auto const &host : hostList)
    {
        try
        {
            ConnectionParams params = ParseConnectionParams(host, effectiveUid);

            if (!uniqueHosts.insert(params.hostname).second)
            {
                log_error("Duplicate host found in input list: {}", host);
                return DCGM_ST_BADPARAM;
            }

            allConnectionParams.push_back(std::move(params));
        }
        catch (std::exception const &e)
        {
            log_error("Failed to parse connection parameters for host {}: {}", host, e.what());
            return DCGM_ST_BADPARAM;
        }
    }
    // Handle loopback entries first, collect remote params for batched connect
    m_connections.reserve(allConnectionParams.size());
    std::vector<ConnectionParams> remoteParams;
    for (auto const &params : allConnectionParams)
    {
        if (IsLoopback(params.hostname))
        {
            m_connections[params.hostname] = ConnectionInfo {
                .handle = 0, .remotePort = 0, .isLoopback = true, .uid = effectiveUid, .remoteSocketPath = ""
            };
        }
        else
        {
            remoteParams.push_back(params);
        }
    }

    // Batch-connect remote nodes with mutex-protected m_connections writes
    DcgmMutex connMutex(0);
    std::atomic<bool> anyFailure { false };
    dcgmReturn_t firstError = DCGM_ST_OK;

    for (std::size_t i = 0; i < remoteParams.size(); i += c_maxConcurrentHostRequests)
    {
        std::size_t const end = std::min(i + c_maxConcurrentHostRequests, remoteParams.size());

        {
            std::vector<std::jthread> threads;
            threads.reserve(end - i);

            for (std::size_t j = i; j < end; ++j)
            {
                threads.emplace_back([this, params = remoteParams[j], &connMutex, &anyFailure, &firstError]() {
                    auto result = ConnectSingleNode(params);

                    if (result.has_value())
                    {
                        DcgmLockGuard lg(&connMutex);
                        m_connections[params.hostname] = std::move(*result);
                    }
                    else
                    {
                        log_error(
                            "Failed to connect to remote node {}: {}", params.hostname, errorString(result.error()));
                        DcgmLockGuard lg(&connMutex);
                        if (!anyFailure.load(std::memory_order_relaxed))
                        {
                            firstError = result.error();
                        }
                        anyFailure.store(true, std::memory_order_relaxed);
                    }
                });
            }
        } // threads join here before anyFailure is checked

        if (anyFailure.load(std::memory_order_relaxed))
        {
            CleanupConnections();
            return firstError;
        }
    }

    return DCGM_ST_OK;
}

dcgmReturn_t MnDiagConnectionManager::CleanupConnections()
{
    log_debug("Cleaning up connections");

    // Collect remote hosts to clean up (skip loopback)
    std::vector<std::pair<std::string, ConnectionInfo>> remoteHosts;
    for (auto const &[hostname, connInfo] : m_connections)
    {
        if (!connInfo.isLoopback)
        {
            remoteHosts.emplace_back(hostname, connInfo);
        }
    }

    // Fan out cleanup across threads
    for (std::size_t i = 0; i < remoteHosts.size(); i += c_maxConcurrentHostRequests)
    {
        std::size_t const end = std::min(i + c_maxConcurrentHostRequests, remoteHosts.size());
        std::vector<std::jthread> threads;
        threads.reserve(end - i);

        for (std::size_t j = i; j < end; ++j)
        {
            threads.emplace_back([this, hostname = remoteHosts[j].first, connInfo = remoteHosts[j].second]() {
                if (connInfo.handle != 0)
                {
                    m_dcgmOps.dcgmDisconnect(connInfo.handle);
                }

                ConnectionParams params {};
                params.hostname     = hostname;
                params.effectiveUid = connInfo.uid;

                if (!connInfo.remoteSocketPath.empty())
                {
                    params.isUnixSocket  = true;
                    params.remoteAddress = connInfo.remoteSocketPath;
                }
                else
                {
                    params.isUnixSocket  = false;
                    params.remoteAddress = connInfo.remotePort;
                }

                EndTunnelSession(params);
            });
        }
    }

    m_connections.clear();

    log_debug("Connection cleanup completed");
    return DCGM_ST_OK;
}

ConnectionMap const &MnDiagConnectionManager::GetConnections() const
{
    return m_connections;
}

void MnDiagConnectionManager::AddConnection(std::string hostname, ConnectionInfo info)
{
    m_connections[std::move(hostname)] = std::move(info);
}

void MnDiagConnectionManager::InitializeSSHTunnelManagers()
{
    if (!m_tcpSSHTunnelManager)
    {
        m_tcpSSHTunnelManager = std::make_unique<TcpSSHTunnelManagerAdapter>();
    }
    if (!m_udsSSHTunnelManager)
    {
        m_udsSSHTunnelManager = std::make_unique<UdsSSHTunnelManagerAdapter>();
    }
    DcgmNs::Common::RemoteConn::detail::ChildProcessFuncs const childProcessFuncs = {
        .Spawn
        = [this](auto &&...args) { return m_coreProxy.ChildProcessSpawn(std::forward<decltype(args)>(args)...); },
        .GetStatus
        = [this](auto &&...args) { return m_coreProxy.ChildProcessGetStatus(std::forward<decltype(args)>(args)...); },
        .GetStdErrHandle =
            [this](auto &&...args) {
                return m_coreProxy.ChildProcessGetStdErrHandle(std::forward<decltype(args)>(args)...);
            },
        .GetStdOutHandle =
            [this](auto &&...args) {
                return m_coreProxy.ChildProcessGetStdOutHandle(std::forward<decltype(args)>(args)...);
            },
        .GetDataChannelHandle =
            [this](auto &&...args) {
                return m_coreProxy.ChildProcessGetDataChannelHandle(std::forward<decltype(args)>(args)...);
            },
        .Stop = [this](auto &&...args) { return m_coreProxy.ChildProcessStop(std::forward<decltype(args)>(args)...); },
        .Wait = [this](auto &&...args) { return m_coreProxy.ChildProcessWait(std::forward<decltype(args)>(args)...); },
        .Destroy
        = [this](auto &&...args) { return m_coreProxy.ChildProcessDestroy(std::forward<decltype(args)>(args)...); },
    };
    m_tcpSSHTunnelManager->SetChildProcessFuncs(&childProcessFuncs);
    m_udsSSHTunnelManager->SetChildProcessFuncs(&childProcessFuncs);
}

void MnDiagConnectionManager::ResetSSHTunnelManagers()
{
    m_tcpSSHTunnelManager.reset();
    m_udsSSHTunnelManager.reset();
}

void MnDiagConnectionManager::SetTcpSSHTunnelManager(std::unique_ptr<TcpSSHTunnelManagerBase> mgr)
{
    m_tcpSSHTunnelManager = std::move(mgr);
}

void MnDiagConnectionManager::SetUdsSSHTunnelManager(std::unique_ptr<UdsSSHTunnelManagerBase> mgr)
{
    m_udsSSHTunnelManager = std::move(mgr);
}

TcpSSHTunnelManagerBase *MnDiagConnectionManager::GetTcpSSHTunnelManager()
{
    return m_tcpSSHTunnelManager.get();
}

UdsSSHTunnelManagerBase *MnDiagConnectionManager::GetUdsSSHTunnelManager()
{
    return m_udsSSHTunnelManager.get();
}

bool MnDiagConnectionManager::IsLoopback(std::string_view host) const
{
    // Basic string matches for common loopback representations
    if (host == "localhost" || host.starts_with("127.") || // Covers all 127.0.0.0/8 IPv4 loopback range
        host == "::1" || host.starts_with("0:0:0:0:0:0:0:1"))
    {
        return true;
    }

    // Check hostname and short hostname
    if (host == m_localHostInfo.hostname || host == m_localHostInfo.shortHostname)
    {
        log_debug("Found loopback match for host {} against hostname {} or shortHostname {}",
                  host,
                  m_localHostInfo.hostname,
                  m_localHostInfo.shortHostname);
        return true;
    }

    // Check all local IPv4 addresses using efficient contains() lookup
    if (m_localHostInfo.ipv4Addresses.contains(std::string(host)))
    {
        log_debug("Found loopback match for host {} in local IPv4 addresses", host);
        return true;
    }

    return false;
}

ConnectionParams MnDiagConnectionManager::ParseConnectionParams(std::string const &host, uid_t effectiveUid)
{
    ConnectionParams params {};
    params.effectiveUid = effectiveUid;

    std::string hostname;
    std::string socketPath;
    uint16_t remotePort = DCGM_HE_PORT_NUMBER;

    // Inline the extraction logic (previously ExtractHostnameAndPort)
    if (host.empty())
    {
        throw std::runtime_error(fmt::format("Empty host string provided"));
    }

    auto equalPos = host.find('=');
    std::string hostPart;

    if (equalPos != std::string::npos)
    {
        hostPart = host.substr(0, equalPos);
        if (hostPart.empty())
        {
            throw std::runtime_error(fmt::format("Missing hostname before GPU list in: {}", host));
        }
    }
    else
    {
        hostPart = host;
    }

    auto colonPos = hostPart.find(':');
    if (colonPos != std::string::npos)
    {
        hostname = hostPart.substr(0, colonPos);
        if (hostname.empty())
        {
            throw std::runtime_error(fmt::format("Empty hostname before colon in: {}", host));
        }

        std::string remainder = hostPart.substr(colonPos + 1);
        if (remainder.starts_with(DCGM_UNIX_SOCKET_PREFIX))
        {
            socketPath = remainder.substr(std::string(DCGM_UNIX_SOCKET_PREFIX).length());
            if (socketPath.empty())
            {
                throw std::runtime_error(fmt::format("Empty unix socket path in host: {}", host));
            }
        }
        else
        {
            try
            {
                int portNum = DcgmNs::strictStrToInt(remainder);
                if (portNum < 0 || portNum > 65535)
                {
                    throw std::runtime_error(fmt::format("Port number out of range (0-65535) in host: {}", host));
                }
                remotePort = static_cast<uint16_t>(portNum);
            }
            catch (std::exception const &ex)
            {
                throw std::runtime_error(
                    fmt::format("Invalid port number in host string: {}, error: {}", host, ex.what()));
            }
        }
    }
    else
    {
        hostname   = std::move(hostPart);
        remotePort = DCGM_HE_PORT_NUMBER;
    }

    params.hostname = std::move(hostname);

    if (!socketPath.empty())
    {
        params.isUnixSocket  = true;
        params.remoteAddress = socketPath;
        params.localAddress  = std::string {};
    }
    else
    {
        params.isUnixSocket  = false;
        params.remoteAddress = remotePort;
        params.localAddress  = uint16_t { 0 };
    }

    return params;
}

DcgmNs::Common::RemoteConn::detail::TunnelState MnDiagConnectionManager::StartTunnelSession(ConnectionParams &params)
{
    DcgmNs::Common::RemoteConn::detail::TunnelState tunnelState;

    if (params.isUnixSocket)
    {
        std::string const &socketPath = std::get<std::string>(params.remoteAddress);
        std::string localSocketPath;

        log_debug("Starting SSH tunnel with Unix socket path {} for host {}", socketPath, params.hostname);
        tunnelState
            = m_udsSSHTunnelManager->StartSession(params.hostname, socketPath, localSocketPath, params.effectiveUid);

        if (tunnelState == DcgmNs::Common::RemoteConn::detail::TunnelState::Active)
        {
            params.localAddress = localSocketPath;
        }
        else
        {
            log_error(
                "Failed to create SSH tunnel to {} with socket path {} (TunnelState: {})",
                params.hostname,
                socketPath,
                static_cast<std::underlying_type_t<DcgmNs::Common::RemoteConn::detail::TunnelState>>(tunnelState));
        }
    }
    else
    {
        uint16_t const &remotePort = std::get<uint16_t>(params.remoteAddress);
        uint16_t localPort;

        log_debug("Starting SSH tunnel with port {} for host {}", remotePort, params.hostname);
        tunnelState = m_tcpSSHTunnelManager->StartSession(params.hostname, remotePort, localPort, params.effectiveUid);

        if (tunnelState == DcgmNs::Common::RemoteConn::detail::TunnelState::Active)
        {
            params.localAddress = localPort;
        }
        else
        {
            log_error(
                "Failed to create SSH tunnel to {}:{} (TunnelState: {})",
                params.hostname,
                remotePort,
                static_cast<std::underlying_type_t<DcgmNs::Common::RemoteConn::detail::TunnelState>>(tunnelState));
        }
    }

    return tunnelState;
}

void MnDiagConnectionManager::EndTunnelSession(ConnectionParams const &params)
{
    if (params.isUnixSocket)
    {
        std::string const &socketPath = std::get<std::string>(params.remoteAddress);
        m_udsSSHTunnelManager->EndSession(params.hostname, socketPath, params.effectiveUid);
    }
    else
    {
        uint16_t const &remotePort = std::get<uint16_t>(params.remoteAddress);
        m_tcpSSHTunnelManager->EndSession(params.hostname, remotePort, params.effectiveUid);
    }
}

dcgmReturn_t MnDiagConnectionManager::CreateDcgmConnection(ConnectionParams const &params, dcgmHandle_t &handle)
{
    std::string connectionString;
    dcgmConnectV3Params_t connectParams;
    memset(&connectParams, 0, sizeof(connectParams));
    connectParams.version = dcgmConnectV3Params_version;

    if (params.isUnixSocket)
    {
        connectionString = fmt::format("unix://{}", std::get<std::string>(params.localAddress));
    }
    else
    {
        connectionString = fmt::format("tcp://127.0.0.1:{}", std::get<uint16_t>(params.localAddress));
    }

    dcgmReturn_t dcgmResult = m_dcgmOps.dcgmConnect_v3(connectionString.c_str(), &connectParams, &handle);

    if (dcgmResult != DCGM_ST_OK)
    {
        log_error("Failed to connect to remote DCGM {} from {}", connectionString, params.hostname);
    }

    return dcgmResult;
}

ConnectionInfo MnDiagConnectionManager::CreateConnectionInfo(ConnectionParams const &params, dcgmHandle_t handle)
{
    if (params.isUnixSocket)
    {
        std::string const &socketPath = std::get<std::string>(params.remoteAddress);
        return ConnectionInfo { .handle           = handle,
                                .remotePort       = 0,
                                .isLoopback       = false,
                                .uid              = params.effectiveUid,
                                .remoteSocketPath = socketPath };
    }
    else
    {
        uint16_t const &remotePort = std::get<uint16_t>(params.remoteAddress);
        return ConnectionInfo { .handle           = handle,
                                .remotePort       = remotePort,
                                .isLoopback       = false,
                                .uid              = params.effectiveUid,
                                .remoteSocketPath = "" };
    }
}

std::expected<ConnectionInfo, dcgmReturn_t> MnDiagConnectionManager::ConnectSingleNode(ConnectionParams params)
{
    auto tunnelState = StartTunnelSession(params);
    if (tunnelState != DcgmNs::Common::RemoteConn::detail::TunnelState::Active)
    {
        return std::unexpected(DCGM_ST_REMOTE_SSH_CONNECTION_FAILED);
    }

    dcgmHandle_t handle;
    auto dcgmResult = CreateDcgmConnection(params, handle);
    if (dcgmResult != DCGM_ST_OK)
    {
        EndTunnelSession(params);
        return std::unexpected(dcgmResult);
    }

    return CreateConnectionInfo(params, handle);
}
