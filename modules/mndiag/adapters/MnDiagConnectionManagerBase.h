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

#include "MnDiagConnectionTypes.h"

#include <dcgm_structs.h>

#include <string>
#include <vector>

/**
 * Interface for connection and tunnel lifecycle management.
 *
 * Manages SSH tunnel creation, DCGM connection establishment, and teardown
 * for multi-node diagnostic sessions.
 */
class MnDiagConnectionManagerBase
{
public:
    virtual ~MnDiagConnectionManagerBase() = default;

    /**
     * Connects to all remote nodes in the host list.
     *
     * Parses connection parameters, detects loopback entries, creates SSH tunnels,
     * and establishes DCGM connections for remote hosts. On failure, cleans up
     * any partial connections.
     *
     * @param[in] hostList List of host strings (hostname:port or hostname:unix://path).
     * @param[in] effectiveUid Effective user ID for SSH tunnel authentication.
     * @return DCGM_ST_OK on success, or a DCGM error code on failure.
     */
    virtual dcgmReturn_t ConnectRemoteNodes(std::vector<std::string> const &hostList, uid_t effectiveUid) = 0;

    /**
     * Cleans up all connections: disconnects DCGM handles and ends tunnel sessions.
     *
     * @return DCGM_ST_OK on success, or a DCGM error code on failure.
     */
    virtual dcgmReturn_t CleanupConnections() = 0;

    /**
     * Returns a const reference to the current connection map.
     *
     * @return The hostname-to-ConnectionInfo map.
     */
    virtual ConnectionMap const &GetConnections() const = 0;


    /**
     * Initializes the SSH tunnel managers for TCP and Unix domain socket tunnels.
     */
    virtual void InitializeSSHTunnelManagers() = 0;

    /**
     * Resets (destroys) the SSH tunnel managers.
     */
    virtual void ResetSSHTunnelManagers() = 0;
};
