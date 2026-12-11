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

#include "dcgm_structs.h"

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>

/// Hash function for heterogeneous lookups with string_view.
struct StringHash : std::hash<std::string_view>
{
    using is_transparent = void;
};

/// Per-connection state for an established DCGM connection.
struct ConnectionInfo
{
    dcgmHandle_t handle;
    uint16_t remotePort;
    bool isLoopback;
    uid_t uid;
    std::string remoteSocketPath;
};

using ConnectionMap = std::unordered_map<std::string, ConnectionInfo, StringHash, std::equal_to<>>;

/// Local host identity used for loopback detection.
struct HostInfo
{
    std::string hostname;
    std::unordered_set<std::string> ipv4Addresses; //!< All local IPv4 addresses (excluding loopback)
    std::string shortHostname;
};

/// Connection parameters for establishing connections (before they're established).
struct ConnectionParams
{
    std::string hostname;                              //!< Remote hostname
    std::variant<uint16_t, std::string> remoteAddress; //!< Remote port or socket path
    std::variant<uint16_t, std::string> localAddress;  //!< Local port or socket path (populated during tunnel creation)
    bool isUnixSocket;                                 //!< True for Unix socket, false for TCP
    uid_t effectiveUid;                                //!< Effective user ID
};
