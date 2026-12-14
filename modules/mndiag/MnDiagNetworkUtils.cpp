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

#include "MnDiagNetworkUtils.h"

#include <DcgmLogging.h>
#include <DcgmStringHelpers.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <string>
#include <unordered_set>

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <unistd.h>

namespace DcgmNs::MnDiag
{

std::unordered_set<std::string> GetLocalIPv4Addresses()
{
    struct ifaddrs *ifaddr = nullptr;
    struct ifaddrs *ifa    = nullptr;
    char ip[INET_ADDRSTRLEN];
    std::unordered_set<std::string> addresses;

    if (getifaddrs(&ifaddr) == -1)
    {
        log_error("getifaddrs failed: {}", strerror(errno));
        return addresses;
    }

    for (ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next)
    {
        if (ifa->ifa_addr == nullptr)
            continue;

        if (ifa->ifa_addr->sa_family == AF_INET && (ifa->ifa_flags & IFF_UP) && (ifa->ifa_flags & IFF_RUNNING)
            && std::string(ifa->ifa_name) != "lo")
        {
            auto *addr = reinterpret_cast<struct sockaddr_in *>(ifa->ifa_addr);
            inet_ntop(AF_INET, &addr->sin_addr, ip, INET_ADDRSTRLEN);
            addresses.insert(ip);
            log_debug("Found local IPv4 address: {} on interface {}", ip, ifa->ifa_name);
        }
    }

    freeifaddrs(ifaddr);
    log_debug("Collected {} unique local IPv4 addresses", addresses.size());
    return addresses;
}

std::expected<HostInfo, dcgmReturn_t> GetLocalHostInfo()
{
    HostInfo hostInfo;

    std::array<char, HOST_NAME_MAX + 1> buffer {};
    if (gethostname(buffer.data(), buffer.size() - 1) == 0)
    {
        hostInfo.hostname = std::string(buffer.data());
        std::string_view localHostName(buffer.data());
        auto dotPos = localHostName.find('.');
        if (dotPos != std::string_view::npos)
        {
            hostInfo.shortHostname = localHostName.substr(0, dotPos);
        }
    }
    else
    {
        return std::unexpected(DCGM_ST_GENERIC_ERROR);
    }

    std::unordered_set<std::string> localIPv4Addresses = GetLocalIPv4Addresses();
    if (localIPv4Addresses.empty())
    {
        return std::unexpected(DCGM_ST_GENERIC_ERROR);
    }

    hostInfo.ipv4Addresses = std::move(localIPv4Addresses);
    return hostInfo;
}

dcgmReturn_t ExtractHostnameAndPort(std::string const &host,
                                    std::string &hostname,
                                    uint16_t &port,
                                    std::string &socketPath)
{
    hostname   = "";
    port       = 0;
    socketPath = "";

    if (host.empty())
    {
        log_error("Empty host string provided");
        return DCGM_ST_BADPARAM;
    }

    auto equalPos = host.find('=');
    std::string hostPart;

    if (equalPos != std::string::npos)
    {
        hostPart = host.substr(0, equalPos);

        if (hostPart.empty())
        {
            log_error("Missing hostname before GPU list in: {}", host);
            return DCGM_ST_BADPARAM;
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
            log_error("Empty hostname before colon in: {}", host);
            return DCGM_ST_BADPARAM;
        }

        std::string remainder = hostPart.substr(colonPos + 1);

        if (remainder.starts_with(DCGM_UNIX_SOCKET_PREFIX))
        {
            socketPath = remainder.substr(std::string(DCGM_UNIX_SOCKET_PREFIX).length());
            return DCGM_ST_OK;
        }
        else
        {
            try
            {
                int portNum = DcgmNs::strictStrToInt(remainder);
                if (portNum < 0 || portNum > 65535)
                {
                    log_error("Port number out of range (0-65535) in host: {}", host);
                    return DCGM_ST_BADPARAM;
                }
                port = static_cast<uint16_t>(portNum);
            }
            catch (std::exception const &ex)
            {
                log_error("Invalid port number in host string: {}, error: {}", host, ex.what());
                return DCGM_ST_BADPARAM;
            }
        }
    }
    else
    {
        hostname = std::move(hostPart);
        port     = DCGM_HE_PORT_NUMBER;
    }

    return DCGM_ST_OK;
}

} // namespace DcgmNs::MnDiag
