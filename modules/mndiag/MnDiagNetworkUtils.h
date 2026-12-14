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

#include <cstdint>
#include <expected>
#include <string>
#include <unordered_set>

namespace DcgmNs::MnDiag
{

/** Collect all non-loopback IPv4 addresses from active network interfaces.
 *
 * @return A set of dotted-decimal IPv4 address strings. Empty when @c getifaddrs fails or no suitable interfaces exist.
 */
std::unordered_set<std::string> GetLocalIPv4Addresses();

/** Build local host identity from the hostname and active IPv4 addresses.
 *
 * @return A populated @c HostInfo on success.
 * @return `DCGM_ST_GENERIC_ERROR` when @c gethostname fails or no IPv4 addresses are found.
 */
std::expected<HostInfo, dcgmReturn_t> GetLocalHostInfo();

/** Extract hostname, port, and optional Unix socket path from a host string.
 *
 * Recognised formats:
 *   - `hostname`
 *   - `hostname:port`
 *   - `hostname:port=gpuList`
 *   - `hostname:unix:///path=gpuList`
 *   - `hostname=gpuList`
 *
 * @param[in]  host       The host string to parse.
 * @param[out] hostname   The extracted hostname.
 * @param[out] port       The extracted port, or `DCGM_HE_PORT_NUMBER` when unspecified.
 * @param[out] socketPath The extracted Unix socket path (empty when not a socket address).
 * @return `DCGM_ST_OK` on success.
 * @return `DCGM_ST_BADPARAM` when the host string is empty, missing a hostname, or contains an invalid port.
 */
dcgmReturn_t ExtractHostnameAndPort(std::string const &host,
                                    std::string &hostname,
                                    uint16_t &port,
                                    std::string &socketPath);

} // namespace DcgmNs::MnDiag
