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

#include "SkipConditions.hpp"

#include <Defer.hpp>
#include <ScopedFd.hpp>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

void SkipConditions::SkipIfTcpListenIsForbidden()
{
    int const fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == -1)
    {
        detail::HandleSocketError("create a TCP socket", errno);
    }
    ScopedFd socketFd(fd);

    sockaddr_in address {};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port        = 0;

    if (bind(socketFd.Get(), reinterpret_cast<sockaddr *>(&address), sizeof(address)) == -1)
    {
        detail::HandleSocketError("bind a loopback TCP socket", errno);
    }
    if (listen(socketFd.Get(), 1) == -1)
    {
        detail::HandleSocketError("listen on a loopback TCP socket", errno);
    }
}

void SkipConditions::SkipIfUnixDomainSocketBindIsForbidden(std::filesystem::path const &socketPath)
{
    auto const path = socketPath.string();
    sockaddr_un address {};
    REQUIRE(path.size() < sizeof(address.sun_path));

    int const fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd == -1)
    {
        detail::HandleSocketError("create a Unix-domain socket", errno);
    }
    ScopedFd socketFd(fd);

    int const reuseAddrOn = 1;
    if (setsockopt(socketFd.Get(), SOL_SOCKET, SO_REUSEADDR, &reuseAddrOn, sizeof(reuseAddrOn)) == -1)
    {
        detail::HandleSocketError("set SO_REUSEADDR on a Unix-domain socket", errno);
    }

    static_cast<void>(unlink(path.c_str()));
    auto cleanup = DcgmNs::Defer([&]() { static_cast<void>(unlink(path.c_str())); });

    address.sun_family = AF_UNIX;
    std::ranges::copy(path, address.sun_path);
    address.sun_path[path.size()] = '\0';

    auto const addressLength = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);
    if (bind(socketFd.Get(), reinterpret_cast<sockaddr *>(&address), addressLength) == -1)
    {
        detail::HandleSocketError("bind a Unix-domain socket", errno);
    }
}

void SkipConditions::SkipIfUnixDomainSocketConnectIsForbidden(std::filesystem::path const &socketPath)
{
    auto const path = socketPath.string();
    sockaddr_un address {};
    REQUIRE(path.size() < sizeof(address.sun_path));

    int const fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd == -1)
    {
        detail::HandleSocketError("create a Unix-domain socket", errno);
    }
    ScopedFd socketFd(fd);

    address.sun_family = AF_UNIX;
    std::ranges::copy(path, address.sun_path);
    address.sun_path[path.size()] = '\0';

    auto const addressLength = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);
    if (connect(socketFd.Get(), reinterpret_cast<sockaddr *>(&address), addressLength) == 0)
    {
        FAIL(fmt::format("Unexpectedly connected to probe socket {}", path));
    }

    detail::HandleSocketPermissionError("connect a Unix-domain socket", errno);
}

void SkipConditions::SkipIfRootOwnershipIsRemapped(std::filesystem::path const &path)
{
    struct stat fileStat = {};
    REQUIRE(stat(path.c_str(), &fileStat) == 0);
    if (fileStat.st_uid != 0 || fileStat.st_gid != 0)
    {
        SKIP(fmt::format(
            "Root ownership is remapped for {} (uid={}, gid={})", path.string(), fileStat.st_uid, fileStat.st_gid));
    }
}

void SkipConditions::detail::HandleSocketPermissionError(std::string_view operation, int error)
{
    if (error == EPERM || error == EACCES)
    {
        SKIP(fmt::format("Test environment does not permit tests to {}: {}", operation, strerror(error)));
    }
}

void SkipConditions::detail::HandleSocketError(std::string_view operation, int error)
{
    HandleSocketPermissionError(operation, error);
    FAIL(fmt::format("Failed to {}: {}", operation, strerror(error)));
}
