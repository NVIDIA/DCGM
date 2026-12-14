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

#include <filesystem>
#include <string_view>

/**
 * Verifies that capabilities required by integration-style unit tests are available in the test environment.
 */
namespace SkipConditions
{
/**
 * Skips the current test when the test environment does not permit a loopback TCP listener.
 */
void SkipIfTcpListenIsForbidden();

/**
 * Skips the current test when the test environment does not permit setting SO_REUSEADDR or binding a Unix-domain
 * socket.
 *
 * @param[in] socketPath Unique socket path to probe.
 */
void SkipIfUnixDomainSocketBindIsForbidden(std::filesystem::path const &socketPath);

/**
 * Skips the current test when the test environment does not permit connecting a Unix-domain socket.
 *
 * @param[in] socketPath Nonexistent socket path to probe.
 */
void SkipIfUnixDomainSocketConnectIsForbidden(std::filesystem::path const &socketPath);

/**
 * Skips the current test when root ownership is remapped in the test environment.
 *
 * @param[in] path Existing fixture whose root ownership is required by the test.
 */
void SkipIfRootOwnershipIsRemapped(std::filesystem::path const &path);

namespace detail
{
    void HandleSocketPermissionError(std::string_view operation, int error);
    void HandleSocketError(std::string_view operation, int error);
} //namespace detail
} //namespace SkipConditions
