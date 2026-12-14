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

#include "MnDiagWorkloadFile.h"

#include <DcgmLogging.h>
#include <DcgmUtilities.h>
#include <UserCredentials.hpp>
#include <dcgm_multinode_internal.h>

#include <json/json.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <new>
#include <pwd.h>
#include <random>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace MnDiagDetail
{

namespace
{
    constexpr std::string_view c_ubergemm2WorkloadPrefix  = "dcgm_mndiag_ubergemm2_";
    constexpr std::string_view c_ubergemm2WorkloadSuffix  = ".json";
    constexpr std::size_t c_ubergemm2WorkloadRandomLength = 6;
    constexpr std::string_view c_alphanumeric = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

    dcgmReturn_t ValidateWorkload(std::string_view fileName, std::string_view content)
    {
        if (!IsValidUbergemm2WorkloadFileName(fileName))
        {
            log_error("Rejecting mndiag workload file with invalid name '{}'", fileName);
            return DCGM_ST_BADPARAM;
        }
        if (content.empty() || content.size() > DCGM_MNDIAG_MAX_WORKLOAD_SIZE)
        {
            log_error("Rejecting mndiag workload file {} with size {} (expected 1 to {} bytes)",
                      fileName,
                      content.size(),
                      DCGM_MNDIAG_MAX_WORKLOAD_SIZE);
            return DCGM_ST_BADPARAM;
        }

        Json::CharReaderBuilder builder;
        Json::CharReaderBuilder::strictMode(&builder.settings_);
        std::unique_ptr<Json::CharReader> const reader(builder.newCharReader());
        Json::Value root;
        std::string errors;
        if (!reader->parse(content.data(), content.data() + content.size(), &root, &errors))
        {
            log_error("Rejecting mndiag workload file {} with invalid JSON: {}", fileName, errors);
            return DCGM_ST_BADPARAM;
        }
        if (!root.isObject() && !root.isArray())
        {
            log_error("Rejecting mndiag workload file {}: JSON root must be an object or array", fileName);
            return DCGM_ST_BADPARAM;
        }
        return DCGM_ST_OK;
    }

} // namespace

uid_t MnDiagWorkloadFileOps::GetProcessEuid()
{
    return geteuid();
}

std::optional<std::string> MnDiagWorkloadFileOps::GetUserName(uid_t uid)
{
    constexpr std::size_t c_fallbackBufferSize = 16384;
    long const suggestedSize                   = sysconf(_SC_GETPW_R_SIZE_MAX);
    std::vector<char> buffer(suggestedSize > 0 ? static_cast<std::size_t>(suggestedSize) : c_fallbackBufferSize);

    passwd entry {};
    passwd *result = nullptr;
    int error      = 0;
    while ((error = getpwuid_r(uid, &entry, buffer.data(), buffer.size(), &result)) == ERANGE)
    {
        buffer.resize(buffer.size() * 2);
    }
    if (error != 0 || result == nullptr)
    {
        return std::nullopt;
    }
    return std::string(result->pw_name);
}

std::expected<std::optional<uid_t>, int> MnDiagWorkloadFileOps::GetUserId(std::string_view userName)
{
    try
    {
        auto const credentials = GetUserCredentials(std::string(userName).c_str());
        if (!credentials.has_value())
        {
            return std::nullopt;
        }
        return credentials->uid;
    }
    catch (std::system_error const &e)
    {
        log_debug("Failed to look up the local account of user '{}': {}", userName, e.what());
        return std::unexpected(e.code().value());
    }
    catch (std::bad_alloc const &)
    {
        return std::unexpected(ENOMEM);
    }
}

int MnDiagWorkloadFileOps::OpenFile(std::filesystem::path const &path, int flags, mode_t mode)
{
    return open(path.c_str(), flags, mode);
}

bool MnDiagWorkloadFileOps::WriteAll(int fd, std::string_view data)
{
    if (auto const error = DcgmNs::Utils::WriteAll(fd, data.data(), data.size()); error != 0)
    {
        errno = error;
        return false;
    }
    return true;
}

bool MnDiagWorkloadFileOps::SetOwner(int fd, uid_t owner)
{
    return fchown(fd, owner, static_cast<gid_t>(-1)) == 0;
}

bool MnDiagWorkloadFileOps::CloseFd(int fd)
{
    return close(fd) == 0;
}

bool MnDiagWorkloadFileOps::RemoveFile(std::filesystem::path const &path)
{
    return unlink(path.c_str()) == 0;
}

std::string GenerateUbergemm2WorkloadFileName()
{
    std::random_device randomDevice;
    std::uniform_int_distribution<std::size_t> distribution(0, c_alphanumeric.size() - 1);

    std::string name(c_ubergemm2WorkloadPrefix);
    for (std::size_t i = 0; i < c_ubergemm2WorkloadRandomLength; ++i)
    {
        name.push_back(c_alphanumeric[distribution(randomDevice)]);
    }
    name.append(c_ubergemm2WorkloadSuffix);
    return name;
}

bool IsValidUbergemm2WorkloadFileName(std::string_view fileName)
{
    if (fileName.size()
            != c_ubergemm2WorkloadPrefix.size() + c_ubergemm2WorkloadRandomLength + c_ubergemm2WorkloadSuffix.size()
        || !fileName.starts_with(c_ubergemm2WorkloadPrefix) || !fileName.ends_with(c_ubergemm2WorkloadSuffix))
    {
        return false;
    }

    auto const randomPart = fileName.substr(c_ubergemm2WorkloadPrefix.size(), c_ubergemm2WorkloadRandomLength);
    return std::ranges::all_of(randomPart, [](char c) { return c_alphanumeric.contains(c); });
}

std::filesystem::path MnDiagWorkloadFilePath(std::string_view fileName)
{
    return std::filesystem::path("/tmp") / fileName;
}

std::expected<std::filesystem::path, dcgmReturn_t> WriteMnDiagWorkloadFile(std::string_view sessionUserName,
                                                                           std::string_view fileName,
                                                                           std::string_view content,
                                                                           MnDiagWorkloadFileOpsBase &ops)
{
    if (auto const result = ValidateWorkload(fileName, content); result != DCGM_ST_OK)
    {
        return std::unexpected(result);
    }
    if (sessionUserName.empty())
    {
        log_error("Rejecting mndiag workload file {} without a session user name", fileName);
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    auto const localUid = ops.GetUserId(sessionUserName);
    if (!localUid.has_value())
    {
        log_error("Failed to resolve the owner of mndiag workload file {}: looking up user '{}' failed: {}",
                  fileName,
                  sessionUserName,
                  strerror(localUid.error()));
        return std::unexpected(DCGM_ST_FILE_IO_ERROR);
    }
    if (!localUid->has_value())
    {
        log_error("Refusing mndiag workload file {}: session user '{}' has no local account on this node",
                  fileName,
                  sessionUserName);
        return std::unexpected(DCGM_ST_NO_PERMISSION);
    }
    uid_t const owner = **localUid;

    auto path    = MnDiagWorkloadFilePath(fileName);
    int const fd = ops.OpenFile(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (fd < 0)
    {
        // An existing file is left untouched: it was not created by this call.
        log_error("Failed to create mndiag workload file {}: {}", path.string(), strerror(errno));
        return std::unexpected(DCGM_ST_FILE_IO_ERROR);
    }

    auto const removeAfterError = [&ops, &path](std::string_view step, int savedErrno) {
        log_error("Failed to {} mndiag workload file {}: {}", step, path.string(), strerror(savedErrno));
        if (!ops.RemoveFile(path))
        {
            log_error("Failed to remove partial mndiag workload file {}: {}", path.string(), strerror(errno));
        }
        return std::unexpected(DCGM_ST_FILE_IO_ERROR);
    };
    auto const closeAfterError = [&ops, &path, fd]() {
        if (!ops.CloseFd(fd))
        {
            log_warning("Failed to close mndiag workload file {} after an error: {}", path.string(), strerror(errno));
        }
    };

    if (!ops.WriteAll(fd, content))
    {
        auto const savedErrno = errno;
        closeAfterError();
        return removeAfterError("write", savedErrno);
    }
    if (ops.GetProcessEuid() == 0 && owner != 0 && !ops.SetOwner(fd, owner))
    {
        auto const savedErrno = errno;
        closeAfterError();
        return removeAfterError("set the owner of", savedErrno);
    }
    if (!ops.CloseFd(fd))
    {
        return removeAfterError("close", errno);
    }

    log_debug("Wrote mndiag workload file {} ({} bytes)", path.string(), content.size());
    return path;
}

bool RemoveMnDiagWorkloadFile(std::filesystem::path const &path, MnDiagWorkloadFileOpsBase &ops)
{
    return ops.RemoveFile(path) || errno == ENOENT;
}

} // namespace MnDiagDetail
