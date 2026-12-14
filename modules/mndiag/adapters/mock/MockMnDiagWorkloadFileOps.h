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

#include <MnDiagWorkloadFile.h>

#include <cerrno>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/**
 * In-memory account database and filesystem implementing MnDiagWorkloadFileOpsBase.
 *
 * Files live in `files`, keyed by absolute path; pre-populated entries make exclusive
 * creation fail with EEXIST.
 */
class MockMnDiagWorkloadFileOps : public MnDiagDetail::MnDiagWorkloadFileOpsBase
{
public:
    /** State recorded for a file created through OpenFile. */
    struct File
    {
        std::string content;        //!< Bytes appended by WriteAll.
        mode_t mode = 0;            //!< Creation mode passed to OpenFile.
        std::optional<uid_t> owner; //!< Set only by SetOwner.
        int openFlags = 0;          //!< Flags passed to OpenFile.
    };

    uid_t processEuid = 0;                       //!< Value returned by GetProcessEuid.
    std::map<uid_t, std::string> userNames;      //!< Local account names returned by GetUserName.
    std::map<std::string, uid_t> userIds;        //!< Local UIDs returned by GetUserId.
    std::optional<int> userIdLookupError;        //!< When set, GetUserId fails with this errno value.
    std::map<std::filesystem::path, File> files; //!< Existing files by absolute path.
    std::vector<std::filesystem::path> removals; //!< Paths passed to successful RemoveFile calls.
    bool writeFails     = false;                 //!< Make WriteAll fail with EIO.
    bool setOwnerFails  = false;                 //!< Make SetOwner fail with EPERM.
    bool closeFileFails = false;                 //!< Make CloseFd fail with EIO.
    bool removeFails    = false;                 //!< Make RemoveFile fail with EIO.

    /** @see MnDiagDetail::MnDiagWorkloadFileOpsBase::GetProcessEuid */
    uid_t GetProcessEuid() override
    {
        return processEuid;
    }

    /** @see MnDiagDetail::MnDiagWorkloadFileOpsBase::GetUserName */
    std::optional<std::string> GetUserName(uid_t uid) override
    {
        auto const it = userNames.find(uid);
        if (it == userNames.end())
        {
            return std::nullopt;
        }
        return it->second;
    }

    /** @see MnDiagDetail::MnDiagWorkloadFileOpsBase::GetUserId */
    std::expected<std::optional<uid_t>, int> GetUserId(std::string_view userName) override
    {
        if (userIdLookupError.has_value())
        {
            return std::unexpected(*userIdLookupError);
        }
        auto const it = userIds.find(std::string(userName));
        if (it == userIds.end())
        {
            return std::nullopt;
        }
        return it->second;
    }

    /**
     * Create @p path; fails with EEXIST when it is already in `files`.
     *
     * @see MnDiagDetail::MnDiagWorkloadFileOpsBase::OpenFile
     */
    int OpenFile(std::filesystem::path const &path, int flags, mode_t mode) override
    {
        if (files.contains(path))
        {
            errno = EEXIST;
            return -1;
        }
        files[path]  = File { .content = {}, .mode = mode, .owner = std::nullopt, .openFlags = flags };
        int const fd = m_nextFd++;
        m_open.emplace(fd, path);
        return fd;
    }

    /** @see MnDiagDetail::MnDiagWorkloadFileOpsBase::WriteAll */
    bool WriteAll(int fd, std::string_view data) override
    {
        auto const it = m_open.find(fd);
        if (it == m_open.end() || writeFails)
        {
            errno = EIO;
            return false;
        }
        files[it->second].content.append(data);
        return true;
    }

    /** @see MnDiagDetail::MnDiagWorkloadFileOpsBase::SetOwner */
    bool SetOwner(int fd, uid_t owner) override
    {
        auto const it = m_open.find(fd);
        if (it == m_open.end() || setOwnerFails)
        {
            errno = EPERM;
            return false;
        }
        files[it->second].owner = owner;
        return true;
    }

    /** @see MnDiagDetail::MnDiagWorkloadFileOpsBase::CloseFd */
    bool CloseFd(int fd) override
    {
        if (m_open.erase(fd) == 0)
        {
            errno = EBADF;
            return false;
        }
        if (closeFileFails)
        {
            errno = EIO;
            return false;
        }
        return true;
    }

    /**
     * Remove @p path from `files` unless removeFails is set; fails with ENOENT when it is absent.
     *
     * @see MnDiagDetail::MnDiagWorkloadFileOpsBase::RemoveFile
     */
    bool RemoveFile(std::filesystem::path const &path) override
    {
        if (removeFails)
        {
            errno = EIO;
            return false;
        }
        if (files.erase(path) == 0)
        {
            errno = ENOENT;
            return false;
        }
        removals.push_back(path);
        return true;
    }

    /** @return The number of descriptors that are still open. */
    std::size_t OpenDescriptorCount() const
    {
        return m_open.size();
    }

private:
    int m_nextFd = 100;
    std::map<int, std::filesystem::path> m_open;
};
