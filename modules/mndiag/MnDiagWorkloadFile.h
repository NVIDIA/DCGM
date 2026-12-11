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

#include <dcgm_structs.h>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>

namespace MnDiagDetail
{

/**
 * Account and filesystem operations used to write and remove mndiag workload files.
 *
 * Tests substitute a fake so that no real file or account database is touched.
 */
class MnDiagWorkloadFileOpsBase
{
public:
    virtual ~MnDiagWorkloadFileOpsBase() = default;

    /** @return The effective UID of this process. */
    virtual uid_t GetProcessEuid() = 0;

    /**
     * Look up the local account name of a UID.
     *
     * @param[in] uid UID to look up.
     * @return The local account name for @p uid, or std::nullopt when @p uid has no local account.
     */
    virtual std::optional<std::string> GetUserName(uid_t uid) = 0;

    /**
     * Look up the local UID of an account name.
     *
     * Does not throw.
     *
     * @param[in] userName Account name to look up.
     * @return The local UID of @p userName.
     * @return std::nullopt when @p userName has no local account.
     * @return An unexpected errno value when the account database lookup itself fails.
     */
    virtual std::expected<std::optional<uid_t>, int> GetUserId(std::string_view userName) = 0;

    /**
     * Open a file with open(2) semantics.
     *
     * @param[in] path File path.
     * @param[in] flags open(2) flags.
     * @param[in] mode Creation mode.
     * @return A file descriptor, or -1 with errno set.
     */
    virtual int OpenFile(std::filesystem::path const &path, int flags, mode_t mode) = 0;

    /**
     * Write every byte of @p data to @p fd.
     *
     * @return true on success; false with errno set otherwise.
     */
    virtual bool WriteAll(int fd, std::string_view data) = 0;

    /**
     * Change the owner of an open file.
     *
     * @param[in] fd Open descriptor.
     * @param[in] owner New owner UID.
     * @return true on success; false with errno set otherwise.
     */
    virtual bool SetOwner(int fd, uid_t owner) = 0;

    /** @return true when the descriptor closed cleanly; false with errno set otherwise. */
    virtual bool CloseFd(int fd) = 0;

    /**
     * Remove a file with unlink(2) semantics; a symlink at @p path is removed, not followed.
     *
     * @param[in] path File path.
     * @return true on success; false with errno set otherwise, including ENOENT for a missing file.
     */
    virtual bool RemoveFile(std::filesystem::path const &path) = 0;
};

/** Production implementation of MnDiagWorkloadFileOpsBase backed by POSIX calls. */
class MnDiagWorkloadFileOps final : public MnDiagWorkloadFileOpsBase
{
public:
    uid_t GetProcessEuid() override;
    std::optional<std::string> GetUserName(uid_t uid) override;
    std::expected<std::optional<uid_t>, int> GetUserId(std::string_view userName) override;
    int OpenFile(std::filesystem::path const &path, int flags, mode_t mode) override;
    bool WriteAll(int fd, std::string_view data) override;
    bool SetOwner(int fd, uid_t owner) override;
    bool CloseFd(int fd) override;
    bool RemoveFile(std::filesystem::path const &path) override;
};

/**
 * Generate a fresh ubergemm2 workload file name.
 *
 * @return A name of the form `dcgm_mndiag_ubergemm2_<6 random [A-Za-z0-9]>.json`.
 */
[[nodiscard]] std::string GenerateUbergemm2WorkloadFileName();

/**
 * Check whether @p fileName is exactly `dcgm_mndiag_ubergemm2_[A-Za-z0-9]{6}.json`.
 *
 * @param[in] fileName Candidate bare file name.
 * @return true when the name matches; false otherwise, including names containing `/` or `..`.
 */
[[nodiscard]] bool IsValidUbergemm2WorkloadFileName(std::string_view fileName);

/**
 * Absolute path of a workload file on every node.
 *
 * @param[in] fileName Bare file name.
 * @return `/tmp/<fileName>`.
 */
[[nodiscard]] std::filesystem::path MnDiagWorkloadFilePath(std::string_view fileName);

/**
 * Validate and write a workload file to MnDiagWorkloadFilePath(@p fileName).
 *
 * The owner UID is resolved from @p sessionUserName on this node. The file is created with
 * `O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC` and mode 0600, and assigned to the
 * resolved UID when this process runs as root and the resolved UID is not root. On any failure
 * after the file is created, the file is removed.
 *
 * @param[in] sessionUserName Head-node session user name; must have a local account on this node.
 * @param[in] fileName Bare file name; must satisfy IsValidUbergemm2WorkloadFileName.
 * @param[in] content File content; must be non-empty, at most DCGM_MNDIAG_MAX_WORKLOAD_SIZE
 *                    bytes, and a JSON object or array accepted by jsoncpp strict mode.
 * @param[in,out] ops Account and filesystem operations.
 * @return The absolute path of the written file on success.
 * @return `DCGM_ST_BADPARAM` when the user name is empty or the file name, size, or content is
 *         invalid. Nothing is created.
 * @return `DCGM_ST_NO_PERMISSION` when @p sessionUserName has no local account. Nothing is created.
 * @return `DCGM_ST_FILE_IO_ERROR` when the account lookup fails, the file cannot be created
 *         (including when it already exists or is a symlink), or writing, ownership assignment,
 *         or closing fails.
 */
[[nodiscard]] std::expected<std::filesystem::path, dcgmReturn_t> WriteMnDiagWorkloadFile(
    std::string_view sessionUserName,
    std::string_view fileName,
    std::string_view content,
    MnDiagWorkloadFileOpsBase &ops);

/**
 * Remove a workload file written by WriteMnDiagWorkloadFile.
 *
 * @param[in] path Absolute path returned by WriteMnDiagWorkloadFile.
 * @param[in,out] ops Filesystem operations.
 * @return true when the file was removed or does not exist; false with errno set otherwise.
 */
[[nodiscard]] bool RemoveMnDiagWorkloadFile(std::filesystem::path const &path, MnDiagWorkloadFileOpsBase &ops);

} // namespace MnDiagDetail
