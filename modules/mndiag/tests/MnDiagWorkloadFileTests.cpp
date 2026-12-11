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

#include <MnDiagWorkloadFile.h>
#include <MockMnDiagWorkloadFileOps.h>
#include <ScopedFd.hpp>
#include <TempDir.hpp>
#include <dcgm_multinode_internal.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace
{
constexpr std::string_view c_validName    = "dcgm_mndiag_ubergemm2_aZ09xY.json";
constexpr std::string_view c_validContent = R"({"workload":"GC"})";
constexpr std::string_view c_userName     = "alice";
constexpr int c_expectedOpenFlags         = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC;

/** @return A valid JSON object that is exactly @p size bytes long. */
std::string JsonObjectOfSize(std::size_t size)
{
    constexpr std::string_view open  = R"({"a":")";
    constexpr std::string_view close = R"("})";
    return std::string(open) + std::string(size - open.size() - close.size(), 'a') + std::string(close);
}
} // namespace

TEST_CASE("GenerateUbergemm2WorkloadFileName", "[mndiag][workload]")
{
    auto const name = MnDiagDetail::GenerateUbergemm2WorkloadFileName();

    CHECK(MnDiagDetail::IsValidUbergemm2WorkloadFileName(name));
}

TEST_CASE("IsValidUbergemm2WorkloadFileName", "[mndiag][workload]")
{
    SECTION("Accepts the exact pattern")
    {
        CHECK(MnDiagDetail::IsValidUbergemm2WorkloadFileName(c_validName));
    }

    SECTION("Rejects other names")
    {
        auto const name = GENERATE(as<std::string> {},
                                   "",
                                   "/tmp/dcgm_mndiag_ubergemm2_aZ09xY.json",
                                   "dcgm_mndiag_ubergemm2_aZ/9xY.json",
                                   "dcgm_mndiag_ubergemm2_aZ..xY.json",
                                   "dcgm_mndiag_ubergemm3_aZ09xY.json",
                                   "dcgm_mndiag_ubergemm2_aZ09x.json",
                                   "dcgm_mndiag_ubergemm2_aZ09xYz.json",
                                   "dcgm_mndiag_ubergemm2_aZ09xY.jsom",
                                   "dcgm_mndiag_ubergemm2_aZ09xY.json.",
                                   "dcgm_mndiag_ubergemm2_aZ-9xY.json",
                                   "dcgm_mndiag_ubergemm2_aZ09x\xc3.json");
        CAPTURE(name);

        CHECK_FALSE(MnDiagDetail::IsValidUbergemm2WorkloadFileName(name));
    }
}

TEST_CASE("MnDiagWorkloadFilePath", "[mndiag][workload]")
{
    CHECK(MnDiagDetail::MnDiagWorkloadFilePath(c_validName) == std::filesystem::path("/tmp") / c_validName);
}

TEST_CASE("WriteMnDiagWorkloadFile", "[mndiag][workload]")
{
    MockMnDiagWorkloadFileOps ops;
    ops.userIds                              = { { "root", 0 }, { std::string(c_userName), 1001 } };
    std::filesystem::path const expectedPath = std::filesystem::path("/tmp") / c_validName;

    SECTION("Root process with a non-root session user writes the file and assigns it to the local UID of the user")
    {
        ops.processEuid = 0;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, c_validContent, ops);

        REQUIRE(result.has_value());
        CHECK(*result == expectedPath);
        REQUIRE(ops.files.contains(expectedPath));
        auto const &file = ops.files.at(expectedPath);
        CHECK(file.content == c_validContent);
        CHECK(file.mode == (S_IRUSR | S_IWUSR));
        CHECK(file.openFlags == c_expectedOpenFlags);
        CHECK(file.owner == uid_t { 1001 });
        CHECK(ops.OpenDescriptorCount() == 0);
    }

    SECTION("Root process with the root session user does not change ownership")
    {
        ops.processEuid = 0;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile("root", c_validName, c_validContent, ops);

        REQUIRE(result.has_value());
        CHECK(*result == expectedPath);
        CHECK(ops.files.at(expectedPath).owner == std::nullopt);
    }

    SECTION("Non-root process does not change ownership")
    {
        ops.processEuid = 1001;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, c_validContent, ops);

        REQUIRE(result.has_value());
        CHECK(*result == expectedPath);
        CHECK(ops.files.at(expectedPath).content == c_validContent);
        CHECK(ops.files.at(expectedPath).owner == std::nullopt);
    }

    SECTION("Content of exactly the maximum size is accepted")
    {
        auto const content = JsonObjectOfSize(DCGM_MNDIAG_MAX_WORKLOAD_SIZE);

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, content, ops);

        REQUIRE(result.has_value());
        CHECK(ops.files.at(expectedPath).content == content);
    }

    SECTION("Smallest JSON object is accepted")
    {
        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, "{}", ops);

        REQUIRE(result.has_value());
        CHECK(ops.files.at(expectedPath).content == "{}");
    }

    SECTION("Invalid file names are rejected before anything is created")
    {
        auto const name = GENERATE(as<std::string> {},
                                   "dcgm_mndiag_ubergemm2_aZ/9xY.json",
                                   "dcgm_mndiag_ubergemm2_aZ..xY.json",
                                   "dcgm_mndiag_ubergemm3_aZ09xY.json",
                                   "dcgm_mndiag_ubergemm2_aZ09x.json",
                                   "dcgm_mndiag_ubergemm2_aZ09xY.jsom");
        CAPTURE(name);

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, name, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_BADPARAM);
        CHECK(ops.files.empty());
    }

    SECTION("Invalid content is rejected before anything is created")
    {
        auto const content = GENERATE(std::string {},
                                      JsonObjectOfSize(DCGM_MNDIAG_MAX_WORKLOAD_SIZE + 1),
                                      std::string("{"),
                                      std::string(R"({"workload":)"),
                                      std::string("{} trailing"),
                                      std::string("1"),
                                      std::string("true"),
                                      std::string("null"),
                                      std::string(R"("str")"));
        CAPTURE(content);

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, content, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_BADPARAM);
        CHECK(ops.files.empty());
    }

    SECTION("An empty session user name is rejected before anything is created")
    {
        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile("", c_validName, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_BADPARAM);
        CHECK(ops.files.empty());
    }

    SECTION("A session user without a local account is refused before anything is created")
    {
        ops.processEuid = 0;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile("unknownuser", c_validName, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_NO_PERMISSION);
        CHECK(ops.files.empty());
    }

    SECTION("An account lookup failure is reported before anything is created")
    {
        ops.processEuid       = 0;
        ops.userIdLookupError = EIO;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_FILE_IO_ERROR);
        CHECK(ops.files.empty());
    }

    SECTION("An existing file is left untouched")
    {
        ops.files[expectedPath].content = "previous";

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_FILE_IO_ERROR);
        REQUIRE(ops.files.size() == 1);
        CHECK(ops.files.at(expectedPath).content == "previous");
        CHECK(ops.removals.empty());
    }

    SECTION("Write failure removes the file")
    {
        ops.writeFails = true;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_FILE_IO_ERROR);
        CHECK(ops.files.empty());
        CHECK(ops.removals == std::vector { expectedPath });
        CHECK(ops.OpenDescriptorCount() == 0);
    }

    SECTION("Ownership failure removes the file")
    {
        ops.processEuid   = 0;
        ops.setOwnerFails = true;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_FILE_IO_ERROR);
        CHECK(ops.files.empty());
        CHECK(ops.removals == std::vector { expectedPath });
        CHECK(ops.OpenDescriptorCount() == 0);
    }

    SECTION("Close failure removes the file")
    {
        ops.closeFileFails = true;

        auto const result = MnDiagDetail::WriteMnDiagWorkloadFile(c_userName, c_validName, c_validContent, ops);

        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_FILE_IO_ERROR);
        CHECK(ops.files.empty());
        CHECK(ops.removals == std::vector { expectedPath });
        CHECK(ops.OpenDescriptorCount() == 0);
    }
}

TEST_CASE("RemoveMnDiagWorkloadFile", "[mndiag][workload]")
{
    MockMnDiagWorkloadFileOps ops;
    std::filesystem::path const path = std::filesystem::path("/tmp") / c_validName;

    SECTION("An existing file is removed")
    {
        ops.files[path].content = c_validContent;

        CHECK(MnDiagDetail::RemoveMnDiagWorkloadFile(path, ops));
        CHECK(ops.files.empty());
    }

    SECTION("A missing file counts as removed")
    {
        CHECK(MnDiagDetail::RemoveMnDiagWorkloadFile(path, ops));
    }

    SECTION("A removal failure is reported and leaves the file")
    {
        ops.files[path].content = c_validContent;
        ops.removeFails         = true;

        errno = 0;
        CHECK_FALSE(MnDiagDetail::RemoveMnDiagWorkloadFile(path, ops));
        CHECK(errno == EIO);
        CHECK(ops.files.contains(path));
    }
}

TEST_CASE("MnDiagWorkloadFileOps account lookups", "[mndiag][workload]")
{
    MnDiagDetail::MnDiagWorkloadFileOps ops;

    SECTION("GetUserName resolves the root UID")
    {
        CHECK(ops.GetUserName(0) == std::optional<std::string>("root"));
    }

    SECTION("GetUserId resolves the root user name")
    {
        auto const uid = ops.GetUserId("root");

        REQUIRE(uid.has_value());
        CHECK(*uid == std::optional<uid_t>(0));
    }

    SECTION("GetUserId reports a user name without a local account")
    {
        auto const uid = ops.GetUserId("dcgm-mndiag-no-such-user");

        REQUIRE(uid.has_value());
        CHECK(*uid == std::nullopt);
    }
}

TEST_CASE("MnDiagWorkloadFileOps file operations", "[mndiag][workload]")
{
    auto const testDir = TempDir::Random("mndiag-workload-");
    auto const path    = testDir.Path() / std::string(c_validName);
    MnDiagDetail::MnDiagWorkloadFileOps ops;

    SECTION("OpenFile creates a new file with the requested mode")
    {
        ScopedFd const fd(ops.OpenFile(path, c_expectedOpenFlags, S_IRUSR | S_IWUSR));

        REQUIRE(fd.Get() >= 0);
        auto const perms = std::filesystem::status(path).permissions();
        CHECK((perms & std::filesystem::perms::all)
              == (std::filesystem::perms::owner_read | std::filesystem::perms::owner_write));
        CHECK((fcntl(fd.Get(), F_GETFD) & FD_CLOEXEC) != 0);
    }

    SECTION("OpenFile rejects an existing file")
    {
        ScopedFd const existing(open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, S_IRUSR | S_IWUSR));

        errno        = 0;
        int const fd = ops.OpenFile(path, c_expectedOpenFlags, S_IRUSR | S_IWUSR);

        CHECK(fd == -1);
        CHECK(errno == EEXIST);
    }

    SECTION("OpenFile rejects a symlink even when its target is missing")
    {
        std::error_code ec;
        std::filesystem::create_symlink(testDir.Path() / "target", path, ec);
        REQUIRE_FALSE(ec);

        int const fd = ops.OpenFile(path, c_expectedOpenFlags, S_IRUSR | S_IWUSR);

        CHECK(fd == -1);
        CHECK_FALSE(std::filesystem::exists(testDir.Path() / "target"));
    }

    SECTION("RemoveFile deletes the file and reports a missing file")
    {
        ScopedFd const existing(open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, S_IRUSR | S_IWUSR));

        CHECK(ops.RemoveFile(path));
        CHECK_FALSE(std::filesystem::exists(std::filesystem::symlink_status(path)));
        errno = 0;
        CHECK_FALSE(ops.RemoveFile(path));
        CHECK(errno == ENOENT);
    }

    SECTION("RemoveFile removes a symlink without touching its target")
    {
        auto const target = testDir.Path() / "target";
        ScopedFd const existing(open(target.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, S_IRUSR | S_IWUSR));
        std::error_code ec;
        std::filesystem::create_symlink(target, path, ec);
        REQUIRE_FALSE(ec);

        CHECK(ops.RemoveFile(path));
        CHECK_FALSE(std::filesystem::exists(std::filesystem::symlink_status(path)));
        CHECK(std::filesystem::exists(target));
    }

    SECTION("RemoveMnDiagWorkloadFile removes a real file and tolerates a missing file")
    {
        ScopedFd const existing(open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, S_IRUSR | S_IWUSR));

        CHECK(MnDiagDetail::RemoveMnDiagWorkloadFile(path, ops));
        CHECK_FALSE(std::filesystem::exists(std::filesystem::symlink_status(path)));
        CHECK(MnDiagDetail::RemoveMnDiagWorkloadFile(path, ops));
    }
}
