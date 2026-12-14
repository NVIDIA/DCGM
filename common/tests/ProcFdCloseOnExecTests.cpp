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

#include <catch2/catch_test_macros.hpp>

#include <ProcFdCloseOnExec.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unistd.h>
#include <variant>
#include <vector>

namespace
{

class ProcFdCloseOnExecTestFixture
{
protected:
    ProcFdCloseOnExecTestFixture()
    {
        REQUIRE(::pipe(m_pipeFds.data()) == 0);
    }

    ProcFdCloseOnExecTestFixture(ProcFdCloseOnExecTestFixture const &)            = delete;
    ProcFdCloseOnExecTestFixture &operator=(ProcFdCloseOnExecTestFixture const &) = delete;

    ~ProcFdCloseOnExecTestFixture()
    {
        for (int const duplicate : m_duplicates)
        {
            ::close(duplicate);
        }
        ::close(m_pipeFds[0]);
        ::close(m_pipeFds[1]);
    }

    [[nodiscard]] int ReadEnd() const
    {
        return m_pipeFds[0];
    }

    [[nodiscard]] int WriteEnd() const
    {
        return m_pipeFds[1];
    }

    static bool IsCloseOnExec(int fd)
    {
        int const flags = ::fcntl(fd, F_GETFD);
        REQUIRE(flags >= 0);
        return (flags & FD_CLOEXEC) != 0;
    }

    /** Duplicates the pipe read end. The fixture owns the duplicate and closes it even if the test aborts. */
    [[nodiscard]] int DuplicateReadEnd()
    {
        int const duplicate = ::dup(ReadEnd());
        REQUIRE(duplicate >= 0);
        m_duplicates.push_back(duplicate);
        return duplicate;
    }

    std::vector<int> m_duplicates;

private:
    std::array<int, 2> m_pipeFds {};
};

} // namespace

SCENARIO_METHOD(ProcFdCloseOnExecTestFixture, "ProcFdCloseOnExec: marks fds that are not excluded")
{
    GIVEN("a pipe whose descriptors are not close-on-exec")
    {
        REQUIRE_FALSE(IsCloseOnExec(ReadEnd()));
        REQUIRE_FALSE(IsCloseOnExec(WriteEnd()));

        WHEN("every descriptor above stderr is marked")
        {
            REQUIRE(DcgmNs::Utils::MarkOpenFdsCloseOnExecViaProcSelfFd([](int fd) { return fd <= STDERR_FILENO; }));

            THEN("both pipe ends are close-on-exec")
            {
                CHECK(IsCloseOnExec(ReadEnd()));
                CHECK(IsCloseOnExec(WriteEnd()));
            }
        }

        WHEN("one pipe end is excluded")
        {
            int const excluded = ReadEnd();
            REQUIRE(DcgmNs::Utils::MarkOpenFdsCloseOnExecViaProcSelfFd(
                [excluded](int fd) { return fd <= STDERR_FILENO || fd == excluded; }));

            THEN("the excluded end is untouched and the other is marked")
            {
                CHECK_FALSE(IsCloseOnExec(excluded));
                CHECK(IsCloseOnExec(WriteEnd()));
            }
        }
    }

    GIVEN("a pipe read end that is already close-on-exec")
    {
        REQUIRE(::fcntl(ReadEnd(), F_SETFD, FD_CLOEXEC) == 0);

        WHEN("every descriptor above stderr is marked")
        {
            REQUIRE(DcgmNs::Utils::MarkOpenFdsCloseOnExecViaProcSelfFd([](int fd) { return fd <= STDERR_FILENO; }));

            THEN("it stays close-on-exec")
            {
                CHECK(IsCloseOnExec(ReadEnd()));
                CHECK(IsCloseOnExec(WriteEnd()));
            }
        }
    }
}

SCENARIO_METHOD(ProcFdCloseOnExecTestFixture, "ProcFdCloseOnExec: reports open fds to the predicate")
{
    GIVEN("a predicate that excludes everything and records the highest descriptor")
    {
        int highestSeen = -1;

        WHEN("open descriptors are enumerated")
        {
            REQUIRE(DcgmNs::Utils::MarkOpenFdsCloseOnExecViaProcSelfFd([&highestSeen](int fd) {
                highestSeen = std::max(highestSeen, fd);
                return true;
            }));

            THEN("the predicate saw at least the pipe descriptors")
            {
                CHECK(highestSeen >= std::max(ReadEnd(), WriteEnd()));
            }
        }
    }
}

SCENARIO_METHOD(ProcFdCloseOnExecTestFixture, "ProcFdCloseOnExec: handles more fds than one directory read returns")
{
    GIVEN("many duplicated descriptors that are not close-on-exec")
    {
        constexpr int c_duplicateCount = 100;
        m_duplicates.reserve(c_duplicateCount);
        for (int i = 0; i < c_duplicateCount; ++i)
        {
            std::ignore = DuplicateReadEnd();
        }

        WHEN("every descriptor above stderr is marked")
        {
            REQUIRE(DcgmNs::Utils::MarkOpenFdsCloseOnExecViaProcSelfFd([](int fd) { return fd <= STDERR_FILENO; }));

            THEN("every duplicate is close-on-exec")
            {
                CHECK(std::all_of(m_duplicates.begin(), m_duplicates.end(), IsCloseOnExec));
            }
        }
    }
}

namespace
{

constexpr int c_fakeDirFd = 1000;

/** One scripted getdents64 outcome: bytes to return or an errno to fail with. */
using FakeRead = std::variant<std::vector<char>, int>;

struct FakeProcSelfFdState
{
    int openErrno = 0; //!< When non-zero, Open fails with this errno.
    std::deque<FakeRead> reads;
    std::map<int, int> flags;      //!< Current F_GETFD flags of each open descriptor.
    std::map<int, int> getFdErrno; //!< Descriptors whose F_GETFD fails with the mapped errno.
    std::set<int> setFdFails;      //!< Descriptors whose F_SETFD fails.
    std::vector<int> queriedFds;
    std::vector<int> closedFds;
};

/** State-based fake of the system calls used to enumerate /proc/self/fd. Copies share one state object. */
class FakeProcSelfFdOperations
{
public:
    explicit FakeProcSelfFdOperations(FakeProcSelfFdState &state)
        : m_state(&state)
    {}

    int Open(char const *, int) const
    {
        if (m_state->openErrno != 0)
        {
            errno = m_state->openErrno;
            return -1;
        }
        return c_fakeDirFd;
    }

    long GetDents64(int, char *buffer, std::size_t size) const
    {
        if (m_state->reads.empty())
        {
            return 0;
        }
        FakeRead read = std::move(m_state->reads.front());
        m_state->reads.pop_front();
        if (auto const *error = std::get_if<int>(&read))
        {
            errno = *error;
            return -1;
        }
        auto const &bytes = std::get<std::vector<char>>(read);
        REQUIRE(bytes.size() <= size);
        std::memcpy(buffer, bytes.data(), bytes.size());
        return static_cast<long>(bytes.size());
    }

    int Fcntl(int fd, int operation) const
    {
        REQUIRE(operation == F_GETFD);
        m_state->queriedFds.push_back(fd);
        if (auto const it = m_state->getFdErrno.find(fd); it != m_state->getFdErrno.end())
        {
            errno = it->second;
            return -1;
        }
        return m_state->flags.at(fd);
    }

    int Fcntl(int fd, int operation, int argument) const
    {
        REQUIRE(operation == F_SETFD);
        if (m_state->setFdFails.contains(fd))
        {
            errno = EPERM;
            return -1;
        }
        m_state->flags.at(fd) = argument;
        return 0;
    }

    int Close(int fd) const
    {
        m_state->closedFds.push_back(fd);
        return 0;
    }

private:
    FakeProcSelfFdState *m_state;
};

class ProcSelfFdFakeTestFixture
{
protected:
    /** Encodes a linux_dirent64 record: u64 d_ino, s64 d_off, u16 d_reclen, u8 d_type, char d_name[]. */
    static std::vector<char> Entry(std::string const &name)
    {
        constexpr std::size_t c_nameOffset = 19;
        std::size_t const recLen           = (c_nameOffset + name.size() + 1 + 7) / 8 * 8;
        std::vector<char> record(recLen, '\0');
        auto const recLen16 = static_cast<std::uint16_t>(recLen);
        std::memcpy(record.data() + 16, &recLen16, sizeof(recLen16));
        std::memcpy(record.data() + c_nameOffset, name.c_str(), name.size() + 1);
        return record;
    }

    static std::vector<char> Entries(std::vector<std::string> const &names)
    {
        std::vector<char> bytes;
        for (auto const &name : names)
        {
            auto const record = Entry(name);
            bytes.insert(bytes.end(), record.begin(), record.end());
        }
        return bytes;
    }

    /** Registers open, non-close-on-exec descriptors and queues their names for one directory read. */
    void AddOpenFds(std::vector<int> const &fds)
    {
        std::vector<std::string> names;
        names.reserve(fds.size());
        for (int const fd : fds)
        {
            m_state.flags[fd] = 0;
            names.push_back(std::to_string(fd));
        }
        m_state.reads.emplace_back(Entries(names));
    }

    bool Mark(std::set<int> const &excluded = {})
    {
        return DcgmNs::Utils::MarkOpenFdsCloseOnExecViaProcSelfFd([&excluded](int fd) { return excluded.contains(fd); },
                                                                  FakeProcSelfFdOperations { m_state })
            .has_value();
    }

    bool IsMarked(int fd) const
    {
        return (m_state.flags.at(fd) & FD_CLOEXEC) != 0;
    }

    FakeProcSelfFdState m_state;
};

} // namespace

SCENARIO_METHOD(ProcSelfFdFakeTestFixture, "ProcFdCloseOnExec: enumeration spans multiple directory reads")
{
    GIVEN("descriptors returned across three getdents64 calls")
    {
        AddOpenFds({ 3, 4 });
        AddOpenFds({ 5 });
        AddOpenFds({ 6, 7 });

        WHEN("every descriptor is marked")
        {
            THEN("all of them are close-on-exec and the directory descriptor is closed")
            {
                REQUIRE(Mark());
                for (int const fd : { 3, 4, 5, 6, 7 })
                {
                    CHECK(IsMarked(fd));
                }
                CHECK(m_state.closedFds == std::vector<int> { c_fakeDirFd });
            }
        }
    }
}

SCENARIO_METHOD(ProcSelfFdFakeTestFixture, "ProcFdCloseOnExec: leaves excluded and directory descriptors untouched")
{
    GIVEN("open descriptors that include an excluded one and the directory descriptor")
    {
        AddOpenFds({ 3, 4, c_fakeDirFd });

        WHEN("descriptor 3 is excluded")
        {
            REQUIRE(Mark({ 3 }));

            THEN("only the remaining non-directory descriptor is marked and the others are never queried")
            {
                CHECK_FALSE(IsMarked(3));
                CHECK(IsMarked(4));
                CHECK_FALSE(IsMarked(c_fakeDirFd));
                CHECK(m_state.queriedFds == std::vector<int> { 4 });
            }
        }
    }
}

SCENARIO_METHOD(ProcSelfFdFakeTestFixture, "ProcFdCloseOnExec: skips entries that are not descriptor numbers")
{
    GIVEN("a directory listing with dot entries and an out-of-range number")
    {
        AddOpenFds({ 3 });
        m_state.reads.emplace_back(Entries({ ".", "..", "99999999999", "12abc" }));

        WHEN("descriptors are marked")
        {
            THEN("the listing is handled successfully and only the valid descriptor is queried")
            {
                REQUIRE(Mark());
                CHECK(IsMarked(3));
                CHECK(m_state.queriedFds == std::vector<int> { 3 });
            }
        }
    }
}

SCENARIO_METHOD(ProcSelfFdFakeTestFixture, "ProcFdCloseOnExec: does not rewrite descriptors already close-on-exec")
{
    GIVEN("a descriptor that is already close-on-exec and cannot have its flags set")
    {
        AddOpenFds({ 3 });
        m_state.flags[3] = FD_CLOEXEC;
        m_state.setFdFails.insert(3);

        WHEN("descriptors are marked")
        {
            THEN("enumeration succeeds because no F_SETFD was needed")
            {
                CHECK(Mark());
                CHECK(IsMarked(3));
            }
        }
    }
}

SCENARIO_METHOD(ProcSelfFdFakeTestFixture, "ProcFdCloseOnExec: reports enumeration failures to the caller")
{
    GIVEN("/proc/self/fd cannot be opened")
    {
        m_state.openErrno = ENOENT;

        THEN("it reports failure without closing anything")
        {
            CHECK_FALSE(Mark());
            CHECK(m_state.closedFds.empty());
        }
    }

    GIVEN("getdents64 fails with a non-retryable error")
    {
        AddOpenFds({ 3 });
        m_state.reads.emplace_back(EIO);
        AddOpenFds({ 4 });

        THEN("it reports failure, stops enumerating and closes the directory descriptor")
        {
            CHECK_FALSE(Mark());
            CHECK(IsMarked(3));
            CHECK_FALSE(IsMarked(4));
            CHECK(m_state.closedFds == std::vector<int> { c_fakeDirFd });
        }
    }

    GIVEN("getdents64 fails with EINVAL because the buffer cannot hold a single record")
    {
        m_state.reads.emplace_back(EINVAL);
        AddOpenFds({ 3 });

        THEN("it reports failure so the caller falls back, and does not mark any descriptor")
        {
            CHECK_FALSE(Mark());
            CHECK_FALSE(IsMarked(3));
            CHECK(m_state.queriedFds.empty());
            CHECK(m_state.closedFds == std::vector<int> { c_fakeDirFd });
        }
    }

    GIVEN("getdents64 is interrupted before the first read")
    {
        m_state.reads.emplace_back(EINTR);
        AddOpenFds({ 3 });

        THEN("the read is retried and enumeration succeeds")
        {
            REQUIRE(Mark());
            CHECK(IsMarked(3));
        }
    }
}

SCENARIO_METHOD(ProcSelfFdFakeTestFixture, "ProcFdCloseOnExec: handles per-descriptor fcntl failures")
{
    GIVEN("a descriptor that closed after it was listed")
    {
        AddOpenFds({ 3, 4 });
        m_state.getFdErrno[3] = EBADF;

        THEN("it is skipped and the remaining descriptors are still marked")
        {
            REQUIRE(Mark());
            CHECK(IsMarked(4));
        }
    }

    GIVEN("F_GETFD fails with an error other than EBADF")
    {
        AddOpenFds({ 3, 4 });
        m_state.getFdErrno[3] = EPERM;

        THEN("it reports failure and stops")
        {
            CHECK_FALSE(Mark());
            CHECK_FALSE(IsMarked(4));
        }
    }

    GIVEN("F_SETFD fails")
    {
        AddOpenFds({ 3, 4 });
        m_state.setFdFails.insert(3);

        THEN("it reports failure and stops")
        {
            CHECK_FALSE(Mark());
            CHECK_FALSE(IsMarked(4));
        }
    }
}
