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

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

// Older sysroot headers lack the macro. The number is shared by all architectures that use the unified syscall table
// (x86_64, aarch64).
#ifndef __NR_close_range
#define __NR_close_range 436
#endif

namespace DcgmNs::Utils
{

/**
 * Production facade for process-launch system and library operations. Tests can substitute a fake for
 * non-deterministic OS behavior. Async-signal-safety depends on the individual operation and its arguments.
 */
class Syscalls
{
public:
    /** Invoke close(2). @return Zero on success, or -1 with `errno` set on failure. */
    static int Close(int fd) noexcept
    {
        return ::close(fd);
    }

    /** Apply the raw Linux close_range(2) syscall to a descriptor range.
     *
     * @param[in] first First descriptor in the inclusive range.
     * @param[in] last Last descriptor in the inclusive range.
     * @param[in] flags Linux close_range flags; CLOSE_RANGE_CLOEXEC marks rather than closes descriptors.
     * @pre `first <= last`.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int CloseRange(unsigned int first,
                                                        unsigned int last,
                                                        unsigned int flags) noexcept
    {
        return static_cast<int>(::syscall(__NR_close_range, first, last, flags));
    }

    /** Duplicate a descriptor onto a specific descriptor number.
     *
     * @param[in] oldFd Descriptor to duplicate.
     * @param[in] newFd Destination descriptor number.
     * @return `newFd` on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Dup2(int oldFd, int newFd) noexcept
    {
        return ::dup2(oldFd, newFd);
    }

    /** Return the process environment vector.
     *
     * @return Borrowed NUL-terminated environment vector.
     */
    [[gnu::always_inline]] static inline char **Environment() noexcept
    {
        return ::environ;
    }

    /** Change descriptor permissions.
     *
     * @param[in] fd Descriptor whose permissions are changed.
     * @param[in] mode Requested permissions.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Fchmod(int fd, mode_t mode) noexcept
    {
        return ::fchmod(fd, mode);
    }

    /** Invoke fcntl(2) without an argument.
     *
     * @param[in] fd Target descriptor.
     * @param[in] operation Operation that consumes no third argument.
     * @return The operation result, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Fcntl(int fd, int operation) noexcept
    {
        return ::fcntl(fd, operation);
    }

    /** Invoke fcntl(2) with an integer argument.
     *
     * @param[in] fd Target descriptor.
     * @param[in] operation Operation consuming an integer third argument.
     * @param[in] argument Operation-specific integer argument.
     * @return The operation result, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Fcntl(int fd, int operation, int argument) noexcept
    {
        return ::fcntl(fd, operation, argument);
    }

    /** Execute an already verified descriptor.
     *
     * @param[in] fd Executable descriptor.
     * @param[in] argv NUL-terminated argument vector.
     * @param[in] environment NUL-terminated environment vector.
     * @pre `argv`, its first entry, and `environment` are non-null. The environment may be empty.
     * @return Only on failure, as -1 with `errno` set.
     */
    [[gnu::always_inline]] static inline int Fexecve(int fd, char *const argv[], char *const environment[]) noexcept
    {
        return ::fexecve(fd, argv, environment);
    }

    /** Fork the current process.
     *
     * @return Zero in the child, the child PID in the parent, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline pid_t Fork() noexcept
    {
        return ::fork();
    }
    /** Query descriptor metadata.
     *
     * @param[in] fd Descriptor to inspect.
     * @param[out] metadata Destination for descriptor metadata.
     * @pre `metadata` is non-null.
     * @return Zero on success, or -1 with `errno` set on failure.
     */

    [[gnu::always_inline]] static inline int Fstat(int fd, struct stat *metadata) noexcept
    {
        return ::fstat(fd, metadata);
    }

    /** Invoke getdents64(2). @return Bytes read, 0 at end of directory, or -1 with `errno` set on failure. */
    [[nodiscard]] static long GetDents64(int fd, char *buffer, std::size_t size) noexcept
    {
        return ::syscall(SYS_getdents64, fd, buffer, size);
    }

    /** Return the parent process identifier.
     *
     * @return Current parent process identifier.
     */
    [[gnu::always_inline]] static inline pid_t GetParentProcessId() noexcept
    {
        return ::getppid();
    }

    /** Return the current process identifier.
     *
     * @return Current process identifier.
     */
    [[gnu::always_inline]] static inline pid_t GetProcessId() noexcept
    {
        return ::getpid();
    }

    /** Query a process resource limit.
     *
     * @param[in] resource Resource selector.
     * @param[out] limit Destination for the current and maximum limits.
     * @pre `limit` is non-null.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int GetRlimit(int resource, struct rlimit *limit) noexcept
    {
        return ::getrlimit(resource, limit);
    }

    /** Reposition a descriptor's file offset.
     *
     * @param[in] fd Descriptor to reposition.
     * @param[in] offset Offset interpreted according to `whence`.
     * @param[in] whence Origin accepted by lseek(2).
     * @return Resulting absolute offset, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline off_t Lseek(int fd, off_t offset, int whence) noexcept
    {
        return ::lseek(fd, offset, whence);
    }

    /** Read the monotonic supervision clock.
     *
     * @return Current steady-clock time point.
     */
    [[gnu::always_inline]] static inline std::chrono::steady_clock::time_point Now() noexcept
    {
        return std::chrono::steady_clock::now();
    }

    /** Open a path without a mode argument.
     *
     * @param[in] path Path to open.
     * @param[in] flags Open flags that do not require a creation mode.
     * @pre `path` is non-null and NUL-terminated.
     * @return A file descriptor, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Open(char const *path, int flags) noexcept
    {
        return ::open(path, flags);
    }

    /** Open a path with a creation mode.
     *
     * @param[in] path Path to open.
     * @param[in] flags Open flags including a flag that consumes `mode`.
     * @param[in] mode Permissions requested when a file is created.
     * @pre `path` is non-null and NUL-terminated.
     * @return A file descriptor, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Open(char const *path, int flags, mode_t mode) noexcept
    {
        return ::open(path, flags, mode);
    }

    /** Create a pipe with flags.
     *
     * @param[out] pipe Destination for the read and write descriptors.
     * @param[in] flags Linux pipe2 flags.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Pipe(std::array<int, 2> &pipe, int flags) noexcept
    {
        return ::pipe2(pipe.data(), flags);
    }

    /** Poll file descriptors.
     *
     * @param[in,out] descriptors Poll descriptors and returned event bits.
     * @param[in] count Number of entries in `descriptors`.
     * @param[in] timeoutMilliseconds Maximum wait in milliseconds.
     * @pre `descriptors` names at least `count` entries when `count` is nonzero.
     * @return Ready descriptor count, zero on timeout, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Poll(struct pollfd *descriptors,
                                                  nfds_t count,
                                                  int timeoutMilliseconds) noexcept
    {
        return ::poll(descriptors, count, timeoutMilliseconds);
    }

    /** Read bytes from a descriptor.
     *
     * @param[in] fd Descriptor to read.
     * @param[out] buffer Destination for read bytes.
     * @param[in] size Writable byte count at `buffer`.
     * @pre `buffer` names at least `size` writable bytes when `size` is nonzero.
     * @return Bytes read, zero at EOF, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline ssize_t Read(int fd, void *buffer, std::size_t size) noexcept
    {
        return ::read(fd, buffer, size);
    }

    /** Resolve a canonical path with realpath(3).
     *
     * @param[in] path Path to resolve.
     * @param[out] resolved Optional caller-owned `PATH_MAX` buffer, or null to request allocation.
     * @pre `path` is non-null and NUL-terminated.
     * @return The resolved path, or null with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline char *RealPath(char const *path, char *resolved) noexcept
    {
        return ::realpath(path, resolved);
    }

    /** Configure the Linux parent-death signal.
     *
     * @param[in] signalNumber Signal delivered when the parent terminates.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int SetParentDeathSignal(int signalNumber) noexcept
    {
        return ::prctl(PR_SET_PDEATHSIG, signalNumber);
    }

    /** Create a new process session.
     *
     * @return New session identifier, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline pid_t SetSid() noexcept
    {
        return ::setsid();
    }

    /** Initialize an empty signal set.
     *
     * @param[out] signals Signal set to initialize.
     * @pre `signals` is non-null.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int SigEmptySet(sigset_t *signals) noexcept
    {
        return ::sigemptyset(signals);
    }

    /** Initialize a full signal set.
     *
     * @param[out] signals Signal set to initialize.
     * @pre `signals` is non-null.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int SigFillSet(sigset_t *signals) noexcept
    {
        return ::sigfillset(signals);
    }

    /** Change a signal disposition.
     *
     * @param[in] signalNumber Signal whose disposition is changed.
     * @param[in] action New disposition, or null when only querying.
     * @param[out] oldAction Optional destination for the prior disposition.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int SigAction(int signalNumber,
                                                       struct sigaction const *action,
                                                       struct sigaction *oldAction) noexcept
    {
        return ::sigaction(signalNumber, action, oldAction);
    }

    /** Deliver a signal to a process or process group.
     *
     * @param[in] target Process identifier or negated process-group identifier.
     * @param[in] signalNumber Signal number, or zero for an existence check.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Signal(pid_t target, int signalNumber) noexcept
    {
        return ::kill(target, signalNumber);
    }

    /** Change the calling thread's signal mask.
     *
     * @param[in] operation Mask update operation.
     * @param[in] signals New mask operand, or null when only querying.
     * @param[out] oldSignals Optional destination for the prior mask.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int SigProcMask(int operation,
                                                         sigset_t const *signals,
                                                         sigset_t *oldSignals) noexcept
    {
        return ::sigprocmask(operation, signals, oldSignals);
    }

    /** Move pipe bytes to another descriptor.
     *
     * @param[in] inputFd Source descriptor.
     * @param[in,out] inputOffset Optional source offset.
     * @param[in] outputFd Destination descriptor.
     * @param[in,out] outputOffset Optional destination offset.
     * @param[in] size Maximum bytes to move.
     * @param[in] flags Linux splice flags.
     * @return Bytes moved, zero at EOF, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline ssize_t Splice(int inputFd,
                                                        loff_t *inputOffset,
                                                        int outputFd,
                                                        loff_t *outputOffset,
                                                        std::size_t size,
                                                        unsigned int flags) noexcept
    {
        return ::splice(inputFd, inputOffset, outputFd, outputOffset, size, flags);
    }

    /** Query path metadata.
     *
     * @param[in] path Path to inspect.
     * @param[out] metadata Destination for path metadata.
     * @pre `path` and `metadata` are non-null and `path` is NUL-terminated.
     * @return Zero on success, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline int Stat(char const *path, struct stat *metadata) noexcept
    {
        return ::stat(path, metadata);
    }

    /** Query a process configuration value.
     *
     * @param[in] name Configuration selector.
     * @return Selected value, or -1 when unavailable or on error.
     */
    [[gnu::always_inline]] static inline long Sysconf(int name) noexcept
    {
        return ::sysconf(name);
    }

    /** Change the calling thread signal mask.
     *
     * @param[in] operation Mask update operation.
     * @param[in] signals New mask operand, or null when only querying.
     * @param[out] oldSignals Optional destination for the prior mask.
     * @return Zero on success, or a pthread error number on failure.
     */
    [[gnu::always_inline]] static inline int ThreadSigMask(int operation,
                                                           sigset_t const *signals,
                                                           sigset_t *oldSignals) noexcept
    {
        return ::pthread_sigmask(operation, signals, oldSignals);
    }

    /** Perform a nonblocking child wait.
     *
     * @param[in] pid Child process identifier.
     * @param[out] status Destination for a collected wait status.
     * @pre `status` is non-null.
     * @return The child PID when collected, zero while running, or -1 with `errno` set on failure.
     */
    [[gnu::always_inline]] static inline pid_t WaitNoHang(pid_t pid, int *status) noexcept
    {
        return ::waitpid(pid, status, WNOHANG);
    }
};

/**
 * Mark every open descriptor that is not excluded close-on-exec by enumerating /proc/self/fd.
 *
 * The work is proportional to the number of open descriptors instead of RLIMIT_NOFILE, which can be ~2^31 in
 * containers. Descriptors are marked rather than closed so the directory being iterated is not modified and
 * descriptors that launch machinery still needs remain usable until exec.
 *
 * With the default operations and a nonallocating predicate, its only OS calls are open(2), getdents64(2), fcntl(2)
 * and close(2), and it performs no heap allocation. The process-wide static buffer avoids a large post-fork stack
 * allocation, but makes concurrent or reentrant calls within one process unsafe. The descriptor used to read the
 * directory is never passed to `isExcluded` and is never modified. `errno` is not preserved.
 *
 * @tparam IsExcluded Callable invocable as `bool(int fd)`. It must itself be async-signal-safe.
 * @tparam Operations System-call facade providing `Open`, `GetDents64`, `Fcntl` (with and without an integer argument)
 *         and `Close` with the semantics of Syscalls. Its members must be async-signal-safe.
 * @param[in] isExcluded Returns true for descriptors that must be left untouched.
 * @param[in] operations System-call facade used to enumerate and mark descriptors.
 * @pre Production callers invoke this only in the single-threaded child between fork and exec.
 * @return An empty expected on success, or an unexpected `errno` value if opening /proc/self/fd, enumerating it, or
 *         marking a descriptor fails. The caller decides how to handle the error.
 */
template <typename IsExcluded, typename Operations = Syscalls>
    requires std::predicate<IsExcluded &, int>
[[nodiscard]] std::expected<void, int> MarkOpenFdsCloseOnExecViaProcSelfFd(IsExcluded &&isExcluded,
                                                                           Operations operations = {})
{
    int const dirFd = operations.Open("/proc/self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirFd < 0)
    {
        return std::unexpected(errno);
    }

    auto result = [dirFd, &isExcluded, &operations] -> std::expected<void, int> {
        static constinit std::array<char, 5120> buffer {};

        while (true)
        {
            auto const bytesRead = operations.GetDents64(dirFd, buffer.data(), buffer.size());

            if (bytesRead == 0)
            {
                return {};
            }

            if (bytesRead < 0)
            {
                if (errno == EINTR)
                {
                    continue;
                }
                return std::unexpected(errno);
            }

            char const *const begin = buffer.begin();

            for (auto it = begin; it - begin < bytesRead;)
            {
                // Layout of struct linux_dirent64, which is the same on every architecture:
                struct linux_dirent64_header
                {
                    std::uint64_t d_ino;     /* 64-bit inode number */
                    std::int64_t d_off;      /* Not an offset; see getdents() */
                    unsigned short d_reclen; /* Size of this dirent */
                    unsigned char d_type;    /* File type */
                    char d_first_byte[1];
                };

                static constexpr std::size_t c_recLenOffset = offsetof(struct linux_dirent64_header, d_reclen);
                static constexpr std::size_t c_nameOffset   = offsetof(struct linux_dirent64_header, d_first_byte);

                unsigned short recordLength;
                std::memcpy(&recordLength, it + c_recLenOffset, sizeof(recordLength));

                assert((recordLength > c_nameOffset)
                       && "Directory entry record length field is less than minimum size");
                assert((recordLength <= (buffer.end() - it)) && "Directory entry extends beyond buffer");

                char const *name = it + c_nameOffset;

                it += recordLength;

                char const *const nameEnd = std::find(name, it, '\0');
                assert(nameEnd != it);

                // Dead write. Workaround for faulty GCC maybe-unitialized diagnostic
                int fd                             = 0;
                auto const [parsedEnd, parseError] = std::from_chars(name, nameEnd, fd);

                if (parseError != std::errc {} || parsedEnd != nameEnd || fd == dirFd || isExcluded(fd))
                {
                    continue;
                }

                auto const flags = operations.Fcntl(fd, F_GETFD);
                if (flags < 0)
                {
                    if (errno == EBADF)
                    {
                        continue;
                    }

                    return std::unexpected(errno);
                }

                if ((flags & FD_CLOEXEC) == 0)
                {
                    if (operations.Fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == 0)
                    {
                        continue;
                    }

                    assert(errno != EBADF);
                    return std::unexpected(errno);
                }
            }
        }

        std::unreachable();
    }();

    operations.Close(dirFd);
    return result;
}

} // namespace DcgmNs::Utils
