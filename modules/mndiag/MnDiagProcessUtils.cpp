/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "MnDiagProcessUtils.h"

#include <DcgmStringHelpers.h>
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <tclap/ArgException.h>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace DcgmNs::Common::ProcessUtils
{
std::vector<std::pair<pid_t, std::string>> GetMpiProcessInfo(CommandExecutor *executor)
{
    std::vector<std::pair<pid_t, std::string>> processInfo;

    // Runtime dependency injection for testing
    SystemCommandExecutor defaultExecutor;
    if (!executor)
    {
        executor = &defaultExecutor;
    }

    std::string cmd = "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader,nounits";
    // Example output:
    // 3505755, /usr/libexec/datacenter-gpu-manager-4/plugins/cuda12/mnubergemm

    log_debug("Searching for MPI processes running on GPUs using command: {}", cmd);

    try
    {
        std::string output = executor->ExecuteCommand(cmd);
        std::istringstream processOutput(output);

        std::string line;
        while (std::getline(processOutput, line))
        {
            std::vector<std::string> tokens;
            dcgmTokenizeString(line, ",", tokens);
            if (tokens.size() == 2)
            {
                pid_t pid               = std::stoi(tokens[0]);
                std::string processName = tokens[1];
                processName.erase(0, processName.find_first_not_of(" \t"));
                processName.erase(processName.find_last_not_of(" \t") + 1);
                log_debug("Found process with PID: {}, name: {}", pid, processName);
                processInfo.emplace_back(pid, processName);
            }
            else
            {
                log_error("Invalid line in nvidia-smi output: {}", line);
            }
        }
    }
    catch (std::exception const &e)
    {
        log_error("Failed to execute command: {}", e.what());
        return {};
    }

    log_debug("Found {} MPI processes running on GPUs", processInfo.size());
    return processInfo;
}

std::vector<pid_t> FindSshZombieProcesses(std::filesystem::path const &procPath)
{
    std::vector<pid_t> sshZombies;

    try
    {
        pid_t ourPid = getpid();

        for (auto const &entry : std::filesystem::directory_iterator(procPath))
        {
            if (!entry.is_directory())
                continue;

            std::string pidStr = entry.path().filename().string();
            if (!std::all_of(pidStr.begin(), pidStr.end(), ::isdigit))
                continue;

            pid_t pid = std::stoi(pidStr);
            if (pid <= 1)
                continue;

            std::string statPath = entry.path() / "stat";
            std::ifstream statFile(statPath);
            if (!statFile.is_open())
                continue;

            std::string line;
            if (!std::getline(statFile, line))
                continue;

            std::istringstream iss(line);
            std::string pidField, comm, state, ppidField;

            if (!(iss >> pidField >> comm >> state >> ppidField))
                continue;

            if (state != "Z")
                continue;

            pid_t ppid = std::stoi(ppidField);
            if (ppid != ourPid)
                continue;

            if (comm.contains("ssh"))
            {
                log_debug("Found SSH zombie process: PID {} ({})", pid, comm);
                sshZombies.push_back(pid);
            }
        }
    }
    catch (const std::exception &e)
    {
        log_warning("Error scanning for SSH zombie processes: {}", e.what());
    }

    return sshZombies;
}

void ReapOrphanedSshProcesses(std::filesystem::path const &procPath)
{
    log_debug("Checking for orphaned SSH processes...");

    std::vector<pid_t> sshZombies = FindSshZombieProcesses(procPath);

    if (sshZombies.empty())
    {
        log_debug("No SSH zombie processes found");
        return;
    }

    log_debug("Found {} potential SSH zombie processes", sshZombies.size());

    int status;
    int reaped = 0;

    for (pid_t pid : sshZombies)
    {
        pid_t result = waitpid(pid, &status, WNOHANG);
        if (result == pid)
        {
            reaped++;
            if (WIFEXITED(status))
            {
                log_debug("Reaped SSH zombie process PID {} (exit code: {})", pid, WEXITSTATUS(status));
            }
            else if (WIFSIGNALED(status))
            {
                log_debug("Reaped SSH zombie process PID {} (killed by signal: {})", pid, WTERMSIG(status));
            }
            else
            {
                log_debug("Reaped SSH zombie process PID {} (unknown exit reason)", pid);
            }
        }
        else if (result == 0)
        {
            log_debug("SSH process PID {} is still running (not a zombie)", pid);
        }
        else if (result == -1)
        {
            if (errno == ECHILD)
            {
                log_debug("SSH process PID {} already reaped by another process", pid);
            }
            else
            {
                log_warning("Error trying to reap SSH process PID {}: {} ({})", pid, strerror(errno), errno);
            }
        }
    }

    if (reaped > 0)
    {
        log_info("Successfully reaped {} orphaned SSH processes", reaped);
    }
    else
    {
        log_debug("No SSH zombie processes were reaped");
    }
}

} // namespace DcgmNs::Common::ProcessUtils
