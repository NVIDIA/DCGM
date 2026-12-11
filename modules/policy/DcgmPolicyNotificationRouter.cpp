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

#include "DcgmPolicyNotificationRouter.h"
#include "DcgmPolicyUtils.h"

#include <TimeLib.hpp>

#include <DcgmLogging.h>
#include <DcgmProtocol.h>
#include <DcgmUtilities.h>
#include <dcgm_fields.h>
#include <dcgm_structs.h>

#include <json/json.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <fmt/format.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace
{

constexpr std::string_view VIOLATION_FILE_PATH_ENV        = "DCGM_POLICY_VIOLATION_FILE_PATH";
constexpr std::string_view VIOLATION_FILE_MAX_BYTES_ENV   = "DCGM_POLICY_VIOLATION_FILE_MAX_BYTES";
constexpr std::string_view VIOLATION_FILE_MAX_BACKUPS_ENV = "DCGM_POLICY_VIOLATION_FILE_MAX_BACKUPS";

constexpr std::string_view DEFAULT_VIOLATION_FILE_PATH    = "/var/log/nvidia-dcgm/policy-violations.jsonl";
constexpr std::size_t DEFAULT_VIOLATION_FILE_MAX_BYTES    = 10UL * 1024 * 1024;
constexpr unsigned int DEFAULT_VIOLATION_FILE_MAX_BACKUPS = 5;
constexpr mode_t VIOLATION_FILE_PERMISSIONS               = 0600;

std::optional<unsigned long long> ReadUnsignedEnv(std::string_view name)
{
    char const *value = getenv(name.data());
    if (value == nullptr || value[0] == '\0')
    {
        return std::nullopt;
    }

    // strtoull accepts a leading '-' and wraps to ULLONG_MAX; reject signed / empty junk up front.
    if (value[0] == '-' || value[0] == '+')
    {
        log_warning("Ignoring non-unsigned environment variable {}: {}", name, value);
        return std::nullopt;
    }

    char *end            = nullptr;
    errno                = 0;
    unsigned long long n = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || errno == ERANGE)
    {
        log_warning("Ignoring malformed environment variable {}: {}", name, value);
        return std::nullopt;
    }

    return n;
}

/**
 * Pick environment, then YAML, then the built-in default for one FILE-channel setting.
 */
template <typename T>
T ResolveSetting(std::optional<T> const &fromEnv, std::optional<T> const &fromYaml, T const &fallback)
{
    if (fromEnv.has_value())
    {
        return *fromEnv;
    }
    if (fromYaml.has_value())
    {
        return *fromYaml;
    }
    return fallback;
}

std::filesystem::path BackupPath(std::filesystem::path const &activePath, unsigned int index)
{
    return std::filesystem::path(fmt::format("{}.{}", activePath.native(), index));
}

} // namespace

/*****************************************************************************/
DcgmPolicyNotificationRouter::DcgmPolicyNotificationRouter(dcgmCoreCallbacks_t coreCallbacks)
    : m_coreProxy(coreCallbacks)
{
    m_recentViolations.buffer.set_capacity(1000);
    log_debug("DcgmPolicyNotificationRouter initialized with circular buffer capacity 1000");
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyNotificationRouter::RouteViolation(dcgm_policy_violation_t const &violation)
{
    bool const hasConsole  = (violation.channelMask & DCGM_POLICY_CHANNEL_CONSOLE) != 0;
    bool const hasFile     = (violation.channelMask & DCGM_POLICY_CHANNEL_FILE) != 0;
    bool const hasCallback = (violation.channelMask & DCGM_POLICY_CHANNEL_CALLBACK) != 0;

    // Recent violations feed dcgmPolicyGetViolations / dcgmi watch, regardless of configured delivery channels.
    m_recentViolations.buffer.push_back(violation); // capacity fixed at construction; never allocates
    log_debug("Added violation to recent buffer: fieldId {} entity {}:{}",
              violation.fieldId,
              violation.entity.entityGroupId,
              violation.entity.entityId);

    // CONSOLE channel
    if (hasConsole)
    {
        log_debug("Console channel requested for fieldId {} entity {}:{}",
                  violation.fieldId,
                  violation.entity.entityGroupId,
                  violation.entity.entityId);
    }

    // FILE channel
    if (hasFile)
    {
        if (!HasFileChannel())
        {
            log_warning(
                "DCGM_POLICY_CHANNEL_FILE requested for fieldId {} but FILE channel is not enabled — violation dropped",
                violation.fieldId);
        }
        else
        {
            Json::Value entry;
            entry["timestamp"]     = static_cast<Json::Int64>(violation.timestamp);
            entry["timestampIso"]  = DcgmNs::Timelib::FormatTimestampIso(violation.timestamp);
            entry["entityGroupId"] = static_cast<Json::UInt>(violation.entity.entityGroupId);
            entry["entityId"]      = static_cast<Json::UInt>(violation.entity.entityId);
            entry["fieldId"]       = static_cast<Json::UInt>(violation.fieldId);
            entry["fieldName"]     = violation.fieldName;
            entry["policyName"]    = violation.policyName;
            entry["currentValue"]  = violation.currentValue;
            entry["threshold"]     = violation.thresholdValue;
            auto operatorStr       = DcgmPolicyUtils::OperatorToString(violation.policyOperator);
            entry["operator"]      = operatorStr.has_value() ? std::string(*operatorStr) : [&] {
                log_warning("Unknown policy operator {} for fieldId {} — writing raw value to log",
                            static_cast<int>(violation.policyOperator),
                            violation.fieldId);
                return fmt::format("UNKNOWN({})", static_cast<int>(violation.policyOperator));
            }();
            entry["status"]        = "VIOLATION";

            Json::StreamWriterBuilder writerBuilder;
            writerBuilder["indentation"] = "";
            std::string const line       = Json::writeString(writerBuilder, entry);

            if (auto const ret = AppendViolationLine(line); ret != DCGM_ST_OK)
            {
                log_error("Failed to append violation to file for fieldId {}: {}", violation.fieldId, ret);
            }
            else
            {
                log_debug("Logged violation to file: fieldId {} entity {}:{}",
                          violation.fieldId,
                          violation.entity.entityGroupId,
                          violation.entity.entityId);
            }
        }
    }

    // CALLBACK channel
    if (hasCallback)
    {
        dcgm_msg_policy_notify_t notify {};
        bool legacyNotifyBuilt = false;
        dcgm_msg_policy_violation_t fieldNotify { violation };

        std::list<DcgmPolicyCallbackInfo> evicted;
        std::map<dcgm_connection_id_t, std::list<DcgmPolicyCallbackInfo>> emptyConnections;
        auto it = m_callbacks.begin();
        while (it != m_callbacks.end())
        {
            auto &[connectionId, infos] = *it;
            auto iter                   = infos.begin();
            while (iter != infos.end())
            {
                auto &callbackInfo = *iter;
                if (callbackInfo.pendingDeregistration.load())
                {
                    evicted.splice(evicted.end(), infos, iter++);
                    continue;
                }
                if ((callbackInfo.fieldIdFilter != 0 && callbackInfo.fieldIdFilter != violation.fieldId)
                    || (callbackInfo.policyIdFilter != 0 && callbackInfo.policyIdFilter != violation.policyId))
                {
                    ++iter;
                    continue;
                }

                if (callbackInfo.payloadKind == DcgmPolicyCallbackPayload::Legacy && !legacyNotifyBuilt)
                {
                    legacyNotifyBuilt = BuildPolicyNotifyMessage(violation, notify);
                }

                if (callbackInfo.payloadKind == DcgmPolicyCallbackPayload::Legacy && !legacyNotifyBuilt)
                {
                    ++iter;
                    continue;
                }

                auto const msgType     = callbackInfo.payloadKind == DcgmPolicyCallbackPayload::Legacy
                                             ? DCGM_MSG_POLICY_NOTIFY
                                             : DCGM_MSG_POLICY_VIOLATION;
                auto *payload          = callbackInfo.payloadKind == DcgmPolicyCallbackPayload::Legacy
                                             ? static_cast<void *>(&notify)
                                             : static_cast<void *>(&fieldNotify);
                auto const payloadSize = callbackInfo.payloadKind == DcgmPolicyCallbackPayload::Legacy
                                             ? sizeof(notify)
                                             : sizeof(fieldNotify);

                log_debug(
                    "Sending callback notification to connectionId {} requestId {} for fieldId {} entity {}:{} msgType {}",
                    connectionId,
                    callbackInfo.requestId,
                    violation.fieldId,
                    violation.entity.entityGroupId,
                    violation.entity.entityId,
                    msgType);

                m_coreProxy.SendRawMessageToClient(
                    connectionId, msgType, callbackInfo.requestId, payload, payloadSize, DCGM_ST_OK);

                ++iter;
            }

            // Extract empty nodes into throwaway map — O(log n) tree relink, no allocation
            if (infos.empty())
            {
                emptyConnections.insert(m_callbacks.extract(it++));
            }
            else
            {
                ++it;
            }
        }
        // emptyConnections destructs here — list nodes freed outside the loop
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
bool DcgmPolicyNotificationRouter::BuildPolicyNotifyMessage(dcgm_policy_violation_t const &violation,
                                                            dcgm_msg_policy_notify_t &message)
{
    if (violation.entity.entityGroupId != DCGM_FE_GPU)
    {
        return false;
    }

    dcgmPolicyCallbackResponse_t &response = message.response;

    if (violation.entity.entityGroupId != DCGM_FE_GPU)
    {
        return false;
    }

    response.version = dcgmPolicyCallbackResponse_version;
    response.gpuId   = static_cast<unsigned int>(violation.entity.entityId);

    switch (violation.fieldId)
    {
        case DCGM_FI_DEV_GPU_TEMP_CELSIUS:
            response.condition                    = DCGM_POLICY_COND_THERMAL;
            response.val.thermal.timestamp        = violation.timestamp;
            response.val.thermal.thermalViolation = static_cast<unsigned int>(violation.currentValue);
            break;

        case DCGM_FI_DEV_BOARD_POWER_WATTS:
            response.condition                = DCGM_POLICY_COND_POWER;
            response.val.power.timestamp      = violation.timestamp;
            response.val.power.powerViolation = static_cast<unsigned int>(violation.currentValue);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_DEV:
        case DCGM_FI_DEV_ECC_DBE_VOL_TOTAL:
        case DCGM_FI_DEV_ECC_DBE_AGG_DEV:
        case DCGM_FI_DEV_ECC_DBE_AGG_TOTAL:
            response.condition         = DCGM_POLICY_COND_DBE;
            response.val.dbe.timestamp = violation.timestamp;
            response.val.dbe.location  = dcgmPolicyConditionDbe_t::DEVICE;
            response.val.dbe.numerrors = static_cast<unsigned int>(violation.currentValue);
            break;

        case DCGM_FI_DEV_PCIE_REPLAY_TOTAL:
            response.condition         = DCGM_POLICY_COND_PCI;
            response.val.pci.timestamp = violation.timestamp;
            response.val.pci.counter   = static_cast<unsigned int>(violation.currentValue);
            break;

        case DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL:
        case DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL:
        case DCGM_FI_DEV_PAGE_RETIRED_PENDING:
            response.condition         = DCGM_POLICY_COND_MAX_PAGES_RETIRED;
            response.val.mpr.timestamp = violation.timestamp;
            if (violation.fieldId == DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL)
            {
                response.val.mpr.sbepages = static_cast<unsigned int>(violation.currentValue);
                response.val.mpr.dbepages = 0;
            }
            else if (violation.fieldId == DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL)
            {
                response.val.mpr.sbepages = 0;
                response.val.mpr.dbepages = static_cast<unsigned int>(violation.currentValue);
            }
            else
            {
                // DCGM_FI_DEV_PAGE_RETIRED_PENDING provides only a total; split evenly (odd remainder -> sbe).
                // TODO(dcgm-docs): note this approximation in the policy API reference.
                auto const total          = static_cast<unsigned int>(violation.currentValue);
                response.val.mpr.sbepages = (total + 1) / 2; // ceiling half
                response.val.mpr.dbepages = total / 2;       // floor half
            }
            break;

        case DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL:
        case DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL:
        case DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL:
        case DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL:
            response.condition            = DCGM_POLICY_COND_NVLINK;
            response.val.nvlink.timestamp = violation.timestamp;
            response.val.nvlink.fieldId   = static_cast<unsigned short>(violation.fieldId);
            response.val.nvlink.counter   = static_cast<unsigned int>(violation.currentValue);
            break;

        case DCGM_FI_DEV_XID_ERROR:
            response.condition         = DCGM_POLICY_COND_XID;
            response.val.xid.timestamp = violation.timestamp;
            response.val.xid.errnum    = static_cast<unsigned int>(violation.currentValue);
            break;

        default:
            log_warning("No legacy condition mapping for fieldId {} - dropping notification", violation.fieldId);
            return false;
    }

    return true;
}

/*****************************************************************************/
std::expected<DcgmPolicyCallbackRAII, dcgmReturn_t> DcgmPolicyNotificationRouter::RegisterCallback(
    dcgm_connection_id_t connectionId,
    dcgm_request_id_t requestId)
{
    return RegisterCallbackImpl(connectionId, requestId, 0, 0, DcgmPolicyCallbackPayload::Legacy);
}

/*****************************************************************************/
std::expected<DcgmPolicyCallbackRAII, dcgmReturn_t> DcgmPolicyNotificationRouter::RegisterViolationCallback(
    dcgm_connection_id_t connectionId,
    dcgm_request_id_t requestId,
    unsigned short fieldId,
    uint64_t policyId)
{
    return RegisterCallbackImpl(connectionId, requestId, fieldId, policyId, DcgmPolicyCallbackPayload::FieldViolation);
}

/*****************************************************************************/
std::expected<DcgmPolicyCallbackRAII, dcgmReturn_t> DcgmPolicyNotificationRouter::RegisterCallbackImpl(
    dcgm_connection_id_t connectionId,
    dcgm_request_id_t requestId,
    unsigned short fieldId,
    uint64_t policyId,
    DcgmPolicyCallbackPayload payloadKind)
{
    // emplace_back instead of push_back — DcgmPolicyCallbackInfo is not movable (contains std::atomic).
    auto &callbackInfo = m_callbacks[connectionId].emplace_back(requestId, fieldId, policyId, payloadKind);

    log_debug("Registered callback for connectionId {} requestId {} fieldId {} policyId {} payloadKind {}",
              connectionId,
              requestId,
              fieldId,
              policyId,
              static_cast<int>(payloadKind));
    return std::expected<DcgmPolicyCallbackRAII, dcgmReturn_t>(std::in_place, callbackInfo);
}

/*****************************************************************************/
std::vector<dcgm_policy_violation_t> DcgmPolicyNotificationRouter::GetRecentViolations(
    std::chrono::steady_clock::time_point since) const
{
    std::vector<dcgm_policy_violation_t> out;
    out.reserve(m_recentViolations.buffer.capacity());
    (void)GetRecentViolations(std::back_inserter(out), since);
    return out;
}

/*****************************************************************************/
std::vector<dcgm_policy_violation_t> DcgmPolicyNotificationRouter::GetRecentViolations(size_t maxCount) const
{
    std::vector<dcgm_policy_violation_t> out;
    out.reserve(std::min(maxCount, m_recentViolations.buffer.capacity()));
    (void)GetRecentViolations(std::back_inserter(out), maxCount);
    return out;
}

/*****************************************************************************/
/* FILE channel                                                              */
/*****************************************************************************/

DcgmPolicyViolationFileConfig DcgmPolicyResolveViolationFileConfig(std::optional<std::filesystem::path> const &yamlPath,
                                                                   std::optional<std::size_t> const &yamlMaxBytes,
                                                                   std::optional<unsigned int> const &yamlMaxBackups)
{
    DcgmPolicyViolationFileConfig config;

    std::optional<std::filesystem::path> envPath;
    if (char const *raw = getenv(VIOLATION_FILE_PATH_ENV.data()); raw != nullptr && raw[0] != '\0')
    {
        envPath = std::filesystem::path(raw);
    }

    config.path = ResolveSetting(envPath, yamlPath, std::filesystem::path(DEFAULT_VIOLATION_FILE_PATH));

    std::optional<std::size_t> envMaxBytes;
    if (auto const parsed = ReadUnsignedEnv(VIOLATION_FILE_MAX_BYTES_ENV); parsed.has_value())
    {
        envMaxBytes = static_cast<std::size_t>(*parsed);
    }
    config.maxBytes = ResolveSetting(envMaxBytes, yamlMaxBytes, DEFAULT_VIOLATION_FILE_MAX_BYTES);

    std::optional<unsigned int> envMaxBackups;
    if (auto const parsed = ReadUnsignedEnv(VIOLATION_FILE_MAX_BACKUPS_ENV); parsed.has_value())
    {
        envMaxBackups = static_cast<unsigned int>(
            std::min<unsigned long long>(*parsed, DcgmPolicyUtils::VIOLATION_FILE_MAX_BACKUPS_LIMIT));
    }
    config.maxBackups = ResolveSetting(envMaxBackups, yamlMaxBackups, DEFAULT_VIOLATION_FILE_MAX_BACKUPS);

    // Any env/YAML override means the operator configured the FILE channel; do not soft-skip on a
    // missing default parent directory just because the path itself was left at the built-in default.
    config.pathIsExplicit = envPath.has_value() || yamlPath.has_value() || envMaxBytes.has_value()
                            || yamlMaxBytes.has_value() || envMaxBackups.has_value() || yamlMaxBackups.has_value();

    return config;
}

/*****************************************************************************/
DcgmPolicyNotificationRouter::~DcgmPolicyNotificationRouter()
{
    CloseViolationFile();
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyNotificationRouter::EnableFileChannel(std::filesystem::path path,
                                                             std::size_t maxBytes,
                                                             unsigned int maxBackups)
{
    // Disable before enabling
    DisableFileChannel();

    m_filePath       = std::move(path);
    m_fileMaxBytes   = maxBytes == 0 ? DEFAULT_VIOLATION_FILE_MAX_BYTES : maxBytes;
    m_fileMaxBackups = std::min(maxBackups, DcgmPolicyUtils::VIOLATION_FILE_MAX_BACKUPS_LIMIT);

    // Clamp maxBackups to the supported limit
    if (maxBackups > DcgmPolicyUtils::VIOLATION_FILE_MAX_BACKUPS_LIMIT)
    {
        log_warning("Violation file maxBackups {} exceeds the supported limit; clamping to {}",
                    maxBackups,
                    DcgmPolicyUtils::VIOLATION_FILE_MAX_BACKUPS_LIMIT);
    }

    if (auto const ret = OpenViolationFile(); ret != DCGM_ST_OK)
    {
        DisableFileChannel();
        return ret;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
void DcgmPolicyNotificationRouter::DisableFileChannel()
{
    CloseViolationFile();
    m_filePath.clear();
    m_fileMaxBytes    = 0;
    m_fileMaxBackups  = 0;
    m_fileCurrentSize = 0;
}

/*****************************************************************************/
bool DcgmPolicyNotificationRouter::HasFileChannel() const
{
    return m_fileFd >= 0;
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyNotificationRouter::OpenViolationFile()
{
    int const fd = open(m_filePath.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, VIOLATION_FILE_PERMISSIONS);
    if (fd < 0)
    {
        log_error("Failed to open violation file {} (errno: {})", m_filePath.native(), errno);
        return DCGM_ST_FILE_IO_ERROR;
    }

    // Seed size from the existing file so a restart/reopen does not reset the rotation budget.
    // Also reject FIFOs / devices / sockets that O_NOFOLLOW alone does not exclude.
    struct stat st {};
    if (fstat(fd, &st) != 0)
    {
        log_error("Failed to stat violation file {} (errno: {})", m_filePath.native(), errno);
        close(fd);
        return DCGM_ST_FILE_IO_ERROR;
    }
    if (!S_ISREG(st.st_mode))
    {
        log_error("Violation file {} is not a regular file", m_filePath.native());
        close(fd);
        return DCGM_ST_FILE_IO_ERROR;
    }

    m_fileFd          = fd;
    m_fileCurrentSize = static_cast<std::size_t>(st.st_size);
    return DCGM_ST_OK;
}

/*****************************************************************************/
void DcgmPolicyNotificationRouter::CloseViolationFile()
{
    if (m_fileFd >= 0)
    {
        close(m_fileFd);
        m_fileFd = -1;
    }
}

/*****************************************************************************/
bool DcgmPolicyNotificationRouter::WriteViolationBytes(char const *data, std::size_t count)
{
    if (m_fileFd < 0)
    {
        return false;
    }

    if (int const err = DcgmNs::Utils::WriteAll(m_fileFd, data, count); err != 0)
    {
        log_error("Failed to write violation file {} (errno: {})", m_filePath.native(), err);
        // Leave the FILE channel closed so later violations hit the disabled-channel drop path
        // instead of retrying WriteAll and logging on every violation until the fault clears.
        CloseViolationFile();
        return false;
    }

    m_fileCurrentSize += count;
    return true;
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyNotificationRouter::AppendViolationLine(std::string_view line)
{
    if (m_fileFd < 0)
    {
        return DCGM_ST_FILE_IO_ERROR;
    }

    // One WriteAll for the record + newline avoids a second syscall per violation.
    std::string record;
    record.reserve(line.size() + 1);
    record.assign(line);
    record.push_back('\n');

    if (!WriteViolationBytes(record.data(), record.size()))
    {
        return DCGM_ST_FILE_IO_ERROR;
    }

    if (m_fileCurrentSize >= m_fileMaxBytes)
    {
        return RotateViolationFile();
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyNotificationRouter::RotateViolationFile()
{
    std::error_code ec;

    CloseViolationFile();

    if (m_fileMaxBackups == 0)
    {
        std::filesystem::remove(m_filePath, ec);
        if (ec)
        {
            // Leave the FILE channel closed. Reopening the still-present over-limit file would
            // reset nothing useful and cause every later append to retry rotation forever.
            log_error("Failed to remove violation file {}: {}", m_filePath.native(), ec.message());
            return DCGM_ST_FILE_IO_ERROR;
        }
    }
    else
    {
        std::filesystem::remove(BackupPath(m_filePath, m_fileMaxBackups), ec);

        for (unsigned int index = m_fileMaxBackups - 1; index >= 1; --index)
        {
            auto const from = BackupPath(m_filePath, index);
            auto const to   = BackupPath(m_filePath, index + 1);

            bool const fromExists = std::filesystem::exists(from, ec);
            if (ec)
            {
                // Treat OS errors separately from "absent". Continuing would let a later
                // predecessor rename overwrite an unshifted backup.
                log_error("Failed to check backup {}: {}", from.native(), ec.message());
                return DCGM_ST_FILE_IO_ERROR;
            }
            if (!fromExists)
            {
                continue;
            }

            std::filesystem::rename(from, to, ec);
            if (ec)
            {
                // Stop the shift chain. Continuing would rename index-1 onto this slot and
                // destroy the backup that failed to move.
                log_error("Failed to rotate {} to {}: {}", from.native(), to.native(), ec.message());
                return DCGM_ST_FILE_IO_ERROR;
            }
        }

        auto const firstBackup = BackupPath(m_filePath, 1);
        std::filesystem::rename(m_filePath, firstBackup, ec);
        if (ec)
        {
            // Leave the FILE channel closed. Reopening the original over-limit file would make
            // every subsequent AppendViolationLine re-enter rotation and log this error forever.
            log_error("Failed to rotate violation file {} to {}: {}",
                      m_filePath.native(),
                      firstBackup.native(),
                      ec.message());
            return DCGM_ST_FILE_IO_ERROR;
        }
    }

    m_fileCurrentSize = 0;

    if (auto const ret = OpenViolationFile(); ret != DCGM_ST_OK)
    {
        log_error("Failed to reopen violation file after rotation: {}", m_filePath.native());
        return ret;
    }

    log_debug("Rotated policy violation file {}", m_filePath.native());
    return DCGM_ST_OK;
}
