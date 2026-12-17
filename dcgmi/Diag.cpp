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
/*
 * Diag.cpp
 *
 *  Created on: Oct 13, 2015
 *      Author: chris
 */

#include "Diag.h"

#include "NvcmTCLAP.h"
#include "dcgmi_common.h"

#include <DcgmBuildInfo.hpp>
#include <DcgmDiagCommon.h>
#include <DcgmDiagRuntimeInfo.hpp>
#include <DcgmError.h>
#include <DcgmGroupEntityPairHelpers.h>
#include <DcgmOps.h>
#include <DcgmStringHelpers.h>
#include <EntityListHelpers.h>
#include <NvvsJsonStrings.h>
#include <PluginStrings.h>
#include <dcgm_agent.h>
#include <dcgm_errors.h>
#include <dcgm_fields.h>
#include <dcgm_structs.h>
#include <dcgm_structs_internal.h>
#include <dcgm_test_apis.h>

#include <fmt/ranges.h>

#include <chrono>
#include <condition_variable>
#include <ctype.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <optional>
#include <ranges>
#include <signal.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stdlib.h>
#include <string.h>
#include <string_view>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

/* Process Info */
char DIAG_HEADER[] = "+---------------------------+------------------------------------------------+\n"
                     "| Diagnostic                | Result                                         |\n"
                     "+===========================+================================================+\n";

char DIAG_DATA[] = "| <DATA_NAME              > | <DATA_INFO                                   > |\n";

const char DIAG_INFO[] = "|-----  Metadata  ----------+------------------------------------------------|\n";

char DIAG_FOOTER[] = "+---------------------------+------------------------------------------------+\n";

char DIAG_DEPLOYMENT[] = "|-----  Deployment  --------+------------------------------------------------|\n";

char DIAG_HARDWARE[] = "+-----  Hardware  ----------+------------------------------------------------+\n";

char DIAG_INTEGRATION[] = "+-----  Integration  -------+------------------------------------------------+\n";

char DIAG_STRESS[] = "+-----  Stress  ------------+------------------------------------------------+\n";

#define DATA_NAME_TAG "<DATA_NAME"
#define DATA_INFO_TAG "<DATA_INFO"
// The amount of space for information
#define DATA_INFO_TAG_LEN 45

std::ifstream::pos_type filesize(const std::string &filename)
{
    std::ifstream in(filename.c_str(), std::ifstream::ate | std::ifstream::binary);
    return in.tellg();
}

/*******************************************************************************/
/* Variables for terminating a running diag on a SIGINT and other signals */
// To avoid conflicting with STL reserved namespace, variables are prefixed with diag_
static std::atomic<bool> g_signalExit = false;
static std::atomic<bool> diag_stopDiagOnSignal
    = false; // Whether we should attempt to stop a running diag on recieving a signal
static bool diag_installed_sig_handlers = false; // Whether sig handlers have been installed

namespace
{
/* Sig handler methods */
void handle_signal_during_diag(int /* signum */)
{
    if (diag_stopDiagOnSignal)
    {
        g_signalExit = true;
    }
}

struct DiagTestVersion
{
    std::optional<std::string> version;
    std::optional<std::string> eudPackageVersion;
};

std::optional<Json::Value> ParseNicEudAuxJson(dcgmDiagTestAuxData_v1 const &auxData)
{
    if (auxData.version != dcgmDiagTestAuxData_version)
    {
        return std::nullopt;
    }

    // Reject both empty and non-null terminated aux data.
    auto const dataEnd = std::find(std::begin(auxData.data), std::end(auxData.data), '\0');
    if (dataEnd == std::begin(auxData.data) || dataEnd == std::end(auxData.data))
    {
        return std::nullopt;
    }

    Json::CharReaderBuilder builder;
    builder["collectComments"]     = false;
    builder["allowComments"]       = false;
    builder["allowTrailingCommas"] = false;
    builder["allowSingleQuotes"]   = false;
    builder["failIfExtra"]         = true;
    builder["rejectDupKeys"]       = true;
    builder["allowSpecialFloats"]  = false;
    builder["skipBom"]             = false;

    Json::Value json;
    Json::String errors;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());

    if (!reader || !reader->parse(std::begin(auxData.data), dataEnd, &json, &errors) || !json.isObject())
    {
        log_error("Failed to parse NIC EUD aux data: {}.", errors);
        return std::nullopt;
    }

    return json;
}

/** One validated NIC EUD auxiliary device entry for CLI and JSON display. */
struct NicEudDisplayDevice
{
    std::vector<std::string> pciBusIds; //!< Trimmed PCI BDF aliases from aux `PciBusIds`.
    std::string deviceType;             //!< Device type reported by NIC EUD.
    dcgmDiagResult_t result;            //!< Device outcome mapped from aux `result`.
    struct Error
    {
        unsigned int code;   //!< DCGM error code reported by NIC EUD.
        std::string message; //!< Error message associated with the code.
    };
    std::vector<Error> errors;     //!< Errors associated with this logical device.
    std::vector<std::string> info; //!< Informational messages associated with this logical device.
};

/** Parsed NIC EUD auxiliary-data controls and logical devices for CLI and JSON display. */
struct NicEudDisplayInfo
{
    bool deviceResultsTruncated;
    std::vector<NicEudDisplayDevice> devices;
};

std::string NicEudDeviceTypeForDisplay(std::string_view deviceType)
{
    if (DcgmNs::EqualsAsciiCaseInsensitive(deviceType, "nic"))
    {
        return "NIC";
    }
    if (DcgmNs::EqualsAsciiCaseInsensitive(deviceType, "dpu"))
    {
        return "DPU";
    }
    return std::string(deviceType);
}

std::string NicEudDeviceName(NicEudDisplayDevice const &device)
{
    bool const isUnknownType = DcgmNs::EqualsAsciiCaseInsensitive(device.deviceType, "unknown");
    std::string const label  = isUnknownType ? "Unknown device" : NicEudDeviceTypeForDisplay(device.deviceType);
    if (device.pciBusIds.empty())
    {
        return isUnknownType ? label : fmt::format("Unknown {}", label);
    }
    return fmt::format("{} [{}]", label, fmt::join(device.pciBusIds, ", "));
}

void AddNicEudJsonMessages(Json::Value &entry, NicEudDisplayDevice const &device, std::string_view identity = {})
{
    auto const formatMessage = [identity](std::string const &message) {
        return identity.empty() ? message : fmt::format("{}: {}", identity, message);
    };

    for (auto const &error : device.errors)
    {
        DcgmError dcgmError(dcgmGroupEntityPair_t { DCGM_FE_NONE, 0 });
        dcgmError.SetCode(static_cast<dcgmError_t>(error.code));

        Json::Value warningEntry;
        warningEntry[NVVS_WARNING]        = formatMessage(error.message);
        warningEntry[NVVS_ERROR_ID]       = error.code;
        warningEntry[NVVS_ERROR_CATEGORY] = static_cast<unsigned int>(dcgmError.GetCategory());
        warningEntry[NVVS_ERROR_SEVERITY] = static_cast<unsigned int>(dcgmError.GetSeverity());
        entry[NVVS_WARNINGS].append(std::move(warningEntry));
    }

    for (auto const &info : device.info)
    {
        entry[NVVS_INFO].append(formatMessage(info));
    }
}

std::optional<dcgmDiagResult_t> ParseNicEudResult(Json::Value const &value)
{
    if (!value.isString())
    {
        return std::nullopt;
    }

    std::string const resultText = value.asString();
    if (resultText == "SKIP")
    {
        return DCGM_DIAG_RESULT_SKIP;
    }
    if (resultText == "PASS")
    {
        return DCGM_DIAG_RESULT_PASS;
    }
    if (resultText == "FAIL")
    {
        return DCGM_DIAG_RESULT_FAIL;
    }

    return std::nullopt;
}

std::optional<std::vector<NicEudDisplayDevice>> ParseNicEudDevices(Json::Value const &json)
{
    Json::Value const &devices = json["devices"];
    if (!devices.isArray())
    {
        return std::nullopt;
    }

    std::vector<NicEudDisplayDevice> parsedDevices;
    parsedDevices.reserve(devices.size());

    for (Json::Value const &device : devices)
    {
        if (!device.isObject() || !device.isMember("PciBusIds") || !device["PciBusIds"].isArray()
            || !device.isMember("result"))
        {
            return std::nullopt;
        }

        auto result = ParseNicEudResult(device["result"]);
        if (!result)
        {
            return std::nullopt;
        }

        std::vector<std::string> displayPciBusIds;
        displayPciBusIds.reserve(device["PciBusIds"].size());
        for (Json::Value const &pciBusId : device["PciBusIds"])
        {
            if (!pciBusId.isString())
            {
                return std::nullopt;
            }

            std::string displayPciBusId = DcgmNs::Trim(pciBusId.asString());
            if (displayPciBusId.empty())
            {
                return std::nullopt;
            }

            displayPciBusIds.push_back(displayPciBusId);
        }

        std::vector<NicEudDisplayDevice::Error> parsedErrors;
        if (device.isMember("errors"))
        {
            Json::Value const &errors = device["errors"];
            if (!errors.isArray())
            {
                return std::nullopt;
            }

            parsedErrors.reserve(errors.size());
            for (Json::Value const &error : errors)
            {
                if (!error.isObject() || !error.isMember("code") || !error["code"].isUInt()
                    || !error.isMember("message") || !error["message"].isString())
                {
                    return std::nullopt;
                }
                parsedErrors.push_back({ .code = error["code"].asUInt(), .message = error["message"].asString() });
            }
        }

        std::vector<std::string> parsedInfo;
        if (device.isMember("info"))
        {
            Json::Value const &info = device["info"];
            if (!info.isArray())
            {
                return std::nullopt;
            }

            parsedInfo.reserve(info.size());
            for (Json::Value const &message : info)
            {
                if (!message.isString())
                {
                    return std::nullopt;
                }
                parsedInfo.push_back(message.asString());
            }
        }

        std::string deviceType = "unknown";
        if (device.isMember("device_type"))
        {
            if (!device["device_type"].isString())
            {
                return std::nullopt;
            }
            deviceType = device["device_type"].asString();
            if (deviceType.find_first_not_of(' ') == std::string::npos)
            {
                deviceType = "unknown";
            }
        }

        parsedDevices.push_back({ .pciBusIds  = std::move(displayPciBusIds),
                                  .deviceType = std::move(deviceType),
                                  .result     = *result,
                                  .errors     = std::move(parsedErrors),
                                  .info       = std::move(parsedInfo) });
    }

    return parsedDevices;
}

std::optional<NicEudDisplayInfo> ParseNicEudDisplayInfo(dcgmDiagTestAuxData_v1 const &auxData)
{
    auto json = ParseNicEudAuxJson(auxData);
    if (!json || !json->isMember("result") || !ParseNicEudResult((*json)["result"])
        || !json->isMember("deviceResultsTruncated") || !(*json)["deviceResultsTruncated"].isBool())
    {
        return std::nullopt;
    }

    std::vector<NicEudDisplayDevice> devices;
    if (json->isMember("devices"))
    {
        auto parsedDevices = ParseNicEudDevices(*json);
        if (!parsedDevices)
        {
            return std::nullopt;
        }
        devices = std::move(*parsedDevices);
    }
    NicEudDisplayInfo info {
        .deviceResultsTruncated = (*json)["deviceResultsTruncated"].asBool(),
        .devices                = std::move(devices),
    };

    return info;
}

} //namespace

DiagTestVersion GetDiagTestVersion(std::string_view testName, dcgmDiagResponse_v12 const &diagResponse)
{
    dcgmDiagTestAuxData_v1 const *auxData = nullptr;

    for (unsigned int idx = 0; idx < diagResponse.numTests; ++idx)
    {
        if (std::string_view(diagResponse.tests[idx].name) == testName)
        {
            auxData = &diagResponse.tests[idx].auxData;
            break;
        }
    }

    if (auxData == nullptr)
    {
        return {};
    }

    auto json = ParseNicEudAuxJson(*auxData);
    if (!json)
    {
        return {};
    }

    DiagTestVersion result {};

    if (json->isMember("version") && (*json)["version"].isString())
    {
        result.version = (*json)["version"].asString();
    }

    if (json->isMember("eudPackageVersion") && (*json)["eudPackageVersion"].isString())
    {
        result.eudPackageVersion = (*json)["eudPackageVersion"].asString();
    }

    return result;
}

/*****************************************************************************
 *****************************************************************************
 * RemoteDiagExecutor
 *****************************************************************************
 *****************************************************************************/
RemoteDiagExecutor::RemoteDiagExecutor(dcgmHandle_t handle, dcgmRunDiag_v12 &drd, DcgmNs::DcgmOpsAnyRef dcgmOps)
    : m_dcgmOps(dcgmOps)
    , m_handle(handle)
    , m_response(std::make_unique<dcgmDiagResponse_v12>())
    , m_result(DCGM_ST_OK)
{
    memcpy(&m_drd, &drd, sizeof(m_drd));
    memset(m_response.get(), 0, sizeof(*m_response));
    m_response->version = dcgmDiagResponse_version12;
}

void RemoteDiagExecutor::run()
{
    std::jthread heartbeatThread;

    if (m_drd.flags & DCGM_RUN_FLAGS_ENABLE_HEARTBEAT)
    {
        heartbeatThread = std::jthread([this](std::stop_token st) {
            std::condition_variable_any cv;
            std::mutex m;
            auto constexpr heartbeatInterval = std::chrono::seconds(8);

            while (!st.stop_requested())
            {
                auto ret = m_dcgmOps.dcgmDiagSendHeartbeat(m_handle);
                if (ret != DCGM_ST_OK)
                {
                    log_debug("Failed to send heartbeat: {}", ret);
                }
                std::unique_lock<std::mutex> lock(m);
                cv.wait_for(lock, st, heartbeatInterval, []() { return false; });
            }
        });
    }
    m_result = m_dcgmOps.dcgmActionValidate_v2(m_handle, reinterpret_cast<dcgmRunDiag_v10 *>(&m_drd), m_response.get());
}

dcgmReturn_t RemoteDiagExecutor::GetResult() const
{
    return m_result;
}

dcgmDiagResponse_v12 const &RemoteDiagExecutor::GetResponse() const
{
    return *(m_response);
}


/*****************************************************************************
 *****************************************************************************
 * Diag
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
Diag::Diag(unsigned int iterations, const std::string &hostname, DcgmNs::DcgmOpsAnyRef dcgmOps)
    : m_dcgmOps(dcgmOps)
    , m_jsonOutput(false)
    , m_iterations(iterations)
    , m_hostname(hostname)
{
    memset(&this->m_drd, 0, sizeof(this->m_drd));
}

Diag::~Diag()
{}

/*******************************************************************************/
void Diag::setDcgmRunDiag(dcgmRunDiag_v12 *drd)
{
    memcpy(&this->m_drd, drd, sizeof(this->m_drd));
}

/*******************************************************************************/
void Diag::setJsonOutput(bool jsonOutput)
{
    this->m_jsonOutput = jsonOutput;
}

/* Retrieve failure results from all software tests and tests targeting GPUs or ConnectX entities, giving precedence to
 * ISOLATE errors. Current and past implementations do not inspect system errors. */
dcgmReturn_t Diag::GetFailureResult(dcgmDiagResponse_v12 &response)
{
    dcgmReturn_t ret     = DCGM_ST_OK;
    bool hasNicEudResult = false;

    unsigned int swTestCatIdx = DCGM_DIAG_RESPONSE_CATEGORIES_MAX;
    for (unsigned int catIdx = 0; catIdx < std::min(static_cast<unsigned int>(response.numCategories),
                                                    static_cast<unsigned int>(std::size(response.categories)));
         catIdx++)
    {
        if (std::string_view(response.categories[catIdx]) == std::string_view(SW_PLUGIN_CATEGORY))
        {
            swTestCatIdx = catIdx;
            break;
        }
    }

    for (auto const &test : std::span(response.tests,
                                      std::min(static_cast<unsigned int>(response.numTests),
                                               static_cast<unsigned int>(std::size(response.tests)))))
    {
        // NIC-only devices and configuration skips do not produce DCGM entity result rows.
        if (std::string_view(test.name) == NIC_EUD_PLUGIN_NAME)
        {
            if (auto const auxJson = ParseNicEudAuxJson(test.auxData); auxJson)
            {
                auto const auxResult = ParseNicEudResult((*auxJson)["result"]);
                hasNicEudResult |= auxResult && *auxResult == test.result
                                   && (*auxResult == DCGM_DIAG_RESULT_PASS || *auxResult == DCGM_DIAG_RESULT_SKIP);
            }
        }

        auto const responseErrorCount = std::min(static_cast<unsigned int>(response.numErrors),
                                                 static_cast<unsigned int>(std::size(response.errors)));
        auto const errorIndices       = std::span(test.errorIndices,
                                                  std::min(static_cast<unsigned int>(test.numErrors),
                                                           static_cast<unsigned int>(std::size(test.errorIndices))));
        if (std::ranges::any_of(
                errorIndices, [responseErrorCount](unsigned int const errIdx) { return errIdx >= responseErrorCount; }))
        {
            log_warning("Diagnostic test '{}' contains out-of-bounds error indices; the response contains {} errors. "
                        "Ignoring invalid indices.",
                        test.name,
                        responseErrorCount);
        }

        auto errors = errorIndices | std::views::filter([responseErrorCount](unsigned int const errIdx) {
                          return errIdx < responseErrorCount;
                      })
                      | std::views::transform([&](unsigned int const errIdx) -> dcgmDiagError_v1 const & {
                            return response.errors[errIdx];
                        });

        for (auto const &error : errors)
        {
            if ((swTestCatIdx != DCGM_DIAG_RESPONSE_CATEGORIES_MAX && test.categoryIndex == swTestCatIdx)
                || error.entity.entityGroupId == DCGM_FE_GPU || error.entity.entityGroupId == DCGM_FE_CONNECTX
                || (error.entity.entityGroupId == DCGM_FE_NONE && error.code != 0))
            {
                if (m_dcgmOps.dcgmErrorGetPriorityByCode(error.code) == DCGM_ERROR_ISOLATE)
                {
                    // Stop here as a serious error was reported.
                    return DCGM_ST_NVVS_ISOLATE_ERROR;
                }
                else
                {
                    ret = DCGM_ST_NVVS_ERROR;
                    // Additional errors are examined to find if any are ISOLATE errors
                }
            }
        }
    }

    // Sanity check this determination based on available data.
    if (response.numTests == 0)
    {
        char const *msg = "No tests were present in the response.";
        if (ret == DCGM_ST_OK)
        {
            log_error(msg);
            ret = DCGM_ST_NO_DATA;
        }
        else
        {
            log_warning(msg);
        }
    }

    if (response.numResults == 0 && !hasNicEudResult)
    {
        char const *msg = "No results were present in the response.";
        if (ret == DCGM_ST_OK)
        {
            log_error(msg);
            ret = DCGM_ST_NO_DATA;
        }
        else
        {
            log_warning(msg);
        }
    }

    if (response.numErrors == 0)
    {
        log_debug("No errors were included in the results.");
    }

    return ret;
}

void Diag::InitializeDiagResponse(dcgmDiagResponse_v12 &response)
{
    memset(&response, 0, sizeof(response));
    response.version = dcgmDiagResponse_version12;
}

void Diag::SetEmbeddedHostEngine(bool embeddedHostEngine)
{
    m_embeddedHostEngine = embeddedHostEngine;
}

static std::optional<std::string> GetResponseSystemErrors(dcgmDiagResponse_v12 const &response)
{
    std::stringstream errMsg;
    char const *delim = "";
    for (auto &err : std::span(response.errors,
                               std::min(static_cast<unsigned int>(response.numErrors),
                                        static_cast<unsigned int>(std::size(response.errors))))
                         | std::ranges::views::filter([](dcgmDiagError_v1 const &cur) {
                               return (cur.testId == DCGM_DIAG_RESPONSE_SYSTEM_ERROR);
                           }))
    {
        errMsg << delim << err.msg;
        delim = "\n";
    }

    std::string const &result = errMsg.str();
    if (result.size() != 0)
    {
        return std::move(result);
    }

    return std::nullopt;
}

/*******************************************************************************/
std::string Diag::HelperBuildFailureMessage(dcgmDiagResponse_v12 const &response, dcgmReturn_t result) const
{
    std::stringstream errMsg;
    if (std::strlen(m_drd.fakeGpuList) != 0)
    {
        errMsg << "Error: Unable to complete diagnostic for fake GPUs " << m_drd.fakeGpuList << ". ";
    }
    else if (m_drd.groupId == DCGM_GROUP_NULL)
    {
        if (m_drd.entityIds[0] != '\0')
        {
            errMsg << "Error: Unable to complete diagnostic for entities " << m_drd.entityIds << ". ";
        }
        else
        {
            errMsg << "Error: Unable to complete diagnostic. ";
        }
    }
    else
    {
        errMsg << "Error: Unable to complete diagnostic for group " << (unsigned int)(uintptr_t)m_drd.groupId << ". ";
    }
    errMsg << "Return: (" << std::to_underlying(result) << ") : " << errorString(result) << "\n";

    if (auto const systemErrors = GetResponseSystemErrors(response); systemErrors.has_value())
    {
        errMsg << *systemErrors << "\n";
    }

    return errMsg.str();
}

/*******************************************************************************/
dcgmReturn_t Diag::RunDiagOnce(dcgmHandle_t handle)
{
    std::unique_ptr<dcgmDiagResponse_v12> responseUptr = std::make_unique<dcgmDiagResponse_v12>();
    dcgmDiagResponse_v12 &response                     = *(responseUptr.get());
    dcgmReturn_t result                                = DCGM_ST_OK;
    std::vector<std::string> gpuStrList;

    std::vector<dcgmGroupEntityPair_t> entityGroups;

    if (m_drd.groupId != DCGM_GROUP_NULL)
    {
        auto pDcgmGroupInfo     = std::make_unique<dcgmGroupInfo_t>();
        pDcgmGroupInfo->version = dcgmGroupInfo_version;

        if (auto ret = m_dcgmOps.dcgmGroupGetInfo(handle, m_drd.groupId, pDcgmGroupInfo.get()); ret != DCGM_ST_OK)
        {
            log_error("Failed to get the entities in this group [{}].", m_drd.groupId);
        }
        else
        {
            entityGroups.reserve(pDcgmGroupInfo->count);
            for (unsigned int i = 0; i < pDcgmGroupInfo->count; ++i)
            {
                entityGroups.push_back(pDcgmGroupInfo->entityList[i]);
            }
        }
    }
    else if (m_drd.entityIds[0] != '\0')
    {
        auto err = DcgmNs::EntityListWithMigAndUuidParser(handle, m_drd.entityIds, entityGroups, m_dcgmOps);
        if (!err.empty())
        {
            std::stringstream errMsg;
            errMsg << "Error: " << err << std::endl;
            HelperDisplayFailureMessage(errMsg.str(), result);
            return DCGM_ST_BADPARAM;
        }
    }

    for (auto const &entity : entityGroups)
    {
        if (entity.entityGroupId == DCGM_FE_CONNECTX)
        {
            HelperDisplayFailureMessage("Error: cx: entities are not valid for dcgmi diag.", result);
            return DCGM_ST_BADPARAM;
        }
        if (entity.entityGroupId != DCGM_FE_GPU && entity.entityGroupId != DCGM_FE_CPU)
        {
            HelperDisplayFailureMessage("Error: Unsupported entities are indicated.", result);
            return DCGM_ST_BADPARAM;
        }
    }

    bool const hasExplicitEntitySelection
        = m_drd.groupId != DCGM_GROUP_NULL
          || (m_drd.entityIds[0] != '\0' && !DcgmNs::IsDefaultDiagEntitySelection(m_drd.entityIds));

    if (hasExplicitEntitySelection)
    {
        for (auto const &slot : m_drd.testNames)
        {
            if (slot[0] == '\0')
            {
                break;
            }
            if (DcgmNs::EqualsAsciiCaseInsensitive(std::string_view(slot), NIC_EUD_PLUGIN_NAME))
            {
                HelperDisplayFailureMessage("Error: the 'nic_eud' test does not accept entity selection (-i or -g).",
                                            result);
                return DCGM_ST_BADPARAM;
            }
        }
    }

    InitializeDiagResponse(response);

    // Setup signal handlers
    if (auto ret
        = DcgmNs::Dcgmi::InstallSigHandlers(diag_installed_sig_handlers, handle_signal_during_diag, "diagnostic");
        ret != DCGM_ST_OK)
    {
        HelperDisplayFailureMessage("Error: Unable to install diagnostic signal handlers.", ret);
        return ret;
    }

    result = ExecuteDiagOnServer(handle, response);

    if (result == DCGM_ST_GROUP_INCOMPATIBLE)
    {
        HelperDisplayFailureMessage("Error: Diagnostic can only be performed on a homogeneous group of GPUs.", result);
        return result;
    }
    else if (result == DCGM_ST_NOT_SUPPORTED)
    {
        HelperDisplayFailureMessage(
            "Error: Diagnostic could not be run because the Tesla recommended driver is not being used.", result);
        return result;
    }
    else if (result == DCGM_ST_PAUSED)
    {
        HelperDisplayFailureMessage("Error: Diagnostic could not be run while DCGM is paused.", result);
        return result;
    }
    else if (result != DCGM_ST_OK)
    {
        std::string errMsg = HelperBuildFailureMessage(response, result);

        if (result == DCGM_ST_TIMEOUT)
        {
            // If there was a timeout, we attempt to stop the launched diagnostic before returning.
            if (dcgmReturn_t ret = m_dcgmOps.dcgmStopDiagnostic(handle); ret != DCGM_ST_OK)
            {
                errMsg += "\nError: Could not stop the launched diagnostic.";
                log_error("There was an error stopping the launched diagnostic. Return: {}", ret);
            }
        }

        HelperDisplayFailureMessage(errMsg, result);
        return result;
    }
    else
    {
        if (auto const &systemErrors = GetResponseSystemErrors(response); systemErrors.has_value())
        {
            HelperDisplayFailureMessage(fmt::format("Error: {}", *systemErrors), result);
            return DCGM_ST_NVVS_ERROR;
        }
    }

    if (m_jsonOutput)
    {
        if (response.version == dcgmDiagResponse_version12)
        {
            result = HelperDisplayAsJson(response);
        }
        else
        {
            log_error("Version mismatch. Version {} not handled.", response.version);
            return DCGM_ST_VER_MISMATCH;
        }
    }
    else
    {
        if (response.version == dcgmDiagResponse_version12)
        {
            result = HelperDisplayAsCli(response);
        }
        else
        {
            log_error("Version mismatch. Version {} not handled.", response.version);
            return DCGM_ST_VER_MISMATCH;
        }
    }

    if (result == DCGM_ST_OK)
    {
        result = GetFailureResult(response);
    }

    return result;
}

/*******************************************************************************/
dcgmReturn_t Diag::ExecuteDiagOnServer(dcgmHandle_t handle, dcgmDiagResponse_v12 &response)
{
    std::unique_ptr<RemoteDiagExecutor> rde = std::make_unique<RemoteDiagExecutor>(handle, m_drd, m_dcgmOps);
    dcgmReturn_t result                     = DCGM_ST_OK;
    diag_stopDiagOnSignal                   = true;

    // Start the diagnostic
    rde->Start();

    while (1)
    {
        if (g_signalExit)
        {
            if (m_embeddedHostEngine)
            {
                // We cannot use AbortDiag as it will fail to connect to the remote host engine.
                // Since it is embedded host engine, we can use handle directly to stop the diagnostic
                if (dcgmReturn_t ret = m_dcgmOps.dcgmStopDiagnostic(handle); ret != DCGM_ST_OK)
                {
                    log_error("There was an error stopping the launched diagnostic. Return: {}", ret);
                }
            }
            else
            {
                // For remote host engine, we need to use AbortDiag to connect to the remote host and stop the
                // diagnostic
                AbortDiag ad(m_hostname, m_dcgmOps);
                ad.Execute();
            }
            // After calling `dcgmStopDiagnostic`, NVVS is likely to be stopped. Typically, we shouldn't need to wait
            // too long for `dcgmActionValidate_v2` to return from `RemoteDiagExecutor`. Just wait for 25 seconds in
            // this case.
            std::chrono::milliseconds constexpr stopDiagTimeout(25000);
            rde->StopAndWait(stopDiagTimeout.count());
            result = DCGM_ST_NVVS_KILLED;
            break;
        }
        else if (rde->HasExited())
        {
            result   = rde->GetResult();
            response = rde->GetResponse();
            break;
        }

        using namespace std::chrono_literals;
        std::this_thread::sleep_for(100ms);
    }

    // Reset global flag so that the sig handler does not attempt to stop a diag when no diag is running.
    diag_stopDiagOnSignal = false;

    return result;
}

/*******************************************************************************/
dcgmReturn_t Diag::RunStartDiag(dcgmHandle_t handle)
{
    if (m_iterations <= 1)
    {
        return RunDiagOnce(handle);
    }

    Json::Value output;
    dcgmReturn_t overallRet = DCGM_ST_OK;
    m_drd.totalIterations   = m_iterations;

    for (unsigned int i = 0; i < m_iterations; i++)
    {
        if (m_jsonOutput == false)
        {
            std::cout << "\nRunning iteration " << i + 1 << " of " << m_iterations << "...\n";
        }

        m_drd.currentIteration = i;

        dcgmReturn_t ret                             = RunDiagOnce(handle);
        output[NVVS_ITERATIONS][static_cast<int>(i)] = m_jsonTmpValue;

        if (ret != DCGM_ST_OK)
        {
            overallRet = ret;
            // Break out of the loop due to a failure
            if (m_jsonOutput == true)
            {
                output[NVVS_RESULT]  = "Fail";
                output[NVVS_WARNING] = errorString(ret);
            }
            break;
        }
    }

    if (m_jsonOutput == true)
    {
        if (overallRet == DCGM_ST_OK)
        {
            output[NVVS_RESULT] = "Pass";
        }

        std::cout << output.toStyledString() << std::endl;
    }
    else if (overallRet == DCGM_ST_OK)
    {
        std::cout << "Passed all " << m_iterations << " runs of the diagnostic" << std::endl;
    }
    else
    {
        std::cout << "Aborting the iterative runs of the diagnostic due to failure: " << errorString(overallRet)
                  << std::endl;
    }

    return overallRet;
}

void Diag::HelperDisplayFailureMessage(const std::string &errMsg, dcgmReturn_t result)
{
    if (m_jsonOutput)
    {
        Json::Value output;
        output[NVVS_NAME][NVVS_VERSION_STR]   = std::string(DcgmNs::DcgmBuildInfo().GetVersion());
        output[NVVS_NAME][NVVS_RUNTIME_ERROR] = errMsg;
        std::cout << output.toStyledString() << std::endl;
    }
    else
    {
        std::cout << errMsg << std::endl;
    }

    if (result != DCGM_ST_OK)
    {
        log_error("Error in diagnostic for group with ID: {}. Return: {} '{}'",
                  (unsigned int)(uintptr_t)m_drd.groupId,
                  result,
                  errMsg);
    }
}

/**
 * Main method driving CLI output rendering.
 */
dcgmReturn_t Diag::HelperDisplayAsCli(dcgmDiagResponse_v12 const &response)
{
    std::cout << "Successfully ran diagnostic for group." << std::endl;
    std::cout << DIAG_HEADER;

    HelperDisplayMetadata(response);

    std::vector<std::pair<std::string_view, std::string_view>> const categories
        = { std::make_pair(PLUGIN_CATEGORY_DEPLOYMENT, DIAG_DEPLOYMENT),
            std::make_pair(PLUGIN_CATEGORY_HW, DIAG_HARDWARE),
            std::make_pair(PLUGIN_CATEGORY_INTEGRATION, DIAG_INTEGRATION),
            std::make_pair(PLUGIN_CATEGORY_STRESS, DIAG_STRESS) };

    for (auto const &[category, displayText] : categories)
    {
        HelperDisplayCategory(category, displayText, response);
    }

    std::cout << DIAG_FOOTER;
    return DCGM_ST_OK;
}

void Diag::HelperDisplayMetadata(dcgmDiagResponse_v12 const &response) const
{
    std::cout << DIAG_INFO;
    HelperDisplayVersionAndDevIds(response);
    HelperDisplayCpuInfo(response);
    HelperDisplayTestVersions(response);
}

/**
 * Render CLI output for DCGM and driver versions, as well as produce the list of entities.
 */

void Diag::HelperDisplayVersionAndDevIds(dcgmDiagResponse_v12 const &response) const
{
    CommandOutputController cmdView = CommandOutputController();

    cmdView.setDisplayStencil(DIAG_DATA);
    cmdView.addDisplayParameter(DATA_NAME_TAG, "DCGM Version");
    cmdView.addDisplayParameter(DATA_INFO_TAG, response.dcgmVersion);
    cmdView.display();

    if (response.driverVersion[0] != '\0')
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "Driver Version Detected");
        cmdView.addDisplayParameter(DATA_INFO_TAG, response.driverVersion);
        cmdView.display();
    }

    unsigned int const maxEntities = std::min(static_cast<unsigned int>(response.numEntities),
                                              static_cast<unsigned int>(std::size(response.entities)));
    for (unsigned int gId = DCGM_FE_GPU; gId < DCGM_FE_COUNT; gId++)
    {
        std::stringstream ss;
        char const *delim = "";
        for (unsigned int i = 0; i < maxEntities; i++)
        {
            if (response.entities[i].entity.entityGroupId == gId && response.entities[i].skuDeviceId[0] != '\0')
            {
                ss << delim << response.entities[i].skuDeviceId;
                delim = ", ";
            }
        }

        std::string const &str { ss.str() };
        if (!str.empty())
        {
            cmdView.addDisplayParameter(
                DATA_NAME_TAG,
                fmt::format("{} Device IDs Detected",
                            DcgmFieldsGetEntityGroupString(static_cast<dcgm_field_entity_group_t>(gId))));
            cmdView.addDisplayParameter(DATA_INFO_TAG, str);
            cmdView.display();
        }
        else
        {
            /* Could explicitly report that no devices were detected. This might be a suitable behavior for verbose
             * mode. */
        }
    }
}

void Diag::HelperDisplayCpuInfo(dcgmDiagResponse_v12 const &response) const
{
    unsigned int const maxEntities = std::min(static_cast<unsigned int>(response.numEntities),
                                              static_cast<unsigned int>(std::size(response.entities)));
    unsigned int numCpus           = 0;
    for (unsigned int i = 0; i < maxEntities; ++i)
    {
        if (response.entities[i].entity.entityGroupId == DCGM_FE_CPU)
        {
            numCpus += 1;
        }
    }

    if (numCpus == 0)
    {
        return;
    }

    CommandOutputController cmdView = CommandOutputController();

    cmdView.setDisplayStencil(DIAG_DATA);
    cmdView.addDisplayParameter(DATA_NAME_TAG, "Number of CPUs Detected");
    cmdView.addDisplayParameter(DATA_INFO_TAG, numCpus);
    cmdView.display();
}

void Diag::HelperDisplayTestVersions(dcgmDiagResponse_v12 const &response) const
{
    CommandOutputController cmdView = CommandOutputController();

    cmdView.setDisplayStencil(DIAG_DATA);

    auto gpuEudVersion = GetDiagTestVersion(EUD_PLUGIN_NAME, response);
    if (gpuEudVersion.version.has_value())
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "EUD Test Version");
        cmdView.addDisplayParameter(DATA_INFO_TAG, *gpuEudVersion.version);
        cmdView.display();
    }
    if (gpuEudVersion.eudPackageVersion.has_value())
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "EUD Package Version");
        cmdView.addDisplayParameter(DATA_INFO_TAG, *gpuEudVersion.eudPackageVersion);
        cmdView.display();
    }

    auto cpuEudVersion = GetDiagTestVersion(CPU_EUD_TEST_NAME, response);
    if (cpuEudVersion.version.has_value())
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "CPU EUD Test Version");
        cmdView.addDisplayParameter(DATA_INFO_TAG, *cpuEudVersion.version);
        cmdView.display();
    }
    if (cpuEudVersion.eudPackageVersion.has_value())
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "CPU EUD Package Version");
        cmdView.addDisplayParameter(DATA_INFO_TAG, *cpuEudVersion.eudPackageVersion);
        cmdView.display();
    }

    auto cpuSdcVersion = GetDiagTestVersion(CPU_SDC_PLUGIN_NAME, response);
    if (cpuSdcVersion.version.has_value())
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "CPU SDC Binary Version");
        cmdView.addDisplayParameter(DATA_INFO_TAG, *cpuSdcVersion.version);
        cmdView.display();
    }

    auto nicEudVersion = GetDiagTestVersion(NIC_EUD_PLUGIN_NAME, response);
    if (nicEudVersion.version.has_value())
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "NIC EUD Test Version");
        cmdView.addDisplayParameter(DATA_INFO_TAG, *nicEudVersion.version);
        cmdView.display();
    }
    if (nicEudVersion.eudPackageVersion.has_value())
    {
        cmdView.addDisplayParameter(DATA_NAME_TAG, "NIC EUD Package Version");
        cmdView.addDisplayParameter(DATA_INFO_TAG, *nicEudVersion.eudPackageVersion);
        cmdView.display();
    }
}

/**
 * Display a summary, and details, about all test results for the specified `category`
 */
void Diag::HelperDisplayCategory(std::string_view categoryName,
                                 std::string_view categoryText,
                                 dcgmDiagResponse_v12 const &response)

{
    auto const allTests = std::span(
        response.tests,
        std::min(static_cast<unsigned int>(response.numTests), static_cast<unsigned int>(std::size(response.tests))));

    for (unsigned int catIdx = 0; catIdx < std::min(static_cast<unsigned int>(response.numCategories),
                                                    static_cast<unsigned int>(std::size(response.categories)));
         catIdx++)
    {
        if (std::string_view(response.categories[catIdx]) != categoryName)
        {
            continue;
        }

        if (!categoryText.empty())
        {
            std::cout << categoryText;
            categoryText = std::string_view("");
        }

        for (auto const &test :
             allTests | std::views::filter([catIdx](auto const &test) { return test.categoryIndex == catIdx; }))
        {
            CommandOutputController view = CommandOutputController();
            HelperDisplayGlobalResult(view, response, test, (m_drd.flags & DCGM_RUN_FLAGS_VERBOSE));
            HelperDisplayEntityResults(view, response, test, (m_drd.flags & DCGM_RUN_FLAGS_VERBOSE));
        }
    }
}

/**
 * Return a string for the result specified by `val`
 */
std::string const Diag::HelperDisplayDiagResult(dcgmDiagResult_t val, displayDiagResultWarn_enum showWarn) const
{
    switch (val)
    {
        case DCGM_DIAG_RESULT_PASS:
            return "Pass";
        case DCGM_DIAG_RESULT_SKIP:
            return "Skip";
        case DCGM_DIAG_RESULT_WARN:
            if (showWarn == DDR_DISPLAY_WARN)
            {
                return "Warn";
            }
            [[fallthrough]];
        case DCGM_DIAG_RESULT_FAIL:
            return "Fail";
        case DCGM_DIAG_RESULT_NOT_RUN:
            return "Not Run";
        default:
            return "";
    }
}

/*****************************************************************************/
std::string Sanitize(std::string sanitized)
{
    // Remove '***' and everything before it, if present
    if (size_t pos = sanitized.find("***"); pos != std::string::npos)
    {
        sanitized.erase(0, (pos + std::size("***")) - 1);
    }

    // Trim leading and trailing whitespace
    auto const isspace = [](unsigned char const c) -> bool {
        return std::isspace(c);
    };

    auto const first  = sanitized.begin();
    auto const middle = std::find_if_not(first, sanitized.end(), isspace);
    auto const last   = std::find_if_not(sanitized.rbegin(), std::make_reverse_iterator(middle), isspace).base();

    sanitized.erase(std::rotate(first, middle, last), sanitized.end());
    return sanitized;
}

/*****************************************************************************/
/**
 * Display column-wrapped output. Use heading `name` and the msg content of the
 * specified `errorOrInfo`.
 */
void Diag::DisplayVerboseInfo(CommandOutputController &cmdView,
                              const std::string &name,
                              std::string_view errorOrInfoMsg)
{
    std::string msg { Sanitize(std::string(errorOrInfoMsg)) };
    // It can only display 45 characters at a time, so split larger messages onto different lines
    for (size_t pos = 0; pos < msg.size(); pos += DATA_INFO_TAG_LEN)
    {
        // Only write the name for the first line
        if (pos == 0)
        {
            cmdView.addDisplayParameter(DATA_NAME_TAG, name);
        }
        else
        {
            cmdView.addDisplayParameter(DATA_NAME_TAG, "");
        }
        cmdView.addDisplayParameter(DATA_INFO_TAG, msg.substr(pos, DATA_INFO_TAG_LEN));
        cmdView.display();
    }
}

/** Display overall result and any global errors that are present. */
void Diag::HelperDisplayGlobalResult(CommandOutputController &view,
                                     dcgmDiagResponse_v12 const &response,
                                     dcgmDiagTestRun_v2 const &test,
                                     bool verbose)
{
    constexpr auto isGlobalEntity = [](dcgmGroupEntityPair_t const &entity) -> bool {
        return entity == dcgmGroupEntityPair_t({ DCGM_FE_NONE, 0 });
    };

    view.setDisplayStencil(DIAG_DATA);
    view.addDisplayParameter(DATA_NAME_TAG, std::string(test.name));
    view.addDisplayParameter(DATA_INFO_TAG, HelperDisplayDiagResult(test.result, DDR_DISPLAY_WARN));
    view.display();

    /* Display errors not associated with any specific entity. */
    auto errors = std::span(test.errorIndices,
                            std::min(static_cast<unsigned int>(test.numErrors),
                                     static_cast<unsigned int>(std::size(test.errorIndices))))
                  | std::views::filter([&](unsigned int const idx) {
                        return (idx < std::min(static_cast<unsigned int>(response.numErrors),
                                               static_cast<unsigned int>(std::size(response.errors))))
                               && isGlobalEntity(response.errors[idx].entity);
                    })
                  | std::views::transform(
                      [&](unsigned int const idx) -> dcgmDiagError_v1 const & { return response.errors[idx]; });

    for (auto const &error : errors)
    {
        Diag::DisplayVerboseInfo(view, "Warning", error.msg);
    }

    if (verbose || test.result == DCGM_DIAG_RESULT_SKIP)
    {
        /* Display info not associated with any specific entity. */
        auto infos = std::span(test.infoIndices,
                               std::min(static_cast<unsigned int>(test.numInfo),
                                        static_cast<unsigned int>(std::size(test.infoIndices))))
                     | std::views::filter([&](unsigned int const idx) {
                           return (idx < std::min(static_cast<unsigned int>(response.numInfo),
                                                  static_cast<unsigned int>(std::size(response.info))))
                                  && isGlobalEntity(response.info[idx].entity)
                                  && (verbose || !DcgmNs::IsDiagTestRuntimeInfo(response.info[idx]));
                       })
                     | std::views::transform(
                         [&](unsigned int const idx) -> dcgmDiagInfo_v1 const & { return response.info[idx]; });

        for (auto const &info : infos)
        {
            Diag::DisplayVerboseInfo(view, "Info", info.msg);
        }
    }
}

/**
 * Display each result for each kind of entity that is present.
 */
void Diag::HelperDisplayEntityResults(CommandOutputController &view,
                                      dcgmDiagResponse_v12 const &response,
                                      dcgmDiagTestRun_v2 const &test,
                                      bool verbose)
{
    std::optional<NicEudDisplayInfo> nicEudDisplayInfo;
    if (std::string_view(test.name) == NIC_EUD_PLUGIN_NAME)
    {
        nicEudDisplayInfo = ParseNicEudDisplayInfo(test.auxData);
    }

    // Iterate the results for this test only ...
    auto results = std::span(test.resultIndices,
                             std::min(static_cast<unsigned int>(test.numResults),
                                      static_cast<unsigned int>(std::size(test.resultIndices))))
                   | std::views::filter([&response](unsigned int const idx) {
                         return idx < std::min(static_cast<unsigned int>(response.numResults),
                                               static_cast<unsigned int>(std::size(response.results)));
                     })
                   | std::views::transform([&response](unsigned int const idx) { return response.results[idx]; });

    for (auto const &result : results)
    {
        view.setDisplayStencil(DIAG_DATA);
        view.addDisplayParameter(DATA_NAME_TAG, "");
        view.addDisplayParameter(DATA_INFO_TAG,
                                 fmt::format("{}{}: {}",
                                             DcgmFieldsGetEntityGroupString(result.entity.entityGroupId),
                                             result.entity.entityId,
                                             HelperDisplayDiagResult(result.result)));
        view.display();

        // Emit the errors and info for this entity only.
        auto errors = std::span(test.errorIndices,
                                std::min(static_cast<unsigned int>(test.numErrors),
                                         static_cast<unsigned int>(std::size(test.errorIndices))))
                      | std::views::filter([&response, &result](unsigned int const idx) {
                            return (idx < std::min(static_cast<unsigned int>(response.numErrors),
                                                   static_cast<unsigned int>(std::size(response.errors))))
                                   && response.errors[idx].entity == result.entity;
                        })
                      | std::views::transform([&response](unsigned int const idx) -> dcgmDiagError_v1 const & {
                            return response.errors[idx];
                        });

        for (auto const &error : errors)
        {
            Diag::DisplayVerboseInfo(view,
                                     fmt::format("{}: {}{}",
                                                 "Warning",
                                                 DcgmFieldsGetEntityGroupString(result.entity.entityGroupId),
                                                 result.entity.entityId),
                                     error.msg);
        }

        if (verbose || result.result == DCGM_DIAG_RESULT_SKIP)
        {
            auto infos = std::span(test.infoIndices,
                                   std::min(static_cast<unsigned int>(test.numInfo),
                                            static_cast<unsigned int>(std::size(test.infoIndices))))
                         | std::views::filter([&response, &result](unsigned int const idx) {
                               return (idx < std::min(static_cast<unsigned int>(response.numInfo),
                                                      static_cast<unsigned int>(std::size(response.info))))
                                      && response.info[idx].entity == result.entity;
                           })
                         | std::views::transform([&response](unsigned int const idx) -> dcgmDiagInfo_v1 const & {
                               return response.info[idx];
                           });

            for (auto const &info : infos)
            {
                Diag::DisplayVerboseInfo(view,
                                         fmt::format("{}: {}{}",
                                                     "Info",
                                                     DcgmFieldsGetEntityGroupString(result.entity.entityGroupId),
                                                     result.entity.entityId),
                                         info.msg);
            }
        }
    }

    if (nicEudDisplayInfo)
    {
        for (auto const &device : nicEudDisplayInfo->devices)
        {
            std::string const deviceName = NicEudDeviceName(device);
            view.setDisplayStencil(DIAG_DATA);
            view.addDisplayParameter(DATA_NAME_TAG, "");
            view.addDisplayParameter(DATA_INFO_TAG,
                                     fmt::format("{}: {}", deviceName, HelperDisplayDiagResult(device.result)));
            view.display();

            for (auto const &error : device.errors)
            {
                DisplayVerboseInfo(view, "Warning", fmt::format("{}: {}", deviceName, error.message));
            }

            if (verbose)
            {
                for (auto const &info : device.info)
                {
                    DisplayVerboseInfo(view, "Info", fmt::format("{}: {}", deviceName, info));
                }
            }
        }
    }

    if (nicEudDisplayInfo && nicEudDisplayInfo->deviceResultsTruncated)
    {
        view.setDisplayStencil(DIAG_DATA);
        DisplayVerboseInfo(view,
                           "Warning",
                           "NIC EUD auxiliary device results were truncated to fit the diagnostic response; some "
                           "devices are not listed.");
    }
}

/******************************************************************************/
/**
 * Adds `result` to `testEntry` and returns true, or returns false if this gpu didn't run the test.
 * @param includeAllErrors If true, include all test errors regardless of entity (for test summary)
 */
bool Diag::HelperJsonAddResult(dcgmDiagResponse_v12 const &response,
                               dcgmDiagTestRun_v2 const &test,
                               dcgmDiagEntityResult_v1 const &result,
                               Json::Value &resultEntry,
                               bool includeAllErrors)
{
    // Don't record an entry for tests that weren't run
    if (result.result == DCGM_DIAG_RESULT_NOT_RUN)
    {
        return false;
    }

    // For re-use with AddTestSummary(), don't display entity info when it is FE_NONE
    if (result.entity != dcgmGroupEntityPair_t({ DCGM_FE_NONE, 0 }))
    {
        resultEntry[NVVS_ENTITY_GRP_ID] = static_cast<unsigned int>(result.entity.entityGroupId);
        resultEntry[NVVS_ENTITY_GRP]    = DcgmFieldsGetEntityGroupString(result.entity.entityGroupId);
        resultEntry[NVVS_ENTITY_ID]     = result.entity.entityId;
    }

    resultEntry[NVVS_STATUS] = HelperDisplayDiagResult(result.result);

    // Report errors associated with this result
    {
        unsigned int resErrIdx = 0;
        for (unsigned int errIdx :
             std::span(test.errorIndices,
                       std::min(static_cast<unsigned int>(test.numErrors),
                                static_cast<unsigned int>(std::size(test.errorIndices))))
                 | std::views::filter([&response, &result, includeAllErrors](unsigned int const errIdx) {
                       return errIdx < response.numErrors
                              && errIdx < static_cast<unsigned int>(std::size(response.errors))
                              && (includeAllErrors || response.errors[errIdx].entity == result.entity);
                   }))
        {
            dcgmDiagError_v1 const &error = response.errors[errIdx];
            Json::Value errorEntry;
            errorEntry[NVVS_WARNING]              = error.msg;
            errorEntry[NVVS_ERROR_ID]             = error.code;
            errorEntry[NVVS_ERROR_CATEGORY]       = error.category;
            errorEntry[NVVS_ERROR_SEVERITY]       = error.severity;
            resultEntry[NVVS_WARNINGS][resErrIdx] = std::move(errorEntry);
            resErrIdx++;
        }
    }

    // Report info associated with this result
    {
        unsigned int resInfoIdx = 0;
        for (unsigned int infoIdx : std::span(test.infoIndices,
                                              std::min(static_cast<unsigned int>(test.numInfo),
                                                       static_cast<unsigned int>(std::size(test.infoIndices))))
                                        | std::views::filter([&response, &result](unsigned int const infoIdx) {
                                              return infoIdx < response.numInfo
                                                     && infoIdx < static_cast<unsigned int>(std::size(response.info))
                                                     && response.info[infoIdx].entity == result.entity;
                                          }))
        {
            dcgmDiagInfo_v1 const &info        = response.info[infoIdx];
            resultEntry[NVVS_INFO][resInfoIdx] = info.msg;
            resInfoIdx++;
        }
    }

    return true;
}

/*****************************************************************************/
/**
 * Adds the plugin output (represented by `testEntry`) to the specified `category` node
 */
void Diag::HelperJsonAddTest(Json::Value &category, unsigned int testIndex, Json::Value &testEntry)
{
    category[NVVS_TESTS][testIndex] = testEntry;
}

/*****************************************************************************/
/**
 * Adds `category` to the test_categories array at position `categoryIndex` in `output` node.
 * The caller is responsible for incrementing the categoryIndex after this is added.
 */
void Diag::HelperJsonAddCategory(Json::Value &output, Json::Value &category)
{
    if (!category.empty())
    {
        output[NVVS_NAME][NVVS_HEADERS].append(std::move(category));
    }
}

/**
 * Produce a JSON object at root `output` documenting all entities within all
 * entity groups found in `response`.
 */
void Diag::HelperJsonAddEntities(Json::Value &output, dcgmDiagResponse_v12 const &response)
{
    for (unsigned int entityGroup = DCGM_FE_GPU; entityGroup < DCGM_FE_COUNT; entityGroup++)
    {
        Json::Value entityGroupEntry;

        for (auto const &entity :
             std::span(response.entities,
                       std::min(static_cast<unsigned int>(response.numEntities),
                                static_cast<unsigned int>(std::size(response.entities))))
                 | std::views::filter([=](auto const &curEnt) { return curEnt.entity.entityGroupId == entityGroup; }))
        {
            Json::Value entityEntry;

            entityEntry[NVVS_ENTITY_ID] = entity.entity.entityId;
            if (std::string_view(entity.serialNum) != std::string_view(DCGM_STR_BLANK))
            {
                entityEntry[NVVS_ENTITY_SERIAL] = entity.serialNum;
            }
            entityEntry[NVVS_ENTITY_DEVICE_ID] = entity.skuDeviceId;
            entityGroupEntry[NVVS_ENTITIES].append(std::move(entityEntry));
        }

        if (entityGroupEntry.isMember(NVVS_ENTITIES) && !entityGroupEntry[NVVS_ENTITIES].empty())
        {
            /* Only display the entity group if it was populated with entities. */
            entityGroupEntry[NVVS_ENTITY_GRP_ID] = entityGroup;
            entityGroupEntry[NVVS_ENTITY_GRP]
                = DcgmFieldsGetEntityGroupString(static_cast<dcgm_field_entity_group_t>(entityGroup));
            output[NVVS_ENTITY_GROUPS].append(std::move(entityGroupEntry));
        }
    }
}

void Diag::HelperJsonAddMetadata(Json::Value &output, dcgmDiagResponse_v12 const &response)
{
    auto gpuEudVersion = GetDiagTestVersion(EUD_PLUGIN_NAME, response);
    if (gpuEudVersion.version.has_value())
    {
        output[NVVS_METADATA]["EUD Test Version"] = *gpuEudVersion.version;
    }
    if (gpuEudVersion.eudPackageVersion.has_value())
    {
        output[NVVS_METADATA]["EUD Package Version"] = *gpuEudVersion.eudPackageVersion;
    }

    auto cpuEudVersion = GetDiagTestVersion(CPU_EUD_TEST_NAME, response);
    if (cpuEudVersion.version.has_value())
    {
        output[NVVS_METADATA]["CPU EUD Test Version"] = *cpuEudVersion.version;
    }
    if (cpuEudVersion.eudPackageVersion.has_value())
    {
        output[NVVS_METADATA]["CPU EUD Package Version"] = *cpuEudVersion.eudPackageVersion;
    }

    auto cpuSdcVersion = GetDiagTestVersion(CPU_SDC_PLUGIN_NAME, response);
    if (cpuSdcVersion.version.has_value())
    {
        output[NVVS_METADATA]["CPU SDC Binary Version"] = *cpuSdcVersion.version;
    }

    auto nicEudVersion = GetDiagTestVersion(NIC_EUD_PLUGIN_NAME, response);
    if (nicEudVersion.version.has_value())
    {
        output[NVVS_METADATA]["NIC EUD Test Version"] = *nicEudVersion.version;
    }
    if (nicEudVersion.eudPackageVersion.has_value())
    {
        output[NVVS_METADATA]["NIC EUD Package Version"] = *nicEudVersion.eudPackageVersion;
    }

    if (response.dcgmVersion[0] != '\0')
    {
        output[NVVS_METADATA][NVVS_VERSION_STR] = response.dcgmVersion;
    }

    if (response.driverVersion[0] != '\0')
    {
        output[NVVS_METADATA][NVVS_DRIVER_VERSION] = response.driverVersion;
    }
}

/**
 * Produce a JSON object at root `output` documenting the overall test result and any
 * errors or info not associated with an entity.
 */
void Diag::HelperJsonAddTestSummary(Json::Value &category,
                                    unsigned int const testIndex,
                                    dcgmDiagTestRun_v2 const &test,
                                    dcgmDiagResponse_v12 const &response)
{
    /* Use a constructed result to capture overall results. */
    dcgmDiagEntityResult_v1 overallResult = { .entity = { DCGM_FE_NONE, 0 }, .result = test.result, .testId = 0 };
    Json::Value testSummary;

    if (HelperJsonAddResult(response, test, overallResult, testSummary, true))
    {
        category[NVVS_TESTS][testIndex][NVVS_TEST_SUMMARY] = std::move(testSummary);
    }
}

/**
 * Produce a JSON object at root `output` from the specified `response`.
 */
void Diag::HelperJsonBuildOutput(Json::Value &output, dcgmDiagResponse_v12 const &response)
{
    HelperJsonAddEntities(output, response);
    HelperJsonAddMetadata(output, response);

    // Process tests by category for output purposes
    for (unsigned int i = 0; i < std::min(static_cast<unsigned int>(response.numCategories),
                                          static_cast<unsigned int>(std::size(response.categories)));
         i++)
    {
        auto const &category = response.categories[i];
        Json::Value categoryEntry;
        categoryEntry[NVVS_HEADER] = category;
        unsigned int jsonTestIdx   = 0;

        for (auto const &test : std::span(response.tests,
                                          std::min(static_cast<unsigned int>(response.numTests),
                                                   static_cast<unsigned int>(std::size(response.tests))))
                                    | std::views::filter([i](auto const &test) { return test.categoryIndex == i; }))
        {
            Json::Value testEntry;
            testEntry[NVVS_TEST_NAME] = test.name;

            std::optional<NicEudDisplayInfo> nicEudDisplayInfo;
            if (std::string_view(test.name) == NIC_EUD_PLUGIN_NAME)
            {
                nicEudDisplayInfo = ParseNicEudDisplayInfo(test.auxData);
                if (nicEudDisplayInfo)
                {
                    testEntry[NVVS_RESULTS] = Json::arrayValue;
                }
            }

            for (unsigned int resIdx : std::span(test.resultIndices,
                                                 std::min(static_cast<unsigned int>(test.numResults),
                                                          static_cast<unsigned int>(std::size(test.resultIndices))))
                                           | std::views::filter([&](unsigned int const resIdx) {
                                                 return resIdx < response.numResults
                                                        && resIdx
                                                               < static_cast<unsigned int>(std::size(response.results));
                                             }))
            {
                dcgmDiagEntityResult_v1 const &result = response.results[resIdx];
                Json::Value resultEntry;
                if (HelperJsonAddResult(response, test, result, resultEntry))
                {
                    testEntry[NVVS_RESULTS].append(std::move(resultEntry));
                }
            }

            if (nicEudDisplayInfo)
            {
                for (auto const &device : nicEudDisplayInfo->devices)
                {
                    if (device.pciBusIds.empty())
                    {
                        continue;
                    }

                    Json::Value resultEntry;
                    resultEntry["device_type"]    = device.deviceType;
                    resultEntry[NVVS_PCI_BUS_IDS] = Json::arrayValue;
                    for (auto const &pciBusId : device.pciBusIds)
                    {
                        resultEntry[NVVS_PCI_BUS_IDS].append(pciBusId);
                    }
                    resultEntry[NVVS_STATUS] = HelperDisplayDiagResult(device.result);
                    AddNicEudJsonMessages(resultEntry, device);

                    testEntry[NVVS_RESULTS].append(std::move(resultEntry));
                }
            }

            if (!testEntry.empty())
            {
                HelperJsonAddTest(categoryEntry, jsonTestIdx, testEntry);
            }
            HelperJsonAddTestSummary(categoryEntry, jsonTestIdx, test, response);
            if (nicEudDisplayInfo && categoryEntry[NVVS_TESTS][jsonTestIdx].isMember(NVVS_TEST_SUMMARY))
            {
                Json::Value &testSummary = categoryEntry[NVVS_TESTS][jsonTestIdx][NVVS_TEST_SUMMARY];
                for (auto const &device : nicEudDisplayInfo->devices)
                {
                    if (!device.pciBusIds.empty())
                    {
                        continue;
                    }

                    std::string const deviceName = NicEudDeviceName(device);
                    testSummary[NVVS_INFO].append(
                        fmt::format("{}: {}", deviceName, HelperDisplayDiagResult(device.result)));
                    AddNicEudJsonMessages(testSummary, device, deviceName);
                }

                if (nicEudDisplayInfo->deviceResultsTruncated)
                {
                    testSummary[NVVS_INFO].append(
                        "NIC EUD device results were truncated to fit the diagnostic response.");
                }
            }
            jsonTestIdx++;
        }

        HelperJsonAddCategory(output, categoryEntry);
    }
}

/**
 * Displays `response` as JSON instead of CLI-formatted output.
 * Accrues output in `m_jsonTmpValue` across multiple iterations when specified.
 */
dcgmReturn_t Diag::HelperDisplayAsJson(dcgmDiagResponse_v12 const &response)
{
    Json::Value output;
    dcgmReturn_t result = DCGM_ST_OK;

    HelperJsonBuildOutput(output, response);

    if (m_iterations <= 1)
    {
        std::cout << output.toStyledString();
    }
    else
    {
        m_jsonTmpValue = std::move(output);
    }

    return result;
}

/*****************************************************************************
 *****************************************************************************
 * Start Diagnostics Invoker
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
StartDiag::StartDiag(const std::string &hostname,
                     const bool hostAddressWasOverridden,
                     const std::string &parms,
                     const std::string &configPath,
                     bool jsonOutput,
                     dcgmRunDiag_v12 &drd,
                     unsigned int iterations,
                     DcgmNs::DcgmOpsAnyRef dcgmOps)
    : Command(dcgmOps)
    , m_diagObj(iterations, hostname, dcgmOps)

{
    std::string configFileContents;
    if (drd.version == 0)
    {
        drd.version = dcgmRunDiag_version12;
    }
    m_hostName = hostname;

    /* If the host address was overridden, complain if we can't connect.
       Otherwise, don't complain and just start an embedded host engine instead */
    m_silent = !hostAddressWasOverridden;

    // Parms is in the format: test_name.attr_name=attr_value[;...]
    // Parse it
    if (parms.size() > 0)
    {
        std::vector<std::string> parmsVec;
        dcgmTokenizeString(parms, ";", parmsVec);

        // Make sure each parameter is properly formatted
        for (size_t i = 0; i < parmsVec.size(); i++)
        {
            if (parmsVec[i].find('=') == std::string::npos)
            {
                std::string err_text("Improperly formatted parameters argument: '");
                err_text += parms + "'. Argument must follow the format: test_name.attr_name=attr_value[;...]";

                throw TCLAP::CmdLineParseException(err_text);
            }
        }
    }

    if (configPath.size() > 0)
    {
        std::ifstream configFile;
        std::stringstream ss;

        if (filesize(configPath) > DCGM_MAX_CONFIG_FILE_LEN)
        {
            std::string err_text;
            ss << "Config file too large. Its size (" << filesize(configPath) << ") exceeds "
               << DCGM_MAX_CONFIG_FILE_LEN;
            throw TCLAP::CmdLineParseException(ss.str());
        }

        configFile.open(configPath.c_str());

        if (configFile.good() == false)
        {
            std::string err_text("Could not open configuration file: '");
            err_text += configPath + "'";
            throw TCLAP::CmdLineParseException(err_text);
        }

        ss.clear();
        ss << configFile.rdbuf();
        dcgm_diag_common_set_config_file_contents(ss.str(), drd);
    }

    this->m_diagObj.setDcgmRunDiag(&drd);
    this->m_diagObj.setJsonOutput(jsonOutput);
}

/*****************************************************************************/
dcgmReturn_t StartDiag::StartListenerServer()
{
    dcgmReturn_t ret          = DCGM_ST_OK;
    unsigned short listenPort = 5555;
    char listenIp[32];
    sprintf(listenIp, "127.0.0.1");
    int connTcp = 1;

    ret = m_dcgmOps.dcgmEngineRun(listenPort, listenIp, connTcp);

    if (ret != DCGM_ST_OK)
    {
        fprintf(stderr, "Err: Can't listen for incoming queries, so DCGM Diag can't get telemetry: %d.\n", ret);
        return ret;
    }

    return ret;
}

/*****************************************************************************/
dcgmReturn_t StartDiag::DoExecuteConnected()
{
    m_silent = true;
    return m_diagObj.RunStartDiag(m_dcgmHandle);
}

dcgmReturn_t StartDiag::DoExecuteConnectionFailure(dcgmReturn_t connectionStatus)
{
    m_silent = true;

    // Attempt to start an embedded host engine
    dcgmStartEmbeddedV2Params_v1 params {};
    params.version  = dcgmStartEmbeddedV2Params_version1;
    params.opMode   = DCGM_OPERATION_MODE_AUTO;
    params.logFile  = nullptr;
    params.severity = DcgmLoggingSeverityUnspecified;

    connectionStatus = m_dcgmOps.dcgmStartEmbedded_v2(&params);

    if (connectionStatus != DCGM_ST_OK)
    {
        std::cout << "Error: Unable to start an embedded host engine. " << errorString(connectionStatus) << "."
                  << std::endl;
    }
    else
    {
        m_diagObj.SetEmbeddedHostEngine(true);
        connectionStatus = m_diagObj.RunStartDiag(params.dcgmHandle);

        m_dcgmOps.dcgmStopEmbedded(params.dcgmHandle);
    }
    return connectionStatus;
}


/*****************************************************************************
 *****************************************************************************
 * Abort Diagnostics Invoker
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
AbortDiag::AbortDiag(std::string hostname, DcgmNs::DcgmOpsAnyRef dcgmOps)
    : Command(dcgmOps)
{
    m_hostName = std::move(hostname);
}

/*****************************************************************************/
dcgmReturn_t AbortDiag::DoExecuteConnected()
{
    return m_dcgmOps.dcgmStopDiagnostic(m_dcgmHandle);
}
