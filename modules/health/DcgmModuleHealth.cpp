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
#include "DcgmModuleHealth.h"
#include "DcgmHealthResponse.h"
#include "DcgmLogging.h"
#include "dcgm_core_structs.h"
#include <dcgm_api_export.h>
#include <dcgm_structs.h>

#include <fmt/format.h>

#include <cstdlib>
#include <span>
#include <stdexcept>
#include <vector>

namespace
{
/* Environment variable that must be set in the hostengine's environment to enable test-only functionality. It is
 * read once, when the module is constructed, as getenv() is not safe to call while another thread changes the
 * environment. */
constexpr char const *c_enableTestFunctionalityEnvVar = "DCGM_ENABLE_TEST_FUNCTIONALITY";
} //namespace


/*****************************************************************************/
DcgmModuleHealth::DcgmModuleHealth(dcgmCoreCallbacks_t &dcc)
    : DcgmModuleWithCoreProxy(dcc)
    , m_testFunctionalityEnabled(std::getenv(c_enableTestFunctionalityEnvVar) != nullptr)
{
    std::vector<DcgmNs::ErrorThresholds::Threshold> thresholds;
    if (auto const ret = m_coreProxy.GetErrorThresholds(thresholds); ret != DCGM_ST_OK)
    {
        throw std::runtime_error(fmt::format("Failed to get the DCGM error thresholds. Error: {}", errorString(ret)));
    }

    mpHealthWatch = std::make_unique<DcgmHealthWatch>(dcc, std::move(thresholds));
}

/*****************************************************************************/
DcgmModuleHealth::~DcgmModuleHealth()
{}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessSetSystemsV2(dcgm_health_msg_set_systems_v2 *msg)
{
    unsigned int groupId;
    dcgmReturn_t dcgmReturn;

    dcgmReturn = CheckVersion(&msg->header, dcgm_health_msg_set_systems_version2);
    if (DCGM_ST_OK != dcgmReturn)
        return dcgmReturn; /* Logging handled by helper method */

    groupId = (uintptr_t)msg->healthSet.groupId;

    /* Verify group id is valid */
    dcgmReturn = m_coreProxy.VerifyAndUpdateGroupId(&groupId);
    if (DCGM_ST_OK != dcgmReturn)
    {
        log_error("Error: Bad group id parameter {}", groupId);
        return dcgmReturn;
    }

    dcgmReturn = mpHealthWatch->SetWatches(groupId,
                                           msg->healthSet.systems,
                                           msg->header.connectionId,
                                           msg->healthSet.updateInterval,
                                           msg->healthSet.maxKeepAge);
    if (DCGM_ST_OK != dcgmReturn)
    {
        log_error("Set Health Watches Err: Unable to set watches");
    }

    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessSetSystemsV3(dcgm_health_msg_set_systems_v3 const *msg)
{
    dcgmReturn_t dcgmReturn = CheckVersion(&msg->header, dcgm_health_msg_set_systems_version3);
    if (DCGM_ST_OK != dcgmReturn)
    {
        return dcgmReturn; /* Logging handled by helper method */
    }

    unsigned int groupId = static_cast<unsigned int>(msg->healthSet.groupId);
    dcgmReturn           = m_coreProxy.VerifyAndUpdateGroupId(&groupId);
    if (DCGM_ST_OK != dcgmReturn)
    {
        log_error("Error: Bad group id parameter {}", groupId);
        return dcgmReturn;
    }

    dcgmReturn = mpHealthWatch->SetWatchesStrict(groupId,
                                                 msg->healthSet.systems,
                                                 msg->header.connectionId,
                                                 msg->healthSet.updateInterval,
                                                 msg->healthSet.maxKeepAge);
    if (DCGM_ST_OK != dcgmReturn)
    {
        log_error("Unable to set health watches: {}", dcgmReturn);
    }
    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessGetSystems(dcgm_health_msg_get_systems_t *msg)
{
    unsigned int groupId;
    dcgmReturn_t dcgmReturn;

    dcgmReturn = CheckVersion(&msg->header, dcgm_health_msg_get_systems_version);
    if (DCGM_ST_OK != dcgmReturn)
        return dcgmReturn; /* Logging handled by helper method */

    groupId = (uintptr_t)msg->groupId;

    /* Verify group id is valid */
    dcgmReturn = m_coreProxy.VerifyAndUpdateGroupId(&groupId);
    if (DCGM_ST_OK != dcgmReturn)
    {
        log_error("Error: Bad group id parameter: {}", groupId);
        return dcgmReturn;
    }

    dcgmReturn = mpHealthWatch->GetWatches(groupId, &msg->systems);
    if (DCGM_ST_OK != dcgmReturn)
    {
        log_error("GetWatches failed with {}", dcgmReturn);
    }

    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessGetSupportedSystems(dcgm_health_msg_get_supported_systems_t *msg)
{
    dcgmReturn_t const dcgmReturn = CheckVersion(&msg->header, dcgm_health_msg_get_supported_systems_version1);
    if (DCGM_ST_OK != dcgmReturn)
    {
        return dcgmReturn; /* Logging handled by helper method */
    }

    msg->supportedSystems.version = dcgmHealthSupportedSystems_version1;
    msg->supportedSystems.systems = DcgmHealthWatch::GetSupportedSystems();
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessCheckV5(dcgm_health_msg_check_v5 *msg)
{
    unsigned int groupId;
    dcgmReturn_t dcgmReturn;

    dcgmReturn = CheckVersion(&msg->header, dcgm_health_msg_check_version5);
    if (DCGM_ST_OK != dcgmReturn)
        return dcgmReturn; /* Logging handled by helper method */

    groupId = (uintptr_t)msg->groupId;

    /* Verify group id is valid */
    dcgmReturn = m_coreProxy.VerifyAndUpdateGroupId(&groupId);
    if (DCGM_ST_OK != dcgmReturn)
    {
        log_error("Error: Bad group id parameter: {}", dcgmReturn);
        return dcgmReturn;
    }

    /* MonitorWatches is expecting a zeroed struct */
    memset(&msg->response, 0, sizeof(msg->response));
    msg->response.version = dcgmHealthResponse_version5;

    DcgmHealthResponse response;
    dcgmReturn = mpHealthWatch->MonitorWatches(groupId, msg->startTime, msg->endTime, response);
    response.PopulateHealthResponse(msg->response);

    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessCheckGpus(dcgm_health_msg_check_gpus_t *msg)
{
    unsigned int gpuIdIndex;
    dcgmReturn_t dcgmReturn;

    dcgmReturn = CheckVersion(&msg->header, dcgm_health_msg_check_gpus_version);
    if (DCGM_ST_OK != dcgmReturn)
        return dcgmReturn; /* Logging handled by helper method */

    if (!msg->systems)
    {
        DCGM_LOG_ERROR << "Systems was missing";
        return DCGM_ST_BADPARAM;
    }

    if (msg->numGpuIds < 1 || msg->numGpuIds > DCGM_MAX_NUM_DEVICES)
    {
        DCGM_LOG_ERROR << "Bad numGpuIds: " << msg->numGpuIds;
        return DCGM_ST_BADPARAM;
    }

    /* MonitorWatches is expecting a zeroed struct, except the version */
    msg->response         = {};
    msg->response.version = dcgmHealthResponse_version5;
    DcgmHealthResponse response;

    for (gpuIdIndex = 0; gpuIdIndex < msg->numGpuIds; gpuIdIndex++)
    {
        dcgmReturn = mpHealthWatch->MonitorWatchesForGpu(
            msg->gpuIds[gpuIdIndex], msg->startTime, msg->endTime, msg->systems, response);
        if (dcgmReturn != DCGM_ST_OK)
            break;
    }

    response.PopulateHealthResponse(msg->response);

    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessClearXidHistory(dcgm_health_msg_clear_xid_history_v1 *msg)
{
    if (!m_testFunctionalityEnabled)
    {
        log_error("Clearing XID history is a test-only function; set {} in the hostengine environment to enable it",
                  c_enableTestFunctionalityEnvVar);
        return DCGM_ST_NO_PERMISSION;
    }

    dcgmReturn_t dcgmReturn = CheckVersion(&msg->header, dcgm_health_msg_clear_xid_history_version1);
    if (DCGM_ST_OK != dcgmReturn)
    {
        return dcgmReturn; /* Logging handled by helper method */
    }

    if (msg->numGpuIds < 1 || msg->numGpuIds > DCGM_MAX_NUM_DEVICES)
    {
        DCGM_LOG_ERROR << "Bad numGpuIds: " << msg->numGpuIds;
        return DCGM_ST_BADPARAM;
    }

    // One call for all of them, so a concurrent health check sees all of the history cleared, or none.
    mpHealthWatch->ClearXidHistory(std::span<dcgm_field_eid_t const>(msg->gpuIds, msg->numGpuIds));

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessGroupRemoved(dcgm_core_msg_group_removed_t *msg)
{
    dcgmReturn_t dcgmReturn = CheckVersion(&msg->header, dcgm_core_msg_group_removed_version);
    if (DCGM_ST_OK != dcgmReturn)
    {
        return dcgmReturn; /* Logging handled by helper method */
    }

    mpHealthWatch->OnGroupRemove(msg->groupId);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessFieldValuesUpdated(dcgm_core_msg_field_values_updated_t *msg)
{
    dcgmReturn_t dcgmReturn = CheckVersion(&msg->header, dcgm_core_msg_field_values_updated_version);
    if (DCGM_ST_OK != dcgmReturn)
    {
        return dcgmReturn; /* Logging handled by helper method */
    }

    DcgmFvBuffer fvbuf;
    fvbuf.SetFromBuffer(msg->fieldValues.buffer, msg->fieldValues.bufferSize);

    mpHealthWatch->OnFieldValuesUpdate(&fvbuf);

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmModuleHealth::ProcessAttachGpus()
{
    return mpHealthWatch->AttachGpus();
}

dcgmReturn_t DcgmModuleHealth::ProcessCoreMessage(dcgm_module_command_header_t *moduleCommand)
{
    dcgmReturn_t retSt = DCGM_ST_OK;

    switch (moduleCommand->subCommand)
    {
        case DCGM_CORE_SR_LOGGING_CHANGED:
            OnLoggingSeverityChange((dcgm_core_msg_logging_changed_t *)moduleCommand);
            break;

        case DCGM_CORE_SR_FIELD_VALUES_UPDATED:
            ProcessFieldValuesUpdated((dcgm_core_msg_field_values_updated_t *)moduleCommand);
            break;

        case DCGM_CORE_SR_GROUP_REMOVED:
            retSt = ProcessGroupRemoved((dcgm_core_msg_group_removed_t *)moduleCommand);
            break;

        case DCGM_CORE_SR_PAUSE_RESUME:
            log_debug("Received Pause/Resume message");
            break;

        case DCGM_CORE_SR_ATTACH_GPUS:
            if (auto ret = ProcessAttachGpus(); ret != DCGM_ST_OK)
            {
                log_error("ProcessAttachGpus failed with {}", ret);
            }
            break;

        default:
            DCGM_LOG_DEBUG << "Unknown subcommand: " << static_cast<int>(moduleCommand->subCommand);
            return DCGM_ST_FUNCTION_NOT_FOUND;
    }

    return retSt;
}

/*****************************************************************************/
dcgmReturn_t DcgmModuleHealth::ProcessMessage(dcgm_module_command_header_t *moduleCommand)
{
    if (moduleCommand == nullptr)
    {
        log_debug("NULL module command seen");
        return DCGM_ST_BADPARAM;
    }

    dcgmReturn_t retSt = DCGM_ST_OK;

    if (moduleCommand->moduleId == DcgmModuleIdCore)
    {
        retSt = ProcessCoreMessage(moduleCommand);
    }
    else if (moduleCommand->moduleId != DcgmModuleIdHealth)
    {
        DCGM_LOG_ERROR << "Unexpected module command for module " << moduleCommand->moduleId;
        return DCGM_ST_BADPARAM;
    }
    else
    {
        switch (moduleCommand->subCommand)
        {
            case DCGM_HEALTH_SR_GET_SYSTEMS:
                retSt = ProcessGetSystems((dcgm_health_msg_get_systems_t *)moduleCommand);
                break;

            case DCGM_HEALTH_SR_GET_SUPPORTED_SYSTEMS:
                retSt = ProcessGetSupportedSystems(
                    reinterpret_cast<dcgm_health_msg_get_supported_systems_t *>(moduleCommand));
                break;

            case DCGM_HEALTH_SR_SET_SYSTEMS_V2:
                retSt = ProcessSetSystemsV2(reinterpret_cast<dcgm_health_msg_set_systems_v2 *>(moduleCommand));
                break;

            case DCGM_HEALTH_SR_SET_SYSTEMS_V3:
                retSt = ProcessSetSystemsV3(reinterpret_cast<dcgm_health_msg_set_systems_v3 const *>(moduleCommand));
                break;

            case DCGM_HEALTH_SR_CHECK_V5:
                retSt = ProcessCheckV5(reinterpret_cast<dcgm_health_msg_check_v5 *>(moduleCommand));
                break;

            case DCGM_HEALTH_SR_CHECK_GPUS:
                retSt = ProcessCheckGpus((dcgm_health_msg_check_gpus_t *)moduleCommand);
                break;

            case DCGM_HEALTH_SR_CLEAR_XID_HISTORY:
                retSt = ProcessClearXidHistory(reinterpret_cast<dcgm_health_msg_clear_xid_history_v1 *>(moduleCommand));
                break;

            default:
                DCGM_LOG_DEBUG << "Unknown subcommand: " << static_cast<int>(moduleCommand->subCommand);
                return DCGM_ST_FUNCTION_NOT_FOUND;
                break;
        }
    }

    return retSt;
}

extern "C" {
/*****************************************************************************/
DCGM_PUBLIC_API DcgmModule *dcgm_alloc_module_instance(dcgmCoreCallbacks_t *dcc)
{
    return SafeWrapper([=] { return new DcgmModuleHealth(*dcc); });
}

DCGM_PUBLIC_API void dcgm_free_module_instance(DcgmModule *freeMe)
{
    delete (freeMe);
}

DCGM_PUBLIC_API dcgmReturn_t dcgm_module_process_message(DcgmModule *module,
                                                         dcgm_module_command_header_t *moduleCommand)
{
    return PassMessageToModule(module, moduleCommand);
}
} // extern "C"
