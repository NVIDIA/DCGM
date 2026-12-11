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
 * File:   DcgmConfigManager.cpp
 */

#include "DcgmConfigManager.h"
#include "dcgm_structs.h"

#include <DcgmLogging.h>

#include <dcgm_nvml.h>
#include <nvcmvalue.h>

#include <fmt/ranges.h>
#include <sstream>
#include <type_traits>

dcgmReturn_t DcgmConfigManager::GetConsistentErrorCode(DcgmConfigManagerStatusList const *statusList)
{
    // If no status list or no errors, use generic error
    if (!statusList || *(statusList->m_errorCount) == 0)
    {
        return DCGM_ST_GENERIC_ERROR;
    }

    // Check if all errors are the same
    dcgmReturn_t commonError = statusList->m_statuses[0].errorCode;

    for (unsigned int i = 1; i < std::min(*(statusList->m_errorCount), statusList->m_maxNumErrors); i++)
    {
        if (statusList->m_statuses[i].errorCode != commonError)
        {
            return DCGM_ST_GENERIC_ERROR; // Found inconsistent error codes
        }
    }

    // All errors are the same, return the common error
    return commonError;
}

DcgmConfigManager::DcgmConfigManager(dcgmCoreCallbacks_t &dcc, bool usingInjectionNvml)
    : mpCoreProxy(dcc)
    , m_usingInjectionNvml(usingInjectionNvml)
{
    mClocksConfigured = 0;

    std::unique_ptr<DcgmMutex> tmpMutex = std::make_unique<DcgmMutex>(0);
    memset(m_activeConfig, 0, sizeof(m_activeConfig));
    InitAliveEntities();
    m_mutex = tmpMutex.release();
}

bool DcgmConfigManager::HasRequiredPrivileges() const
{
    return DcgmNs::Utils::IsRunningAsRoot() || m_usingInjectionNvml;
}

/*****************************************************************************/
DcgmConfigManager::~DcgmConfigManager()
{
    int i;

    dcgmConfig_t *configToFree[DCGM_MAX_NUM_DEVICES];
    {
        /* Cleanup Data structures */
        DcgmLockGuard lockGuard(m_mutex);
        for (i = 0; i < DCGM_MAX_NUM_DEVICES; i++)
        {
            if (m_activeConfig[i])
            {
                configToFree[i]   = m_activeConfig[i];
                m_activeConfig[i] = nullptr;
            }
            else
            {
                configToFree[i] = nullptr;
            }
        }
    }
    for (i = 0; i < DCGM_MAX_NUM_DEVICES; i++)
    {
        if (configToFree[i])
        {
            free(configToFree[i]);
        }
    }

    // coverity[double_unlock] - This is a false positive. The DcgmMutex destructor checks the mutex state
    delete m_mutex;
    m_mutex = nullptr;
}

void DcgmConfigManager::InitAliveEntities()
{
    std::vector<unsigned int> gpuIds;
    int constexpr activeOnly = 1;
    auto ret                 = mpCoreProxy.GetGpuIds(activeOnly, gpuIds);
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to get GPU IDs, ret: {}", ret);
        throw std::runtime_error(fmt::format("Failed to get GPU IDs, ret: {}", ret));
    }
    for (auto gpuId : gpuIds)
    {
        m_aliveEntities.insert({ DCGM_FE_GPU, gpuId });
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::HelperSetEccMode(unsigned int gpuId,
                                                 dcgmConfig_t *setConfig,
                                                 dcgmConfig_t *currentConfig,
                                                 bool *pIsResetNeeded)
{
    dcgmReturn_t dcgmRet;

    if (DCGM_INT32_IS_BLANK(setConfig->eccMode))
    {
        log_debug("ECC mode was blank");
        return DCGM_ST_OK;
    }

    /* Is ECC even supported by the hardware? */
    if (DCGM_INT32_IS_BLANK(currentConfig->eccMode))
    {
        log_debug("ECC mode was blank for gpuId {}", gpuId);
        return DCGM_ST_OK;
    }

    if (currentConfig->eccMode == setConfig->eccMode)
    {
        log_debug("ECC mode {} already matches for gpuId {}.", setConfig->eccMode, gpuId);
        return DCGM_ST_OK;
    }

    dcgmcm_sample_t valueToSet;

    memset(&valueToSet, 0, sizeof(valueToSet));
    valueToSet.val.i64 = setConfig->eccMode;

    dcgmRet = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_ECC_PENDING, &valueToSet);
    switch (dcgmRet)
    {
        case DCGM_ST_OK:
            log_debug("Successfully set ECC to {} for gpuId {}", setConfig->eccMode, gpuId);
            *pIsResetNeeded = true;
            break;
        case DCGM_ST_GPU_IS_LOST:
            log_debug("GPU is lost while setting ECC to {} for gpuId {}", setConfig->eccMode, gpuId);
            return dcgmRet;
        default:
            log_error("Got error {} while setting ECC to {} for gpuId {}", dcgmRet, setConfig->eccMode, gpuId);
            return dcgmRet;
    }
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::HelperSetPowerLimit(unsigned int gpuId, dcgmConfig_t *setConfig)
{
    dcgmReturn_t dcgmRet;

    if (DCGM_INT32_IS_BLANK(setConfig->powerLimit.val))
    {
        log_debug("Power limit was blank for gpuId {}", gpuId);
        return DCGM_ST_OK;
    }

    dcgmcm_sample_t value;
    memset(&value, 0, sizeof(value));
    value.val.d = setConfig->powerLimit.val;

    dcgmRet = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS, &value);
    switch (dcgmRet)
    {
        case DCGM_ST_OK:
            log_debug("Successfully set power limit: {} for gpuId {}", setConfig->powerLimit.val, gpuId);
            break;
        case DCGM_ST_GPU_IS_LOST:
            log_debug("GPU is lost while setting power limit: {} for gpuId {}", setConfig->powerLimit.val, gpuId);
            return dcgmRet;
        default:
            log_error(
                "Got error {} while setting power limit: {} for gpuId {}", dcgmRet, setConfig->powerLimit.val, gpuId);
            return dcgmRet;
    }
    return DCGM_ST_OK;
}


/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::HelperSetPerfState(unsigned int gpuId, dcgmConfig_t *setConfig)
{
    dcgmReturn_t dcgmRet;
    long long targetMemClock, targetSmClock;
    dcgmcm_sample_t value;

    targetMemClock = setConfig->perfState.targetClocks.memClock;
    targetSmClock  = setConfig->perfState.targetClocks.smClock;

    if (DCGM_INT64_IS_BLANK(targetMemClock) && DCGM_INT64_IS_BLANK(targetSmClock))
    {
        log_debug("Both memClock and smClock were blank for gpuId {}", gpuId);
        /* Ignore the clock settings if both clock values are BLANK */
        return DCGM_ST_OK;
    }

    // The cache manager's device setter still takes MHz; preserve 64-bit sentinels.
    for (auto clock : { &targetMemClock, &targetSmClock })
    {
        if (!DCGM_INT64_IS_BLANK(*clock))
        {
            if (*clock < 0 || *clock % 1000000 != 0 || *clock / 1000000 >= DCGM_INT32_BLANK)
            {
                return DCGM_ST_BADPARAM;
            }
            *clock /= 1000000;
        }
    }

    /* Update the Clock Configured to 1 */
    mClocksConfigured = 1;

    /* Are both 0s? That means reset target clocks */
    if (targetMemClock == 0 && targetSmClock == 0)
    {
        memset(&value, 0, sizeof(value));
        value.val.i64  = targetMemClock;
        value.val2.i64 = targetSmClock;

        /* Set the clock. 0-0 implies Reset */
        dcgmRet = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_APP_MEM_CLOCK, &value);
        switch (dcgmRet)
        {
            case DCGM_ST_OK:
                log_debug("Successfully set reset clocks for GPU Id {}", gpuId);
                break;
            case DCGM_ST_GPU_IS_LOST:
                log_debug("GPU is lost while setting reset clocks for GPU Id {}", gpuId);
                return dcgmRet;
            default:
                log_error("Can't set fixed clocks {}, {} for GPU Id {}. Error: {}",
                          targetMemClock,
                          targetSmClock,
                          gpuId,
                          dcgmRet);
                return dcgmRet;
        }

        /* Reenable auto boosted clocks when app clocks are disabled */
        memset(&value, 0, sizeof(value));
        value.val.i64 = 1; // Enable Auto Boost Mode
        dcgmRet       = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_CLOCKS_AUTOBOOST_MODE, &value);
        if (dcgmRet == DCGM_ST_NOT_SUPPORTED)
        {
            /* Not an error for >= Pascal. NVML returns NotSupported */
            log_debug("Got NOT_SUPPORTED when setting auto boost for gpuId {}", gpuId);
            /* Return success below */
        }
        else if (dcgmRet == DCGM_ST_GPU_IS_LOST)
        {
            log_debug("GPU is lost while setting auto boost for gpuId {}", gpuId);
            return dcgmRet;
        }
        else if (DCGM_ST_OK != dcgmRet)
        {
            log_error("Can't set Auto-boost for GPU Id {}. Error: {}", gpuId, dcgmRet);
            return dcgmRet;
        }
        else
        {
            log_debug("Successfully set Auto-boost for GPU Id {}", gpuId);
        }

        return DCGM_ST_OK;
    }

    /* Set the clock */
    memset(&value, 0, sizeof(value));
    value.val.i64  = targetMemClock;
    value.val2.i64 = targetSmClock;
    dcgmRet        = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_APP_MEM_CLOCK, &value);
    switch (dcgmRet)
    {
        case DCGM_ST_OK:
            log_debug("Successfully set fixed clocks {}, {} for GPU Id {}", targetMemClock, targetSmClock, gpuId);
            break;
        case DCGM_ST_GPU_IS_LOST:
            log_debug(
                "GPU is lost while setting fixed clocks {}, {} for GPU Id {}", targetMemClock, targetSmClock, gpuId);
            return dcgmRet;
        default:
            log_error("Can't set fixed clocks {}, {} for GPU Id {}. Error: {}",
                      targetMemClock,
                      targetSmClock,
                      gpuId,
                      dcgmRet);
            return dcgmRet;
    }

    /* Disable auto boosted clocks when app clocks are set */
    memset(&value, 0, sizeof(value));
    value.val.i64 = 0; // Disable Auto Boost Mode
    dcgmRet       = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_CLOCKS_AUTOBOOST_MODE, &value);
    if (dcgmRet == DCGM_ST_NOT_SUPPORTED)
    {
        /* Not an error for >= Pascal. NVML returns NotSupported */
        log_debug("Got NOT_SUPPORTED when setting auto boost for gpuId {}", gpuId);
        /* Return success below */
    }
    else if (dcgmRet == DCGM_ST_GPU_IS_LOST)
    {
        log_debug("GPU is lost while setting auto boost for gpuId {}", gpuId);
        return dcgmRet;
    }
    else if (DCGM_ST_OK != dcgmRet)
    {
        log_error("Can't set Auto-boost for GPU Id {}. Error: {}", gpuId, dcgmRet);
        return dcgmRet;
    }
    else
    {
        log_debug("Successfully disable auto boosted clocks for GPU Id {}", gpuId);
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::HelperSetComputeMode(unsigned int gpuId, dcgmConfig_t *config)
{
    dcgmReturn_t dcgmRet;

    if (DCGM_INT32_IS_BLANK(config->computeMode))
    {
        log_debug("compute mode was blank");
        return DCGM_ST_OK;
    }

    dcgmcm_sample_t value;
    memset(&value, 0, sizeof(value));
    value.val.i64 = config->computeMode;

    dcgmRet = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_GPU_COMPUTE_MODE, &value);
    switch (dcgmRet)
    {
        case DCGM_ST_OK:
            log_debug("Successfully set compute mode {} for GPU Id {}", config->computeMode, gpuId);
            break;
        case DCGM_ST_GPU_IS_LOST:
            log_debug("GPU is lost while setting compute mode {} for GPU Id {}", config->computeMode, gpuId);
            return dcgmRet;
        default:
            log_error("Failed to set compute mode for GPU ID: {} Error: {}", gpuId, dcgmRet);
            return dcgmRet;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
template <size_t N>
dcgmReturn_t DcgmConfigManager::HelperGetWorkloadPowerProfiles(dcgmConfig_t const &targetConfig,
                                                               dcgmConfig_t const &currentConfig,
                                                               dcgmConfig_t const &newConfig,
                                                               unsigned int (&mergedWorkloadPowerProfiles)[N],
                                                               bool &needsMerge,
                                                               dcgmcmWorkloadPowerProfile_t &newCmWorkloadPowerProfiles)
{
    bool isEmpty = true; // User specified profiles are all 0s
    bool isBlank = true; // User didn't specify anything, NO-OP
    bool match   = true; // New config matches current config
    needsMerge   = true; // Target workload power profiles are different and needs to be merged with new config

    for (unsigned int i = 0; i < N; i++)
    {
        if (!DCGM_INT32_IS_BLANK(newConfig.workloadPowerProfiles[i]))
        {
            isBlank = false;
            if (currentConfig.workloadPowerProfiles[i] != newConfig.workloadPowerProfiles[i])
            {
                match = false;
            }
        }

        if (newConfig.workloadPowerProfiles[i] != 0)
        {
            isEmpty = false;
        }
    }

    if (isBlank)
    {
        log_debug("Workload power profile was blank for gpuId {}", currentConfig.gpuId);
        newCmWorkloadPowerProfiles.action = DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_NONE;
        needsMerge                        = false;
    }
    else if (isEmpty)
    {
        // All workload power profiles need to be cleared if all 0s are specified
        log_debug("New workload power profile is empty for gpuId {}", currentConfig.gpuId);
        newCmWorkloadPowerProfiles.action = DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_CLEAR;
        memset(newCmWorkloadPowerProfiles.profileMask, 0xff, sizeof(newCmWorkloadPowerProfiles.profileMask));
        memset(mergedWorkloadPowerProfiles, 0, sizeof(mergedWorkloadPowerProfiles));
    }
    else
    {
        if (match)
        {
            log_debug("New workload power profile matches current workload power profile for gpuId {}",
                      currentConfig.gpuId);
            newCmWorkloadPowerProfiles.action = DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_NONE;
        }
        else
        {
            newCmWorkloadPowerProfiles.action = DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_SET;
        }
        memcpy(newCmWorkloadPowerProfiles.profileMask,
               newConfig.workloadPowerProfiles,
               sizeof(newCmWorkloadPowerProfiles.profileMask));
        memcpy(mergedWorkloadPowerProfiles, targetConfig.workloadPowerProfiles, sizeof(mergedWorkloadPowerProfiles));
        for (unsigned int i = 0; i < N; i++)
        {
            if (DCGM_INT32_IS_BLANK(mergedWorkloadPowerProfiles[i]))
            {
                /* erase BLANK target before merging */
                mergedWorkloadPowerProfiles[i] = 0;
            }
            mergedWorkloadPowerProfiles[i] |= newConfig.workloadPowerProfiles[i];
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::HelperSetWorkloadPowerProfiles(
    unsigned int gpuId,
    dcgmcmWorkloadPowerProfile_t const &newCmWorkloadPowerProfiles)
{
    dcgmReturn_t dcgmRet;

    dcgmcm_sample_t value {};

    value.val.blob     = (void *)&newCmWorkloadPowerProfiles;
    value.val2.ptrSize = sizeof(newCmWorkloadPowerProfiles);

    log_debug("Setting requested workload power profile for GPU ID: {} with action {} and mask {}",
              gpuId,
              newCmWorkloadPowerProfiles.action,
              DcgmNs::Utils::HelperDisplayPowerBitmask(newCmWorkloadPowerProfiles.profileMask));
    dcgmRet = mpCoreProxy.SetValue(gpuId, DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK, &value);
    switch (dcgmRet)
    {
        case DCGM_ST_OK:
            log_debug("Successfully set requested workload power profile for GPU ID: {} with action {} and mask {}",
                      gpuId,
                      newCmWorkloadPowerProfiles.action,
                      DcgmNs::Utils::HelperDisplayPowerBitmask(newCmWorkloadPowerProfiles.profileMask));
            break;
        case DCGM_ST_GPU_IS_LOST:
            log_debug(
                "GPU is lost while setting requested workload power profile for GPU ID: {} with action {} and mask {}",
                gpuId,
                newCmWorkloadPowerProfiles.action,
                DcgmNs::Utils::HelperDisplayPowerBitmask(newCmWorkloadPowerProfiles.profileMask));
            return dcgmRet;
        default:
            log_error("Failed to set requested workload power profile for GPU ID: {} Error: {}", gpuId, dcgmRet);
            return dcgmRet;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
static void dcmBlankConfig(dcgmConfig_t *config, unsigned int gpuId)
{
    /* Make a blank record */
    memset(config, 0, sizeof(*config));
    config->version                         = dcgmConfig_version;
    config->gpuId                           = gpuId;
    config->eccMode                         = DCGM_INT32_BLANK;
    config->computeMode                     = DCGM_INT32_BLANK;
    config->perfState.syncBoost             = DCGM_INT32_BLANK;
    config->perfState.targetClocks.version  = dcgmClockSet_version;
    config->perfState.targetClocks.memClock = DCGM_INT64_BLANK;
    config->perfState.targetClocks.smClock  = DCGM_INT64_BLANK;
    config->powerLimit.type                 = DCGM_CONFIG_POWER_CAP_INDIVIDUAL;
    config->powerLimit.val                  = DCGM_INT32_BLANK;
    for (unsigned int i = 0; i < DCGM_POWER_PROFILE_ARRAY_SIZE; i++)
    {
        config->workloadPowerProfiles[i] = DCGM_INT32_BLANK;
    }
}

/*****************************************************************************/
dcgmConfig_t *DcgmConfigManager::HelperGetTargetConfig(unsigned int gpuId)
{
    dcgmConfig_t *retVal = nullptr;
    dcgmConfig_t *newRec = (dcgmConfig_t *)malloc(sizeof(dcgmConfig_t));

    {
        DcgmLockGuard lockGuard(m_mutex);

        if (m_activeConfig[gpuId] != nullptr)
        {
            retVal = m_activeConfig[gpuId];
        }
        else
        {
            /* Activate our blank record. */
            dcmBlankConfig(newRec, gpuId);
            m_activeConfig[gpuId] = newRec;
            retVal                = newRec;
        }
    }

    if (retVal != newRec && newRec != nullptr)
    {
        free(newRec);
    }
    return retVal;
}

/*****************************************************************************/
void DcgmConfigManager::HelperMergeTargetConfiguration(unsigned int gpuId,
                                                       unsigned int fieldId,
                                                       dcgmConfig_t *setConfig)
{
    dcgmConfig_t *targetConfig = HelperGetTargetConfig(gpuId);
    if (targetConfig == setConfig)
    {
        log_warning("Caller tried to set targetConfig to identical setConfig.");
        return;
    }

    switch (fieldId)
    {
        case DCGM_FI_DEV_ECC_MODE:
        {
            if (!DCGM_INT32_IS_BLANK(setConfig->eccMode))
                targetConfig->eccMode = setConfig->eccMode;
            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS:
        {
            if (!DCGM_INT32_IS_BLANK(setConfig->powerLimit.val))
                targetConfig->powerLimit.val = setConfig->powerLimit.val;
            break;
        }

        case DCGM_FI_DEV_SM_APP_CLOCK_HERTZ: /* Fall-through is intentional */
        case DCGM_FI_DEV_MEMORY_APP_CLOCK_HERTZ:
        {
            if (!DCGM_INT64_IS_BLANK(setConfig->perfState.targetClocks.memClock))
                targetConfig->perfState.targetClocks.memClock = setConfig->perfState.targetClocks.memClock;
            if (!DCGM_INT64_IS_BLANK(setConfig->perfState.targetClocks.smClock))
                targetConfig->perfState.targetClocks.smClock = setConfig->perfState.targetClocks.smClock;
            break;
        }

        case DCGM_FI_DEV_GPU_COMPUTE_MODE:
        {
            if (!DCGM_INT32_IS_BLANK(setConfig->computeMode))
                targetConfig->computeMode = setConfig->computeMode;

            break;
        }

        case DCGM_FI_SYSTEM_GPU_SYNC_BOOST:
        {
            if (!DCGM_INT32_IS_BLANK(setConfig->perfState.syncBoost))
                targetConfig->perfState.syncBoost = setConfig->perfState.syncBoost;
            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK:
        {
            // SetConfig already has the target workload power profiles set
            memcpy(targetConfig->workloadPowerProfiles,
                   setConfig->workloadPowerProfiles,
                   sizeof(targetConfig->workloadPowerProfiles));
            break;
        }

        default:
            log_error("Unhandled fieldId {}", fieldId);
            // Should never happen
            break;
    }

    return;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::SetConfigGpu(unsigned int gpuId,
                                             dcgmConfig_t *setConfig,
                                             DcgmConfigManagerStatusList *statusList)
{
    unsigned int multiPropertyRetCode = 0;
    dcgmReturn_t dcgmRet;
    dcgmConfig_t currentConfig;

    if (!m_aliveEntities.contains({ DCGM_FE_GPU, gpuId }))
    {
        statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_GPU_IS_LOST);
        return DCGM_ST_GPU_IS_LOST;
    }

    if (!setConfig)
    {
        statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_BADPARAM);
        return DCGM_ST_BADPARAM;
    }

    if (setConfig->version != dcgmConfig_version)
    {
        statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_VER_MISMATCH);
        return DCGM_ST_VER_MISMATCH;
    }

    if (!HasRequiredPrivileges())
    {
        log_debug("SetConfig not supported for non-root");
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_REQUIRES_ROOT);
        return DCGM_ST_REQUIRES_ROOT;
    }

    /* Most of the children of this function need the current config. Get it once */
    dcgmRet = GetCurrentConfigGpu(gpuId, &currentConfig);
    if (dcgmRet != DCGM_ST_OK)
    {
        log_error("Error {} from GetCurrentConfigGpu() of gpuId {}", dcgmRet, gpuId);
        return dcgmRet;
    }

    /* Set Ecc Mode */
    bool isResetNeeded = false;
    dcgmRet            = HelperSetEccMode(gpuId, setConfig, &currentConfig, &isResetNeeded);
    switch (dcgmRet)
    {
        // Treat GPU is lost as success and update the active config, since it will be re-applied when the GPU is
        // re-attached.
        case DCGM_ST_OK:
        case DCGM_ST_GPU_IS_LOST:
            HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_ECC_MODE, setConfig);
            break;
        default:
        {
            multiPropertyRetCode++;
            statusList->AddStatus(gpuId, DCGM_FI_DEV_ECC_MODE, dcgmRet);

            if ((dcgmRet != DCGM_ST_BADPARAM) && (dcgmRet != DCGM_ST_NOT_SUPPORTED))
            {
                HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_ECC_MODE, setConfig);
            }
        }
        break;
    }

    /* Check if GPU reset is needed after GPU reset */
    if (isResetNeeded)
    {
        log_info("Reset Needed for GPU ID: {}", gpuId);

        /* Best effort to enforce the config */
        HelperEnforceConfig(gpuId, statusList);
    }

    /* Set Power Limit */
    dcgmRet = HelperSetPowerLimit(gpuId, setConfig);
    switch (dcgmRet)
    {
        // Treat GPU is lost as success and update the active config, since it will be re-applied when the GPU is
        // re-attached.
        case DCGM_ST_OK:
        case DCGM_ST_GPU_IS_LOST:
            HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS, setConfig);
            break;
        default:
        {
            multiPropertyRetCode++;
            statusList->AddStatus(gpuId, DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS, dcgmRet);

            if ((dcgmRet != DCGM_ST_BADPARAM) && (dcgmRet != DCGM_ST_NOT_SUPPORTED))
            {
                HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS, setConfig);
            }
        }
        break;
    }

    /* Set Perf States */
    dcgmRet = HelperSetPerfState(gpuId, setConfig);
    switch (dcgmRet)
    {
        // Treat GPU is lost as success and update the active config, since it will be re-applied when the GPU is
        // re-attached.
        case DCGM_ST_OK:
        case DCGM_ST_GPU_IS_LOST:
            HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_SM_APP_CLOCK_HERTZ, setConfig);
            break;
        default:
        {
            multiPropertyRetCode++;
            statusList->AddStatus(gpuId, DCGM_FI_DEV_APP_SM_CLOCK, dcgmRet);
            statusList->AddStatus(gpuId, DCGM_FI_DEV_APP_MEM_CLOCK, dcgmRet);

            if ((dcgmRet != DCGM_ST_BADPARAM) && (dcgmRet != DCGM_ST_NOT_SUPPORTED))
                HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_SM_APP_CLOCK_HERTZ, setConfig);
        }
        break;
    }

    dcgmRet = HelperSetComputeMode(gpuId, setConfig);
    switch (dcgmRet)
    {
        // Treat GPU is lost as success and update the active config, since it will be re-applied when the GPU is
        // re-attached.
        case DCGM_ST_OK:
        case DCGM_ST_GPU_IS_LOST:
            HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_GPU_COMPUTE_MODE, setConfig);
            break;
        default:
        {
            multiPropertyRetCode++;
            statusList->AddStatus(gpuId, DCGM_FI_DEV_GPU_COMPUTE_MODE, dcgmRet);

            if ((dcgmRet != DCGM_ST_BADPARAM) && (dcgmRet != DCGM_ST_NOT_SUPPORTED))
                HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_GPU_COMPUTE_MODE, setConfig);
        }
        break;
    }

    /* Set Workload Power Profiles */
    dcgmcmWorkloadPowerProfile_t newCmWorkloadPowerProfiles {};
    bool needsMerge            = true;
    dcgmConfig_t *targetConfig = HelperGetTargetConfig(gpuId);
    dcgmConfig_t mergeConfig   = *setConfig;
    HelperGetWorkloadPowerProfiles(*targetConfig,
                                   currentConfig,
                                   *setConfig,
                                   mergeConfig.workloadPowerProfiles,
                                   needsMerge,
                                   newCmWorkloadPowerProfiles);
    dcgmRet = HelperSetWorkloadPowerProfiles(gpuId, newCmWorkloadPowerProfiles);
    switch (dcgmRet)
    {
        // Treat GPU is lost as success and update the active config, since it will be re-applied when the GPU is
        // re-attached.
        case DCGM_ST_OK:
        case DCGM_ST_GPU_IS_LOST:
            if (needsMerge)
            {
                HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK, &mergeConfig);
            }
            break;
        default:
        {
            multiPropertyRetCode++;
            statusList->AddStatus(gpuId, DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK, dcgmRet);

            if ((dcgmRet != DCGM_ST_BADPARAM) && (dcgmRet != DCGM_ST_NOT_SUPPORTED))
            {
                if (needsMerge)
                {
                    HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK, &mergeConfig);
                }
            }
        }
        break;
    }

    /* If any of the operation failed. Return it as specific error if all errors are the same */
    if (0 != multiPropertyRetCode)
    {
        return GetConsistentErrorCode(statusList);
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::GetCurrentConfigGpu(unsigned int gpuId, dcgmConfig_t *config)
{
    std::vector<dcgmGroupEntityPair_t> entities;
    std::vector<unsigned short> fieldIds;
    DcgmFvBuffer fvBuffer;
    dcgmReturn_t dcgmReturn;

    /* Blank out the values before we populate them */
    dcmBlankConfig(config, gpuId);

    dcgmGroupEntityPair_t entityPair;
    entityPair.entityGroupId = DCGM_FE_GPU;
    entityPair.entityId      = gpuId;
    entities.push_back(entityPair);

    fieldIds.push_back(DCGM_FI_DEV_ECC_MODE);
    fieldIds.push_back(DCGM_FI_DEV_MEMORY_APP_CLOCK_HERTZ);
    fieldIds.push_back(DCGM_FI_DEV_SM_APP_CLOCK_HERTZ);
    fieldIds.push_back(DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS);
    fieldIds.push_back(DCGM_FI_DEV_GPU_COMPUTE_MODE);
    fieldIds.push_back(DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK);

    dcgmReturn = mpCoreProxy.GetMultipleLatestLiveSamples(entities, fieldIds, &fvBuffer);
    if (dcgmReturn != DCGM_ST_OK)
    {
        log_error("Got error {} from GetMultipleLatestLiveSamples()", dcgmReturn);
        return dcgmReturn;
    }

    {
        DcgmLockGuard lockGuard(m_mutex);
        if (!m_aliveEntities.contains({ DCGM_FE_GPU, gpuId }))
        {
            return DCGM_ST_GPU_IS_LOST;
        }
    }

    config->gpuId = gpuId;

    dcgmBufferedFvCursor_t cursor = 0;
    dcgmBufferedFv_t *fv;
    for (fv = fvBuffer.GetNextFv(&cursor); fv; fv = fvBuffer.GetNextFv(&cursor))
    {
        if (fv->status != DCGM_ST_OK)
        {
            log_debug("Ignoring gpuId {} fieldId {} with status {}", fv->entityId, fv->fieldId, fv->status);
            continue;
        }

        switch (fv->fieldId)
        {
            case DCGM_FI_DEV_ECC_MODE:
                config->eccMode = nvcmvalue_int64_to_int32(fv->value.i64);
                break;

            case DCGM_FI_DEV_MEMORY_APP_CLOCK_HERTZ:
                config->perfState.targetClocks.memClock = fv->value.i64;
                break;

            case DCGM_FI_DEV_SM_APP_CLOCK_HERTZ:
                config->perfState.targetClocks.smClock = fv->value.i64;
                break;

            case DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS:
                config->powerLimit.type = DCGM_CONFIG_POWER_CAP_INDIVIDUAL;
                config->powerLimit.val  = nvcmvalue_double_to_int32(fv->value.dbl);
                break;

            case DCGM_FI_DEV_GPU_COMPUTE_MODE:
                config->computeMode = nvcmvalue_int64_to_int32(fv->value.i64);
                break;

            case DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK:
                memcpy(config->workloadPowerProfiles, fv->value.blob, sizeof(config->workloadPowerProfiles));
                break;

            default:
                log_error("Unexpected fieldId {}", fv->fieldId);
                break;
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::GetCurrentConfig(unsigned int groupId,
                                                 unsigned int *numConfigs,
                                                 dcgmConfig_t *configs,
                                                 DcgmConfigManagerStatusList *statusList)
{
    dcgmReturn_t dcgmReturn;
    unsigned int multiRetCode = 0;
    std::vector<unsigned int> gpuIds;

    if (!numConfigs || !configs || !statusList)
    {
        return DCGM_ST_BADPARAM;
    }
    *numConfigs = 0;

    if (!HasRequiredPrivileges())
    {
        log_debug("GetCurrentConfig not supported for non-root");
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_REQUIRES_ROOT);
        return DCGM_ST_REQUIRES_ROOT;
    }

    /* Get group's gpu ids */
    dcgmReturn = mpCoreProxy.GetGroupGpuIds(0, groupId, EntityListOption::ActiveOnly, gpuIds);
    if (dcgmReturn != DCGM_ST_OK)
    {
        /* Implies Invalid group ID */
        log_error("Config Get Err: Cannot get group Info from group id : {}", groupId);
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_BADPARAM);
        return DCGM_ST_BADPARAM;
    }

    /* Get number of gpus from the group */
    if (!gpuIds.size())
    {
        /* Implies group is not configured */
        log_error("Config Get Err: No GPUs configured for the group id : {}", groupId);
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_BADPARAM);
        return DCGM_ST_BADPARAM;
    }

    for (size_t i = 0; i < gpuIds.size(); ++i)
    {
        unsigned int gpuId;

        gpuId = gpuIds[i];

        dcgmReturn = GetCurrentConfigGpu(gpuId, &configs[*numConfigs]);
        if (dcgmReturn != DCGM_ST_OK)
            multiRetCode++;

        (*numConfigs)++;
    }

    /* Sync boost is no longer supported. Set it to BLANK */
    for (unsigned int i = 0; i < (*numConfigs); i++)
    {
        configs[i].perfState.syncBoost = DCGM_INT32_NOT_SUPPORTED;
    }

    if (multiRetCode != 0)
        return DCGM_ST_GENERIC_ERROR;
    else
        return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::GetTargetConfig(unsigned int groupId,
                                                unsigned int *numConfigs,
                                                dcgmConfig_t *configs,
                                                DcgmConfigManagerStatusList *statusList)
{
    unsigned int index;
    dcgmReturn_t multiRetCode;
    std::vector<unsigned int> gpuIds;
    dcgmReturn_t dcgmReturn;

    if (!HasRequiredPrivileges())
    {
        log_debug("GetTargetConfig not supported for non-root");
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_REQUIRES_ROOT);
        return DCGM_ST_REQUIRES_ROOT;
    }

    dcgmReturn = mpCoreProxy.GetGroupGpuIds(0, groupId, EntityListOption::ActiveOnly, gpuIds);
    if (dcgmReturn != DCGM_ST_OK)
    {
        log_error("Error {} from GetAllGroupIds", (int)dcgmReturn);
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_BADPARAM);
        return dcgmReturn;
    }

    /* Get number of gpus from thr group */
    if (!gpuIds.size())
    {
        /* Implies group is not configured */
        log_error("Config Get Err: No GPUs configured for the group id : {}", groupId);
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_BADPARAM);
        return DCGM_ST_BADPARAM;
    }

    std::vector<unsigned int> unexpectedGpus;
    unexpectedGpus.reserve(gpuIds.size());
    multiRetCode = DCGM_ST_OK;
    {
        /* Acquire the lock for the remainder of the function */
        DcgmLockGuard lockGuard(m_mutex);

        *numConfigs = 0;
        for (index = 0; index < gpuIds.size(); index++)
        {
            unsigned int gpuId         = gpuIds[index];
            dcgmConfig_t *activeConfig = HelperGetTargetConfig(gpuId);

            if (!m_aliveEntities.contains({ DCGM_FE_GPU, gpuId }))
            {
                statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_GPU_IS_LOST);
                multiRetCode = DCGM_ST_GPU_IS_LOST;
                continue;
            }

            if (!activeConfig)
            {
                unexpectedGpus.push_back(gpuId);
                statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_MEMORY);
                multiRetCode = DCGM_ST_MEMORY;
                continue;
            }

            memcpy(&configs[*numConfigs], activeConfig, sizeof(configs[0]));
            (*numConfigs)++;
        }
    }

    if (!unexpectedGpus.empty())
    {
        log_error("Unexpected NULL config for gpuIds: {}", fmt::join(unexpectedGpus, ", "));
    }

    return multiRetCode;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::HelperEnforceConfig(unsigned int gpuId, DcgmConfigManagerStatusList *statusList)
{
    dcgmReturn_t dcgmReturn;
    unsigned int multiPropertyRetCode = 0;

    /*
        activeConfig - the config that a user has set previously that we're going to enforce
        currentConfig - the current state of the GPUs from the cache manager
    */
    dcgmConfig_t *activeConfig = m_activeConfig[gpuId];
    if (!activeConfig)
    {
        statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_NOT_CONFIGURED);
        return DCGM_ST_NOT_CONFIGURED;
    }

    dcgmConfig_t currentConfig;
    dcgmReturn = GetCurrentConfigGpu(gpuId, &currentConfig);
    if (dcgmReturn != DCGM_ST_OK)
    {
        log_error("Unable to get the current configuration for gpuId {}. st {}", gpuId, dcgmReturn);
        statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, dcgmReturn);
        return dcgmReturn;
    }

    /* Set Ecc Mode */
    /* Always keep setting ECC mode as first. (might trigger GPU reset) */
    bool isResetNeeded = false;
    dcgmReturn         = HelperSetEccMode(gpuId, activeConfig, &currentConfig, &isResetNeeded);
    if (DCGM_ST_OK != dcgmReturn)
    {
        multiPropertyRetCode++;
        statusList->AddStatus(gpuId, DCGM_FI_DEV_ECC_MODE, dcgmReturn);
    }

    if (isResetNeeded)
    {
        log_warning("For GPU ID {}, reset can't be performed: {}", gpuId, dcgmReturn);

        multiPropertyRetCode++;
        statusList->AddStatus(gpuId, DCGM_FI_DEV_ECC_MODE, DCGM_ST_RESET_REQUIRED);
    }

    /* Set Power Limit */
    dcgmReturn = HelperSetPowerLimit(gpuId, activeConfig);
    if (DCGM_ST_OK != dcgmReturn)
    {
        multiPropertyRetCode++;
        statusList->AddStatus(gpuId, DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS, dcgmReturn);
    }

    /* Set Perf States */
    dcgmReturn = HelperSetPerfState(gpuId, activeConfig);
    if (DCGM_ST_OK != dcgmReturn)
    {
        multiPropertyRetCode++;
        statusList->AddStatus(gpuId, DCGM_FI_DEV_APP_SM_CLOCK, dcgmReturn);
        statusList->AddStatus(gpuId, DCGM_FI_DEV_APP_MEM_CLOCK, dcgmReturn);
    }

    /* Set Compute Mode */
    dcgmReturn = HelperSetComputeMode(gpuId, activeConfig);
    if (DCGM_ST_OK != dcgmReturn)
    {
        multiPropertyRetCode++;
        statusList->AddStatus(gpuId, DCGM_FI_DEV_GPU_COMPUTE_MODE, dcgmReturn);
    }

    /* Set Workload Power Profiles */
    unsigned int targetWorkloadPowerProfiles[DCGM_POWER_PROFILE_ARRAY_SIZE];
    dcgmcmWorkloadPowerProfile_t newCmWorkloadPowerProfiles;
    bool needsMerge; // this is irrelevant for this invocation because we're enforcing the target config
    HelperGetWorkloadPowerProfiles(*activeConfig,
                                   currentConfig,
                                   *activeConfig,
                                   targetWorkloadPowerProfiles,
                                   needsMerge,
                                   newCmWorkloadPowerProfiles);
    dcgmReturn = HelperSetWorkloadPowerProfiles(gpuId, newCmWorkloadPowerProfiles);
    if (DCGM_ST_OK != dcgmReturn)
    {
        multiPropertyRetCode++;
        statusList->AddStatus(gpuId, DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK, dcgmReturn);
    }

    /* If any of the operation failed. Return it as an generic error */
    if (0 != multiPropertyRetCode)
    {
        return DCGM_ST_GENERIC_ERROR;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::EnforceConfigGpu(unsigned int gpuId, DcgmConfigManagerStatusList *statusList)
{
    dcgmReturn_t dcgmRet;

    if (!HasRequiredPrivileges())
    {
        log_debug("EnforceConfig not supported for non-root");
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_REQUIRES_ROOT);
        return DCGM_ST_REQUIRES_ROOT;
    }

    if (gpuId >= DCGM_MAX_NUM_DEVICES)
    {
        log_error("EnforceConfigGpu got invalid gpuId {}", gpuId);
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_BADPARAM);
        return DCGM_ST_BADPARAM;
    }

    /* Get the lock for the remainder of this call */
    std::unique_ptr<DcgmLockGuard> lockGuard = std::make_unique<DcgmLockGuard>(m_mutex);

    if (!m_aliveEntities.contains({ DCGM_FE_GPU, gpuId }))
    {
        statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_GPU_IS_LOST);
        return DCGM_ST_GPU_IS_LOST;
    }

    dcgmRet = HelperEnforceConfig(gpuId, statusList);
    if (DCGM_ST_OK != dcgmRet)
    {
        lockGuard.reset(nullptr);
        log_error("Failed to enforce configuration for the GPU Id: {}. Error: {}", gpuId, dcgmRet);
        return dcgmRet;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
template <size_t N>
dcgmReturn_t DcgmConfigManager::HelperGetWorkloadPowerProfiles(
    dcgmConfig_t const &targetConfig,
    dcgmWorkloadPowerProfile_t const &newWorkloadPowerProfile,
    unsigned int (&mergedWorkloadPowerProfiles)[N],
    dcgmcmWorkloadPowerProfile_t &newCmWorkloadPowerProfiles)
{
    // Initialize the merged workload power profiles to the target config
    memcpy(mergedWorkloadPowerProfiles, targetConfig.workloadPowerProfiles, sizeof(mergedWorkloadPowerProfiles));

    // Switch on the underlying integer type: switching on an enum object whose value is not a
    // declared enumerator is undefined behavior and is diagnosed by -fsanitize=undefined
    // (trap-on-error yields SIGILL).
    using ActionInt                    = std::underlying_type_t<dcgmWorkloadProfileAction_t>;
    ActionInt const actionAsUnderlying = static_cast<ActionInt>(newWorkloadPowerProfile.action);
    switch (actionAsUnderlying)
    {
        case static_cast<ActionInt>(DCGM_WORKLOAD_PROFILE_ACTION_SET):
        {
            newCmWorkloadPowerProfiles.action = DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_SET;
            for (unsigned int i = 0; i < N; i++)
            {
                if (DCGM_INT32_IS_BLANK(mergedWorkloadPowerProfiles[i]))
                {
                    /* erase BLANK target before merging */
                    mergedWorkloadPowerProfiles[i] = 0;
                }
                mergedWorkloadPowerProfiles[i] |= newWorkloadPowerProfile.profileMask[i];
            }
            break;
        }
        case static_cast<ActionInt>(DCGM_WORKLOAD_PROFILE_ACTION_CLEAR):
        {
            newCmWorkloadPowerProfiles.action = DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_CLEAR;
            for (unsigned int i = 0; i < N; i++)
            {
                if (DCGM_INT32_IS_BLANK(mergedWorkloadPowerProfiles[i]))
                {
                    /* erase BLANK target before merging */
                    mergedWorkloadPowerProfiles[i] = 0;
                }
                // Clear the workload power profile according to the mask
                mergedWorkloadPowerProfiles[i] &= ~newWorkloadPowerProfile.profileMask[i];
            }
            break;
        }
        case static_cast<ActionInt>(DCGM_WORKLOAD_PROFILE_ACTION_SET_AND_OVERWRITE):
        {
            newCmWorkloadPowerProfiles.action = DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_SET_AND_OVERWRITE;
            memcpy(
                mergedWorkloadPowerProfiles, newWorkloadPowerProfile.profileMask, sizeof(mergedWorkloadPowerProfiles));
            break;
        }
        default:
        {
            log_error("Invalid workload power profile action used. Action: {}", actionAsUnderlying);
            return DCGM_ST_BADPARAM;
        }
    }

    memcpy(newCmWorkloadPowerProfiles.profileMask,
           newWorkloadPowerProfile.profileMask,
           sizeof(newCmWorkloadPowerProfiles.profileMask));

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::HelperSetWorkloadPowerProfileGpu(unsigned int gpuId,
                                                                 dcgmWorkloadPowerProfile_t *workloadPowerProfile)
{
    if (!m_aliveEntities.contains({ DCGM_FE_GPU, gpuId }))
    {
        return DCGM_ST_GPU_IS_LOST;
    }

    dcgmReturn_t dcgmRet = DCGM_ST_OK;
    dcgmcmWorkloadPowerProfile_t newCmWorkloadPowerProfiles {};
    dcgmConfig_t newConfig {};
    unsigned int targetWorkloadPowerProfiles[DCGM_POWER_PROFILE_ARRAY_SIZE];

    dcgmConfig_t *targetConfig = HelperGetTargetConfig(gpuId);

    dcgmRet = HelperGetWorkloadPowerProfiles(
        *targetConfig, *workloadPowerProfile, targetWorkloadPowerProfiles, newCmWorkloadPowerProfiles);
    if (DCGM_ST_OK != dcgmRet)
    {
        return dcgmRet;
    }

    dcgmRet = HelperSetWorkloadPowerProfiles(gpuId, newCmWorkloadPowerProfiles);
    if (DCGM_ST_OK != dcgmRet)
    {
        if ((dcgmRet == DCGM_ST_BADPARAM) || (dcgmRet == DCGM_ST_NOT_SUPPORTED))
        {
            return dcgmRet;
        }
    }

    dcmBlankConfig(&newConfig, gpuId);
    memcpy(newConfig.workloadPowerProfiles, targetWorkloadPowerProfiles, sizeof(newConfig.workloadPowerProfiles));

    // Merge the current config with the new config
    HelperMergeTargetConfiguration(gpuId, DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK, &newConfig);

    return dcgmRet;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::SetWorkloadPowerProfile(dcgmWorkloadPowerProfile_t *workloadPowerProfile)
{
    dcgmReturn_t dcgmReturn;
    std::vector<dcgmGroupEntityPair_t> entities;
    std::vector<unsigned int> gpuIds;
    unsigned int index;

    if (!HasRequiredPrivileges())
    {
        log_debug("SetConfig not supported for non-root");
        return DCGM_ST_REQUIRES_ROOT;
    }

    /* GroupId was already validated by the caller */
    dcgmReturn = mpCoreProxy.GetGroupEntities(workloadPowerProfile->groupId, EntityListOption::ActiveOnly, entities);
    if (dcgmReturn != DCGM_ST_OK)
    {
        log_debug("GetGroupEntities returned {} for groupId {}", dcgmReturn, workloadPowerProfile->groupId);
        return dcgmReturn;
    }

    for (index = 0; index < entities.size(); index++)
    {
        if (entities[index].entityGroupId != DCGM_FE_GPU)
            continue;

        gpuIds.push_back(entities[index].entityId);
    }

    /* Get number of gpus from the group */
    if (!gpuIds.size())
    {
        /* Implies group is not configured */
        log_error("No gpus configured for the group id : {}", workloadPowerProfile->groupId);
        return DCGM_ST_NOT_CONFIGURED;
    }


    /* For deferred logging */
    std::vector<std::pair<dcgm_field_eid_t, dcgmReturn_t>> failedSetWorkloadPowerProfile;
    failedSetWorkloadPowerProfile.reserve(gpuIds.size());

    /* Loop through the group to set configuration for each GPU */
    unsigned int errorCount   = 0;
    unsigned int maxNumErrors = static_cast<unsigned int>(gpuIds.size());
    std::unique_ptr<dcgm_config_status_t[]> statuses(new dcgm_config_status_t[maxNumErrors]);
    DcgmConfigManagerStatusList statusList(maxNumErrors, &errorCount, statuses.get());
    {
        /* Acquire the lock for the remainder of the function */
        DcgmLockGuard lockGuard(m_mutex);
        for (auto gpuId : gpuIds)
        {
            dcgmReturn = HelperSetWorkloadPowerProfileGpu(gpuId, workloadPowerProfile);
            if (DCGM_ST_OK != dcgmReturn)
            {
                failedSetWorkloadPowerProfile.push_back({ gpuId, dcgmReturn });
                statusList.AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, dcgmReturn);
            }
        }
    }

    /* Deferred logging */
    for (auto const &[gpuId, ret] : failedSetWorkloadPowerProfile)
    {
        log_error("Failed to set workload power profile for gpuId {}. Error: {}", gpuId, ret);
    }

    if (errorCount > 0)
    {
        return GetConsistentErrorCode(&statusList);
    }
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::SetSyncBoost(unsigned int /* gpuIdList */[],
                                             unsigned int count,
                                             dcgmConfig_t *setConfig,
                                             DcgmConfigManagerStatusList *statusList)
{
    if (DCGM_INT32_IS_BLANK(setConfig->perfState.syncBoost))
    {
        log_debug("syncBoost was blank");
        return DCGM_ST_OK;
    }

    if (count <= 1)
    {
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_GPU_SYNC_BOOST, DCGM_ST_BADPARAM);
        log_error("Error: At least two GPUs needed to set sync boost");
        return DCGM_ST_BADPARAM;
    }

    /* Sync boost is no longer supported */
    statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_GPU_SYNC_BOOST, DCGM_ST_NOT_SUPPORTED);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::SetConfig(unsigned int groupId,
                                          dcgmConfig_t *setConfig,
                                          DcgmConfigManagerStatusList *statusList)

{
    dcgmReturn_t dcgmReturn;
    std::vector<dcgmGroupEntityPair_t> entities;
    std::vector<unsigned int> gpuIds;
    unsigned int index;

    /* GroupId was already validated by the caller */
    dcgmReturn = mpCoreProxy.GetGroupEntities(groupId, EntityListOption::ActiveOnly, entities);
    if (dcgmReturn != DCGM_ST_OK)
    {
        log_debug("GetGroupEntities returned {} for groupId {}", dcgmReturn, groupId);
        return dcgmReturn;
    }

    /* Config manager only works on globals and GPUs. The sync boost call needs all GPU IDs in a contiguous array,
       so aggregate them in gpuIds[] */
    for (index = 0; index < entities.size(); index++)
    {
        if (entities[index].entityGroupId != DCGM_FE_NONE && entities[index].entityGroupId != DCGM_FE_GPU)
            continue;

        gpuIds.push_back(entities[index].entityId);
    }

    /* Get number of gpus from thr group */
    if (!gpuIds.size())
    {
        /* Implies group is not configured */
        log_error("Config Set Err: No gpus configured for the group id : {}", groupId);
        return DCGM_ST_NOT_CONFIGURED;
    }

    /* For deferred logging */
    std::pair<std::size_t, unsigned int> powerLimitDivided = { -1U, 0 };
    std::vector<std::pair<dcgm_field_eid_t, dcgmReturn_t>> failedSetConfig;
    failedSetConfig.reserve(gpuIds.size());

    int grpRetCode = 0;

    {
        /* Acquire the lock for the remainder of the function */
        DcgmLockGuard lockGuard(m_mutex);

        /* Check if group level power budget is specified */
        if (!DCGM_INT32_IS_BLANK(setConfig->powerLimit.val))
        {
            if (setConfig->powerLimit.type == DCGM_CONFIG_POWER_BUDGET_GROUP)
            {
                setConfig->powerLimit.type = DCGM_CONFIG_POWER_CAP_INDIVIDUAL;
                setConfig->powerLimit.val /= gpuIds.size();
                powerLimitDivided = { gpuIds.size(), setConfig->powerLimit.val };
            }
        }

        /* Loop through the group to set configuration for each GPU */
        for (index = 0; index < gpuIds.size(); index++)
        {
            unsigned int gpuId = gpuIds[index];
            dcgmReturn         = SetConfigGpu(gpuId, setConfig, statusList);
            if (DCGM_ST_OK != dcgmReturn)
            {
                failedSetConfig.push_back({ gpuId, dcgmReturn });
                grpRetCode++;
            }
        }

        /* Special handling for sync boost */
        dcgmReturn = SetSyncBoost(&gpuIds[0], gpuIds.size(), setConfig, statusList);
        if (DCGM_ST_OK != dcgmReturn)
        {
            grpRetCode++;
        }
    }

    if (powerLimitDivided.first != -1U)
    {
        log_debug("Divided our group power limit by {}. is now {}", powerLimitDivided.first, powerLimitDivided.second);
    }
    for (auto const &[gpuId, ret] : failedSetConfig)
    {
        log_error("Failed to set config for gpuId {}. Error: {}", gpuId, ret);
    }

    /* If any of the operation failed. Return specific error if consistent */
    if (grpRetCode)
    {
        return GetConsistentErrorCode(statusList);
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::EnforceConfigGroup(unsigned int groupId, DcgmConfigManagerStatusList *statusList)

{
    int index;
    unsigned int grpRetCode = 0;
    std::vector<dcgmGroupEntityPair_t> entities;
    std::vector<unsigned int> gpuIds;
    dcgmReturn_t dcgmReturn;

    /* The caller already verified and updated the groupId */

    dcgmReturn = mpCoreProxy.GetGroupEntities(groupId, EntityListOption::ActiveOnly, entities);
    if (dcgmReturn != DCGM_ST_OK)
    {
        log_error("Error {} from GetGroupEntities()", (int)dcgmReturn);
        return dcgmReturn;
    }

    /* Config manager only works on globals and GPUs. The sync boost call needs all GPU IDs in a contiguous array,
       so aggregate them in gpuIds[] */
    for (index = 0; index < (int)entities.size(); index++)
    {
        if (entities[index].entityGroupId != DCGM_FE_NONE && entities[index].entityGroupId != DCGM_FE_GPU)
            continue;

        gpuIds.push_back(entities[index].entityId);
    }

    if (!gpuIds.size())
    {
        /* Implies group is not configured */
        log_error("Config Enforce Err: No GPUs configured for the group id : {}", groupId);
        return DCGM_ST_NOT_CONFIGURED;
    }

    /* Acquire the lock for the remainder of the function */
    DcgmLockGuard lockGuard(m_mutex);

    /* Loop through the group to set configuration for each GPU */
    for (index = 0; index < (int)gpuIds.size(); index++)
    {
        unsigned int gpuId;
        gpuId      = gpuIds[index];
        dcgmReturn = EnforceConfigGpu(gpuId, statusList);
        if (DCGM_ST_OK != dcgmReturn)
        {
            grpRetCode++;
        }
    }

    if (0 == grpRetCode)
        return DCGM_ST_OK;
    else
        return DCGM_ST_GENERIC_ERROR;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::ResetConfigGpu(unsigned int gpuId, DcgmConfigManagerStatusList *statusList)
{
    if (gpuId >= DCGM_MAX_NUM_DEVICES)
    {
        log_error("ResetConfigGpu got invalid gpuId {}", gpuId);
        statusList->AddStatus(DCGM_INT32_BLANK, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_BADPARAM);
        return DCGM_ST_BADPARAM;
    }

    dcgmConfig_t *configToFree = nullptr;

    {
        DcgmLockGuard lockGuard(m_mutex);

        if (!m_aliveEntities.contains({ DCGM_FE_GPU, gpuId }))
        {
            statusList->AddStatus(gpuId, DCGM_FI_SYSTEM_FIELD_UNKNOWN, DCGM_ST_GPU_IS_LOST);
            return DCGM_ST_GPU_IS_LOST;
        }

        configToFree          = m_activeConfig[gpuId];
        m_activeConfig[gpuId] = nullptr;
    }

    if (configToFree != nullptr)
    {
        free(configToFree);
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmConfigManager::ResetConfig(unsigned int groupId, DcgmConfigManagerStatusList *statusList)
{
    dcgmReturn_t dcgmReturn;
    std::vector<dcgmGroupEntityPair_t> entities;
    std::vector<unsigned int> gpuIds;

    /* The caller already verified and updated the groupId */

    dcgmReturn = mpCoreProxy.GetGroupEntities(groupId, EntityListOption::ActiveOnly, entities);
    if (dcgmReturn != DCGM_ST_OK)
    {
        log_error("Error {} from GetGroupEntities()", (int)dcgmReturn);
        return dcgmReturn;
    }

    for (auto const &entity : entities)
    {
        if (entity.entityGroupId != DCGM_FE_NONE && entity.entityGroupId != DCGM_FE_GPU)
        {
            continue;
        }

        gpuIds.push_back(entity.entityId);
    }

    if (gpuIds.empty())
    {
        /* Implies group is not configured */
        log_error("Config Reset Err: No GPUs configured for the group id : {}", groupId);
        return DCGM_ST_NOT_CONFIGURED;
    }

    unsigned int grpRetCode = 0;

    for (unsigned int gpuId : gpuIds)
    {
        dcgmReturn = ResetConfigGpu(gpuId, statusList);
        if (DCGM_ST_OK != dcgmReturn)
        {
            log_error("GPU {} ResetConfigGpu returned {}", gpuId, dcgmReturn);
            grpRetCode++;
        }
    }


    if (0 == grpRetCode)
    {
        log_debug("GPU ResetConfigGpu succeeded for GPUs {}", gpuIds);
        return DCGM_ST_OK;
    }

    return GetConsistentErrorCode(statusList);
}

// Explicit template instantiations for DCGM_POWER_PROFILE_ARRAY_SIZE
template dcgmReturn_t DcgmConfigManager::HelperGetWorkloadPowerProfiles<DCGM_POWER_PROFILE_ARRAY_SIZE>(
    dcgmConfig_t const &targetConfig,
    dcgmConfig_t const &currentConfig,
    dcgmConfig_t const &newConfig,
    unsigned int (&mergedWorkloadPowerProfiles)[DCGM_POWER_PROFILE_ARRAY_SIZE],
    bool &needsMerge,
    dcgmcmWorkloadPowerProfile_t &newCmWorkloadPowerProfiles);

template dcgmReturn_t DcgmConfigManager::HelperGetWorkloadPowerProfiles<DCGM_POWER_PROFILE_ARRAY_SIZE>(
    dcgmConfig_t const &targetConfig,
    dcgmWorkloadPowerProfile_t const &workloadPowerProfile,
    unsigned int (&mergedWorkloadPowerProfiles)[DCGM_POWER_PROFILE_ARRAY_SIZE],
    dcgmcmWorkloadPowerProfile_t &newCmWorkloadPowerProfiles);

/*****************************************************************************/

dcgmReturn_t DcgmConfigManager::AttachGpus()
{
    unsigned int groupId = DCGM_GROUP_ALL_GPUS;
    if (auto ret = mpCoreProxy.VerifyAndUpdateGroupId(&groupId); DCGM_ST_OK != ret)
    {
        log_error("Error: Bad group id parameter {}, ret: {}", groupId, ret);
        return ret;
    }

    std::vector<dcgmGroupEntityPair_t> entities;
    if (auto ret = mpCoreProxy.GetGroupEntities(groupId, EntityListOption::ActiveOnly, entities); ret != DCGM_ST_OK)
    {
        log_error("GetGroupEntities returned {} for all gpus group.", ret);
        return ret;
    }

    unsigned int errorCount   = 0;
    unsigned int maxNumErrors = static_cast<unsigned int>(entities.size());
    std::vector<dcgm_config_status_t> statuses(maxNumErrors);

    /* For deferred logging */
    std::vector<dcgm_field_eid_t> skippedNoConfig;
    skippedNoConfig.reserve(entities.size());
    std::vector<dcgm_field_eid_t> resetConfig;
    resetConfig.reserve(entities.size());
    std::vector<std::pair<dcgm_field_eid_t, dcgmReturn_t>> failedReset;
    failedReset.reserve(entities.size());

    dcgmConfig_t *configToFree[DCGM_MAX_NUM_DEVICES] = { nullptr };
    DcgmConfigManagerStatusList statusList(maxNumErrors, &errorCount, statuses.data());
    {
        DcgmLockGuard lockGuard(m_mutex);
        for (auto const &[entityGroupId, entityId] : entities)
        {
            if (entityGroupId != DCGM_FE_GPU || entityId >= DCGM_MAX_NUM_DEVICES)
            {
                continue;
            }

            m_aliveEntities.insert({ DCGM_FE_GPU, entityId });
            if (m_activeConfig[entityId] == nullptr)
            {
                skippedNoConfig.push_back(entityId);
                continue;
            }

            auto ret = HelperEnforceConfig(entityId, &statusList);
            if (DCGM_ST_OK != ret)
            {
                failedReset.push_back({ entityId, ret });
            }
            else
            {
                resetConfig.push_back(entityId);
            }
        }

        // Remove configurations for GPUs that are not reattached, preventing them from being applied in the future.
        for (unsigned int i = 0; i < DCGM_MAX_NUM_DEVICES; i++)
        {
            configToFree[i] = nullptr;
            if (m_activeConfig[i] == nullptr)
            {
                continue;
            }
            if (!m_aliveEntities.contains({ DCGM_FE_GPU, i }))
            {
                configToFree[i]   = m_activeConfig[i];
                m_activeConfig[i] = nullptr;
            }
        }
    }

    /* Deferred logging */
    for (auto const &gpuId : skippedNoConfig)
    {
        log_debug("GPU id {} has not set config, skipping", gpuId);
    }
    for (auto const &[gpuId, ret] : failedReset)
    {
        log_error("Error: Failed to reset config for GPU id {}, ret: {}", gpuId, ret);
    }
    for (auto const &gpuId : resetConfig)
    {
        log_debug("Reset config for GPU id {}", gpuId);
    }

    for (unsigned int i = 0; i < DCGM_MAX_NUM_DEVICES; i++)
    {
        if (configToFree[i])
        {
            free(configToFree[i]);
        }
    }

    if (errorCount > 0)
    {
        return GetConsistentErrorCode(&statusList);
    }
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmConfigManager::DetachGpus()
{
    DcgmLockGuard lockGuard(m_mutex);
    // Clear the GPUs from the alive entities set so that the following operations can be correctly blocked due to GPU
    // is lost.
    std::erase_if(m_aliveEntities, [](auto const &entity) { return entity.entityGroupId == DCGM_FE_GPU; });
    return DCGM_ST_OK;
}
