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
#include "DcgmCacheManager.h"
#include "DcgmCMUtils.h"
#include "DcgmGpuInstance.h"
#include "DcgmHostEngineHandler.h"
#include "DcgmMutex.h"
#include "DcgmNvLinkCachedWatch.h"
#include "DcgmProfiles.h"
#include "DcgmTopology.hpp"
#include "DcgmVgpu.hpp"
#include "DeferredPrmCounterApply.h"
#include "MurmurHash3.h"
#include "NvmlTaskRunner.hpp"
#include "dcgm_errors.h"
#include "dcgm_fields.h"
#include "dcgm_nvml.h"
#include "dcgm_prm_structs.h"
#include "dcgm_structs.h"
#include "dcgm_structs_internal.h"
#include "nvcmvalue.h"
#include <DcgmException.hpp>
#include <DcgmStringHelpers.h>
#include <DcgmUtilities.h>
#include <Defer.hpp>
#include <TimeLib.hpp>
#include <atomic>
#include <cstdint>
#include <dcgm_agent.h>
#include <dcgm_nvswitch_structs.h>

#include <fmt/chrono.h>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define DRIVER_VERSION_510 510

/*****************************************************************************/
/* Conditional / Debug Features */
//#define DEBUG_UPDATE_LOOP 1

/*****************************************************************************/
/*****************************************************************************/
/* Hash callbacks for m_entityWatchHashTable */
static unsigned int entityKeyHashCB(const void *key)
{
    unsigned int retVal = 0;

    /* We're passing address to key because the pointer passed in is the actual value */
    MurmurHash3_x86_32(&key, sizeof(key), 0, &retVal);
    return retVal;
}

/* Comparison callbacks for m_entityWatchHashTable */
static int entityKeyCmpCB(const void *key1, const void *key2)
{
    if (key1 == key2)
        return 1; /* Yes. The caller expects 1 for == */
    else
        return 0;
}

namespace
{

using namespace DcgmNs::Cache;

std::atomic_uint64_t g_nextWatchGeneration { 1 };

/**
 * Key that identifies one deferred PRM TLV hardware read.
 */
struct PrmTlvReadKey
{
    dcgm_field_eid_t linkEntityId; //!< DCGM FE_LINK entity ID to read.
    uint32_t registerId;           //!< PRM register ID used to build the TLV request.
    uint32_t groupId;              //!< PRM group ID used to build the TLV request.

    auto operator<=>(PrmTlvReadKey const &) const = default;
};

/**
 * Deferred PRM TLV read request and the representative field that triggered it.
 */
struct DeferredPrmTlvRead
{
    PrmTlvReadKey key;      //!< Hardware-read key shared by fields in the same PRM register group.
    unsigned short fieldId; //!< Representative DCGM field ID for the deferred read.
};

/**
 * Key that identifies one deferred PRM counter hardware read.
 */
struct PrmCounterReadKey
{
    dcgm_field_eid_t linkEntityId; //!< DCGM FE_LINK entity ID to read.
    unsigned int localPort;        //!< NVML PRM local port for the entity and field contract.
    nvmlPRMCounterId_t counterId;  //!< NVML PRM counter ID to read.
    unsigned short fieldId;        //!< DCGM field ID represented by this counter read.

    auto operator<=>(PrmCounterReadKey const &) const = default;
};

size_t constexpr MaxPrmTlvCoveredFields      = 8;
size_t constexpr PrmTlvRecoveryCoveredFields = 4;
size_t constexpr PrmTlvPhysicalCoveredFields = 2;
size_t constexpr PrmTlvPlrCoveredFields      = 7;
static_assert(MaxPrmTlvCoveredFields >= PrmTlvRecoveryCoveredFields);
static_assert(MaxPrmTlvCoveredFields >= PrmTlvPhysicalCoveredFields);
static_assert(MaxPrmTlvCoveredFields >= PrmTlvPlrCoveredFields);

std::optional<DeferredPrmTlvRead> TryGetDeferredPrmTlvRead(dcgm_field_eid_t linkEntityId, unsigned short fieldId);

std::optional<nvmlPRMCounterId_t> GetPrmCounterId(unsigned short fieldId);

std::optional<PrmCounterReadKey> TryGetDeferredPrmCounterRead(dcgm_field_eid_t linkEntityId, unsigned short fieldId);

using DcgmNs::Cache::ShouldOmitDualPublishSiblingFromBatch;
using DcgmNs::Cache::TryGetDualPublishSiblingFieldId;

template <typename Callback>
void ForEachPrmTlvCoveredFieldId(unsigned short fieldId, Callback &&callback);

std::optional<uint64_t> FindExpectedWatchGeneration(
    std::span<std::pair<unsigned short, uint64_t> const> expectedGenerations,
    unsigned short fieldId);

struct PrmCounterReadResult
{
    int64_t value           = DCGM_INT64_BLANK;
    nvmlReturn_t nvmlStatus = NVML_ERROR_UNKNOWN;
    dcgmReturn_t liveStatus = DCGM_ST_NVML_ERROR;
};

/**
 * Deferred link-state result fields used for debug logging.
 */
struct NvLinkStateCachedWatchLog
{
    nvmlReturn_t nvmlReturn  = NVML_SUCCESS; //!< Top-level NVML call status.
    nvmlReturn_t fieldReturn = NVML_SUCCESS; //!< Per-field NVML status.
    unsigned int scopeId     = 0;            //!< Raw NVML scope ID requested.
};

/**
 * Deferred BER result fields used for debug logging.
 */
struct NvLinkBerCachedWatchLog
{
    nvmlReturn_t nvmlReturn  = NVML_SUCCESS; //!< Top-level NVML call status.
    nvmlReturn_t fieldReturn = NVML_SUCCESS; //!< Per-field NVML status.
    unsigned int nvmlFieldId = 0;            //!< Raw NVML field ID requested.
};

/**
 * Deferred error-counter result fields used for debug logging.
 */
struct NvLinkErrorCounterCachedWatchLog
{
    nvmlReturn_t nvmlReturn  = NVML_SUCCESS; //!< Top-level NVML call status.
    nvmlReturn_t fieldReturn = NVML_SUCCESS; //!< Per-field NVML status.
    unsigned int scopeId     = 0;            //!< Raw NVML scope ID requested.
    unsigned int nvmlFieldId = 0;            //!< Raw NVML field ID requested.
};

/**
 * Deferred bandwidth result fields used for debug logging.
 */
struct NvLinkBandwidthCachedWatchLog
{
    NvLinkBandwidthLogReason type;           //!< Reason for the log entry.
    nvmlReturn_t nvmlReturn  = NVML_SUCCESS; //!< NVML status associated with the log entry.
    unsigned int nvmlFieldId = 0;            //!< Raw NVML field ID associated with the log entry.
};

/**
 * Production reader for batched raw NVLink state field-values.
 */
class DcgmNvLinkStateNvmlReader : public DcgmNvLinkStateReader
{
public:
    bool CanRead(bool nvmlLoaded, bool skipDriverCalls) const override
    {
        return nvmlLoaded && !skipDriverCalls;
    }

    std::map<DcgmNvLinkStateReadKey, DcgmNvLinkStateRawResult> ReadBatch(
        NvmlTaskRunner &nvmlDriver,
        SafeNvmlHandle safeNvmlDevice,
        std::span<DcgmNvLinkStateReadSpec const> readSpecs) override
    {
        std::map<DcgmNvLinkStateReadKey, DcgmNvLinkStateRawResult> results;
        std::vector<nvmlFieldValue_t> fieldValues;
        std::vector<DcgmNvLinkStateReadKey> requestedKeys;
        fieldValues.reserve(readSpecs.size());
        requestedKeys.reserve(readSpecs.size());

        for (auto const &readSpec : readSpecs)
        {
            results.emplace(readSpec.key, DcgmNvLinkStateRawResult {});

            nvmlFieldValue_t fieldValue {};
            fieldValue.fieldId = NVML_FI_DEV_NVLINK_GET_STATE;
            fieldValue.scopeId = readSpec.key.scopeId;
            fieldValues.push_back(fieldValue);
            requestedKeys.push_back(readSpec.key);
        }

        for (auto const chunk : BuildNvmlFieldValueChunks(fieldValues.size()))
        {
            auto const readResult
                = ReadNvmlFieldValues(std::span(fieldValues).subspan(chunk.offset, chunk.size),
                                      [&](unsigned int count, nvmlFieldValue_t *values) {
                                          return nvmlDriver.NvmlDeviceGetFieldValues(safeNvmlDevice, count, values);
                                      });
            nvmlReturn_t const nvmlReturn = readResult ? NVML_SUCCESS : readResult.error();

            for (size_t i = chunk.offset; i < chunk.offset + chunk.size; ++i)
            {
                auto result = results.find(requestedKeys[i]);
                if (result == results.end())
                {
                    continue;
                }

                result->second.nvmlReturn = nvmlReturn;
                if (nvmlReturn == NVML_SUCCESS)
                {
                    result->second.state = fieldValues[i];
                }
            }
        }

        return results;
    }
};

/**
 * Create the production raw NVLink state reader.
 *
 * @return Reader used by the default cache-manager constructor.
 */
std::unique_ptr<DcgmNvLinkStateReader> MakeDefaultNvLinkStateReader()
{
    return std::make_unique<DcgmNvLinkStateNvmlReader>();
}

/**
 * Production reader for Hopper raw NVLink error-counter field-values.
 */
class DcgmNvLinkErrorCounterNvmlReader : public DcgmNvLinkErrorCounterReader
{
public:
    bool CanRead(bool nvmlLoaded, bool skipDriverCalls) const override
    {
        return nvmlLoaded && !skipDriverCalls;
    }

    std::map<DcgmNvLinkErrorCounterReadKey, DcgmNvLinkErrorCounterRawResult> ReadBatch(
        NvmlTaskRunner &nvmlDriver,
        SafeNvmlHandle safeNvmlDevice,
        std::span<DcgmNvLinkErrorCounterReadSpec const> readSpecs) override
    {
        std::map<DcgmNvLinkErrorCounterReadKey, DcgmNvLinkErrorCounterRawResult> results;
        std::vector<nvmlFieldValue_t> fieldValues;
        std::vector<DcgmNvLinkErrorCounterReadKey> requestedKeys;
        fieldValues.reserve(readSpecs.size());
        requestedKeys.reserve(readSpecs.size());

        for (auto const &readSpec : readSpecs)
        {
            results.emplace(readSpec.key, DcgmNvLinkErrorCounterRawResult {});

            nvmlFieldValue_t fieldValue {};
            fieldValue.fieldId = readSpec.key.nvmlFieldId;
            fieldValue.scopeId = readSpec.key.scopeId;
            fieldValues.push_back(fieldValue);
            requestedKeys.push_back(readSpec.key);
        }

        for (auto const chunk : BuildNvmlFieldValueChunks(fieldValues.size()))
        {
            auto const readResult
                = ReadNvmlFieldValues(std::span(fieldValues).subspan(chunk.offset, chunk.size),
                                      [&](unsigned int count, nvmlFieldValue_t *values) {
                                          return nvmlDriver.NvmlDeviceGetFieldValues(safeNvmlDevice, count, values);
                                      });
            nvmlReturn_t const nvmlReturn = readResult ? NVML_SUCCESS : readResult.error();

            for (size_t i = chunk.offset; i < chunk.offset + chunk.size; ++i)
            {
                auto result = results.find(requestedKeys[i]);
                if (result == results.end())
                {
                    continue;
                }

                result->second.nvmlReturn = nvmlReturn;
                if (nvmlReturn == NVML_SUCCESS)
                {
                    result->second.value = fieldValues[i];
                }
            }
        }

        return results;
    }
};

/**
 * Create the production raw NVLink error-counter reader.
 *
 * @return Reader used by the default cache-manager constructor.
 */
std::unique_ptr<DcgmNvLinkErrorCounterReader> MakeDefaultNvLinkErrorCounterReader()
{
    return std::make_unique<DcgmNvLinkErrorCounterNvmlReader>();
}

/**
 * Production reader for raw NVLink bandwidth field-values.
 */
class DcgmNvLinkBandwidthNvmlReader : public DcgmNvLinkBandwidthReader
{
public:
    bool CanRead(bool driverIsR450OrNewer, bool nvmlLoaded, bool skipDriverCalls) const override
    {
        return driverIsR450OrNewer && nvmlLoaded && !skipDriverCalls;
    }

    DcgmNvLinkBandwidthRawResult Read(NvmlTaskRunner &nvmlDriver,
                                      SafeNvmlHandle safeNvmlDevice,
                                      DcgmNvLinkBandwidthReadKey key,
                                      uint8_t directionMask) override
    {
        std::array<DcgmNvLinkBandwidthReadSpec, 1> const readSpecs = {
            DcgmNvLinkBandwidthReadSpec { .key = key, .directionMask = directionMask },
        };
        auto results = ReadBatch(nvmlDriver, safeNvmlDevice, readSpecs);
        if (auto result = results.find(key); result != results.end())
        {
            return result->second;
        }
        return {};
    }

    std::map<DcgmNvLinkBandwidthReadKey, DcgmNvLinkBandwidthRawResult> ReadBatch(
        NvmlTaskRunner &nvmlDriver,
        SafeNvmlHandle safeNvmlDevice,
        std::span<DcgmNvLinkBandwidthReadSpec const> readSpecs) override
    {
        std::map<DcgmNvLinkBandwidthReadKey, DcgmNvLinkBandwidthRawResult> results;
        std::vector<nvmlFieldValue_t> fieldValues;
        std::vector<std::pair<DcgmNvLinkBandwidthReadKey, unsigned int>> requestedFields;
        fieldValues.reserve(readSpecs.size() * 2);
        requestedFields.reserve(readSpecs.size() * 2);

        auto addRawField = [&](DcgmNvLinkBandwidthReadKey key, unsigned int nvmlFieldId) {
            nvmlFieldValue_t fieldValue {};
            fieldValue.fieldId = nvmlFieldId;
            fieldValue.scopeId = key.scopeId;
            fieldValues.push_back(fieldValue);
            requestedFields.emplace_back(key, nvmlFieldId);
        };

        for (auto const &readSpec : readSpecs)
        {
            results.emplace(readSpec.key, DcgmNvLinkBandwidthRawResult {});

            if (readSpec.directionMask & DcgmNvLinkBandwidthDirectionRx)
            {
                addRawField(readSpec.key, NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX);
            }

            if (readSpec.directionMask & DcgmNvLinkBandwidthDirectionTx)
            {
                addRawField(readSpec.key, NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX);
            }
        }

        if (fieldValues.empty())
        {
            return results;
        }

        for (auto const chunk : BuildNvmlFieldValueChunks(fieldValues.size()))
        {
            auto const readResult
                = ReadNvmlFieldValues(std::span(fieldValues).subspan(chunk.offset, chunk.size),
                                      [&](unsigned int count, nvmlFieldValue_t *values) {
                                          return nvmlDriver.NvmlDeviceGetFieldValues(safeNvmlDevice, count, values);
                                      });
            nvmlReturn_t const nvmlReturn = readResult ? NVML_SUCCESS : readResult.error();

            for (size_t i = chunk.offset; i < chunk.offset + chunk.size; ++i)
            {
                auto result = results.find(requestedFields[i].first);
                if (result == results.end())
                {
                    continue;
                }

                if (result->second.nvmlReturn == NVML_ERROR_UNKNOWN || nvmlReturn != NVML_SUCCESS)
                {
                    result->second.nvmlReturn = nvmlReturn;
                }
                if (nvmlReturn != NVML_SUCCESS)
                {
                    continue;
                }

                switch (requestedFields[i].second)
                {
                    case NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX:
                        result->second.rx = fieldValues[i];
                        break;
                    case NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX:
                        result->second.tx = fieldValues[i];
                        break;
                }
            }
        }

        return results;
    }
};

/**
 * Create the production raw NVLink bandwidth reader.
 *
 * @return Reader used by the default cache-manager constructor.
 */
std::unique_ptr<DcgmNvLinkBandwidthReader> MakeDefaultNvLinkBandwidthReader()
{
    return std::make_unique<DcgmNvLinkBandwidthNvmlReader>();
}

/**
 * Production reader for raw NVLink BER field-values.
 */
class DcgmNvLinkBerNvmlReader : public DcgmNvLinkBerReader
{
public:
    bool CanRead(bool nvmlLoaded, bool skipDriverCalls) const override
    {
        return nvmlLoaded && !skipDriverCalls;
    }

    DcgmNvLinkBerRawResult Read(NvmlTaskRunner &nvmlDriver,
                                SafeNvmlHandle safeNvmlDevice,
                                DcgmNvLinkBerReadKey,
                                bool isNvLink5OrNewer,
                                uint8_t fieldMask) override
    {
        DcgmNvLinkBerRawResult result;
        std::array<nvmlFieldValue_t, 2> fieldValues {};
        unsigned int fieldValueCount = 0;

        auto addRawField = [&](unsigned short nvmlFieldId) {
            fieldValues[fieldValueCount].fieldId = nvmlFieldId;
            if (isNvLink5OrNewer && NvmlFieldRequiresNvLinkAggregate(nvmlFieldId))
            {
                fieldValues[fieldValueCount].scopeId = std::numeric_limits<unsigned>::max();
            }
            ++fieldValueCount;
        };

        if (fieldMask & DcgmNvLinkBerFieldSymbol)
        {
            addRawField(NVML_FI_DEV_NVLINK_COUNT_SYMBOL_BER);
        }

        if (fieldMask & DcgmNvLinkBerFieldEffective)
        {
            addRawField(NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_BER);
        }

        if (fieldValueCount == 0)
        {
            return result;
        }

        if (fieldValueCount > fieldValues.size())
        {
            log_debug(
                "NVLink BER request field-value count {} exceeds buffer size {}.", fieldValueCount, fieldValues.size());
            return result;
        }

        if (safeNvmlDevice.nvmlDevice == nullptr)
        {
            result.nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
        }
        else
        {
            auto const readResult = ReadNvmlFieldValues(
                std::span(fieldValues).first(fieldValueCount), [&](unsigned int count, nvmlFieldValue_t *values) {
                    return nvmlDriver.NvmlDeviceGetFieldValues(safeNvmlDevice, count, values);
                });
            result.nvmlReturn = readResult ? NVML_SUCCESS : readResult.error();
        }

        for (unsigned int i = 0; i < fieldValueCount; ++i)
        {
            if (fieldValues[i].fieldId == NVML_FI_DEV_NVLINK_COUNT_SYMBOL_BER)
            {
                result.symbol = fieldValues[i];
            }
            else if (fieldValues[i].fieldId == NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_BER)
            {
                result.effective = fieldValues[i];
            }
        }

        return result;
    }
};

/**
 * Create the production raw NVLink BER reader.
 *
 * @return Reader used by the default cache-manager constructor.
 */
std::unique_ptr<DcgmNvLinkBerReader> MakeDefaultNvLinkBerReader()
{
    return std::make_unique<DcgmNvLinkBerNvmlReader>();
}

/**
 * Read a batch of PRM counter requests for one GPU.
 *
 * @param[in] nvmlDriver NVML task runner used for backend calls.
 * @param[in] gpuId DCGM GPU ID associated with the requests.
 * @param[in] safeNvmlDevice NVML device handle to query.
 * @param[in] requests PRM counter keys to read.
 * @return PRM counter results keyed by request.
 */
std::map<PrmCounterReadKey, PrmCounterReadResult> ReadNvLinkPrmCounterBatch(NvmlTaskRunner &nvmlDriver,
                                                                            unsigned int gpuId,
                                                                            SafeNvmlHandle safeNvmlDevice,
                                                                            std::span<PrmCounterReadKey const> requests)
{
    std::map<PrmCounterReadKey, PrmCounterReadResult> results;
    std::vector<nvmlPRMCounter_v1_t> counters(requests.size());

    for (size_t i = 0; i < requests.size(); ++i)
    {
        auto const &request          = requests[i];
        counters[i].inData.localPort = request.localPort;
        counters[i].counterId        = request.counterId;
        results.emplace(request, PrmCounterReadResult {});
    }

    nvmlPRMCounterList_v1_t counterList {};
    counterList.numCounters   = counters.size();
    counterList.counters      = counters.data();
    auto const requestedCount = counterList.numCounters;

    log_debug("Reading PRM counter batch for GPU {}, requestCount {}", gpuId, requests.size());
    if (nvmlReturn_t const nvmlResult = nvmlDriver.NvmlDeviceReadPRMCounters_v1(safeNvmlDevice, &counterList);
        nvmlResult != NVML_SUCCESS)
    {
        for (auto &result : results)
        {
            result.second.value      = NvmlErrorToInt64Value(nvmlResult);
            result.second.nvmlStatus = nvmlResult;
            result.second.liveStatus = DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlResult);
        }
        return results;
    }

    if (!counterList.counters)
    {
        log_warning("NVML returned success but no PRM counter array for GPU {}", gpuId);
        return results;
    }

    if (counterList.numCounters > requestedCount)
    {
        log_warning("NVML returned {} PRM counters for GPU {} after {} were requested",
                    counterList.numCounters,
                    gpuId,
                    requestedCount);
        return results;
    }

    auto const returnedCount = counterList.numCounters;
    if (returnedCount != requestedCount)
    {
        log_warning(
            "NVML returned {} PRM counters for GPU {} after {} were requested", returnedCount, gpuId, requestedCount);
    }

    std::map<std::pair<unsigned int, unsigned int>, unsigned int> resultIdentityCounts;
    for (unsigned int i = 0; i < returnedCount; ++i)
    {
        auto const &counterResult = counterList.counters[i];
        auto const identity       = std::pair { counterResult.inData.localPort, counterResult.counterId };
        ++resultIdentityCounts[identity];
    }

    for (unsigned int i = 0; i < returnedCount; ++i)
    {
        auto const &counterResult = counterList.counters[i];
        auto const identity       = std::pair { counterResult.inData.localPort, counterResult.counterId };
        if (resultIdentityCounts[identity] != 1)
        {
            continue;
        }

        auto requestIt = std::find_if(results.begin(), results.end(), [&identity](auto const &result) {
            return result.first.localPort == identity.first && result.first.counterId == identity.second;
        });
        if (requestIt == results.end())
        {
            continue;
        }

        requestIt->second.nvmlStatus = counterResult.counterValue.status;
        if (counterResult.counterValue.status != NVML_SUCCESS)
        {
            requestIt->second.value      = NvmlErrorToInt64Value(counterResult.counterValue.status);
            requestIt->second.liveStatus = DcgmNs::Utils::NvmlReturnToDcgmReturn(counterResult.counterValue.status);
            continue;
        }

        switch (counterResult.counterValue.outputType)
        {
            case NVML_VALUE_TYPE_UNSIGNED_INT:
                requestIt->second.value      = static_cast<int64_t>(counterResult.counterValue.outputValue.uiVal);
                requestIt->second.liveStatus = DCGM_ST_OK;
                break;
            case NVML_VALUE_TYPE_UNSIGNED_LONG:
                requestIt->second.value      = static_cast<int64_t>(counterResult.counterValue.outputValue.ulVal);
                requestIt->second.liveStatus = DCGM_ST_OK;
                break;
            case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
                requestIt->second.value      = static_cast<int64_t>(counterResult.counterValue.outputValue.ullVal);
                requestIt->second.liveStatus = DCGM_ST_OK;
                break;
            default:
                requestIt->second.value      = NvmlErrorToInt64Value(NVML_ERROR_UNKNOWN);
                requestIt->second.nvmlStatus = NVML_ERROR_UNKNOWN;
                requestIt->second.liveStatus = DCGM_ST_NVML_ERROR;
                break;
        }
    }

    return results;
}
} // namespace

static void entityValueFreeCB(void *WatchInfo)
{
    dcgmcm_watch_info_p watchInfo = (dcgmcm_watch_info_p)WatchInfo;

    if (!watchInfo)
    {
        log_error("FreeWatchInfo got NULL watchInfo");
        return;
    }

    if (watchInfo->timeSeries)
    {
        timeseries_destroy(watchInfo->timeSeries);
        watchInfo->timeSeries = 0;
    }

    delete (watchInfo);
}

static dcgmReturn_t helperNvSwitchAddFieldWatch(dcgm_field_entity_group_t entityGroupId,
                                                unsigned int entityId,
                                                unsigned short dcgmFieldId,
                                                long long monitorIntervalUsec,
                                                DcgmWatcher watcher)
{
    dcgm_nvswitch_msg_watch_field_t msg = {};
    DcgmHostEngineHandler *pDcgmHandle  = DcgmHostEngineHandler::Instance();

    if (!pDcgmHandle)
    {
        return DCGM_ST_GENERIC_ERROR;
    }

    msg.header.length     = sizeof(msg);
    msg.header.version    = dcgm_nvswitch_msg_watch_field_version;
    msg.header.moduleId   = DcgmModuleIdNvSwitch;
    msg.header.subCommand = DCGM_NVSWITCH_SR_WATCH_FIELD;

    msg.entityGroupId      = entityGroupId;
    msg.entityId           = entityId;
    msg.numFieldIds        = 1;
    msg.fieldIds[0]        = dcgmFieldId;
    msg.updateIntervalUsec = monitorIntervalUsec;
    msg.watcherType        = watcher.watcherType;
    msg.connectionId       = watcher.connectionId;

    return pDcgmHandle->ProcessModuleCommand(&msg.header);
}

static dcgmReturn_t helperNvSwitchRemoveFieldWatch(DcgmWatcher watcher)
{
    dcgm_nvswitch_msg_unwatch_field_t msg = {};
    DcgmHostEngineHandler *pDcgmHandle    = DcgmHostEngineHandler::Instance();

    if (!pDcgmHandle)
    {
        return DCGM_ST_GENERIC_ERROR;
    }

    msg.header.length     = sizeof(msg);
    msg.header.version    = dcgm_nvswitch_msg_unwatch_field_version;
    msg.header.moduleId   = DcgmModuleIdNvSwitch;
    msg.header.subCommand = DCGM_NVSWITCH_SR_UNWATCH_FIELD;

    msg.watcherType  = watcher.watcherType;
    msg.connectionId = watcher.connectionId;

    return pDcgmHandle->ProcessModuleCommand(&msg.header);
}

/**
 * Contiguous legacy NVLink field range and its first link index.
 */
struct NvLinkFieldRange
{
    unsigned int firstFieldId; //!< First DCGM field ID in the range.
    unsigned int lastFieldId;  //!< Last DCGM field ID in the range.
    unsigned int firstLinkId;  //!< Link index represented by `firstFieldId`.
};

/**
 * Translate a legacy per-link field ID through a set of contiguous field ranges.
 *
 * @param[in] fieldId DCGM field ID to classify.
 * @param[in] ranges Legacy field ranges to search.
 * @param[out] linkId Link index represented by `fieldId` when found.
 * @return True when `fieldId` is covered by one of the ranges.
 */
template <std::size_t N>
static bool TryGetLinkIdFromRanges(unsigned int fieldId,
                                   std::array<NvLinkFieldRange, N> const &ranges,
                                   unsigned int &linkId)
{
    for (auto const &range : ranges)
    {
        if (fieldId >= range.firstFieldId && fieldId <= range.lastFieldId)
        {
            linkId = range.firstLinkId + fieldId - range.firstFieldId;
            return true;
        }
    }

    return false;
}


static bool TryGetNvLinkErrorFieldInfo(unsigned int fieldId, unsigned int &linkId, nvmlNvLinkErrorCounter_t &counter)
{
    /* Legacy per-link error counters (L0-L17). Links 18+ are served by the
       dcgm_link_t-keyed DCGM_FI_DEV_NVLINK_*_ERROR fields via ReadAndCacheNvLinkFields. */
    static constexpr std::array<NvLinkFieldRange, 4> flitRanges     = { {
        { DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L0_TOTAL, DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L5_TOTAL, 0 },
        { DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L6_TOTAL, DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L11_TOTAL, 6 },
        { DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L12_TOTAL, DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L14_TOTAL, 12 },
        { DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L15_TOTAL, DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L17_TOTAL, 15 },
    } };
    static constexpr std::array<NvLinkFieldRange, 4> dataRanges     = { {
        { DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L0_TOTAL, DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L5_TOTAL, 0 },
        { DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L6_TOTAL, DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L11_TOTAL, 6 },
        { DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L12_TOTAL, DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L14_TOTAL, 12 },
        { DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L15_TOTAL, DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L17_TOTAL, 15 },
    } };
    static constexpr std::array<NvLinkFieldRange, 4> replayRanges   = { {
        { DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L0_TOTAL, DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L5_TOTAL, 0 },
        { DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L6_TOTAL, DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L11_TOTAL, 6 },
        { DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L12_TOTAL, DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L14_TOTAL, 12 },
        { DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L15_TOTAL, DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L17_TOTAL, 15 },
    } };
    static constexpr std::array<NvLinkFieldRange, 4> recoveryRanges = { {
        { DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L0_TOTAL, DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L5_TOTAL, 0 },
        { DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L6_TOTAL, DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L11_TOTAL, 6 },
        { DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L12_TOTAL, DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L14_TOTAL, 12 },
        { DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L15_TOTAL, DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L17_TOTAL, 15 },
    } };

    if (TryGetLinkIdFromRanges(fieldId, flitRanges, linkId))
    {
        counter = NVML_NVLINK_ERROR_DL_CRC_FLIT;
        return true;
    }

    if (TryGetLinkIdFromRanges(fieldId, dataRanges, linkId))
    {
        counter = NVML_NVLINK_ERROR_DL_CRC_DATA;
        return true;
    }

    if (TryGetLinkIdFromRanges(fieldId, replayRanges, linkId))
    {
        counter = NVML_NVLINK_ERROR_DL_REPLAY;
        return true;
    }

    if (TryGetLinkIdFromRanges(fieldId, recoveryRanges, linkId))
    {
        counter = NVML_NVLINK_ERROR_DL_RECOVERY;
        return true;
    }

    return false;
}

/*****************************************************************************/
bool DcgmCacheManager::IsGpuMigEnabled(unsigned int gpuId)
{
    {
        DcgmLockGuard dlg(m_mutex);
        if (gpuId < m_numGpus && gpuId < static_cast<unsigned int>(m_gpus.size()))
        {
            return m_gpus[gpuId].migEnabled;
        }
    }
    DCGM_LOG_DEBUG << "GPU id " << gpuId << " is not valid.";
    return false;
}

/*****************************************************************************/
bool DcgmCacheManager::IsMigEnabledAnywhere()
{
    return std::ranges::any_of(std::views::iota(0u, m_gpus.size()) | std::views::take(m_numGpus),
                               [this](unsigned int i) { return IsGpuMigEnabled(i); });
}

void DcgmCacheManager::ClearGpuMigInfo(dcgmcm_gpu_info_t &gpuInfo)
{
    unsigned int const ciCount = std::accumulate(
        gpuInfo.instances.cbegin(), gpuInfo.instances.cend(), 0, [](unsigned int acc, DcgmGpuInstance const &v) {
            return acc + v.GetComputeInstanceCount();
        });

    // Reduce global counts appropriately
    m_numInstances -= gpuInfo.instances.size();
    m_numComputeInstances -= ciCount;
    gpuInfo.instances.clear();
}

namespace
{
class GpuInstanceProfiles
{
public:
    struct Iterator
    {
        Iterator(NvmlTaskRunner &nvmlTaskRunner)
            : m_nvmlDriver(nvmlTaskRunner)
        {}
        Iterator(Iterator const &other) = default;

        Iterator &operator++() noexcept(false)
        {
            /*
             * In the code below:
             * NVML_ERROR_NOT_SUPPORTED is returned if profile is skipped. Example 3_SLICES on 8 GPCs hardware
             * NVML_ERROR_INVALID_ARGUMENT is returned once we query for too big profileIndex
             *
             * The logic behind allows us to support future hardware automatically
             */
            nvmlReturn_t nvmlResult = NVML_SUCCESS;
            do
            {
                nvmlResult
                    = m_nvmlDriver.NvmlDeviceGetGpuInstanceProfileInfo(m_nvmlDevice, ++m_profileIndex, &m_profileInfo);
            } while (nvmlResult == NVML_ERROR_NOT_SUPPORTED);

            if (nvmlResult != NVML_SUCCESS)
            {
                m_exhausted = true;
                if (nvmlResult != NVML_ERROR_INVALID_ARGUMENT && nvmlResult != NVML_ERROR_UNINITIALIZED)
                {
                    DCGM_LOG_ERROR << "[Mig] Unable to get GpuInstance profile info for the profile index "
                                   << m_profileIndex << ", NVML Device " << m_nvmlDevice.nvmlDevice << ", NVML Error ("
                                   << nvmlResult << ") " << m_nvmlDriver.NvmlErrorString(nvmlResult);
                    throw DcgmNs::DcgmException(DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlResult));
                }
            }

            unsigned int memSizeGB = (m_profileInfo.memorySizeMB + 1024 - 1) / 1024;
            m_name                 = std::to_string(m_profileInfo.sliceCount) + "g." + std::to_string(memSizeGB) + "gb";

            return *this;
        }

        bool operator==(Iterator const &other) const
        {
            return this == &other || (m_profileIndex == other.m_profileIndex && m_nvmlDevice == other.m_nvmlDevice)
                   || (m_exhausted && other.m_exhausted);
        }

        bool operator!=(Iterator const &other) const
        {
            return !(*this == other);
        }

        std::tuple<unsigned int, nvmlGpuInstanceProfileInfo_t &, std::string &> operator*()
        {
            return std::forward_as_tuple(m_profileIndex, m_profileInfo, m_name);
        }

        std::tuple<unsigned int, nvmlGpuInstanceProfileInfo_t &, std::string &> operator->()
        {
            return this->operator*();
        }

    private:
        unsigned int m_profileIndex = -1;
        SafeNvmlHandle m_nvmlDevice {};
        nvmlGpuInstanceProfileInfo_t m_profileInfo {};
        bool m_exhausted = false;
        std::string m_name;
        NvmlTaskRunner &m_nvmlDriver;

        friend class GpuInstanceProfiles;
    };

    explicit GpuInstanceProfiles(SafeNvmlHandle nvmlDevice, NvmlTaskRunner &nvmlTaskRunner)
        : m_nvmlDevice(nvmlDevice)
        , m_nvmlDriver(nvmlTaskRunner)
    {}

    Iterator begin() const
    {
        Iterator result(m_nvmlDriver);
        result.m_nvmlDevice = m_nvmlDevice;
        ++result;
        return result;
    }

    Iterator end() const
    {
        Iterator result(m_nvmlDriver);
        result.m_exhausted = true;
        return result;
    }

private:
    SafeNvmlHandle m_nvmlDevice;
    NvmlTaskRunner &m_nvmlDriver;
};

class ComputeInstanceProfiles
{
public:
    struct Iterator
    {
        Iterator(NvmlTaskRunner &nvmlTaskRunner)
            : m_nvmlDriver(nvmlTaskRunner)
        {}
        Iterator(Iterator const &other) = default;

        Iterator &operator++() noexcept(false)
        {
            /*
             * In the code below:
             * NVML_ERROR_NOT_SUPPORTED is returned if profile is skipped. Example 7_SLICES on 8 GPCs hardware
             * NVML_ERROR_INVALID_ARGUMENT is returned once we query for too big profileIndex
             *
             * The logic behind allows us to support future hardware automatically
             */
            nvmlReturn_t nvmlResult = NVML_SUCCESS;
            do
            {
                nvmlResult = m_nvmlDriver.NvmlGpuInstanceGetComputeInstanceProfileInfo(
                    m_nvmlGpuInstance, ++m_profileIndex, NVML_COMPUTE_INSTANCE_ENGINE_PROFILE_SHARED, &m_profileInfo);
            } while (nvmlResult == NVML_ERROR_NOT_SUPPORTED);

            if (nvmlResult != NVML_SUCCESS)
            {
                m_exhausted = true;
                if (nvmlResult != NVML_ERROR_INVALID_ARGUMENT && nvmlResult != NVML_ERROR_UNINITIALIZED)
                {
                    DCGM_LOG_ERROR << "[Mig] Unable to get Compute Instance profile info for the profile index "
                                   << m_profileIndex << ", NVML GPU Instance " << m_nvmlGpuInstance.gpuInstance
                                   << ", NVML Error (" << nvmlResult << ") "
                                   << m_nvmlDriver.NvmlErrorString(nvmlResult);
                    throw DcgmNs::DcgmException(DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlResult));
                }
            }
            return *this;
        }

        bool operator==(Iterator const &other) const
        {
            return this == &other
                   || (m_profileIndex == other.m_profileIndex && m_nvmlGpuInstance == other.m_nvmlGpuInstance)
                   || (m_exhausted && other.m_exhausted);
        }

        bool operator!=(Iterator const &other) const
        {
            return !(*this == other);
        }

        std::tuple<unsigned int, nvmlComputeInstanceProfileInfo_t &> operator*()
        {
            return std::forward_as_tuple(m_profileIndex, m_profileInfo);
        }

        std::tuple<unsigned int, nvmlComputeInstanceProfileInfo_t &> operator->()
        {
            return this->operator*();
        }

    private:
        unsigned int m_profileIndex = -1;
        SafeGpuInstance m_nvmlGpuInstance {};
        nvmlComputeInstanceProfileInfo_t m_profileInfo {};
        bool m_exhausted = false;
        NvmlTaskRunner &m_nvmlDriver;

        friend class ComputeInstanceProfiles;
    };

    explicit ComputeInstanceProfiles(SafeGpuInstance nvmlGpuInstance, NvmlTaskRunner &nvmlTaskRunner)
        : m_nvmlGpuInstance(nvmlGpuInstance)
        , m_nvmlDriver(nvmlTaskRunner)
    {}

    Iterator begin() const
    {
        Iterator result(m_nvmlDriver);
        result.m_nvmlGpuInstance = m_nvmlGpuInstance;
        ++result;
        return result;
    }

    Iterator end() const
    {
        Iterator result(m_nvmlDriver);
        result.m_exhausted = true;
        return result;
    }

private:
    SafeGpuInstance m_nvmlGpuInstance;
    NvmlTaskRunner &m_nvmlDriver;
};

class GpuInstances
{
public:
    struct Iterator
    {
        Iterator(NvmlTaskRunner &nvmlTaskRunner)
            : m_nvmlDriver(nvmlTaskRunner)
        {}
        Iterator(Iterator const &other) = default;
        Iterator &operator++() noexcept(false)
        {
            ++m_instanceIndex;
            if (m_instanceIndex >= m_parent->m_instances.size())
            {
                m_exhausted = true;
            }
            else
            {
                memset(&m_instanceInfo, 0, sizeof(m_instanceInfo));
                nvmlReturn_t nvmlRet
                    = m_nvmlDriver.NvmlGpuInstanceGetInfo(m_parent->m_instances[m_instanceIndex], &m_instanceInfo);
                if (nvmlRet != NVML_SUCCESS && nvmlRet != NVML_ERROR_UNINITIALIZED)
                {
                    DCGM_LOG_ERROR << "Failed to call nvmlGpuInstanceGetInfo for GPU Instance "
                                   << m_parent->m_instances[m_instanceIndex].gpuInstance << ", NVML Error (" << nvmlRet
                                   << ") " << m_nvmlDriver.NvmlErrorString(nvmlRet);
                    throw DcgmNs::DcgmException(DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet));
                }
            }

            return *this;
        }

        bool operator==(Iterator const &other) const
        {
            return (this == &other) || (m_parent == other.m_parent && m_instanceIndex == other.m_instanceIndex)
                   || (m_exhausted && other.m_exhausted);
        }

        bool operator!=(Iterator const &other) const
        {
            return !(*this == other);
        }

        std::tuple<SafeGpuInstance &, nvmlGpuInstanceInfo_t &> operator*()
        {
            return std::forward_as_tuple(m_parent->m_instances[m_instanceIndex], m_instanceInfo);
        }

        std::tuple<SafeGpuInstance &, nvmlGpuInstanceInfo_t &> operator->()
        {
            return this->operator*();
        }

    private:
        bool m_exhausted       = false;
        GpuInstances *m_parent = nullptr;
        size_t m_instanceIndex = -1;
        nvmlGpuInstanceInfo_t m_instanceInfo {};
        NvmlTaskRunner &m_nvmlDriver;
        friend class GpuInstances;
    };

    explicit GpuInstances(SafeNvmlHandle nvmlDevice,
                          nvmlGpuInstanceProfileInfo_t const &profileInfo,
                          NvmlTaskRunner &nvmlTaskRunner) noexcept(false)
        : m_nvmlDriver(nvmlTaskRunner)
    {
        m_instances.resize(profileInfo.instanceCount);
        unsigned int count   = 0;
        nvmlReturn_t nvmlRet = m_nvmlDriver.NvmlDeviceGetGpuInstances(nvmlDevice, profileInfo.id, m_instances, count);
        if (count > m_instances.size())
        {
            DCGM_LOG_ERROR << "[MIG] nvmlDeviceGetGpuInstances returned more instances that expected. "
                              "Memory corruption should be assumed after this point."
                           << " NVML Device: " << nvmlDevice.nvmlDevice << " ProfileId: " << profileInfo.id
                           << " Expected number of instances: " << profileInfo.instanceCount
                           << " Actual number of instances: " << count;
            throw std::runtime_error("Unexpected number of GPU instances returned from NVML. "
                                     "Memory corruption should be assumed at this moment");
        }
        m_instances.resize(count);
        if (nvmlRet != NVML_SUCCESS && nvmlRet != NVML_ERROR_UNINITIALIZED)
        {
            DCGM_LOG_ERROR << "Failed to call nvmlDeviceGetGpuInstances for NVML device " << nvmlDevice.nvmlDevice
                           << ", Profile ID " << profileInfo.id << ", NVML Error (" << nvmlRet << ") "
                           << m_nvmlDriver.NvmlErrorString(nvmlRet);
            throw DcgmNs::DcgmException(DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet));
        }
    }

    Iterator begin()
    {
        if (m_instances.empty())
        {
            return end();
        }
        Iterator result(m_nvmlDriver);
        result.m_parent        = this;
        result.m_instanceIndex = -1;
        ++result;
        return result;
    }

    Iterator end()
    {
        Iterator result(m_nvmlDriver);
        result.m_exhausted = true;
        return result;
    }

private:
    std::vector<SafeGpuInstance> m_instances;
    NvmlTaskRunner &m_nvmlDriver;
};

class ComputeInstances
{
public:
    struct Iterator
    {
        Iterator(NvmlTaskRunner &nvmlTaskRunner)
            : m_nvmlDriver(nvmlTaskRunner)
        {}
        Iterator(Iterator const &other) = default;
        Iterator &operator++() noexcept(false)
        {
            ++m_instanceIndex;
            if (m_instanceIndex >= m_parent->m_instances.size())
            {
                m_exhausted = true;
            }
            else
            {
                memset(&m_instanceInfo, 0, sizeof(m_instanceInfo));
                nvmlReturn_t nvmlRet
                    = m_nvmlDriver.NvmlComputeInstanceGetInfo(m_parent->m_instances[m_instanceIndex], &m_instanceInfo);
                if (nvmlRet != NVML_SUCCESS && nvmlRet != NVML_ERROR_UNINITIALIZED)
                {
                    DCGM_LOG_ERROR << "Failed to call nvmlComputeInstanceGetInfo for Compute Instance "
                                   << m_parent->m_instances[m_instanceIndex].computeInstance << ", NVML Error ("
                                   << nvmlRet << ") " << m_nvmlDriver.NvmlErrorString(nvmlRet);
                    throw DcgmNs::DcgmException(DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet));
                }
            }

            return *this;
        }

        bool operator==(Iterator const &other) const
        {
            return (this == &other) || (m_parent == other.m_parent && m_instanceIndex == other.m_instanceIndex)
                   || (m_exhausted && other.m_exhausted);
        }

        bool operator!=(Iterator const &other) const
        {
            return !(*this == other);
        }

        std::tuple<SafeComputeInstance &, nvmlComputeInstanceInfo_t &> operator*()
        {
            return std::forward_as_tuple(m_parent->m_instances[m_instanceIndex], m_instanceInfo);
        }

        std::tuple<SafeComputeInstance &, nvmlComputeInstanceInfo_t &> operator->()
        {
            return this->operator*();
        }

    private:
        bool m_exhausted           = false;
        ComputeInstances *m_parent = nullptr;
        size_t m_instanceIndex     = -1;
        nvmlComputeInstanceInfo_t m_instanceInfo {};
        NvmlTaskRunner &m_nvmlDriver;
        friend class ComputeInstances;
    };

    explicit ComputeInstances(SafeGpuInstance gpuInstance,
                              nvmlComputeInstanceProfileInfo_t const &profileInfo,
                              NvmlTaskRunner &nvmlTaskRunner) noexcept(false)
        : m_nvmlDriver(nvmlTaskRunner)
    {
        m_instances.resize(profileInfo.instanceCount);
        unsigned int count = 0;
        nvmlReturn_t nvmlRet
            = m_nvmlDriver.NvmlGpuInstanceGetComputeInstances(gpuInstance, profileInfo.id, m_instances, count);
        if (count > m_instances.size())
        {
            DCGM_LOG_ERROR << "[MIG] nvmlGpuInstanceGetComputeInstances returned more instances that expected. "
                              "Memory corruption should be assumed after this point."
                           << " NVML GpuInstance: " << gpuInstance.gpuInstance << " ProfileId: " << profileInfo.id
                           << " Expected number of instances: " << profileInfo.instanceCount
                           << " Actual number of instances: " << count;
            throw std::runtime_error("Unexpected number of compute instances returned from NVML. "
                                     "Memory corruption should be assumed at this moment");
        }
        m_instances.resize(count);
        if (nvmlRet != NVML_SUCCESS && nvmlRet != NVML_ERROR_UNINITIALIZED)
        {
            DCGM_LOG_ERROR << "Failed to call nvmlGpuInstanceGetComputeInstances for GPU Instance "
                           << gpuInstance.gpuInstance << ", Profile ID " << profileInfo.id << ", NVML Error ("
                           << nvmlRet << ") " << m_nvmlDriver.NvmlErrorString(nvmlRet);
            throw DcgmNs::DcgmException(DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet));
        }
    }

    Iterator begin()
    {
        if (m_instances.empty())
        {
            return end();
        }
        Iterator result(m_nvmlDriver);
        result.m_parent        = this;
        result.m_instanceIndex = -1;
        ++result;
        return result;
    }

    Iterator end()
    {
        Iterator result(m_nvmlDriver);
        result.m_exhausted = true;
        return result;
    }

private:
    std::vector<SafeComputeInstance> m_instances;
    NvmlTaskRunner &m_nvmlDriver;
};
} // namespace

dcgmReturn_t DcgmCacheManager::FindAndStoreMigDeviceHandles(dcgmcm_gpu_info_t &gpuInfo)
{
    for (unsigned int i = 0; i < gpuInfo.maxGpcs; i++)
    {
        dcgmReturn_t ret = FindAndStoreDeviceHandle(gpuInfo, i);

        if (ret != DCGM_ST_OK)
        {
            if (ret == DCGM_ST_NO_DATA)
            {
                // Some entries don't exist so we move to the next one
                DCGM_LOG_DEBUG << "There is no entry for compute index " << i << ", skipping.";
                continue;
            }

            DCGM_LOG_ERROR << "Cannot store the mig device handle for compute instance index " << i << " for GPU "
                           << gpuInfo.gpuId;
            return ret;
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
void DcgmCacheManager::StoreDeviceHandle(dcgmcm_gpu_info_t &gpuInfo,
                                         SafeNvmlHandle safeMigNvmlHandle,
                                         unsigned int nvmlGpuInstanceId,
                                         unsigned int nvmlComputeInstanceId)
{
    for (auto &gpuInstance : gpuInfo.instances)
    {
        if (gpuInstance.GetNvmlInstanceId().id == nvmlGpuInstanceId)
        {
            dcgmReturn_t ret = gpuInstance.StoreMigDeviceHandle(nvmlComputeInstanceId, safeMigNvmlHandle);
            if (ret != DCGM_ST_OK)
            {
                DCGM_LOG_ERROR << "Cannot store MIG device handle with NVML GPU instance id " << nvmlGpuInstanceId
                               << " and NVML compute instance id " << nvmlComputeInstanceId << ": " << errorString(ret);
            }

            break;
        }
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::FindAndStoreDeviceHandle(dcgmcm_gpu_info_t &gpuInfo, unsigned int ciIndex)
{
    auto safeMigNvmlHandle = m_nvmlDriver->GetSafeMigNvmlHandle(gpuInfo.safeNvmlHandle, ciIndex);
    if (safeMigNvmlHandle.is_error())
    {
        return safeMigNvmlHandle.error();
    }
    unsigned int instanceId;
    unsigned int computeInstanceId;

    auto &safeMigNvmlHandleValue = *safeMigNvmlHandle;
    auto nvmlReturn              = m_nvmlDriver->NvmlDeviceGetGpuInstanceId(safeMigNvmlHandleValue, &instanceId);
    if (nvmlReturn != NVML_SUCCESS)
    {
        DCGM_LOG_ERROR << "Couldn't retrieve the GPU instance id for compute instance index " << ciIndex << ": '"
                       << m_nvmlDriver->NvmlErrorString(nvmlReturn);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
    }

    nvmlReturn = m_nvmlDriver->NvmlDeviceGetComputeInstanceId(safeMigNvmlHandleValue, &computeInstanceId);
    if (nvmlReturn != NVML_SUCCESS)
    {
        DCGM_LOG_ERROR << "Couldn't retrieve the compute instance id for compute instance index " << ciIndex << ": '"
                       << m_nvmlDriver->NvmlErrorString(nvmlReturn);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
    }

    StoreDeviceHandle(gpuInfo, safeMigNvmlHandleValue, instanceId, computeInstanceId);

    return DCGM_ST_OK;
}


/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::InitializeGpuInstances(dcgmcm_gpu_info_t &gpuInfo)
{
    if (gpuInfo.status != DcgmEntityStatusOk && gpuInfo.status != DcgmEntityStatusFake)
    {
        return DCGM_ST_GPU_IS_LOST;
    }

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return DCGM_ST_NVML_NOT_LOADED;
    }

    // When the NVML code is ready & supported
    unsigned int currentMode = 0;
    unsigned int pendingMode = 0;
    nvmlReturn_t nvmlRet     = m_nvmlDriver->NvmlDeviceGetMigMode(gpuInfo.safeNvmlHandle, &currentMode, &pendingMode);

    IF_DCGM_LOG_DEBUG
    {
        DCGM_LOG_DEBUG << "[CacheManager][MIG] nvmlDeviceGetMigMode result: (" << nvmlRet << ") "
                       << m_nvmlDriver->NvmlErrorString(nvmlRet) << ". CurrentMode: " << currentMode
                       << ", PendingMode: " << pendingMode;
    }

    gpuInfo.migEnabled = false;

    if (nvmlRet == NVML_SUCCESS)
    {
        // We only care about the current mode since reaching the pending mode will require a restart of DCGM
        if (currentMode != NVML_DEVICE_MIG_ENABLE)
        {
            // Nothing more to do if the mode is disabled
            return DCGM_ST_OK;
        }
    }
    else if (nvmlRet == NVML_ERROR_NOT_SUPPORTED || nvmlRet == NVML_ERROR_FUNCTION_NOT_FOUND)
    {
        // Older hardware may not support this query
        DCGM_LOG_DEBUG << "Cannot check for MIG devices: " << m_nvmlDriver->NvmlErrorString(nvmlRet);
        return DCGM_ST_OK;
    }
    else
    {
        log_error("Error {} from NvmlDeviceGetMigMode()", m_nvmlDriver->NvmlErrorString(nvmlRet));
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet);
    }

    gpuInfo.migEnabled = true;
    gpuInfo.ciCount    = 0;
    gpuInfo.maxGpcs    = 0;
    gpuInfo.usedGpcs   = 0;

    unsigned int maxGpcs = 0;

    if (geteuid() != 0 && !m_usingInjectionNvml)
    {
        // We cannot access MIG information unless we are root.
        DCGM_LOG_ERROR << "MIG mode is currently enabled; DCGM must be run as root if MIG mode is enabled.";
        return DCGM_ST_REQUIRES_ROOT;
    }

    nvmlRet = m_nvmlDriver->NvmlDeviceGetMaxMigDeviceCount(gpuInfo.safeNvmlHandle, &maxGpcs);
    if (nvmlRet != NVML_SUCCESS)
    {
        DCGM_LOG_ERROR << "[Mig] Unable to detect maximum possible number of GPCs on gpuId " << gpuInfo.gpuId
                       << ". NVML result (" << nvmlRet << ") " << m_nvmlDriver->NvmlErrorString(nvmlRet);
        maxGpcs = DCGM_MAX_INSTANCES_PER_GPU; // fallback for tests
    }
    else
    {
        gpuInfo.maxGpcs = maxGpcs;
    }

    unsigned int maxGpcsInProfiles = 0;

    try
    {
        for (auto const &[profileIndex, profileInfo, profileName] :
             GpuInstanceProfiles { gpuInfo.safeNvmlHandle, *m_nvmlDriver })
        {
            maxGpcsInProfiles = std::max(maxGpcsInProfiles, profileInfo.sliceCount);

            for (auto const &[gpuInstance, gpuInstanceInfo] :
                 GpuInstances(gpuInfo.safeNvmlHandle, profileInfo, *m_nvmlDriver))
            {
                DcgmNs::Mig::GpuInstanceId gpuInstanceId { gpuInfo.gpuId * gpuInfo.maxGpcs + gpuInfo.instances.size() };

                DcgmGpuInstance dgi(gpuInstanceId,
                                    gpuInstanceInfo.id,
                                    DcgmNs::Mig::GpuInstanceProfileId { gpuInstanceInfo.profileId },
                                    gpuInstance,
                                    gpuInstanceInfo.placement,
                                    profileInfo,
                                    profileIndex);

                bool first = true;
                for (auto const &[cpIndex, ciProfileInfo] : ComputeInstanceProfiles(gpuInstance, *m_nvmlDriver))
                {
                    for (auto const &[computeInstance, computeInstanceInfo] :
                         ComputeInstances(gpuInstance, ciProfileInfo, *m_nvmlDriver))
                    {
                        gpuInfo.usedGpcs += ciProfileInfo.sliceCount;

                        dcgmcm_gpu_compute_instance_t ci {};
                        ci.computeInstance       = computeInstance;
                        ci.nvmlComputeInstanceId = DcgmNs::Mig::Nvml::ComputeInstanceId { computeInstanceInfo.id };
                        ci.nvmlParentInstanceId  = DcgmNs::Mig::Nvml::GpuInstanceId { gpuInstanceInfo.id };
                        ci.parentInstance        = gpuInstance;
                        ci.profileId             = computeInstanceInfo.profileId;
                        ci.profile               = ciProfileInfo;
                        ci.profileName           = profileName;

                        // Only set the GPU instance profile name once
                        if (first == true)
                        {
                            dgi.SetProfileName(profileName);
                        }
                        first = false;

                        ci.dcgmComputeInstanceId
                            = DcgmNs::Mig::ComputeInstanceId { gpuInfo.gpuId * maxGpcs + gpuInfo.ciCount };

                        gpuInfo.ciCount += 1;

                        switch (cpIndex)
                        {
                            case NVML_COMPUTE_INSTANCE_PROFILE_1_SLICE:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice1;
                                break;
                            case NVML_COMPUTE_INSTANCE_PROFILE_2_SLICE:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice2;
                                break;
                            case NVML_COMPUTE_INSTANCE_PROFILE_3_SLICE:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice3;
                                break;
                            case NVML_COMPUTE_INSTANCE_PROFILE_4_SLICE:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice4;
                                break;
                            case NVML_COMPUTE_INSTANCE_PROFILE_7_SLICE:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice7;
                                break;
                            case NVML_COMPUTE_INSTANCE_PROFILE_8_SLICE:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice8;
                                break;
                            case NVML_COMPUTE_INSTANCE_PROFILE_6_SLICE:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice6;
                                break;
                            case NVML_COMPUTE_INSTANCE_PROFILE_1_SLICE_REV1:
                                ci.sliceProfile = DcgmMigProfileComputeInstanceSlice1Rev1;
                                break;
                            default:
                                DCGM_LOG_ERROR << "Unknown NVML Compute Instance Profile " << cpIndex
                                               << ". Slices: " << profileInfo.sliceCount;
                                ci.sliceProfile = DcgmMigProfileNone;
                        }

                        dgi.AddComputeInstance(ci);
                        m_migManager.RecordGpuComputeInstance(gpuInfo.gpuId, gpuInstanceId, ci.dcgmComputeInstanceId);
                        m_numComputeInstances++;
                    }
                }

                IF_DCGM_LOG_DEBUG
                {
                    DCGM_LOG_DEBUG << "[CacheManager][MIG] Adding GpuInstance " << dgi.GetInstanceId()
                                   << " (nvmlInstanceId: " << dgi.GetNvmlInstanceId() << ") with "
                                   << dgi.GetComputeInstanceCount()
                                   << " compute instances for GpuId: " << gpuInfo.gpuId;
                }

                gpuInfo.instances.push_back(dgi);

                m_migManager.RecordGpuInstance(gpuInfo.gpuId, gpuInstanceId);
                m_numInstances++;
            }
        }
    }
    catch (DcgmNs::DcgmException const &ex)
    {
        DCGM_LOG_ERROR << "[MIG] Unable to initialize gpu instances. Ex: " << ex.what();
        return ex.GetErrorCode();
    }
    catch (std::exception const &ex)
    {
        DCGM_LOG_ERROR << "[MIG] Unable to initialize gpu instances. Ex: " << ex.what();
        return DCGM_ST_GENERIC_ERROR;
    }

    gpuInfo.maxGpcs = std::max(maxGpcsInProfiles, gpuInfo.maxGpcs);

    FindAndStoreMigDeviceHandles(gpuInfo);

    return DCGM_ST_OK;
}

/*****************************************************************************/
// NOTE: NVML is initialized by DcgmHostEngineHandler before DcgmCacheManager is instantiated
DcgmCacheManager::DcgmCacheManager()
    : DcgmCacheManager(std::getenv("NVML_INJECTION_MODE") != nullptr)
{}

DcgmCacheManager::DcgmCacheManager(bool usingInjectionNvml)
    : DcgmCacheManager(MakeDefaultNvLinkBandwidthReader(),
                       MakeDefaultNvLinkBerReader(),
                       MakeDefaultNvLinkStateReader(),
                       MakeDefaultNvLinkErrorCounterReader())
{
    m_usingInjectionNvml = usingInjectionNvml;
}

DcgmCacheManager::DcgmCacheManager(std::unique_ptr<DcgmNvLinkBandwidthReader> nvLinkBandwidthReader,
                                   std::unique_ptr<DcgmNvLinkBerReader> nvLinkBerReader,
                                   std::unique_ptr<DcgmNvLinkStateReader> nvLinkStateReader,
                                   std::unique_ptr<DcgmNvLinkErrorCounterReader> nvLinkErrorCounterReader)
    : m_pollInLockStep(0)
    , m_maxSampleAgeUsec((timelib64_t)3600 * 1000000)
    , m_driverIsR450OrNewer(false)
    , m_driverIsR520OrNewer(false)
    , m_driverSupportsFabricInfoV3(true)
    , m_driverMajorVersion(0)
    , m_numGpus(0)
    , m_numFakeGpus(0)
    , m_numInstances(0)
    , m_numComputeInstances(0)
    , m_gpus {}
    , m_inDriverCount(0)
    , m_waitForDriverClearCount(0)
    , m_nvmlEventSetInitialized(false)
    , m_nvmlEventSet()
    , m_runStats {}
    , m_subscriptions()
    , m_migManager()
    , m_delayedMigReconfigProcessingTimestamp(0)
    , m_forceProfMetricsThroughGpm(false)
    , m_nvmlInjectionManager()
    , m_updateThreadCtx(nullptr)
    , m_skipDriverCalls(false)
    , m_nvLinkBandwidthReader(nvLinkBandwidthReader ? std::move(nvLinkBandwidthReader)
                                                    : MakeDefaultNvLinkBandwidthReader())
    , m_nvLinkBerReader(nvLinkBerReader ? std::move(nvLinkBerReader) : MakeDefaultNvLinkBerReader())
    , m_nvLinkStateReader(nvLinkStateReader ? std::move(nvLinkStateReader) : MakeDefaultNvLinkStateReader())
    , m_nvLinkErrorCounterReader(nvLinkErrorCounterReader ? std::move(nvLinkErrorCounterReader)
                                                          : MakeDefaultNvLinkErrorCounterReader())
    , m_nvLinkErrorCounterFieldValuesUnsupported(false)
{
    m_nvmlDriver = std::make_unique<NvmlTaskRunner>();

    m_entityWatchHashTable   = 0;
    m_haveAnyLiveSubscribers = false;

    m_mutex         = new DcgmMutex(0);
    m_nvmlTopoMutex = new DcgmMutex(0);
    // m_mutex->EnableDebugLogging(true);

    m_entityWatchHashTable = hashtable_create(entityKeyHashCB, entityKeyCmpCB, 0, entityValueFreeCB);
    if (!m_entityWatchHashTable)
    {
        log_fatal("hashtable_create failed");
        throw std::runtime_error("DcgmCacheManager failed to create its hashtable.");
    }

    memset(&m_currentEventMask[0], 0, sizeof(m_currentEventMask));

    for (unsigned short fieldId = 1; fieldId < DCGM_FI_SYSTEM_FIELD_MAX_IDS; ++fieldId)
    {
        dcgm_field_meta_p fieldMeta = DcgmFieldGetById(fieldId);
        if (fieldMeta && fieldMeta->fieldId != DCGM_FI_SYSTEM_FIELD_UNKNOWN)
        {
            m_allValidFieldIds.push_back(fieldId);
        }
    }

    m_eventThread = new DcgmCacheManagerEventThread(this);
    m_kmsgThread  = new DcgmKmsgReaderThread();

    const char *gpmEnvStr = getenv("__DCGM_FORCE_PROF_METRICS_THROUGH_GPM");
    if (gpmEnvStr && gpmEnvStr[0] == '1')
    {
        m_forceProfMetricsThroughGpm = true;
    }
    DCGM_LOG_DEBUG << "Set m_forceProfMetricsThroughGpm to " << m_forceProfMetricsThroughGpm;
}

/*****************************************************************************/
DcgmCacheManager::~DcgmCacheManager()
{
    try
    {
        Shutdown();

        delete m_mutex;
        m_mutex = nullptr;

        delete m_nvmlTopoMutex;
        m_nvmlTopoMutex = nullptr;

        if (m_entityWatchHashTable)
        {
            hashtable_destroy(m_entityWatchHashTable);
            m_entityWatchHashTable = 0;
        }

        UninitializeNvmlEventSet();

        m_nvmlDriver->StopAndWait(10000);
        m_nvmlDriver.reset(nullptr);
    }
    catch (const std::exception &e)
    {
        // The application is hereafter in an undefined state. As above, we could throw an exception or
        // abruptly terminate, but we'll just log an error and continue to shutdown.
        log_error("Failed to shutdown DcgmCacheManager: {}", e.what());
    }
    catch (...)
    {
        // The application is hereafter in an undefined state. As above, we could throw an exception or
        // abruptly terminate, but we'll just log an error and continue to shutdown.
        log_error("Failed to shutdown DcgmCacheManager: unknown exception");
    }
}

/*****************************************************************************/
void DcgmCacheManager::UninitializeNvmlEventSet()
{
    if (m_nvmlEventSetInitialized)
    {
        m_nvmlDriver->NvmlEventSetFree(m_nvmlEventSet);
        m_nvmlEventSetInitialized = false;
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::InitializeNvmlEventSet()
{
    if (!m_nvmlEventSetInitialized && m_nvmlLoaded.load(std::memory_order_acquire))
    {
        nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlEventSetCreate(&m_nvmlEventSet);
        if (nvmlReturn != NVML_SUCCESS)
        {
            log_error("Error {} from nvmlEventSetCreate", m_nvmlDriver->NvmlErrorString(nvmlReturn));
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
        }
        m_nvmlEventSetInitialized = true;
    }
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmcm_watch_info_p DcgmCacheManager::GetGlobalWatchInfo(unsigned int fieldId, int createIfNotExists)
{
    return GetEntityWatchInfo(DCGM_FE_NONE, 0, fieldId, createIfNotExists);
}

/*****************************************************************************/
int DcgmCacheManager::IsGpuAllowlisted(unsigned int gpuId)
{
    static bool haveReadEnv     = false;
    static bool bypassAllowlist = false;
    dcgmChipArchitecture_t minChipArch;

    if (gpuId >= m_numGpus)
    {
        log_error("Invalid gpuId {} to IsGpuAllowlisted", gpuId);
        return 0;
    }

    /* First, see if we're bypassing the allowlist */
    if (!haveReadEnv)
    {
        haveReadEnv = true;
        if (getenv(DCGM_ENV_WL_BYPASS))
        {
            log_debug("Allowlist bypassed with env variable");
            bypassAllowlist = true;
        }
        else
        {
            log_debug("Allowlist NOT bypassed with env variable");
            bypassAllowlist = false;
        }
    }

    if (bypassAllowlist)
    {
        log_debug("gpuId {} allowed due to env allowlist bypass", gpuId);
        return 1;
    }

    dcgmGpuBrandType_t brand;
    dcgmChipArchitecture_t arch;
    {
        DcgmLockGuard dlg(m_mutex);
        brand = m_gpus[gpuId].brand;
        arch  = m_gpus[gpuId].arch;
    }

    /* Check our chip architecture against DCGM's minimum supported arch.
       This is Kepler for Tesla GPUs and Maxwell for everything else */
    minChipArch = DCGM_CHIP_ARCH_MAXWELL;
    if (brand == DCGM_GPU_BRAND_TESLA)
    {
        log_debug("gpuId {} is a Tesla GPU", gpuId);
        minChipArch = DCGM_CHIP_ARCH_KEPLER;
    }

    if (arch >= minChipArch)
    {
        log_debug("gpuId {}, arch {} is on the allowlist.", gpuId, arch);
        return 1;
    }
    else
    {
        log_debug("gpuId {}, arch {} is NOT on the allowlist.", gpuId, arch);
        return 0;
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetGpuExcludeList(std::vector<nvmlExcludedDeviceInfo_t> &excludeList)
{
    DcgmLockGuard dlg(m_mutex);
    excludeList = m_gpuExcludeList;
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ReadAndCacheGpuExclusionList(void)
{
    std::vector<nvmlExcludedDeviceInfo_t> gpuExcludeList;
    auto ret = m_nvmlDriver->DispatchTask([&gpuExcludeList]() -> dcgmReturn_t {
        unsigned int i, exListCount = 0;
        nvmlExcludedDeviceInfo_t exListEntry;
        auto nvmlSt = nvmlGetExcludedDeviceCount(&exListCount);
        if (nvmlSt == NVML_ERROR_FUNCTION_NOT_FOUND)
        {
            DCGM_LOG_INFO << "nvmlGetExcludedDeviceCount(). was not found. Driver is likely older than r470.";
            return DCGM_ST_NOT_SUPPORTED;
        }
        else if (nvmlSt != NVML_SUCCESS)
        {
            DCGM_LOG_ERROR << "nvmlGetExcludedDeviceCount returned " << (int)nvmlSt;
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlSt);
        }

        DCGM_LOG_INFO << "Got " << exListCount << " excluded GPUs";

        /* Start over since we're reading the exclusion list again */
        gpuExcludeList.clear();

        for (i = 0; i < exListCount; i++)
        {
            memset(&exListEntry, 0, sizeof(exListEntry));

            nvmlSt = nvmlGetExcludedDeviceInfoByIndex(i, &exListEntry);
            if (nvmlSt != NVML_SUCCESS)
            {
                DCGM_LOG_ERROR << "nvmlGetExcludedDeviceInfoByIndex(" << i << ") returned " << (int)nvmlSt;
                continue;
            }

            DCGM_LOG_INFO << "Read GPU exclude entry PCI " << exListEntry.pciInfo.busId << ", UUID "
                          << exListEntry.uuid;

            gpuExcludeList.push_back(exListEntry);
        }
        return DCGM_ST_OK;
    });

    if (ret != DCGM_ST_OK)
    {
        return ret;
    }
    m_gpuExcludeList = std::move(gpuExcludeList);
    return DCGM_ST_OK;
}

/*****************************************************************************/
// NOTE: This method assumes that m_mutex is locked as it's going to manipulate m_gpus
void DcgmCacheManager::MergeNewlyDetectedGpuList(dcgmcm_gpu_info_p detectedGpus, int count)
{
    if (m_numGpus == 0)
    {
        unsigned int gpuId = 0;
        for (int i = 0; i < count; i++)
        {
            // We use the uuid to match GPUs, so we need to skip GPUs with no uuid.
            if (detectedGpus[i].uuid[0] == '\0')
            {
                continue;
            }

            m_gpus[gpuId]                = detectedGpus[i];
            m_gpus[gpuId].safeNvmlHandle = detectedGpus[i].safeNvmlHandle;
            gpuId += 1;
        }
        m_numGpus = gpuId;
    }
    else
    {
        // Match each detected GPU to existing GPUs by uuid
        std::vector<int> unmatchedIndices;

        // Update the list from the GPUs that are currently detected
        for (int detectedIndex = 0; detectedIndex < count; detectedIndex++)
        {
            // We use the uuid to match GPUs, so we need to skip GPUs with no uuid.
            if (detectedGpus[detectedIndex].uuid[0] == '\0')
            {
                continue;
            }

            bool matched = false;

            for (unsigned int existingIndex = 0; existingIndex < m_numGpus; existingIndex++)
            {
                if (!strcmp(detectedGpus[detectedIndex].uuid, m_gpus[existingIndex].uuid))
                {
                    m_gpus[existingIndex].safeNvmlHandle     = detectedGpus[detectedIndex].safeNvmlHandle;
                    m_gpus[existingIndex].brand              = detectedGpus[detectedIndex].brand;
                    m_gpus[existingIndex].arch               = detectedGpus[detectedIndex].arch;
                    m_gpus[existingIndex].virtualizationMode = detectedGpus[detectedIndex].virtualizationMode;
                    m_gpus[existingIndex].supportGpm         = detectedGpus[detectedIndex].supportGpm;
                    m_gpus[existingIndex].pciInfo            = detectedGpus[detectedIndex].pciInfo;
                    SafeCopyTo(m_gpus[existingIndex].deviceName, detectedGpus[detectedIndex].deviceName);

                    // Found a match, turn this GPU back on
                    m_gpus[existingIndex].status = DcgmEntityStatusOk;
                    matched                      = true;

                    ClearGpuMigInfo(m_gpus[existingIndex]);
                    // The m_numInstances and m_numComputeInstances are not updated here because they
                    // have already been updated in InitializeGpuInstances().
                    m_gpus[existingIndex].migEnabled = detectedGpus[detectedIndex].migEnabled;
                    m_gpus[existingIndex].ciCount    = detectedGpus[detectedIndex].ciCount;
                    m_gpus[existingIndex].maxGpcs    = detectedGpus[detectedIndex].maxGpcs;
                    m_gpus[existingIndex].usedGpcs   = detectedGpus[detectedIndex].usedGpcs;
                    m_gpus[existingIndex].instances  = detectedGpus[detectedIndex].instances;

                    m_gpus[existingIndex].ccMode = detectedGpus[detectedIndex].ccMode;

                    /* Sending an empty vgpuList to free vgpuList of all GPUs*/
                    SafeVgpuInstance vgpuInstanceCount;
                    vgpuInstanceCount.generation   = 0;
                    vgpuInstanceCount.vgpuInstance = 0;
                    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
                    {
                        ManageVgpuList(gpu.gpuId, &vgpuInstanceCount);
                    }
                    break;
                }
            }

            if (matched == false)
            {
                unmatchedIndices.push_back(detectedIndex);
            }
        }

        // Add in new GPUs that weren't previously detected
        for (size_t i = 0; i < unmatchedIndices.size() && m_numGpus < DCGM_MAX_NUM_DEVICES; i++)
        {
            // Copy each new GPU after the ones that are previously detected
            m_gpus[m_numGpus]                = detectedGpus[unmatchedIndices[i]];
            m_gpus[m_numGpus].safeNvmlHandle = detectedGpus[unmatchedIndices[i]].safeNvmlHandle;
            // Make sure we have unique gpuIds
            m_gpus[m_numGpus].gpuId = m_numGpus;

            m_numGpus++;
        }
    }

    // Clear and repopulate pci bus info-gpu id map
    pciBusGpuIdMap.clear();
    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        std::string pciBdf = dcgmStrToLower(gpu.pciInfo.busIdLegacy);
        pciBusGpuIdMap.emplace(pciBdf, gpu.gpuId);
        log_debug("Added GPU {} with GPU ID {} to the pciBusGpuIdMap", pciBdf, gpu.gpuId);
    }
}

/*****************************************************************************/
void DcgmCacheManager::InitializeNvLinkCount(dcgmcm_gpu_info_t &gpuInfo)
{
    // Get the number of links on this device
    nvmlFieldValue_t value = {};
    value.fieldId          = NVML_FI_DEV_NVLINK_LINK_COUNT;
    nvmlReturn_t nvmlSt    = m_nvmlDriver->NvmlDeviceGetFieldValues(gpuInfo.safeNvmlHandle, 1, &value);

    if ((NVML_SUCCESS != nvmlSt) || (NVML_SUCCESS != value.nvmlReturn) || (value.value.uiVal == 0))
    {
        // Set to 0 NVLinks
        gpuInfo.numNvLinks = 0;
    }
    else
    {
        gpuInfo.numNvLinks = value.value.uiVal;
    }

    DCGM_LOG_INFO << "Detected " << gpuInfo.numNvLinks << " NVLinks for GPU " << gpuInfo.gpuId;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AttachGpus(bool nvmlLoaded)
{
    nvmlReturn_t nvmlSt;
    dcgmcm_gpu_info_t detectedGpus[DCGM_MAX_NUM_DEVICES]; /* All of the GPUs we know about, indexed by gpuId */
    memset(&detectedGpus, 0, sizeof(detectedGpus));
    dcgmReturn_t ret;

    if (nvmlLoaded)
    {
        ReadAndCacheDriverVersions();
    }

    DcgmLockGuard dlg     = DcgmLockGuard(m_mutex);
    m_numInstances        = 0;
    m_numComputeInstances = 0;

    m_nvmlLoaded.store(nvmlLoaded, std::memory_order_release);
    if (m_nvmlLoaded.load(std::memory_order_acquire) == false)
    {
        log_debug("Not attaching to GPUs because NVML is not loaded.");
        return DCGM_ST_OK;
    }

    auto handles = m_nvmlDriver->GetSafeNvmlHandles();
    if (handles.is_error())
    {
        log_error("Got error {} from GetSafeNvmlHandles", (int)handles.error());
        return handles.error();
    }
    auto const &safeHandles = *handles;

    ret = InitializeNvmlEventSet();
    if (ret != DCGM_ST_OK)
    {
        log_error("Couldn't create the proper NVML event set when re-attaching to GPUS: {}", errorString(ret));
    }

    /* Get the confidential computing (cc) mode of the system */

    nvmlConfComputeSystemState_t ccMode = {};
    nvmlSt                              = m_nvmlDriver->NvmlSystemGetConfComputeState(&ccMode);
    if (nvmlSt != NVML_SUCCESS)
    {
        memset(&ccMode, 0, sizeof(ccMode));
        DCGM_LOG_INFO << "nvmlSystemGetConfComputeState returned " << (int)nvmlSt;
        /* Non-fatal. Keep going. */
    }

    for (unsigned int i = 0; i < safeHandles.size(); i++)
    {
        auto &[handle, status]         = safeHandles[i];
        detectedGpus[i].gpuId          = i;
        detectedGpus[i].ccMode         = ccMode.ccFeature;
        detectedGpus[i].status         = status;
        detectedGpus[i].safeNvmlHandle = handle;

        if (status != DcgmEntityStatusOk)
        {
            // This GPU was detected but cannot get handle.
            continue;
        }

        nvmlSt = m_nvmlDriver->NvmlDeviceGetUUID(
            detectedGpus[i].safeNvmlHandle, detectedGpus[i].uuid, sizeof(detectedGpus[i].uuid));
        if (nvmlSt != NVML_SUCCESS)
        {
            log_error("Got nvml error {} from nvmlDeviceGetUUID of nvmlIndex {}", (int)nvmlSt, i);
            /* Non-fatal. Keep going. */
        }

        nvmlSt = m_nvmlDriver->NvmlDeviceGetSerial(
            detectedGpus[i].safeNvmlHandle, detectedGpus[i].serial, sizeof(detectedGpus[i].serial));
        if (nvmlSt != NVML_SUCCESS)
        {
            log_debug("Got nvml error {} from nvmlDeviceGetSerial of nvmlIndex {}", (int)nvmlSt, i);
            detectedGpus[i].serial[0] = '\0'; // Set to empty string on failure
            /* Non-fatal. Keep going. */
        }

        nvmlBrandType_t nvmlBrand = NVML_BRAND_UNKNOWN;
        nvmlSt                    = m_nvmlDriver->NvmlDeviceGetBrand(detectedGpus[i].safeNvmlHandle, &nvmlBrand);
        if (nvmlSt != NVML_SUCCESS)
        {
            log_error("Got nvml error {} from nvmlDeviceGetBrand of nvmlIndex {}", (int)nvmlSt, i);
            /* Non-fatal. Keep going. */
        }
        detectedGpus[i].brand = (dcgmGpuBrandType_t)nvmlBrand;

        nvmlSt = m_nvmlDriver->NvmlDeviceGetPciInfo_v3(detectedGpus[i].safeNvmlHandle, &detectedGpus[i].pciInfo);
        if (nvmlSt != NVML_SUCCESS)
        {
            log_error("Got nvml error {} from nvmlDeviceGetPciInfo_v3 of nvmlIndex {}", (int)nvmlSt, i);
            /* Non-fatal. Keep going. */
        }

        nvmlSt = m_nvmlDriver->NvmlDeviceGetName(
            detectedGpus[i].safeNvmlHandle, detectedGpus[i].deviceName, sizeof(detectedGpus[i].deviceName));
        if (nvmlSt != NVML_SUCCESS)
        {
            log_error("Got nvml error {} from nvmlDeviceGetName of nvmlIndex {}", (int)nvmlSt, i);
            /* Non-fatal. Keep going. */
        }

        /* Read the arch before we check the allowlist since the arch is used for the allowlist */
        ret = HelperGetLiveChipArch(detectedGpus[i].safeNvmlHandle, detectedGpus[i].arch);
        if (ret != DCGM_ST_OK)
        {
            log_warning("Got error {} from HelperGetLiveChipArch of nvmlIndex {}", (int)ret, i);
            /* Non-fatal. Keep going. */
        }

        /* Get the virtualization mode of the GPU */

        nvmlGpuVirtualizationMode_t nvmlVirtualMode;
        nvmlSt = m_nvmlDriver->NvmlDeviceGetVirtualizationMode(detectedGpus[i].safeNvmlHandle, &nvmlVirtualMode);
        if (nvmlSt == NVML_SUCCESS)
        {
            detectedGpus[i].virtualizationMode = (dcgmGpuVirtualizationMode_t)nvmlVirtualMode;
        }
        else
        {
            detectedGpus[i].virtualizationMode = DCGM_GPU_VIRTUALIZATION_MODE_NONE;
            DCGM_LOG_ERROR << "nvmlDeviceGetVirtualizationMode returned " << (int)nvmlSt << " for nvmlIndex " << i;
            /* Non-fatal. Keep going. */
        }
        detectedGpus[i].supportGpm
            = m_gpmManager.DoesNvmlDeviceSupportGpm(*m_nvmlDriver, detectedGpus[i].safeNvmlHandle);

        InitializeNvLinkCount(detectedGpus[i]);

        ret = InitializeGpuInstances(detectedGpus[i]);
        if (ret != DCGM_ST_OK)
        {
            return ret;
        }
    }

    MergeNewlyDetectedGpuList(detectedGpus, safeHandles.size());

    /* We keep track of all GPUs that NVML knew about.
     * Do this before the for loop so that IsGpuAllowlisted doesn't
     * think we are setting invalid gpuIds */

    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        if (gpu.status == DcgmEntityStatusDetached || gpu.status == DcgmEntityStatusInaccessible)
            continue;

        if (!IsGpuAllowlisted(gpu.gpuId))
        {
            log_debug("gpuId {} is NOT on the allowlist.", gpu.gpuId);
            gpu.status = DcgmEntityStatusUnsupported;
        }

        UpdateNvLinkLinkState(gpu.gpuId);
    }

    // Remove watches on still-detached GPUs
    void *hashIter = hashtable_iter(m_entityWatchHashTable);
    while (hashIter)
    {
        auto currentIter              = hashIter;
        hashIter                      = hashtable_iter_next(m_entityWatchHashTable, hashIter);
        dcgmcm_watch_info_p watchInfo = (dcgmcm_watch_info_p)hashtable_iter_value(currentIter);
        if (watchInfo == nullptr)
        {
            continue;
        }
        auto gpuId = GetGpuIdForEntity(static_cast<dcgm_field_entity_group_t>(watchInfo->watchKey.entityGroupId),
                                       watchInfo->watchKey.entityId);
        if (gpuId
            && (m_gpus[*gpuId].status == DcgmEntityStatusDetached
                || m_gpus[*gpuId].status == DcgmEntityStatusInaccessible))
        {
            log_debug("Removing watch on detached entityId {} and fieldId {}",
                      watchInfo->watchKey.entityId,
                      watchInfo->watchKey.fieldId);
            ClearWatchInfo(watchInfo, 1);
        }
    }

    // Since we will re-init NVML. We must clear the current event mask so that we can re-register for events in
    // ManageDeviceEvents.
    memset(&m_currentEventMask[0], 0, sizeof(m_currentEventMask));
    m_gpuGoeState.fill(GpuOperationalEventState::Unregistered);
    m_useGoeEventThread = false;
    for (auto &events : m_unmatchedXidEvents)
    {
        events.clear();
    }

    /* Read and cache the GPU exclusion list on each attach */
    ReadAndCacheGpuExclusionList();

    return DCGM_ST_OK;
}

std::vector<dcgm_topology_helper_t> DcgmCacheManager::GetTopologyHelper(bool includeLinkStatus)
{
    std::vector<dcgm_topology_helper_t> gpuInfo;
    dcgmNvLinkStatus_v5 linkStatus;

    memset(&linkStatus, 0, sizeof(linkStatus));

    if (m_numGpus >= 2 && includeLinkStatus)
    {
        PopulateNvLinkLinkStatus(linkStatus);
    }

    {
        DcgmLockGuard dlg(m_mutex);

        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            dcgm_topology_helper_t gpuTopo = {};

            gpuTopo.gpuId      = gpu.gpuId;
            gpuTopo.status     = gpu.status;
            gpuTopo.nvmlDevice = gpu.safeNvmlHandle;
            gpuTopo.numNvLinks = gpu.numNvLinks;
            gpuTopo.arch       = gpu.arch;
            memcpy(gpuTopo.busId, gpu.pciInfo.busId, sizeof(gpuTopo.busId));
            if (includeLinkStatus)
            {
                memcpy(
                    gpuTopo.nvLinkLinkState, linkStatus.gpus[gpuTopo.gpuId].linkState, sizeof(gpuTopo.nvLinkLinkState));
            }
            gpuInfo.push_back(gpuTopo);
        }
    }

    return gpuInfo;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::HelperGetLiveChipArch(SafeNvmlHandle safeNvmlHandle, dcgmChipArchitecture_t &arch)
{
    arch = DCGM_CHIP_ARCH_UNKNOWN;

    if (safeNvmlHandle.nvmlDevice == nullptr)
        return DCGM_ST_BADPARAM;

    /* TODO: aalsudani - Use new NVML API from DCGM-1398. If this API returns NVML_ERROR_FUNCTION_NOT_FOUND,
                         then fall-through to the code that's already here */

    int majorCC             = 0;
    int minorCC             = 0;
    nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlDeviceGetCudaComputeCapability(safeNvmlHandle, &majorCC, &minorCC);
    if (nvmlReturn != NVML_SUCCESS)
    {
        log_error("Got error {} from nvmlDeviceGetCudaComputeCapability of nvmlDevice {}",
                  (int)nvmlReturn,
                  (void *)safeNvmlHandle.nvmlDevice);
        return DCGM_ST_NVML_ERROR;
    }

    /* Taken from here: https://en.wikipedia.org/wiki/CUDA */
    switch (majorCC)
    {
        case 0:
        case 1:
        case 2:
            arch = DCGM_CHIP_ARCH_OLDER;
            break;

        case 3:
            arch = DCGM_CHIP_ARCH_KEPLER;
            break;

        case 5:
            arch = DCGM_CHIP_ARCH_MAXWELL;
            break;

        case 6:
            arch = DCGM_CHIP_ARCH_PASCAL;
            break;

        case 7:
            if (minorCC < 5)
                arch = DCGM_CHIP_ARCH_VOLTA;
            else
                arch = DCGM_CHIP_ARCH_TURING;
            break;

        case 8:
            arch = (minorCC < 9) ? DCGM_CHIP_ARCH_AMPERE : DCGM_CHIP_ARCH_ADA;
            break;

        case 9:
            arch = DCGM_CHIP_ARCH_HOPPER;
            break;

        case 10:
        case 12:
            arch = DCGM_CHIP_ARCH_BLACKWELL;
            break;

        case 4:
        default:
            arch = DCGM_CHIP_ARCH_UNKNOWN;
            break;
    }

    log_debug("nvmlDevice {} is arch {}", (void *)safeNvmlHandle.nvmlDevice, arch);
    return DCGM_ST_OK;
}

/*****************************************************************************/
unsigned int DcgmCacheManager::AddFakeGpu(unsigned int pciDeviceId, unsigned int pciSubSystemId)
{
    unsigned int gpuId = DCGM_GPU_ID_BAD;
    dcgmcm_gpu_info_t *gpuInfo;
    int i;
    dcgmReturn_t dcgmReturn;
    dcgmcm_sample_t sample;

    if (m_numGpus >= DCGM_MAX_NUM_DEVICES)
    {
        log_error("Could not add another GPU. Already at limit of {}", DCGM_MAX_NUM_DEVICES);
        return gpuId; /* Too many already */
    }

    dcgm_mutex_lock(m_mutex);

    gpuId   = m_numGpus;
    gpuInfo = &m_gpus[gpuId];

    gpuInfo->brand                    = DCGM_GPU_BRAND_TESLA;
    gpuInfo->gpuId                    = gpuId;
    gpuInfo->safeNvmlHandle.nvmlIndex = gpuId;
    memset(&gpuInfo->pciInfo, 0, sizeof(gpuInfo->pciInfo));
    gpuInfo->pciInfo.pciDeviceId    = pciDeviceId;
    gpuInfo->pciInfo.pciSubSystemId = pciSubSystemId;
    gpuInfo->status                 = DcgmEntityStatusFake;
    gpuInfo->maxGpcs                = DCGM_MAX_INSTANCES_PER_GPU;
    strncpy(gpuInfo->uuid, "GPU-00000000-0000-0000-0000-000000000000", sizeof(gpuInfo->uuid));
    for (i = 0; i < DCGM_NVLINK_MAX_LINKS_PER_GPU; i++)
    {
        gpuInfo->nvLinkLinkState[i] = DcgmNvLinkLinkStateNotSupported;
    }

    m_numGpus++;
    m_numFakeGpus++;
    dcgm_mutex_unlock(m_mutex);

    log_info("DcgmCacheManager::AddFakeGpu {}", gpuId);

    /* Inject ECC mode as enabled so policy management works */
    memset(&sample, 0, sizeof(sample));
    sample.timestamp = timelib_usecSince1970();
    sample.val.i64   = 1;

    dcgmReturn = InjectSamples(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_ECC_MODE, &sample, 1);
    if (dcgmReturn != DCGM_ST_OK)
        log_error("Error {} from InjectSamples()", (int)dcgmReturn);

    return gpuId;
}

/*****************************************************************************/
unsigned int DcgmCacheManager::AddFakeGpu(void)
{
    return AddFakeGpu(0, 0);
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetAllGpuInfo(std::vector<dcgmcm_gpu_info_cached_t> &gpuInfo)
{
    /* Acquire the lock for consistency */
    DcgmLockGuard dlg(m_mutex);

    gpuInfo.resize(m_numGpus);

    for (auto [i, gpu] : m_gpus | std::views::enumerate | std::views::take(m_numGpus))
    {
        gpuInfo[i].gpuId              = gpu.gpuId;
        gpuInfo[i].status             = gpu.status;
        gpuInfo[i].brand              = gpu.brand;
        gpuInfo[i].nvmlIndex          = gpu.safeNvmlHandle.nvmlIndex;
        gpuInfo[i].pciInfo            = gpu.pciInfo;
        gpuInfo[i].arch               = gpu.arch;
        gpuInfo[i].virtualizationMode = gpu.virtualizationMode;
        SafeCopyTo(gpuInfo[i].uuid, gpu.uuid);
        SafeCopyTo(gpuInfo[i].serial, gpu.serial);
        SafeCopyTo(gpuInfo[i].deviceName, gpu.deviceName);
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
bool DcgmCacheManager::AreAnyGpusInHostVGPUMode(void)
{
    unsigned int gpuIdInHostVGPUMode = DCGM_GPU_ID_BAD;
    {
        DcgmLockGuard dlg(m_mutex);
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (gpu.virtualizationMode == DCGM_GPU_VIRTUALIZATION_MODE_HOST_VGPU)
            {
                gpuIdInHostVGPUMode = gpu.gpuId;
                break;
            }
        }
    }

    if (gpuIdInHostVGPUMode != DCGM_GPU_ID_BAD)
    {
        log_verbose("gpuId {} is in virtualizationMode NVML_GPU_VIRTUALIZATION_MODE_HOST_VGPU", gpuIdInHostVGPUMode);
        return true;
    }
    log_verbose("No gpus are in virtualizationMode NVML_GPU_VIRTUALIZATION_MODE_HOST_VGPU");
    return false;
}

/*****************************************************************************/
bool DcgmCacheManager::GetIsValidEntityId(dcgm_field_entity_group_t entityGroupId, dcgm_field_eid_t entityId)
{
    std::unique_ptr<DcgmLockGuard> lockGuard = std::make_unique<DcgmLockGuard>(m_mutex);
    switch (entityGroupId)
    {
        case DCGM_FE_GPU:
        {
            return entityId < m_numGpus;
        }

        case DCGM_FE_GPU_I:
        {
            unsigned int gpuId;
            return m_migManager.GetGpuIdFromInstanceId(DcgmNs::Mig::GpuInstanceId { entityId }, gpuId) == DCGM_ST_OK;
        }

        case DCGM_FE_GPU_CI:
        {
            unsigned int gpuId;
            return m_migManager.GetGpuIdFromComputeInstanceId(DcgmNs::Mig::ComputeInstanceId { entityId }, gpuId)
                   == DCGM_ST_OK;
        }

        case DCGM_FE_LINK:
        {
            dcgm_link_t link { .raw = entityId };

            switch (link.parsed.type)
            {
                case DCGM_FE_GPU:
                    if (!GetIsValidEntityId(link.parsed.type, link.parsed.gpuId))
                    {
                        return false;
                    }

                    if (link.parsed.index >= DCGM_NVLINK_MAX_LINKS_PER_GPU * 2)
                    {
                        return false;
                    }

                    break;

                case DCGM_FE_SWITCH:
                    if (link.parsed.index >= DCGM_NVLINK_MAX_LINKS_PER_NVSWITCH * 2)
                    {
                        return false;
                    }

                    /**
                     * We can't validate NVSwitches like we do GPUs, but we presume
                     * them valid as this is usually used to inject NvLink values in
                     * testing. The caller to this explicity does not call us to check
                     * NvSwitches in that context and lets them pass, so we do the same
                     * thing here.
                     */

                    break;

                default:
                    return false;
            }

            return true;
        }
        case DCGM_FE_CPU:
            return true;
        case DCGM_FE_CPU_CORE:
            return true;
        case DCGM_FE_NONE:
            return true;

        case DCGM_FE_SWITCH: // We don't validate Switch IDs here. */
        case DCGM_FE_CONNECTX:
        case DCGM_FE_COUNT:
            lockGuard.reset(nullptr);
            log_debug("GetIsValidEntityId not supported for entityGroup {}, entityId {}", entityGroupId, entityId);
            return false;

        case DCGM_FE_VGPU:
            /* Handle below */
            break;
    }

    /* This is O(n^2) but only used by injecting FVs from the test framework */
    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        for (dcgmcm_vgpu_info_p vgpu = gpu.vgpuList; vgpu != nullptr; vgpu = vgpu->next)
        {
            if (vgpu->vgpuId.vgpuInstance == entityId)
            {
                return true;
            }
        }
    }

    return false;
}

/*****************************************************************************/
dcgm_field_eid_t DcgmCacheManager::AddFakeInstance(dcgm_field_eid_t parentId)
{
    dcgm_field_eid_t entityId = DCGM_ENTITY_ID_BAD;
    if (m_numInstances >= DCGM_MAX_INSTANCES)
    {
        log_error("Could not add another instance. Already at limit of {}", DCGM_MAX_INSTANCES);
        return entityId; /* Too many already */
    }

    if (m_numGpus <= parentId)
    {
        log_error("Cannot add a GPU instance to non-existent GPU {}", parentId);
        return entityId;
    }

    if (m_gpus[parentId].instances.size() >= DCGM_MAX_INSTANCES_PER_GPU)
    {
        log_error(
            "Could not add another instance to GPU {}. Already at limit of {}", parentId, DCGM_MAX_INSTANCES_PER_GPU);
        return entityId;
    }

    entityId = parentId * DCGM_MAX_INSTANCES_PER_GPU + m_gpus[parentId].instances.size();
    log_info("DcgmCacheManager::AddFakeInstance {} {}", parentId, entityId);
    unsigned int nvmlInstanceId = m_gpus[parentId].instances.size();
    SafeGpuInstance instance;
    nvmlGpuInstanceProfileInfo_t profileInfo = {};
    nvmlGpuInstancePlacement_t placement     = {};
    auto gpuInstanceId                       = DcgmNs::Mig::GpuInstanceId { entityId };
    DcgmGpuInstance dgi(
        gpuInstanceId, nvmlInstanceId, DcgmNs::Mig::GpuInstanceProfileId { 0 }, instance, placement, profileInfo, 0);

    dgi.SetProfileName("1fg.4gb"); // Make a fake GPU instance profile name
    m_gpus[parentId].instances.push_back(dgi);
    m_migManager.RecordGpuInstance(parentId, gpuInstanceId);

    m_gpus[parentId].migEnabled = true;
    m_gpus[parentId].usedGpcs += 1;
    m_gpus[parentId].maxGpcs = DCGM_MAX_INSTANCES_PER_GPU;
    m_numInstances++;

    return entityId;
}

/*****************************************************************************/
dcgm_field_eid_t DcgmCacheManager::AddFakeComputeInstance(dcgm_field_eid_t parentId)
{
    dcgm_field_eid_t entityId = DCGM_ENTITY_ID_BAD;
    if (m_numComputeInstances >= DCGM_MAX_COMPUTE_INSTANCES)
    {
        log_error("Could not add another compute instance. Already at limit of {}", DCGM_MAX_COMPUTE_INSTANCES);
        return entityId; /* Too many already */
    }

    auto parentGpuInstanceId = DcgmNs::Mig::GpuInstanceId { parentId };

    // Find the instance that should be the parent here
    for (unsigned int gpuIndex = 0; gpuIndex < m_numGpus; gpuIndex++)
    {
        bool found { false };

        DCGM_LOG_DEBUG << "AddFakeComputeInstance GPU " << gpuIndex;

        for (auto &gpuInstance : m_gpus[gpuIndex].instances)
        {
            DCGM_LOG_DEBUG << "AddFakeComputeInstance GPU Instance " << gpuInstance.GetInstanceId();
            if (gpuInstance.GetInstanceId() == parentGpuInstanceId)
            {
                DCGM_LOG_DEBUG << "AddFakeComputeInstance " << "parentId=" << parentId << " "
                               << "parentInstId=" << parentGpuInstanceId << " "
                               << "maxCI=" << DCGM_MAX_COMPUTE_INSTANCES_PER_GPU << " "
                               << "instId=" << gpuInstance.GetInstanceId();

                if (m_gpus[gpuIndex].maxGpcs < 1)
                {
                    DCGM_LOG_ERROR << "Unable to add compute instances to gpuId " << gpuIndex
                                   << " that does not have maxGpcs > 0. " << "Use an injected GPU or a MIG-enabled GPU";
                    return DCGM_ENTITY_ID_BAD;
                }

                /*
                 * This isn't perfect: We should really compare to gpu instance
                 * slice count, but we don't do that anywhere else, so we just
                 * compare to GPU limits.
                 */
                if (m_gpus[gpuIndex].ciCount >= DCGM_MAX_COMPUTE_INSTANCES_PER_GPU)
                {
                    DCGM_LOG_ERROR << "Unable to add compute instances to gpuId " << gpuIndex << " that has "
                                   << m_gpus[gpuIndex].ciCount << " compute instances. "
                                   << "Use an injected GPU or a MIG-enabled GPU";
                    return DCGM_ENTITY_ID_BAD;
                }

                // Add the compute instance here
                dcgmcm_gpu_compute_instance_t ci = {};
                ci.dcgmComputeInstanceId
                    = DcgmNs::Mig::ComputeInstanceId { m_gpus[gpuIndex].gpuId * m_gpus[gpuIndex].maxGpcs
                                                       + m_gpus[gpuIndex].ciCount };
                ci.nvmlComputeInstanceId = DcgmNs::Mig::Nvml::ComputeInstanceId {};
                ci.parentGpuId           = m_gpus[gpuIndex].gpuId;
                ci.profile.sliceCount    = 1;
                ci.profileName           = "1fc.1g.4gb"; // Make a fake compute instance profile name
                gpuInstance.AddComputeInstance(ci);
                entityId = ci.dcgmComputeInstanceId.id;
                log_info("DcgmCacheManager::AddFakeComputeInstance {} {}", gpuIndex, entityId);
                m_migManager.RecordGpuComputeInstance(gpuIndex, gpuInstance.GetInstanceId(), ci.dcgmComputeInstanceId);
                m_numComputeInstances++;
                m_gpus[gpuIndex].ciCount++;
                found = true;
                break;
            }
        }

        if (found)
        {
            break;
        }
    }

    if (entityId == DCGM_ENTITY_ID_BAD)
    {
        log_error(
            "Could not find GPU instance {} on any of the GPUs or room for a compute instance. No compute instance added.",
            parentId);
    }

    return entityId;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::SetGpuNvLinkLinkState(unsigned int gpuId,
                                                     unsigned int linkId,
                                                     dcgmNvLinkLinkState_t linkState)
{
    std::unique_ptr<DcgmLockGuard> lockGuard = std::make_unique<DcgmLockGuard>(m_mutex);

    if (gpuId >= m_numGpus)
    {
        lockGuard.reset(nullptr);
        log_error("Bad gpuId {}", gpuId);
        return DCGM_ST_BADPARAM;
    }

    if (linkId >= DCGM_NVLINK_MAX_LINKS_PER_GPU)
    {
        lockGuard.reset(nullptr);
        log_error("SetGpuNvLinkLinkState called for invalid linkId {}", linkId);
        return DCGM_ST_BADPARAM;
    }

    m_gpus[gpuId].nvLinkLinkState[linkId] = linkState;
    lockGuard.reset(nullptr);
    log_info("Set gpuId {}, link {} to link state {}", gpuId, linkId, linkState);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::SetEntityNvLinkLinkState(dcgm_field_entity_group_t entityGroupId,
                                                        dcgm_field_eid_t entityId,
                                                        unsigned int linkId,
                                                        dcgmNvLinkLinkState_t linkState)
{
    if (entityGroupId == DCGM_FE_GPU)
    {
        return SetGpuNvLinkLinkState(entityId, linkId, linkState);
    }

    log_error("entityGroupId {} does not support setting NvLink link state", entityGroupId);
    return DCGM_ST_NOT_SUPPORTED;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::Init(int pollInLockStep, double /*maxSampleAge*/, bool nvmlLoaded)
{
    if (!m_nvmlDriver->HasRun())
    {
        m_nvmlDriver->SetHangDetectMonitor(m_monitor);
        m_nvmlDriver->Start();
    }

    m_pollInLockStep = pollInLockStep;

    dcgmReturn_t ret = AttachGpus(nvmlLoaded);
    if (ret != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "Cannot successfully attach to the GPUs: " << errorString(ret);
        return ret;
    }

    /* Start the event watch before we start the event reading thread */
    ManageDeviceEvents(DCGM_GPU_ID_BAD, 0);

    /* Don't bother starting the event and kmsg threads if NVML isn't loaded */
    if (m_nvmlLoaded.load(std::memory_order_acquire))
    {
        if (!m_eventThread)
        {
            log_error("m_eventThread was NULL. We're unlikely to collect any events.");
            return DCGM_ST_GENERIC_ERROR;
        }
        m_eventThread->SetHangDetectMonitor(m_monitor);
        int st = m_eventThread->Start();
        if (st)
        {
            log_error("m_eventThread->Start() returned {}", st);
            return DCGM_ST_GENERIC_ERROR;
        }

        if (!m_kmsgThread)
        {
            log_error("m_kmsgThread was NULL. We're unlikely to collect any events.");
            return DCGM_ST_GENERIC_ERROR;
        }
        if (!m_kmsgThread->HasRun())
        {
            st = m_kmsgThread->Start();
            if (st)
            {
                log_error("m_kmsgThread->Start() returned {}", st);
                return DCGM_ST_GENERIC_ERROR;
            }
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
void DcgmCacheManager::StopThread(DcgmThread *dcgmThread)
{
    if (dcgmThread)
    {
        try
        {
            int st = dcgmThread->StopAndWait(10000);
            if (st)
            {
                log_warning("Killing thread that is still running.");
                dcgmThread->Kill();
            }
            else
            {
                log_info("Event thread was stopped normally.");
            }
        }
        catch (std::exception const &ex)
        {
            DCGM_LOG_ERROR << "Exception in thread StopAndWait(): " << ex.what();
            dcgmThread->Kill();
        }
        catch (...)
        {
            DCGM_LOG_ERROR << "Unknown exception in thread StopAndWait()";
            dcgmThread->Kill();
        }

        delete dcgmThread;
    }
    else
    {
        log_warning("dcgmThread was NULL");
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::Shutdown()
{
    dcgmReturn_t retSt = DCGM_ST_OK;

    log_info("Stopping event thread.");
    StopThread(m_eventThread);
    m_eventThread = nullptr;

    log_info("Stopping kmsg thread.");
    StopThread(m_kmsgThread);
    m_kmsgThread = nullptr;

    /* Wake up the cache manager thread if it's sleeping. No need to wait */
    TaskRunner::Stop();
    UpdateAllFields(0);

    /* Wait for the thread to exit for a reasonable amount of time. After that,
       just kill the polling thread so we don't wait forever */
    try
    {
        int st = StopAndWait(30000);
        if (st)
        {
            DCGM_LOG_WARNING << "Killing stats thread that is still running.";
            Kill();
        }
    }
    catch (std::exception const &ex)
    {
        DCGM_LOG_ERROR << "Exception in StopAndWait(): " << ex.what();
        Kill();
    }
    catch (...)
    {
        DCGM_LOG_ERROR << "Unknown exception in StopAndWait()";
        Kill();
    }

    /* Sending an empty vgpuList to free vgpuList of all GPUs*/
    SafeVgpuInstance vgpuInstanceCount;
    vgpuInstanceCount.generation   = 0;
    vgpuInstanceCount.vgpuInstance = 0;
    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        ManageVgpuList(gpu.gpuId, &vgpuInstanceCount);
    }

    if (m_entityWatchHashTable)
    {
        hashtable_destroy(m_entityWatchHashTable);
        m_entityWatchHashTable = 0;
    }

    return retSt;
}

/*****************************************************************************/
dcgmGpuBrandType_t DcgmCacheManager::GetGpuBrand(unsigned int gpuId)
{
    DcgmLockGuard dlg(m_mutex);
    if (gpuId >= m_numGpus)
    {
        return DCGM_GPU_BRAND_UNKNOWN;
    }
    return m_gpus[gpuId].brand;
}

/*****************************************************************************/
void DcgmCacheManager::EntityIdToWatchKey(dcgm_entity_key_t *watchKey,
                                          dcgm_field_entity_group_t entityGroupId,
                                          dcgm_field_eid_t entityId,
                                          unsigned int fieldId)
{
    if (!watchKey)
        return;

    watchKey->entityId      = entityId;
    watchKey->entityGroupId = entityGroupId;
    watchKey->fieldId       = fieldId;
}

dcgmReturn_t DcgmCacheManager::SetPracticalEntityInfo(dcgmcm_watch_info_t &watchInfo) const
{
    dcgmReturn_t ret = DCGM_ST_OK;

    switch (watchInfo.watchKey.entityGroupId)
    {
        case DCGM_FE_NONE:
        case DCGM_FE_GPU:
        case DCGM_FE_VGPU:
        case DCGM_FE_SWITCH:
        case DCGM_FE_LINK:
        case DCGM_FE_CPU:
        case DCGM_FE_CPU_CORE:
        case DCGM_FE_CONNECTX:
            // Initialized by our caller already
            return DCGM_ST_OK;

        case DCGM_FE_GPU_I:
        case DCGM_FE_GPU_CI:

            // Set below
            break;

        default:
            DCGM_LOG_WARNING << "Received group id " << watchInfo.watchKey.entityGroupId
                             << " which has no known practical group id";
            return DCGM_ST_BADPARAM;
    }

    dcgm_field_meta_p fieldMeta = DcgmFieldGetById(watchInfo.watchKey.fieldId);
    if (fieldMeta == nullptr)
    {
        DCGM_LOG_DEBUG << "No field information for " << watchInfo.watchKey.fieldId;
        return DCGM_ST_BADPARAM;
    }

    switch (fieldMeta->entityLevel)
    {
        case DCGM_FE_GPU:
        {
            // This field can only be watched / retrieved at the GPU level. If passed in an instance or
            // compute instance, then translate it to the corresponding GPU id.
            unsigned int gpuId {};
            if (watchInfo.watchKey.entityGroupId == DCGM_FE_GPU_I)
            {
                ret = m_migManager.GetGpuIdFromInstanceId(DcgmNs::Mig::GpuInstanceId { watchInfo.watchKey.entityId },
                                                          gpuId);
            }
            else
            {
                // This is a compute instance
                ret = m_migManager.GetGpuIdFromComputeInstanceId(
                    DcgmNs::Mig::ComputeInstanceId { watchInfo.watchKey.entityId }, gpuId);
            }

            if (ret != DCGM_ST_OK)
            {
                LOG_VERBOSE << "Unable to find a GPU id for entity " << watchInfo.watchKey.entityId << " from group "
                            << watchInfo.watchKey.entityGroupId;
                return ret;
            }

            watchInfo.practicalEntityGroupId = DCGM_FE_GPU;
            watchInfo.practicalEntityId      = gpuId;
            break;
        }
        case DCGM_FE_GPU_I:
        {
            // This field can only be watched / retrieved at the GPU or GPU instance level. If passed in a
            // compute instance, then translate it to the corresponding GPU instance id.
            if (watchInfo.watchKey.entityGroupId == DCGM_FE_GPU_CI)
            {
                DcgmNs::Mig::GpuInstanceId instanceId;
                ret = m_migManager.GetInstanceIdFromComputeInstanceId(
                    DcgmNs::Mig::ComputeInstanceId { watchInfo.watchKey.entityId }, instanceId);

                if (ret != DCGM_ST_OK)
                {
                    LOG_VERBOSE << "Unable to find a GPU instance for compute instance " << watchInfo.watchKey.entityId;
                    return ret;
                }

                watchInfo.practicalEntityId      = instanceId.id;
                watchInfo.practicalEntityGroupId = DCGM_FE_GPU_I;
            }
            else
            {
                // Any other entityGroupId requires no change
                watchInfo.practicalEntityGroupId
                    = static_cast<dcgm_field_entity_group_t>(watchInfo.watchKey.entityGroupId);
                watchInfo.practicalEntityId = watchInfo.watchKey.entityId;
            }
            break;
        }
        case DCGM_FE_GPU_CI:
        default:
        {
            // No change is required since we can watch this at any level.
            watchInfo.practicalEntityGroupId = static_cast<dcgm_field_entity_group_t>(watchInfo.watchKey.entityGroupId);
            watchInfo.practicalEntityId      = watchInfo.watchKey.entityId;
            break;
        }
    }

    return ret;
}

/*****************************************************************************/
dcgmcm_watch_info_p DcgmCacheManager::AllocWatchInfo(dcgm_entity_key_t entityKey)
{
    dcgmcm_watch_info_p retInfo = new dcgmcm_watch_info_t;

    retInfo->watchKey              = entityKey;
    retInfo->isWatched             = 0;
    retInfo->hasSubscribedWatchers = 0;
    retInfo->lastStatus            = NVML_SUCCESS;
    retInfo->lastQueriedUsec       = 0;
    retInfo->monitorIntervalUsec   = 0;
    retInfo->maxAgeUsec            = DCGM_MAX_AGE_USEC_DEFAULT;
    retInfo->execTimeUsec          = 0;
    retInfo->fetchCount            = 0;
    retInfo->watchGeneration       = g_nextWatchGeneration.fetch_add(1, std::memory_order_relaxed);
    retInfo->timeSeries            = 0;
    retInfo->pushedByModule        = false;

    // Explicitly initialize these fields to make valgrind happy
    retInfo->practicalEntityGroupId = static_cast<dcgm_field_entity_group_t>(retInfo->watchKey.entityGroupId);
    retInfo->practicalEntityId      = retInfo->watchKey.entityId;

    // Initialize the practical watch information for fields whose data is not retrievable
    // in all the places where they can be watched. This is relevant for MIG mode.
    SetPracticalEntityInfo(*retInfo);
    return retInfo;
}

/*****************************************************************************/
void DcgmCacheManager::FreeWatchInfo(dcgmcm_watch_info_p watchInfo)
{
    /* Call the static version that is used by the hashtable callbacks */
    entityValueFreeCB(watchInfo);
}

/*****************************************************************************/
dcgmcm_watch_info_p DcgmCacheManager::GetEntityWatchInfo(dcgm_field_entity_group_t entityGroupId,
                                                         dcgm_field_eid_t entityId,
                                                         unsigned int fieldId,
                                                         int createIfNotExists)
{
    dcgmcm_watch_info_p retInfo = 0;
    dcgmMutexReturn_t mutexReturn;
    void *hashKey = 0;
    static_assert(sizeof(hashKey) == sizeof(dcgm_entity_key_t));
    int st;

    mutexReturn = dcgm_mutex_lock_me(m_mutex);

    /* Global watches have no entityId */
    if (entityGroupId == DCGM_FE_NONE)
        entityId = 0;

    EntityIdToWatchKey((dcgm_entity_key_t *)&hashKey, entityGroupId, entityId, fieldId);

    retInfo = (dcgmcm_watch_info_p)hashtable_get(m_entityWatchHashTable, hashKey);
    if (!retInfo)
    {
        if (!createIfNotExists)
        {
            if (mutexReturn == DCGM_MUTEX_ST_OK)
                dcgm_mutex_unlock(m_mutex);
            log_debug("watch key eg {}, eid {}, fieldId {} doesn't exist. createIfNotExists == false",
                      entityGroupId,
                      entityId,
                      fieldId);
            return NULL;
        }

        /* Allocate a new one */
        log_debug("Adding WatchInfo on entityKey {} (eg {}, entityId {}, fieldId {})",
                  (void *)hashKey,
                  entityGroupId,
                  entityId,
                  fieldId);
        dcgm_entity_key_t addKey;
        EntityIdToWatchKey(&addKey, entityGroupId, entityId, fieldId);
        retInfo = AllocWatchInfo(addKey);
        st      = hashtable_set(m_entityWatchHashTable, hashKey, retInfo);
        if (st)
        {
            log_error("hashtable_set failed with st {}. Likely out of memory", st);
            FreeWatchInfo(retInfo);
            retInfo = 0;
        }
    }
    else
    {
        if (auto ret = SetPracticalEntityInfo(*retInfo); ret != DCGM_ST_OK)
        {
            log_debug("SetPracticalEntityInfo failed with st {}.", ret);
        }
    }

    if (mutexReturn == DCGM_MUTEX_ST_OK)
        dcgm_mutex_unlock(m_mutex);

    return retInfo;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::EmptyCache(void)
{
    dcgm_mutex_lock(m_mutex);
    ClearAllEntities(1);
    m_accountingManager.EmptyPidCache();
    dcgm_mutex_unlock(m_mutex);

    return DCGM_ST_OK;
}

/*********************************f********************************************/
std::optional<int> DcgmCacheManager::GpuIdToNvmlIndex(unsigned int gpuId)
{
    DcgmLockGuard dlg(m_mutex);
    /* Treat as index for now. Just bounds check it */
    if (gpuId >= m_numGpus)
    {
        return std::nullopt;
    }
    return m_gpus[gpuId].safeNvmlHandle.nvmlIndex;
}

/*********************************f********************************************/
std::optional<unsigned int> DcgmCacheManager::NvmlIndexToGpuId(int nvmlIndex)
{
    {
        DcgmLockGuard dlg(m_mutex);
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (gpu.safeNvmlHandle.nvmlIndex == (unsigned int)nvmlIndex && gpu.status != DcgmEntityStatusDetached)
            {
                return gpu.gpuId;
            }
        }
    }
    log_error("nvmlIndex {} not found in {} gpus", nvmlIndex, m_numGpus);
    return std::nullopt;
}

/*********************************f********************************************/
dcgmReturn_t DcgmCacheManager::Start(void)
{
    SetThreadName("cache_mgr_main");

    int st = DcgmThread::Start();
    if (st)
    {
        DCGM_LOG_ERROR << "DcgmThread::Start() returned " << st;
        return DCGM_ST_GENERIC_ERROR;
    }

    /* Wait for the thread to actually run so it can service UpdateAllFields...etc. */

    long long waitSoFarUsec = 0;
    long long waitFor       = 100;
    long long timeOutUsec   = 30000000; /* 30 second timeout. Should never hit unless we're
                                       at a breakpoint or something */
    for (waitSoFarUsec = 0; waitSoFarUsec < timeOutUsec; waitSoFarUsec += waitFor)
    {
        if (HasRun())
        {
            DCGM_LOG_DEBUG << "Waited " << waitSoFarUsec << " usec for the cache manager thread to start.";
            return DCGM_ST_OK;
        }

        usleep(waitFor);
    }

    DCGM_LOG_ERROR << "Timed out waiting for the cache manager thread to start after " << waitSoFarUsec << " usec.";
    return DCGM_ST_TIMEOUT;
}

/*********************************f********************************************/
DcgmEntityStatus_t DcgmCacheManager::GetGpuStatus(unsigned int gpuId)
{
    log_debug("Checking status for gpu {}", gpuId);
    DcgmLockGuard dlg(m_mutex);
    if (gpuId >= m_numGpus)
    {
        return DcgmEntityStatusUnknown;
    }
    return m_gpus[gpuId].status;
}

/******************************************************************************/
dcgmReturn_t DcgmCacheManager::GetGpuArch(unsigned int gpuId, dcgmChipArchitecture_t &arch)
{
    DcgmLockGuard dlg(m_mutex);
    if (gpuId >= m_numGpus)
    {
        return DCGM_ST_BADPARAM;
    }
    arch = m_gpus[gpuId].arch;
    return DCGM_ST_OK;
}

/*********************************f********************************************/
DcgmResult<bool> DcgmCacheManager::PauseGpu(unsigned int gpuId)
{
    if (gpuId >= m_numGpus)
    {
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    switch (m_gpus[gpuId].status)
    {
        case DcgmEntityStatusDisabled:
        case DcgmEntityStatusUnknown:
        default:
            /* Nothing to do */
            return false;

        case DcgmEntityStatusOk:
            /* Pause the GPU */
            m_gpus[gpuId].status = DcgmEntityStatusDisabled;
            return true;
    }
}

/*****************************************************************************/
DcgmResult<bool> DcgmCacheManager::ResumeGpu(unsigned int gpuId)
{
    if (gpuId >= m_numGpus)
    {
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    switch (m_gpus[gpuId].status)
    {
        case DcgmEntityStatusOk:
        case DcgmEntityStatusUnknown:
        default:
            /* Nothing to do */
            return false;

        case DcgmEntityStatusDisabled:
            /* Resume the GPU */
            m_gpus[gpuId].status = DcgmEntityStatusOk;
            return true;
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::Pause()
{
    std::vector<unsigned int> pausedGpus;
    pausedGpus.reserve(DCGM_MAX_NUM_DEVICES);
    {
        DcgmLockGuard dlg(m_mutex);
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (gpu.status > DcgmEntityStatusUnknown && gpu.status != DcgmEntityStatusDetached)
            {
                auto ret = PauseGpu(gpu.gpuId);
                if (ret.is_error())
                {
                    dlg.Unlock();
                    log_error("failed to pause GPU {}, ret: {}", gpu.gpuId, ret.error());
                    return ret.error();
                }
                if (ret.value())
                {
                    pausedGpus.push_back(gpu.gpuId);
                }
            }
        }
    }

    for (auto const &gpuId : pausedGpus)
    {
        log_info("gpuId {} PAUSED.", gpuId);
    }

    if (!pausedGpus.empty())
    {
        /* Force an update to occur so that we get blank values saved */
        (void)UpdateAllFields(1);
    }
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::Resume()
{
    std::vector<unsigned int> resumedGpus;
    resumedGpus.reserve(DCGM_MAX_NUM_DEVICES);
    {
        DcgmLockGuard dlg(m_mutex);
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (gpu.status > DcgmEntityStatusUnknown && gpu.status != DcgmEntityStatusDetached)
            {
                auto ret = ResumeGpu(gpu.gpuId);
                if (ret.is_error())
                {
                    dlg.Unlock();
                    log_error("failed to resume GPU {}, ret: {}", gpu.gpuId, ret.error());
                    return ret.error();
                }
                if (ret.value())
                {
                    resumedGpus.push_back(gpu.gpuId);
                }
            }
        }
    }

    for (auto const &gpuId : resumedGpus)
    {
        log_info("gpuId {} RESUMED.", gpuId);
    }
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::UpdateAllFields(int waitForUpdate)
{
    using namespace DcgmNs;
    auto task = Enqueue(make_task("DoOneUpdateAllFields", [this] { return DoOneUpdateAllFields(); }));

    if (!task.has_value())
    {
        DCGM_LOG_ERROR << "Unable to enqueueDoOneUpdateAllFields";
        return DCGM_ST_GENERIC_ERROR;
    }
    else if (waitForUpdate)
    {
        if (HasRun())
        {
            /* Wait for the return value */
            timelib64_t nextWakeup = (*task).get();
            DCGM_LOG_DEBUG << "DoOneUpdateAllFields returned " << (long long)nextWakeup;
        }
        else
        {
            DCGM_LOG_DEBUG << "Skipping waitForUpdate since cache thread hasn't run yet.";
        }
    }

    return DCGM_ST_OK;
}

std::optional<std::shared_future<dcgmReturn_t>> DcgmCacheManager::DetachDriver()
{
    return Enqueue(DcgmNs::make_task("DetachDriver", [this] { return DetachDriverImpl(); }));
}

dcgmReturn_t DcgmCacheManager::DetachDriverImpl()
{
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_info("Driver is already in unloaded state in cache manager.");
        return DCGM_ST_OK;
    }

    log_info("Detaching driver");

    StopThread(m_eventThread);
    m_eventThread = nullptr;
    // we don't need to take any lock to UninitializeNvmlEventSet as event thread has stopped.
    UninitializeNvmlEventSet();
    // We must stop the event thread before entering driver attach and detach contexts to avoid deadlocks.

    // Updates GPU status inside cache manager
    // This is a critical section where we mark each gpu as detached, etc. We cannot do this before stopping event
    // thread as event thread may update them as well.
    dcgm_mutex_lock(m_mutex);
    m_nvmlLoaded.store(false, std::memory_order_release);
    // Preserve all GPUs info
    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        gpu.status = DcgmEntityStatusDetached;
    }
    dcgm_mutex_unlock(m_mutex);

    m_nvmlDriver->BlockNewTasks();

    log_info("Detached driver from cache manager");
    return DCGM_ST_OK;
}


std::optional<std::shared_future<dcgmReturn_t>> DcgmCacheManager::AttachDriver()
{
    return Enqueue(DcgmNs::make_task("AttachDriver", [this] { return AttachDriverImpl(); }));
}

dcgmReturn_t DcgmCacheManager::AttachDriverImpl()
{
    if (m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_info("Driver is already in loaded state in cache manager.");
        return DCGM_ST_OK;
    }

    log_info("Attaching driver");
    m_nvmlDriver->AllowNewTasks();

    m_eventThread = new DcgmCacheManagerEventThread(this);
    // The NVML context is maintained at the host engine level.
    DcgmHostEngineHandler *pDcgmHandle = DcgmHostEngineHandler::Instance();
    if (!pDcgmHandle)
    {
        log_error("Failed to get DcgmHostEngineHandler instance");
        return DCGM_ST_GENERIC_ERROR;
    }

    if (auto ret = Init(m_pollInLockStep, 0, pDcgmHandle->IsNvmlLoaded()); ret != DCGM_ST_OK)
    {
        log_error("Failed to re-init cache manager");
        return ret;
    }

    WatchMetaGroupFieldsForNewAttachedGpus();
    log_info("Attached driver to cache manager");
    return DCGM_ST_OK;
}

void DcgmCacheManager::WatchMetaGroupFieldsForNewAttachedGpus()
{
    // Skip DCGM_GROUP_ALL_INSTANCES, DCGM_GROUP_ALL_COMPUTE_INSTANCES and DCGM_GROUP_ALL_ENTITIES as they are not
    // implemented yet,
    std::array<std::pair<dcgm_field_entity_group_t, dcgmGpuGrp_t>, 1> constexpr metaGroups {
        std::make_pair(DCGM_FE_GPU, DCGM_GROUP_ALL_GPUS),
    };

    for (auto const &[entityGroup, metaGroupId] : metaGroups)
    {
        std::vector<dcgmGroupEntityPair_t> activeEntities;

        if (auto ret = GetAllEntitiesOfEntityGroup(1, entityGroup, activeEntities); ret != DCGM_ST_OK)
        {
            log_error("Failed to get all active entities, ret: {}", ret);
            activeEntities.clear();
        }

        for (auto const &entity : activeEntities)
        {
            std::list<DcgmWatchedFieldInfo> watchedFields;
            {
                DcgmLockGuard dlg = DcgmLockGuard(m_mutex);
                watchedFields     = m_metaGroupWatchedFields[metaGroupId];
            }
            for (auto const &watchedField : watchedFields)
            {
                bool wasFirstWatcher = false;
                if (auto ret = AddFieldWatch(entity.entityGroupId,
                                             entity.entityId,
                                             watchedField.fieldId,
                                             watchedField.monitorIntervalUsec,
                                             watchedField.maxSampleAge,
                                             watchedField.maxKeepSamples,
                                             watchedField.watcher,
                                             false,
                                             false,
                                             wasFirstWatcher);
                    ret != DCGM_ST_OK)
                {
                    log_error("Failed to add field watch for entity {} with entity type {}, field id: {}, ret: {}",
                              entity.entityId,
                              entity.entityGroupId,
                              watchedField.fieldId,
                              ret);
                }
                else
                {
                    log_debug("Added field watch for entity {} with entity type {}, field id: {}",
                              entity.entityId,
                              entity.entityGroupId,
                              watchedField.fieldId);
                }
            }
        }
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ManageDeviceEvents(unsigned int /* addWatchOnGpuId */,
                                                  unsigned short /* addWatchOnFieldId */)
{
    unsigned long long desiredEvents[DCGM_MAX_NUM_DEVICES] = { 0 };
    unsigned long long eventsMap                           = nvmlEventTypeXidCriticalError;
    nvmlReturn_t nvmlReturn;
    dcgmReturn_t ret = DCGM_ST_OK;

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return DCGM_ST_OK;
    }

    ret = InitializeNvmlEventSet();
    if (ret != DCGM_ST_OK)
    {
        return ret;
    }

    struct GpuEventRegistration
    {
        unsigned int gpuId;
        SafeNvmlHandle safeNvmlHandle;
        std::string uuid;
    };

    std::vector<GpuEventRegistration> eventMaskChangedGpus;
    std::vector<GpuEventRegistration> unregisteredGoeGpus;
    eventMaskChangedGpus.reserve(DCGM_MAX_NUM_DEVICES);
    unregisteredGoeGpus.reserve(DCGM_MAX_NUM_DEVICES);
    {
        DcgmLockGuard dlg(m_mutex);

        /* First, walk all GPUs to build a bitmask of which event types we care about */
        for (unsigned int gpuId = 0; gpuId < m_numGpus; gpuId++)
        {
            if (m_gpus[gpuId].status == DcgmEntityStatusDetached || m_gpus[gpuId].status == DcgmEntityStatusFake)
            {
                continue;
            }

            /* We always subscribe for XIDs so that we have SOMETHING watched. Otherwise,
           the event thread won't start */
#if 1
            if (m_gpus[gpuId].arch >= DCGM_CHIP_ARCH_AMPERE && m_driverIsR450OrNewer)
            {
                desiredEvents[gpuId] |= eventsMap | nvmlEventMigConfigChange;
            }
            else
            {
                desiredEvents[gpuId] |= eventsMap;
            }

#else
            watchInfo = GetEntityWatchInfo(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_XID_ERROR);
            if (watchInfo->isWatched || ((gpuId == addWatchOnGpuId) && (addWatchOnFieldId == watchInfo->fieldId)))
            {
                log_debug("gpuId {} wants nvmlEventTypeXidCriticalError", gpuId);
                desiredEvents[gpuId] |= nvmlEventTypeXidCriticalError;
            }
#endif

            // TODO: add a check here to investigate gpuInstanceId and computeInstanceId.
            GpuEventRegistration gpuRegistration {
                .gpuId          = gpuId,
                .safeNvmlHandle = m_gpus[gpuId].safeNvmlHandle,
                .uuid           = m_gpus[gpuId].uuid,
            };
            if (desiredEvents[gpuId] != m_currentEventMask[gpuId])
            {
                eventMaskChangedGpus.push_back(gpuRegistration);
            }
            if (m_gpuGoeState[gpuId] == GpuOperationalEventState::Unregistered)
            {
                unregisteredGoeGpus.push_back(std::move(gpuRegistration));
            }
        }
    }

    if (eventMaskChangedGpus.empty() && unregisteredGoeGpus.empty())
    {
        return DCGM_ST_OK;
    }

    for (auto const &gpu : eventMaskChangedGpus)
    {
        log_debug("gpuId {}, desiredEvents x{}, m_currentEventMask x{}",
                  gpu.gpuId,
                  desiredEvents[gpu.gpuId],
                  m_currentEventMask[gpu.gpuId]);
    }

    for (auto const &gpu : unregisteredGoeGpus)
    {
        nvmlGpuOperationalEventConfig_v1_t config {};
        SafeCopyTo(config.uuid, gpu.uuid.c_str());
        config.minLogLevel = NVML_GPU_OPERATIONAL_EVENT_LOG_LEVEL_ALL;
        config.minSeverity = NVML_OPERATIONAL_EVENT_SEVERITY_ALL;

        nvmlReturn = m_nvmlDriver->NvmlEventSetRegisterGpuOperationalEvents_v1(m_nvmlEventSet, &config);
        switch (nvmlReturn)
        {
            case NVML_SUCCESS:
            {
                DcgmLockGuard dlg(m_mutex);
                m_gpuGoeState[gpu.gpuId] = GpuOperationalEventState::Active;
            }
                m_useGoeEventThread = true;
                break;
            case NVML_ERROR_FUNCTION_NOT_FOUND:
            case NVML_ERROR_NOT_SUPPORTED:
            case NVML_ERROR_INSUFFICIENT_RESOURCES:
            {
                DcgmLockGuard dlg(m_mutex);
                m_gpuGoeState[gpu.gpuId] = GpuOperationalEventState::Unavailable;
            }
                log_debug("GPU Operational Events are unavailable for gpuId {}. Using legacy XID events.", gpu.gpuId);
                break;
            default:
                log_error("ManageDeviceEvents: nvmlEventSetRegisterGpuOperationalEvents_v1 returned {} for gpuId {}",
                          static_cast<int>(nvmlReturn),
                          gpu.gpuId);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
        }
    }

    for (auto const &gpu : eventMaskChangedGpus)
    {
        unsigned long long appliedMask = 0;

        // The v3 wait API also delivers event-bit subscriptions, so retain them when GOE is enabled.
        auto const maskToRegister = desiredEvents[gpu.gpuId] & ~nvmlEventMigConfigChange;
        if (maskToRegister != 0)
        {
            nvmlReturn = m_nvmlDriver->NvmlDeviceRegisterEvents(gpu.safeNvmlHandle, maskToRegister, m_nvmlEventSet);
            if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
            {
                log_warning("ManageDeviceEvents: Desired events are not supported for gpuId: {}. Events mask: {}",
                            gpu.gpuId,
                            maskToRegister);
                continue;
            }
            else if (nvmlReturn != NVML_SUCCESS)
            {
                log_error("ManageDeviceEvents: nvmlDeviceRegisterEvents returned {} for gpuId {}",
                          static_cast<int>(nvmlReturn),
                          gpu.gpuId);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            appliedMask |= maskToRegister;
        }

        if (desiredEvents[gpu.gpuId] & nvmlEventMigConfigChange)
        {
            // New nvml enables us to listen to MIG change event regardless MIG state.
            // Ignore NVML_ERROR_NOT_SUPPORTED to ensure backward compatibility with older drivers.
            nvmlReturn
                = m_nvmlDriver->NvmlDeviceRegisterEvents(gpu.safeNvmlHandle, nvmlEventMigConfigChange, m_nvmlEventSet);
            switch (nvmlReturn)
            {
                case NVML_ERROR_NOT_SUPPORTED:
                    break;
                case NVML_SUCCESS:
                    appliedMask |= nvmlEventMigConfigChange;
                    break;
                default:
                    log_error("ManageDeviceEvents: nvmlDeviceRegisterEvents returned {} for gpuId {}",
                              (int)nvmlReturn,
                              (int)gpu.gpuId);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
        }

        log_debug("Set nvmlIndex {} event mask to x{}", gpu.gpuId, appliedMask);

        {
            DcgmLockGuard dlg             = DcgmLockGuard(m_mutex);
            m_currentEventMask[gpu.gpuId] = appliedMask;
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
bool DcgmCacheManager::DriverVersionIsAtLeast(std::string const &compareVersion)
{
    DcgmLockGuard dlg = DcgmLockGuard(m_mutex);
    return m_driverVersion >= compareVersion;
}

/*****************************************************************************/
void DcgmCacheManager::ReadAndCacheDriverVersions(void)
{
    char driverVersion[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = { 0 };

    nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlSystemGetDriverVersion(driverVersion, sizeof(driverVersion));
    if (NVML_SUCCESS != nvmlReturn)
    {
        DCGM_LOG_ERROR << "nvmlSystemGetDriverVersion returned " << (int)nvmlReturn << ": "
                       << m_nvmlDriver->NvmlErrorString(nvmlReturn);
        DcgmLockGuard dlg     = DcgmLockGuard(m_mutex);
        m_driverVersion       = "";
        m_driverIsR450OrNewer = false;
        return;
    }

    DcgmLockGuard dlg = DcgmLockGuard(m_mutex);
    m_driverVersion   = "";
    std::string version(driverVersion);

    try
    {
        m_driverMajorVersion = stoi(version.substr(0, version.find(".")));
    }
    catch (std::exception const &ex)
    {
        /* log exception but continue, m_driverMajorVersion will be treated as old driver (<510) */
        DCGM_LOG_WARNING << "Unable to parse driver major version. Ex: " << ex.what();
    }

    m_driverFullVersion = version;
    log_debug("The full driver version is {}", m_driverFullVersion);
    version.erase(std::remove(version.begin(), version.end(), '.'), version.end());
    if (version.empty())
    {
        log_debug("nvmlSystemGetDriverVersion returned an empty string.");
        m_driverVersion       = "";
        m_driverIsR450OrNewer = false;
        return;
    }

    m_driverVersion = std::move(version);

    if (DriverVersionIsAtLeast("45000"))
    {
        m_driverIsR450OrNewer = true;
    }
    else
    {
        m_driverIsR450OrNewer = false;
    }

    if (DriverVersionIsAtLeast("52000"))
    {
        m_driverIsR520OrNewer = true;
    }
    else
    {
        m_driverIsR520OrNewer = false;
    }

    DCGM_LOG_INFO << "Parsed driver string is " << m_driverVersion << ", IsR450OrNewer: " << m_driverIsR450OrNewer
                  << ", IsR520OrNewer: " << m_driverIsR520OrNewer;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::NvmlPreWatch(unsigned int gpuId, unsigned short dcgmFieldId)
{
    nvmlReturn_t nvmlReturn;
    dcgm_field_meta_p fieldMeta = 0;
    nvmlEnableState_t enabledState;

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
        return DCGM_ST_UNKNOWN_FIELD;

    if (fieldMeta->scope != DCGM_FS_GLOBAL)
    {
        if (gpuId >= m_numGpus)
        {
            log_error("NvmlPreWatch: gpuId {} too high. We've detected {} GPUs", gpuId, m_numGpus);
            return DCGM_ST_GENERIC_ERROR;
        }

        if (m_gpus[gpuId].status == DcgmEntityStatusFake)
        {
            log_debug("Skipping NvmlPreWatch for fieldId {}, fake gpuId {}", dcgmFieldId, gpuId);
            return DCGM_ST_OK;
        }
    }
    switch (dcgmFieldId)
    {
        case DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS:
        {
            if (m_gpus[gpuId].status == DcgmEntityStatusDetached)
            {
                log_debug("Cannot perform NvmlPreWatch for fieldId {} on detached gpuId {}", dcgmFieldId, gpuId);
                return DCGM_ST_GPU_IS_LOST;
            }
            auto safeNvmlHandle = m_gpus[gpuId].safeNvmlHandle;
            nvmlReturn          = m_nvmlDriver->NvmlDeviceGetAccountingMode(safeNvmlHandle, &enabledState);
            if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
            {
                DCGM_LOG_WARNING << "Accounting mode is not supported for gpuId " << gpuId;
                break;
            }
            else if (nvmlReturn != NVML_SUCCESS)
            {
                log_error("nvmlDeviceGetAccountingMode returned {} for gpuId {}", (int)nvmlReturn, gpuId);
                return DCGM_ST_NVML_ERROR;
            }
            if (enabledState == NVML_FEATURE_ENABLED)
            {
                log_debug("Accounting is already enabled for gpuId {}", gpuId);
                break;
            }

            /* Enable accounting */
            nvmlReturn = m_nvmlDriver->NvmlDeviceSetAccountingMode(safeNvmlHandle, NVML_FEATURE_ENABLED);
            if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
            {
                DCGM_LOG_DEBUG << "Accounting mode is not supported for gpuId " << gpuId;
                break;
            }
            else if (nvmlReturn == NVML_ERROR_NO_PERMISSION)
            {
                log_debug("nvmlDeviceSetAccountingMode() got no permission. running as uid {}", geteuid());
                return DCGM_ST_REQUIRES_ROOT;
            }
            else if (nvmlReturn != NVML_SUCCESS)
            {
                log_error("nvmlDeviceSetAccountingMode returned {} for gpuId {}", (int)nvmlReturn, gpuId);
                return DCGM_ST_NVML_ERROR;
            }

            log_debug("nvmlDeviceSetAccountingMode successful for gpuId {}", gpuId);
            break;
        }
        case DCGM_FI_DEV_XID_ERROR:
        case DCGM_FI_DEV_NVLINK_ERROR:
            ManageDeviceEvents(gpuId, dcgmFieldId);
            break;

        default:
            /* Nothing to do */
            break;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::NvmlPostWatch(unsigned int /* gpuId */, unsigned short dcgmFieldId)
{
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return DCGM_ST_OK;
    }

    switch (dcgmFieldId)
    {
        case DCGM_FI_DEV_XID_ERROR:
        case DCGM_FI_DEV_NVLINK_ERROR:
            ManageDeviceEvents(DCGM_GPU_ID_BAD, 0);
            break;

        default:
            /* Nothing to do */
            break;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AddFieldWatch(dcgm_field_entity_group_t entityGroupId,
                                             dcgm_field_eid_t entityId,
                                             unsigned short dcgmFieldId,
                                             timelib64_t monitorIntervalUsec,
                                             double maxSampleAge,
                                             int maxKeepSamples,
                                             DcgmWatcher watcher,
                                             bool subscribeForUpdates,
                                             bool updateOnFirstWatch,
                                             bool &wereFirstWatcher)
{
    dcgm_field_meta_p fieldMeta = 0;

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        switch (entityGroupId)
        {
            case DCGM_FE_GPU:    // Fall through
            case DCGM_FE_VGPU:   // Fall through
            case DCGM_FE_GPU_I:  // Fall through
            case DCGM_FE_GPU_CI: // Fall through
                log_debug("Cannot watch requested field ID {} because NVML is not loaded.", dcgmFieldId);
                return DCGM_ST_NVML_NOT_LOADED;
                break;
            case DCGM_FE_LINK:
                /*
                 * DCGM_FE_LINK is shared by GPU NVLink fields and NvSwitch link fields.
                 * NvSwitch link fields in the NvSwitch field range are pushed by the
                 * NvSwitch module and can be serviced by NSCQ/NVSDM without NVML.
                 */
                if (dcgmFieldId < DCGM_FI_SYSTEM_NVSWITCH_FIRST_ID || dcgmFieldId > DCGM_FI_SYSTEM_NVSWITCH_LAST_ID
                    || !IsModulePushedFieldId(dcgmFieldId))
                {
                    bool const readerCanServiceBandwidth
                        = IsNvLinkPerLinkBandwidthField(entityGroupId, dcgmFieldId)
                          && m_nvLinkBandwidthReader->CanRead(
                              m_driverIsR450OrNewer, false, m_skipDriverCalls.load(std::memory_order_acquire));
                    if (!readerCanServiceBandwidth)
                    {
                        log_debug("Cannot watch requested field ID {} because NVML is not loaded.", dcgmFieldId);
                        return DCGM_ST_NVML_NOT_LOADED;
                    }
                }
                break;
            default:
                // NO-OP
                break;
        }
    }

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
        return DCGM_ST_UNKNOWN_FIELD;

    if (auto ret = DcgmValidateProfFieldWatchFrequency(entityGroupId, entityId, dcgmFieldId, monitorIntervalUsec);
        ret != DCGM_ST_OK)
    {
        return ret;
    }

    if (fieldMeta->scope == DCGM_FS_GLOBAL && entityGroupId != DCGM_FE_NONE)
    {
        log_warning("Fixing global field watch to be correct scope.");
        entityGroupId = DCGM_FE_NONE;
    }

    if (entityGroupId != DCGM_FE_NONE)
    {
        return AddEntityFieldWatch(entityGroupId,
                                   entityId,
                                   dcgmFieldId,
                                   monitorIntervalUsec,
                                   maxSampleAge,
                                   maxKeepSamples,
                                   watcher,
                                   subscribeForUpdates,
                                   updateOnFirstWatch,
                                   wereFirstWatcher);
    }
    else
    {
        return AddGlobalFieldWatch(dcgmFieldId,
                                   monitorIntervalUsec,
                                   maxSampleAge,
                                   maxKeepSamples,
                                   watcher,
                                   subscribeForUpdates,
                                   updateOnFirstWatch,
                                   wereFirstWatcher);
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::UpdateFieldWatch(dcgmcm_watch_info_p watchInfo,
                                                timelib64_t monitorIntervalUsec,
                                                double maxAgeSec,
                                                int maxKeepSamples,
                                                DcgmWatcher /* watcher */)
{
    using DcgmNs::Timelib::FromLegacyTimestamp;
    using DcgmNs::Timelib::ToLegacyTimestamp;
    using DcgmNs::Utils::GetMaxAge;
    using namespace std::chrono;

    if (!watchInfo)
        return DCGM_ST_BADPARAM;

    dcgm_mutex_lock(m_mutex);

    if (!watchInfo->isWatched)
    {
        dcgm_mutex_unlock(m_mutex);
        return DCGM_ST_NOT_WATCHED;
    }

    if (auto ret
        = DcgmValidateProfFieldWatchFrequency(static_cast<dcgm_field_entity_group_t>(watchInfo->watchKey.entityGroupId),
                                              watchInfo->watchKey.entityId,
                                              watchInfo->watchKey.fieldId,
                                              monitorIntervalUsec);
        ret != DCGM_ST_OK)
    {
        dcgm_mutex_unlock(m_mutex);
        return ret;
    }

    watchInfo->monitorIntervalUsec = monitorIntervalUsec;

    watchInfo->maxAgeUsec = ToLegacyTimestamp(GetMaxAge(
        FromLegacyTimestamp<milliseconds>(monitorIntervalUsec), seconds(std::uint64_t(maxAgeSec)), maxKeepSamples));

    dcgm_mutex_unlock(m_mutex);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::RemoveFieldWatch(dcgm_field_entity_group_t entityGroupId,
                                                unsigned int entityId,
                                                unsigned short dcgmFieldId,
                                                int clearCache,
                                                DcgmWatcher watcher)
{
    dcgm_field_meta_p fieldMeta = 0;

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
        return DCGM_ST_UNKNOWN_FIELD;

    if (entityGroupId != DCGM_FE_NONE)
    {
        return RemoveEntityFieldWatch(entityGroupId, entityId, dcgmFieldId, clearCache, watcher);
    }
    else
    {
        return RemoveGlobalFieldWatch(dcgmFieldId, clearCache, watcher);
    }
}


/*************************************************************************/
dcgmReturn_t DcgmCacheManager::RemoveWatcher(dcgmcm_watch_info_p watchInfo, dcgm_watch_watcher_info_t *watcher)
{
    std::vector<dcgm_watch_watcher_info_t>::iterator it;

    if (watchInfo == nullptr)
    {
        DCGM_LOG_ERROR << "RemoveWatcher got watchInfo == null";
        return DCGM_ST_BADPARAM;
    }

    for (it = watchInfo->watchers.begin(); it != watchInfo->watchers.end(); ++it)
    {
        if ((*it).watcher == watcher->watcher)
        {
            log_debug("RemoveWatcher removing existing watcher type {}, connectionId {}",
                      watcher->watcher.watcherType,
                      watcher->watcher.connectionId);

            watchInfo->watchers.erase(it);
            watchInfo->watchGeneration += 1;
            /* Update the watchInfo frequency and quota now that we removed a watcher */
            UpdateWatchFromWatchers(watchInfo);

            /* Last watcher? */
            if (watchInfo->watchers.size() < 1)
            {
                watchInfo->isWatched = 0;

                if (m_nvmlLoaded.load(std::memory_order_acquire))
                {
                    if (watchInfo->watchKey.entityGroupId == DCGM_FE_GPU)
                    {
                        NvmlPostWatch(watchInfo->watchKey.entityId, watchInfo->watchKey.fieldId);
                    }
                    else if (watchInfo->watchKey.entityGroupId == DCGM_FE_NONE)
                    {
                        NvmlPostWatch(-1, watchInfo->watchKey.fieldId);
                    }
                }
            }

            return DCGM_ST_OK;
        }
    }

    log_debug("RemoveWatcher() type {}, connectionId {} was not a watcher",
              watcher->watcher.watcherType,
              watcher->watcher.connectionId);
    return DCGM_ST_NOT_WATCHED;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AddOrUpdateWatcher(dcgmcm_watch_info_p watchInfo,
                                                  bool *wasAdded,
                                                  dcgm_watch_watcher_info_t *newWatcher)
{
    if (watchInfo == nullptr)
    {
        DCGM_LOG_ERROR << "AddOrUpdateWatcher got watchInfo == null";
        return DCGM_ST_BADPARAM;
    }

    for (auto it = watchInfo->watchers.begin(); it != watchInfo->watchers.end(); ++it)
    {
        if ((*it).watcher == newWatcher->watcher)
        {
            log_debug("Updating existing watcher type {}, connectionId {}",
                      newWatcher->watcher.watcherType,
                      newWatcher->watcher.connectionId);

            *it       = *newWatcher;
            *wasAdded = false;
            watchInfo->watchGeneration += 1;
            /* Update the watchInfo frequency and quota now that we updated a watcher */
            UpdateWatchFromWatchers(watchInfo);
            return DCGM_ST_OK;
        }
    }

    log_debug("Adding new watcher type {}, connectionId {}",
              newWatcher->watcher.watcherType,
              newWatcher->watcher.connectionId);

    watchInfo->watchers.push_back(*newWatcher);
    *wasAdded = true;
    watchInfo->watchGeneration += 1;

    /* Update the watchInfo frequency and quota now that we added a watcher */
    UpdateWatchFromWatchers(watchInfo);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::UpdateWatchFromWatchers(dcgmcm_watch_info_p watchInfo)
{
    if (watchInfo == nullptr)
    {
        DCGM_LOG_ERROR << "UpdateWatchFromWatchers got watchInfo == null";
        return DCGM_ST_BADPARAM;
    }

    if (watchInfo->watchers.empty())
    {
        watchInfo->hasSubscribedWatchers = 0;
        return DCGM_ST_NOT_WATCHED;
    }

    auto it = watchInfo->watchers.begin();

    /* Don't update watchInfo's value here because we don't want non-locking readers to them in a temporary state */
    timelib64_t minMonitorFreqUsec = it->monitorIntervalUsec;
    timelib64_t minMaxAgeUsec      = it->maxAgeUsec;
    bool hasSubscribedWatchers     = it->isSubscribed;

    for (++it; it != watchInfo->watchers.end(); ++it)
    {
        minMonitorFreqUsec = std::min(minMonitorFreqUsec, it->monitorIntervalUsec);
        minMaxAgeUsec      = std::max(minMaxAgeUsec, it->maxAgeUsec);
        if (it->isSubscribed)
            hasSubscribedWatchers = 1;
    }

    watchInfo->monitorIntervalUsec   = minMonitorFreqUsec;
    watchInfo->maxAgeUsec            = minMaxAgeUsec;
    watchInfo->hasSubscribedWatchers = hasSubscribedWatchers;

    log_debug("UpdateWatchFromWatchers gid {}, eid {}, fid {}, minMonitorFreqUsec {}, minMaxAgeUsec {}, hsw {}",
              watchInfo->watchKey.entityGroupId,
              watchInfo->watchKey.entityId,
              watchInfo->watchKey.fieldId,
              (long long)minMonitorFreqUsec,
              (long long)minMaxAgeUsec,
              watchInfo->hasSubscribedWatchers);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AddEntityFieldWatch(dcgm_field_entity_group_t entityGroupId,
                                                   unsigned int entityId,
                                                   unsigned short dcgmFieldId,
                                                   timelib64_t monitorIntervalUsec,
                                                   double maxSampleAge,
                                                   int maxKeepSamples,
                                                   DcgmWatcher watcher,
                                                   bool subscribeForUpdates,
                                                   bool updateOnFirstWatch,
                                                   bool &wereFirstWatcher)
{
    dcgmcm_watch_info_p watchInfo;
    dcgmReturn_t dcgmReturn = DCGM_ST_OK;
    bool wasAdded           = false;
    dcgm_watch_watcher_info_t newWatcher;

    if (dcgmFieldId >= DCGM_FI_SYSTEM_FIELD_MAX_IDS)
        return DCGM_ST_BADPARAM;
    else if (dcgmFieldId == DCGM_FI_DEV_INFOROM_CHECKSUM || dcgmFieldId == DCGM_FI_DEV_INFOROM_VALID)
    {
        /* For inforom checks, enforce a 30-second minumum to avoid excessive CPU cycles */
        const timelib64_t minMonitorFrequenceUsec = 30000000;
        if (monitorIntervalUsec < minMonitorFrequenceUsec)
        {
            DCGM_LOG_DEBUG << "Adjusted logging for eg " << entityGroupId << " eid " << entityId << " fieldId "
                           << dcgmFieldId << " from " << monitorIntervalUsec << " to " << minMonitorFrequenceUsec;
            monitorIntervalUsec = minMonitorFrequenceUsec;
        }
    }

    dcgm_field_entity_group_t watchEntityGroupId = entityGroupId;
    unsigned int watchEntityId                   = entityId;

    /* Populate the cache manager version of watcher so we can insert/update it in this watchInfo's
       watcher table */
    newWatcher.watcher             = watcher;
    newWatcher.monitorIntervalUsec = monitorIntervalUsec;

    using DcgmNs::Timelib::FromLegacyTimestamp;
    using DcgmNs::Timelib::ToLegacyTimestamp;
    using DcgmNs::Utils::GetMaxAge;
    using namespace std::chrono;

    newWatcher.maxAgeUsec   = ToLegacyTimestamp(GetMaxAge(
        FromLegacyTimestamp<milliseconds>(monitorIntervalUsec), seconds(std::uint64_t(maxSampleAge)), maxKeepSamples));
    newWatcher.isSubscribed = subscribeForUpdates ? 1 : 0;

    // Block adding watches on detached GPUs, associated MIG instances and VGPUs
    auto blockDetachedGpuWatch = [&]() -> dcgmReturn_t {
        auto lock  = DcgmLockGuard(m_mutex);
        auto gpuId = GetGpuIdForEntity(entityGroupId, entityId);
        if (gpuId && m_gpus[*gpuId].status == DcgmEntityStatusDetached)
        {
            log_debug("Cannot watch requested field ID {} on detached gpuId {}", dcgmFieldId, *gpuId);
            return DCGM_ST_GPU_IS_LOST;
        }
        return DCGM_ST_OK;
    };
    if (auto ret = blockDetachedGpuWatch(); ret != DCGM_ST_OK)
    {
        return ret;
    }

    {
        dcgm_entity_key_t entityKey;
        entityKey.entityGroupId   = entityGroupId;
        entityKey.entityId        = entityId;
        entityKey.fieldId         = dcgmFieldId;
        bool entityKeySupportsGpm = EntityKeySupportsGpm(entityKey);

        /* Scoped lock */
        DcgmLockGuard dlg(m_mutex);

        if (auto ret = blockDetachedGpuWatch(); ret != DCGM_ST_OK)
        {
            return ret;
        }

        /* Trigger the update loop to buffer updates from now on */
        if (subscribeForUpdates)
        {
            m_haveAnyLiveSubscribers = true;
        }

        watchInfo = GetEntityWatchInfo(watchEntityGroupId, watchEntityId, dcgmFieldId, 1);
        if (watchInfo == nullptr)
        {
            DCGM_LOG_ERROR << "Got watchInfo == null from the GetEntityWatchInfo";
            return DCGM_ST_GENERIC_ERROR;
        }

        /* New watch? */
        if (!watchInfo->isWatched && watchEntityGroupId == DCGM_FE_GPU)
        {
            watchInfo->lastQueriedUsec = 0;

            /* Do the pre-watch first in case it fails */
            dcgmReturn = NvmlPreWatch(watchEntityId, dcgmFieldId);
            if (dcgmReturn != DCGM_ST_OK)
            {
                log_error(
                    "NvmlPreWatch eg {}, eid {}, failed with {}", watchEntityGroupId, watchEntityId, (int)dcgmReturn);
                return dcgmReturn;
            }
        }

        /* Add or update the watcher in our table */
        AddOrUpdateWatcher(watchInfo, &wasAdded, &newWatcher);

        watchInfo->isWatched      = 1;
        watchInfo->pushedByModule = false;

        if (entityKeySupportsGpm)
        {
            timelib64_t maxSampleAgeUsec = std::uint64_t(maxSampleAge) * 1000000;
            dcgmReturn
                = m_gpmManager.AddWatcher(entityKey, watcher, monitorIntervalUsec, maxSampleAgeUsec, maxKeepSamples);
            if (dcgmReturn != DCGM_ST_OK)
            {
                DCGM_LOG_ERROR << "Unexpected return " << dcgmReturn << " from m_gpmManager->AddWatcher()";
            }
        }
        else if (IsModulePushedFieldId(watchInfo->watchKey.fieldId))
        {
            /* If this isn't a supported GPM field and the field is a module-pushed field, mark it so */
            DCGM_LOG_DEBUG << "Setting eg " << watchEntityGroupId << ", eid " << watchEntityId << ", fieldId "
                           << dcgmFieldId << " as module-pushed";
            watchInfo->pushedByModule = true;
        }

        wereFirstWatcher = false;
        if (watchInfo->lastQueriedUsec == 0)
        {
            wereFirstWatcher = true;
        }

    } /* End scoped lock */

    /* The NVSwitch/NVLink watch needs to be added after the cache manager adds the watch on its side to avoid the
       race condition, that is, if NVSwitch module knows about the watch first, it might call CacheManager before
       the watch has been added on the CacheManager side. */
    if ((entityGroupId == DCGM_FE_SWITCH) || (entityGroupId == DCGM_FE_LINK) || (entityGroupId == DCGM_FE_CONNECTX))
    {
        dcgmReturn_t retSt
            = helperNvSwitchAddFieldWatch(entityGroupId, entityId, dcgmFieldId, monitorIntervalUsec, watcher);

        if (retSt != DCGM_ST_OK)
        {
            DCGM_LOG_ERROR << "Got status " << errorString(retSt) << "(" << retSt << ")"
                           << " when trying to set watches";
        }
    }

    /* If our field has never been queried. Force an update to get the cache to start updating. Otherwise,
       this field may not update until the cache manager thread times out in 10 seconds */
    if (wereFirstWatcher && updateOnFirstWatch)
    {
        UpdateAllFields(1);
    }

    DCGM_LOG_DEBUG << "AddFieldWatch eg " << watchEntityGroupId << ", eid " << watchEntityId << ", fieldId "
                   << dcgmFieldId << ", mfu " << (long long int)monitorIntervalUsec << ", msa " << maxSampleAge
                   << ", mka " << maxKeepSamples << ", sfu " << subscribeForUpdates << ", connectionId "
                   << watcher.connectionId;

    return dcgmReturn;
}

/*****************************************************************************/
bool DcgmCacheManager::EntityPairSupportsGpm(dcgmGroupEntityPair_t const &entityPair)
{
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_debug("GPM cannot be used: NVML is not loaded");
        return false;
    }

    switch (entityPair.entityGroupId)
    {
        case DCGM_FE_GPU:
        case DCGM_FE_GPU_I:
        case DCGM_FE_GPU_CI:
        case DCGM_FE_LINK:
            break;
        default:
            return false;
    }

    std::unique_ptr<DcgmLockGuard> dlg = std::make_unique<DcgmLockGuard>(m_mutex);
    unsigned int gpuId                 = m_numGpus; // Initialize to an invalid value for check below
    dcgmReturn_t ret                   = DCGM_ST_OK;

    if (entityPair.entityGroupId == DCGM_FE_LINK)
    {
        /* Per-link GPM fields are keyed by a dcgm_link_t entity; the GPU lives in the packed id. */
        dcgm_link_t const link { .raw = entityPair.entityId };
        if (link.parsed.type != DCGM_FE_GPU)
        {
            return false;
        }
        if (link.parsed.index >= DCGM_NVLINK_MAX_LINKS_PER_GPU)
        {
            return false;
        }
        gpuId = link.parsed.gpuId;
    }
    else
    {
        ret = GetGpuId(entityPair.entityGroupId, entityPair.entityId, gpuId);
    }

    if (ret != DCGM_ST_OK || gpuId >= m_numGpus)
    {
        dlg.reset(nullptr);
        log_error(
            "Could not query eg {} eid {} gpu {}. ret {}", entityPair.entityGroupId, entityPair.entityId, gpuId, ret);
        return false;
    }

    if (m_forceProfMetricsThroughGpm)
    {
        return true;
    }
    return m_gpus[gpuId].supportGpm;
}
/*****************************************************************************/
bool DcgmCacheManager::EntityKeySupportsGpm(const dcgm_entity_key_t &entityKey)
{
    if (!DCGM_FIELD_ID_IS_PROF_FIELD(entityKey.fieldId))
    {
        return false;
    }
    return EntityPairSupportsGpm(
        dcgmGroupEntityPair_t { .entityGroupId = static_cast<dcgm_field_entity_group_t>(entityKey.entityGroupId),
                                .entityId      = entityKey.entityId });
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::RemoveEntityFieldWatch(dcgm_field_entity_group_t entityGroupId,
                                                      unsigned int entityId,
                                                      unsigned short dcgmFieldId,
                                                      int clearCache,
                                                      DcgmWatcher watcher)
{
    dcgmcm_watch_info_p watchInfo;
    dcgm_watch_watcher_info_t remWatcher;
    dcgmReturn_t retSt               = DCGM_ST_OK;
    timeseries_p timeSeriesToDestroy = nullptr;

    if (dcgmFieldId >= DCGM_FI_SYSTEM_FIELD_MAX_IDS)
        return DCGM_ST_BADPARAM;

    /* Populate the cache manager version of watcher so we can remove it in this watchInfo's
       watcher table */
    remWatcher.watcher = watcher;

    if (entityGroupId == DCGM_FE_SWITCH)
    {
        retSt = helperNvSwitchRemoveFieldWatch(watcher);

        if (retSt != DCGM_ST_OK)
        {
            DCGM_LOG_ERROR << "Got status " << errorString(retSt) << "(" << retSt << ")"
                           << " when trying to unset watches";
        }
    }

    dcgm_entity_key_t entityKey;
    entityKey.entityGroupId   = entityGroupId;
    entityKey.entityId        = entityId;
    entityKey.fieldId         = dcgmFieldId;
    bool entityKeySupportsGpm = EntityKeySupportsGpm(entityKey);

    std::unique_ptr<DcgmLockGuard> dlg = std::make_unique<DcgmLockGuard>(m_mutex);

    if (entityGroupId == DCGM_FE_GPU && entityId >= m_numGpus)
    {
        dlg.reset(nullptr);
        log_error("Invalid entityId {} >= numGpus {}", entityId, m_numGpus);
        return DCGM_ST_BADPARAM;
    }

    watchInfo = GetEntityWatchInfo(entityGroupId, entityId, dcgmFieldId, 0);
    if (!watchInfo)
    {
        DCGM_LOG_WARNING << "Got unwatch for unknown eg " << entityGroupId << ", eid " << entityId << ", fieldId "
                         << dcgmFieldId;
        return DCGM_ST_NOT_WATCHED;
    }

    dcgmReturn_t const removeWatcherSt = RemoveWatcher(watchInfo, &remWatcher);
    if (removeWatcherSt == DCGM_ST_OK && !watchInfo->isWatched)
    {
        ClearWatchInfo(watchInfo, 0);
        if (clearCache)
        {
            timeSeriesToDestroy   = watchInfo->timeSeries;
            watchInfo->timeSeries = nullptr;
        }
    }

    if (entityKeySupportsGpm)
    {
        retSt = m_gpmManager.RemoveWatcher(entityKey, watcher);
        if (retSt != DCGM_ST_OK)
        {
            DCGM_LOG_ERROR << "Unexpected return " << retSt << " from m_gpmManager->RemoveWatcher()";
        }
    }

    dlg.reset(nullptr);
    if (timeSeriesToDestroy)
    {
        timeseries_destroy(timeSeriesToDestroy);
    }

    DCGM_LOG_DEBUG << "RemoveEntityFieldWatch eg " << entityGroupId << ", eid " << entityId << ", fieldId "
                   << dcgmFieldId << ", clearCache " << clearCache;

    return retSt;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AddGlobalFieldWatch(unsigned short dcgmFieldId,
                                                   timelib64_t monitorIntervalUsec,
                                                   double maxSampleAge,
                                                   int maxKeepSamples,
                                                   DcgmWatcher watcher,
                                                   bool subscribeForUpdates,
                                                   bool updateOnFirstWatch,
                                                   bool &wereFirstWatcher)
{
    using namespace DcgmNs::Timelib;
    using namespace std::chrono;
    using DcgmNs::Utils::GetMaxAge;

    dcgmcm_watch_info_p watchInfo;
    bool wasAdded = false;
    dcgm_watch_watcher_info_t newWatcher;

    if (dcgmFieldId >= DCGM_FI_SYSTEM_FIELD_MAX_IDS)
        return DCGM_ST_BADPARAM;

    { /* Scoped lock */
        DcgmLockGuard dlg(m_mutex);

        /* Trigger the update loop to buffer updates from now on */
        if (subscribeForUpdates)
        {
            m_haveAnyLiveSubscribers = true;
        }

        watchInfo = GetGlobalWatchInfo(dcgmFieldId, 1);
        if (watchInfo == nullptr)
        {
            DCGM_LOG_ERROR << "Got watchInfo == null from GetGlobalWatchInfo";
            return DCGM_ST_GENERIC_ERROR;
        }

        /* Populate the cache manager version of watcher so we can insert/update it in this watchInfo's
            watcher table */
        newWatcher.watcher             = watcher;
        newWatcher.monitorIntervalUsec = monitorIntervalUsec;

        newWatcher.maxAgeUsec   = ToLegacyTimestamp(GetMaxAge(FromLegacyTimestamp<milliseconds>(monitorIntervalUsec),
                                                              seconds(std::uint64_t(maxSampleAge)),
                                                              maxKeepSamples));
        newWatcher.isSubscribed = subscribeForUpdates;

        /* New watch? */
        if (!watchInfo->isWatched)
        {
            NvmlPreWatch(-1, dcgmFieldId);
        }

        /* Add or update the watcher in our table */
        AddOrUpdateWatcher(watchInfo, &wasAdded, &newWatcher);

        watchInfo->isWatched = 1;

        wereFirstWatcher = false;
        if (watchInfo->lastQueriedUsec == 0)
        {
            wereFirstWatcher = true;
        }

    } /* End scoped lock */

    /* If our field has never been queried. Force an update to get the cache to start updating. Otherwise,
       this field may not update until the cache manager thread times out in 10 seconds */
    if (wereFirstWatcher && updateOnFirstWatch)
    {
        UpdateAllFields(1);
    }

    log_debug("AddGlobalFieldWatch dcgmFieldId {}, mfu {}, msa {}, mka {}, sfu {}",
              dcgmFieldId,
              (long long int)monitorIntervalUsec,
              maxSampleAge,
              maxKeepSamples,
              subscribeForUpdates ? 1 : 0);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::RemoveGlobalFieldWatch(unsigned short dcgmFieldId, int clearCache, DcgmWatcher watcher)
{
    dcgmcm_watch_info_p watchInfo;
    dcgm_watch_watcher_info_t remWatcher;
    timeseries_p timeSeriesToDestroy = nullptr;

    if (dcgmFieldId >= DCGM_FI_SYSTEM_FIELD_MAX_IDS)
        return DCGM_ST_BADPARAM;

    /* Populate the cache manager version of watcher so we can remove it in this watchInfo's
       watcher table */
    remWatcher.watcher = watcher;

    {
        DcgmLockGuard dlg(m_mutex);

        watchInfo = GetGlobalWatchInfo(dcgmFieldId, 0);

        if (watchInfo)
        {
            dcgmReturn_t const removeWatcherSt = RemoveWatcher(watchInfo, &remWatcher);
            if (removeWatcherSt == DCGM_ST_OK && !watchInfo->isWatched)
            {
                ClearWatchInfo(watchInfo, 0);
                if (clearCache)
                {
                    timeSeriesToDestroy   = watchInfo->timeSeries;
                    watchInfo->timeSeries = nullptr;
                }
            }
        }
    }

    if (timeSeriesToDestroy)
    {
        timeseries_destroy(timeSeriesToDestroy);
    }

    log_debug("RemoveGlobalFieldWatch dcgmFieldId {}, clearCache {}", dcgmFieldId, clearCache);

    return DCGM_ST_OK;
}

/*****************************************************************************/
/*
 * Helper to convert a timeseries entry to a sample
 *
 */
static dcgmReturn_t DcgmcmTimeSeriesEntryToSample(dcgmcm_sample_p sample,
                                                  timeseries_entry_p entry,
                                                  timeseries_p timeseries)
{
    sample->timestamp = entry->usecSince1970;


    switch (timeseries->tsType)
    {
        case TS_TYPE_DOUBLE:
            sample->val.d  = entry->val.dbl;
            sample->val2.d = entry->val2.dbl;
            break;
        case TS_TYPE_INT64:
            sample->val.i64  = entry->val.i64;
            sample->val2.i64 = entry->val2.i64;
            break;
        case TS_TYPE_STRING:
            sample->val.str = strdup((char *)entry->val.ptr);
            if (!sample->val.str)
            {
                sample->val2.ptrSize = 0;
                return DCGM_ST_MEMORY;
            }
            sample->val2.ptrSize = strlen(sample->val.str) + 1;
            break;
        case TS_TYPE_BLOB:
            sample->val.blob = malloc(entry->val2.ptrSize);
            if (!sample->val.blob)
            {
                sample->val2.ptrSize = 0;
                return DCGM_ST_MEMORY;
            }
            sample->val2.ptrSize = entry->val2.ptrSize;
            memcpy(sample->val.blob, entry->val.ptr, entry->val2.ptrSize);
            break;

        default:
            log_error("Shouldn't get here for type {}", (int)timeseries->tsType);
            return DCGM_ST_BADPARAM;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
static dcgmReturn_t DcgmcmWriteTimeSeriesEntryToFvBuffer(dcgm_field_entity_group_t entityGroupId,
                                                         dcgm_field_eid_t entityId,
                                                         unsigned short fieldId,
                                                         timeseries_entry_p entry,
                                                         DcgmFvBuffer *fvBuffer,
                                                         timeseries_p timeseries)
{
    dcgmBufferedFv_t *fv = 0;

    switch (timeseries->tsType)
    {
        case TS_TYPE_DOUBLE:
            fv = fvBuffer->AddDoubleValue(
                entityGroupId, entityId, fieldId, entry->val.dbl, entry->usecSince1970, DCGM_ST_OK);
            break;
        case TS_TYPE_INT64:
            fv = fvBuffer->AddInt64Value(
                entityGroupId, entityId, fieldId, entry->val.i64, entry->usecSince1970, DCGM_ST_OK);
            break;
        case TS_TYPE_STRING:
            fv = fvBuffer->AddStringValue(
                entityGroupId, entityId, fieldId, (char *)entry->val.ptr, entry->usecSince1970, DCGM_ST_OK);
            break;
        case TS_TYPE_BLOB:
            fv = fvBuffer->AddBlobValue(entityGroupId,
                                        entityId,
                                        fieldId,
                                        entry->val.ptr,
                                        entry->val2.ptrSize,
                                        entry->usecSince1970,
                                        DCGM_ST_OK);
            break;

        default:
            log_error("Shouldn't get here for type {}", (int)timeseries->tsType);
            return DCGM_ST_BADPARAM;
    }

    if (!fv)
    {
        log_error("Unexpected NULL fv returned for eg {}, eid {}, fieldId {}. Out of memory?",
                  entityGroupId,
                  entityId,
                  fieldId);
        return DCGM_ST_MEMORY;
    }

    // log_debug("eg {}, eid {}, fieldId {} buffered {} bytes.", entityGroupId, entityId, fieldId, fv->length);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetUniquePidLists(dcgm_field_entity_group_t entityGroupId,
                                                 dcgm_field_eid_t entityId,
                                                 unsigned short dcgmFieldId,
                                                 unsigned int excludePid,
                                                 dcgmProcessUtilInfo_t *pidInfo,
                                                 unsigned int *numPids,
                                                 timelib64_t startTime,
                                                 timelib64_t endTime)
{
    if (!pidInfo || !numPids)
        return DCGM_ST_BADPARAM;
    if (dcgmFieldId != DCGM_FI_DEV_GRAPHICS_PIDS && dcgmFieldId != DCGM_FI_DEV_GPU_COMPUTE_PIDS)
        return DCGM_ST_BADPARAM;

    dcgm_mutex_lock(m_mutex);
    dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(entityGroupId, entityId, dcgmFieldId, 0);
    dcgmReturn_t dcgmReturn       = PrecheckWatchInfoForSamples(watchInfo);
    if (dcgmReturn != DCGM_ST_OK)
    {
        dcgm_mutex_unlock(m_mutex);
        return dcgmReturn;
    }
    dcgmReturn = m_accountingManager.GetUniquePidLists(*watchInfo, excludePid, pidInfo, numPids, startTime, endTime);
    dcgm_mutex_unlock(m_mutex);
    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetUniquePidLists(dcgm_field_entity_group_t entityGroupId,
                                                 dcgm_field_eid_t entityId,
                                                 unsigned short dcgmFieldId,
                                                 unsigned int excludePid,
                                                 unsigned int *pids,
                                                 unsigned int *numPids,
                                                 timelib64_t startTime,
                                                 timelib64_t endTime)
{
    if (!pids || !numPids)
        return DCGM_ST_BADPARAM;
    if (dcgmFieldId != DCGM_FI_DEV_GRAPHICS_PIDS && dcgmFieldId != DCGM_FI_DEV_GPU_COMPUTE_PIDS)
        return DCGM_ST_BADPARAM;

    dcgm_mutex_lock(m_mutex);
    dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(entityGroupId, entityId, dcgmFieldId, 0);
    dcgmReturn_t dcgmReturn       = PrecheckWatchInfoForSamples(watchInfo);
    if (dcgmReturn != DCGM_ST_OK)
    {
        dcgm_mutex_unlock(m_mutex);
        return dcgmReturn;
    }
    dcgmReturn = m_accountingManager.GetUniquePidLists(*watchInfo, excludePid, pids, numPids, startTime, endTime);
    dcgm_mutex_unlock(m_mutex);
    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::PrecheckWatchInfoForSamples(dcgmcm_watch_info_p watchInfo)
{
    /* Note: This code assumes that the cache manager is locked */

    if (!watchInfo)
    {
        log_debug("PrecheckWatchInfoForSamples: not watched");
        return DCGM_ST_NOT_WATCHED;
    }

    /* Matching existing behavior: if there is data for an entity, then we can
       return it. This bypasses recent NVML failures or the field no longer
       being watched. */
    if (watchInfo->timeSeries)
        return DCGM_ST_OK;

    if (!watchInfo->isWatched)
    {
        log_debug("eg {}, eid {}, fieldId {} not watched",
                  watchInfo->watchKey.entityGroupId,
                  watchInfo->watchKey.entityId,
                  watchInfo->watchKey.fieldId);
        return DCGM_ST_NOT_WATCHED;
    }

    if (watchInfo->lastStatus != NVML_SUCCESS)
    {
        log_debug("eg {}, eid {}, fieldId {} NVML status {}",
                  watchInfo->watchKey.entityGroupId,
                  watchInfo->watchKey.entityId,
                  watchInfo->watchKey.fieldId,
                  watchInfo->lastStatus);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(watchInfo->lastStatus);
    }

    int numElements = timeseries_size(watchInfo->timeSeries);
    if (!numElements)
    {
        log_debug("eg {}, eid {}, fieldId {} has NO DATA",
                  watchInfo->watchKey.entityGroupId,
                  watchInfo->watchKey.entityId,
                  watchInfo->watchKey.fieldId);
        return DCGM_ST_NO_DATA;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetUniquePidUtilLists(dcgm_field_entity_group_t entityGroupId,
                                                     dcgm_field_eid_t entityId,
                                                     unsigned short dcgmFieldId,
                                                     unsigned int includePid,
                                                     dcgmProcessUtilSample_t *processUtilSamples,
                                                     unsigned int *numUniqueSamples,
                                                     timelib64_t startTime,
                                                     timelib64_t endTime)
{
    if (!processUtilSamples || !numUniqueSamples)
        return DCGM_ST_BADPARAM;
    if (dcgmFieldId != DCGM_FI_DEV_GPU_UTIL_SAMPLES && dcgmFieldId != DCGM_FI_DEV_MEM_COPY_UTIL_SAMPLES
        && dcgmFieldId != DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO && dcgmFieldId != DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO)
        return DCGM_ST_BADPARAM;

    dcgm_mutex_lock(m_mutex);
    dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(entityGroupId, entityId, dcgmFieldId, 0);
    dcgmReturn_t dcgmReturn       = PrecheckWatchInfoForSamples(watchInfo);
    if (dcgmReturn != DCGM_ST_OK)
    {
        dcgm_mutex_unlock(m_mutex);
        return dcgmReturn;
    }
    dcgmReturn = m_accountingManager.GetUniquePidUtilLists(
        *watchInfo, includePid, processUtilSamples, numUniqueSamples, startTime, endTime);
    dcgm_mutex_unlock(m_mutex);
    return dcgmReturn;
}


/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetLatestProcessInfo(unsigned int gpuId,
                                                    unsigned int pid,
                                                    dcgmDevicePidAccountingStats_t *pidInfo)
{
    if (!pid || !pidInfo)
        return DCGM_ST_BADPARAM;

    dcgm_mutex_lock(m_mutex);

    dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS, 0);
    dcgmReturn_t dcgmReturn       = PrecheckWatchInfoForSamples(watchInfo);

    if (dcgmReturn != DCGM_ST_OK)
    {
        dcgm_mutex_unlock(m_mutex);
        return dcgmReturn;
    }

    dcgmReturn = m_accountingManager.GetLatestProcessInfo(*watchInfo, pid, pidInfo);
    dcgm_mutex_unlock(m_mutex);
    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetInt64SummaryData(dcgm_field_entity_group_t entityGroupId,
                                                   dcgm_field_eid_t entityId,
                                                   unsigned short dcgmFieldId,
                                                   int numSummaryTypes,
                                                   DcgmcmSummaryType_t *summaryTypes,
                                                   long long *summaryValues,
                                                   timelib64_t startTime,
                                                   timelib64_t endTime,
                                                   pfUseEntryForSummary pfUseEntryCB,
                                                   void *userData)
{
    dcgmcm_watch_info_p watchInfo = 0;
    int stIndex;

    if (!dcgmFieldId || numSummaryTypes < 1 || !summaryTypes || !summaryValues)
        return DCGM_ST_BADPARAM;

    dcgm_field_entity_group_t watchEntityGroupId = entityGroupId;
    unsigned int watchEntityId                   = entityId;

    /* Initialize all return data to blank */
    for (stIndex = 0; stIndex < numSummaryTypes; stIndex++)
    {
        summaryValues[stIndex] = DCGM_INT64_BLANK;
    }

    dcgm_mutex_lock(m_mutex);

    watchInfo = GetEntityWatchInfo(watchEntityGroupId, watchEntityId, dcgmFieldId, 0);

    dcgmReturn_t dcgmReturn = PrecheckWatchInfoForSamples(watchInfo);
    if (dcgmReturn != DCGM_ST_OK)
    {
        dcgm_mutex_unlock(m_mutex);
        return dcgmReturn;
    }

    if (watchInfo->timeSeries->tsType != TS_TYPE_INT64)
    {
        auto tsType = watchInfo->timeSeries->tsType;
        dcgm_mutex_unlock(m_mutex);
        log_error("Expected type TS_TYPE_INT64 for field {}. Got {}", dcgmFieldId, tsType);
        return DCGM_ST_GENERIC_ERROR;
    }

    /* Data type is assumed to be a time series type */
    timeseries_p timeseries = watchInfo->timeSeries;
    kv_cursor_t cursor;
    timeseries_entry_p entry  = 0;
    timelib64_t prevTimestamp = 0;
    int Nseen                 = 0;
    long long value = 0, prevValue = 0, sumValue = 0;
    long long firstValue = DCGM_INT64_BLANK;

    /* Walk forward  */
    if (startTime)
    {
        timeseries_entry_t key;

        key.usecSince1970 = startTime;
        entry = (timeseries_entry_p)keyedvector_find_by_key(timeseries->keyedVector, &key, KV_LGE_GREATEQUAL, &cursor);
    }
    else
        entry = (timeseries_entry_p)keyedvector_first(timeseries->keyedVector, &cursor);

    for (; entry; entry = (timeseries_entry_p)keyedvector_next(timeseries->keyedVector, &cursor))
    {
        /* Past our time range? */
        if (endTime && entry->usecSince1970 > endTime)
            break;


        if (pfUseEntryCB)
        {
            if (!pfUseEntryCB(entry, userData))
            {
                continue;
            }
        }

        Nseen++;
        value = entry->val.i64;

        /* All of the current summary types ignore blank values */
        if (DCGM_INT64_IS_BLANK(value))
        {
            log_debug("Skipping blank value at Nseen {}. fieldId {}", Nseen, watchInfo->watchKey.fieldId);
            prevValue     = value;
            prevTimestamp = entry->usecSince1970;
            continue;
        }

        /* Keep track of first non-blank value */
        if (DCGM_INT64_IS_BLANK(firstValue))
        {
            firstValue = value;
        }

        /* Keep a running sum */
        sumValue += value;

        /* Walk over each summary type the caller is requesting and do the necessary work
         * for this value */
        for (stIndex = 0; stIndex < numSummaryTypes; stIndex++)
        {
            switch (summaryTypes[stIndex])
            {
                case DcgmcmSummaryTypeMinimum:
                    if (DCGM_INT64_IS_BLANK(summaryValues[stIndex]) || value < summaryValues[stIndex])
                    {
                        summaryValues[stIndex] = value;
                    }
                    break;

                case DcgmcmSummaryTypeMaximum:
                    if (DCGM_INT64_IS_BLANK(summaryValues[stIndex]) || value > summaryValues[stIndex])
                    {
                        summaryValues[stIndex] = value;
                    }
                    break;

                case DcgmcmSummaryTypeAverage:
                    summaryValues[stIndex] = sumValue / (long long)Nseen;
                    break;

                case DcgmcmSummaryTypeSum:
                    summaryValues[stIndex] = sumValue;
                    break;

                case DcgmcmSummaryTypeCount:
                    summaryValues[stIndex] = Nseen;
                    break;

                case DcgmcmSummaryTypeIntegral:
                {
                    timelib64_t timeDiff;
                    long long avgValue, area;

                    /* Need a time difference to calculate an area */
                    if (!prevTimestamp)
                    {
                        summaryValues[stIndex] = 0; /* Make sure our starting value is non-blank */
                        break;
                    }

                    avgValue = (value + prevValue) / 2;
                    timeDiff = entry->usecSince1970 - prevTimestamp;
                    area     = (avgValue * timeDiff);
                    summaryValues[stIndex] += area;
                    break;
                }

                case DcgmcmSummaryTypeDifference:
                {
                    summaryValues[stIndex] = value - firstValue;
                    break;
                }

                default:
                    dcgm_mutex_unlock(m_mutex);
                    log_error("Unhandled summaryType {}", (int)summaryTypes[stIndex]);
                    return DCGM_ST_BADPARAM;
            }
        }

        /* Save previous values before going around loop */
        prevValue     = value;
        prevTimestamp = entry->usecSince1970;
    }

    dcgm_mutex_unlock(m_mutex);

    if (!Nseen)
    {
        log_debug("No values found");

        if (!watchInfo->isWatched)
            return DCGM_ST_NOT_WATCHED;
        else
            return DCGM_ST_NO_DATA;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetFp64SummaryData(dcgm_field_entity_group_t entityGroupId,
                                                  dcgm_field_eid_t entityId,
                                                  unsigned short dcgmFieldId,
                                                  int numSummaryTypes,
                                                  DcgmcmSummaryType_t *summaryTypes,
                                                  double *summaryValues,
                                                  timelib64_t startTime,
                                                  timelib64_t endTime,
                                                  pfUseEntryForSummary pfUseEntryCB,
                                                  void *userData)
{
    dcgmcm_watch_info_p watchInfo = 0;
    int stIndex;

    if (!dcgmFieldId || numSummaryTypes < 1 || !summaryTypes || !summaryValues)
        return DCGM_ST_BADPARAM;

    dcgm_field_entity_group_t watchEntityGroupId = entityGroupId;
    unsigned int watchEntityId                   = entityId;

    /* Initialize all return data to blank */
    for (stIndex = 0; stIndex < numSummaryTypes; stIndex++)
    {
        summaryValues[stIndex] = DCGM_FP64_BLANK;
    }

    dcgm_mutex_lock(m_mutex);

    watchInfo = GetEntityWatchInfo(watchEntityGroupId, watchEntityId, dcgmFieldId, 0);

    dcgmReturn_t dcgmReturn = PrecheckWatchInfoForSamples(watchInfo);
    if (dcgmReturn != DCGM_ST_OK)
    {
        dcgm_mutex_unlock(m_mutex);
        return dcgmReturn;
    }

    if (watchInfo->timeSeries->tsType != TS_TYPE_DOUBLE)
    {
        auto tsType = watchInfo->timeSeries->tsType;
        dcgm_mutex_unlock(m_mutex);
        log_error("Expected type TS_TYPE_DOUBLE for field {}. Got {}", dcgmFieldId, tsType);
        return DCGM_ST_GENERIC_ERROR;
    }

    /* Data type is assumed to be a time series type */
    timeseries_p timeseries = watchInfo->timeSeries;
    kv_cursor_t cursor;
    timeseries_entry_p entry  = 0;
    timelib64_t prevTimestamp = 0;
    int Nseen                 = 0;
    double value = 0.0, prevValue = 0.0, sumValue = 0.0;
    double firstValue = DCGM_FP64_BLANK;

    /* Walk forward  */
    if (startTime)
    {
        timeseries_entry_t key;

        key.usecSince1970 = startTime;
        entry = (timeseries_entry_p)keyedvector_find_by_key(timeseries->keyedVector, &key, KV_LGE_GREATEQUAL, &cursor);
    }
    else
        entry = (timeseries_entry_p)keyedvector_first(timeseries->keyedVector, &cursor);

    for (; entry; entry = (timeseries_entry_p)keyedvector_next(timeseries->keyedVector, &cursor))
    {
        /* Past our time range? */
        if (endTime && entry->usecSince1970 > endTime)
            break;

        if (pfUseEntryCB)
        {
            if (!pfUseEntryCB(entry, userData))
            {
                continue;
            }
        }

        Nseen++;
        value = entry->val.dbl;

        /* All of the current summary types ignore blank values */
        if (DCGM_FP64_IS_BLANK(value))
        {
            log_debug("Skipping blank value at Nseen {}. fieldId {}", Nseen, watchInfo->watchKey.fieldId);
            prevValue     = value;
            prevTimestamp = entry->usecSince1970;
            continue;
        }

        /* Keep track of the first non-blank value seen */
        if (DCGM_FP64_IS_BLANK(firstValue))
        {
            firstValue = value;
        }

        /* Keep a running sum */
        sumValue += value;

        /* Walk over each summary type the caller is requesting and do the necessary work
         * for this value */
        for (stIndex = 0; stIndex < numSummaryTypes; stIndex++)
        {
            switch (summaryTypes[stIndex])
            {
                case DcgmcmSummaryTypeMinimum:
                    if (DCGM_FP64_IS_BLANK(summaryValues[stIndex]) || value < summaryValues[stIndex])
                    {
                        summaryValues[stIndex] = value;
                    }
                    break;

                case DcgmcmSummaryTypeMaximum:
                    if (DCGM_FP64_IS_BLANK(summaryValues[stIndex]) || value > summaryValues[stIndex])
                    {
                        summaryValues[stIndex] = value;
                    }
                    break;

                case DcgmcmSummaryTypeAverage:
                    summaryValues[stIndex] = sumValue / (double)Nseen;
                    break;

                case DcgmcmSummaryTypeSum:
                    summaryValues[stIndex] = sumValue;
                    break;

                case DcgmcmSummaryTypeCount:
                    summaryValues[stIndex] = Nseen;
                    break;

                case DcgmcmSummaryTypeIntegral:
                {
                    timelib64_t timeDiff;
                    double avgValue, area;

                    /* Need a time difference to calculate an area */
                    if (!prevTimestamp)
                    {
                        summaryValues[stIndex] = 0; /* Make sure our starting value is non-blank */
                        break;
                    }

                    avgValue = (value + prevValue) / 2.0;
                    timeDiff = entry->usecSince1970 - prevTimestamp;
                    area     = (avgValue * timeDiff);
                    summaryValues[stIndex] += area;
                    break;
                }

                case DcgmcmSummaryTypeDifference:
                {
                    summaryValues[stIndex] = value - firstValue;
                    break;
                }

                default:
                    dcgm_mutex_unlock(m_mutex);
                    log_error("Unhandled summaryType {}", (int)summaryTypes[stIndex]);
                    return DCGM_ST_BADPARAM;
            }
        }

        /* Save previous values before going around loop */
        prevValue     = value;
        prevTimestamp = entry->usecSince1970;
    }

    dcgm_mutex_unlock(m_mutex);

    if (!Nseen)
    {
        log_debug("No values found");

        if (!watchInfo->isWatched)
            return DCGM_ST_NOT_WATCHED;
        else
            return DCGM_ST_NO_DATA;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetSamples(dcgm_field_entity_group_t entityGroupId,
                                          dcgm_field_eid_t entityId,
                                          unsigned short dcgmFieldId,
                                          dcgmcm_sample_p samples,
                                          int *Msamples,
                                          timelib64_t startTime,
                                          timelib64_t endTime,
                                          dcgmOrder_t order,
                                          DcgmFvBuffer *fvBuffer)
{
    dcgm_field_meta_p fieldMeta = 0;
    dcgmReturn_t st, retSt = DCGM_ST_OK;
    timeseries_p timeseries = 0;
    int maxSamples;
    dcgmcm_watch_info_p watchInfo = 0;

    if (!Msamples || (*Msamples) < 1)
    {
        return DCGM_ST_BADPARAM;
    }
    else if (!samples && !fvBuffer)
    {
        DCGM_LOG_ERROR << "Need one of samples or fvBuffer";
        return DCGM_ST_BADPARAM;
    }

    maxSamples = *Msamples; /* Store the passed in value */
    *Msamples  = 0;         /* No samples collected yet. Set right away in case we error out */

    if (order != DCGM_ORDER_ASCENDING && order != DCGM_ORDER_DESCENDING)
    {
        return DCGM_ST_BADPARAM;
    }

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
        return DCGM_ST_UNKNOWN_FIELD;

    dcgm_field_entity_group_t watchEntityGroupId = entityGroupId;
    unsigned int watchEntityId                   = entityId;

    if (fieldMeta->scope == DCGM_FS_GLOBAL && watchEntityGroupId != DCGM_FE_NONE)
    {
        DCGM_LOG_DEBUG << "Fixing entityGroupId for global field";
        watchEntityGroupId = DCGM_FE_NONE;
    }

    DCGM_LOG_DEBUG << "eg " << entityGroupId << ", eid " << entityId << ", fieldId " << dcgmFieldId << ", maxSamples "
                   << maxSamples << ", startTime " << startTime << ", endTime " << endTime << ", order " << order;

    DcgmLockGuard dlg(m_mutex);

    if (watchEntityGroupId != DCGM_FE_NONE)
    {
        watchInfo = GetEntityWatchInfo(watchEntityGroupId, watchEntityId, fieldMeta->fieldId, 0);
    }
    else
    {
        watchInfo = GetGlobalWatchInfo(fieldMeta->fieldId, 0);
    }

    st = PrecheckWatchInfoForSamples(watchInfo);
    if (st != DCGM_ST_OK)
    {
        return st;
    }

    /* Data type is assumed to be a time series type */

    timeseries = watchInfo->timeSeries;
    kv_cursor_t cursor;
    timeseries_entry_p entry = 0;

    if (order == DCGM_ORDER_ASCENDING)
    {
        /* Which entry we start on depends on if a starting timestamp was provided or not */
        if (!startTime)
        {
            entry = (timeseries_entry_p)keyedvector_first(timeseries->keyedVector, &cursor);
        }
        else
        {
            timeseries_entry_t key;

            key.usecSince1970 = startTime;
            entry             = (timeseries_entry_p)keyedvector_find_by_key(
                timeseries->keyedVector, &key, KV_LGE_GREATEQUAL, &cursor);
        }

        /* Walk all samples until we fill our buffer, run out of samples, or go past our end timestamp */
        for (; entry && (*Msamples) < maxSamples;
             entry = (timeseries_entry_p)keyedvector_next(timeseries->keyedVector, &cursor))
        {
            /* Past our time range? */
            if (endTime && entry->usecSince1970 > endTime)
                break;

            /* Got an entry. Convert it to a sample */
            st = DCGM_ST_OK;
            if (samples)
            {
                st = DcgmcmTimeSeriesEntryToSample(&samples[*Msamples], entry, timeseries);
            }
            if (fvBuffer)
            {
                st = DcgmcmWriteTimeSeriesEntryToFvBuffer(
                    entityGroupId, entityId, dcgmFieldId, entry, fvBuffer, timeseries);
            }

            if (st)
            {
                DCGM_LOG_ERROR << "st " << st;
                *Msamples = 0;
                return st;
            }

            (*Msamples)++;
        }
    }
    else /* DCGM_ORDER_DESCENDING */
    {
        /* Which entry we start on depends on if a starting timestamp was provided or not */
        if (!endTime)
        {
            entry = (timeseries_entry_p)keyedvector_last(timeseries->keyedVector, &cursor);
        }
        else
        {
            timeseries_entry_t key;

            key.usecSince1970 = endTime;
            entry
                = (timeseries_entry_p)keyedvector_find_by_key(timeseries->keyedVector, &key, KV_LGE_LESSEQUAL, &cursor);
        }

        /* Walk all samples until we fill our buffer, run out of samples, or go past our end timestamp */
        for (; entry && (*Msamples) < maxSamples;
             entry = (timeseries_entry_p)keyedvector_prev(timeseries->keyedVector, &cursor))
        {
            /* Past our time range? */
            if (startTime && entry->usecSince1970 < startTime)
                break;

            /* Got an entry. Convert it to a sample */
            st = DCGM_ST_OK;
            if (samples)
            {
                st = DcgmcmTimeSeriesEntryToSample(&samples[*Msamples], entry, timeseries);
            }
            if (fvBuffer)
            {
                st = DcgmcmWriteTimeSeriesEntryToFvBuffer(
                    entityGroupId, entityId, dcgmFieldId, entry, fvBuffer, timeseries);
            }

            if (st)
            {
                DCGM_LOG_ERROR << "st " << st;
                *Msamples = 0;
                return st;
            }

            (*Msamples)++;
        }
    }

    /* Handle case where no samples are returned because of nvml errors calling the API */
    if (!(*Msamples))
    {
        if (keyedvector_size(timeseries->keyedVector) > 0)
            retSt = DCGM_ST_NO_DATA; /* User just asked for a time range that has no records */
        else if (watchInfo->lastStatus != NVML_SUCCESS)
            retSt = DcgmNs::Utils::NvmlReturnToDcgmReturn(watchInfo->lastStatus);
        else if (!watchInfo->isWatched)
            retSt = DCGM_ST_NOT_WATCHED;
        else
            retSt = DCGM_ST_NO_DATA;
    }


    DCGM_LOG_DEBUG << "Returning " << retSt << " Msamples " << *Msamples;
    return retSt;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetLatestSample(dcgm_field_entity_group_t entityGroupId,
                                               dcgm_field_eid_t entityId,
                                               unsigned short dcgmFieldId,
                                               dcgmcm_sample_p sample,
                                               DcgmFvBuffer *fvBuffer)
{
    dcgm_field_meta_p fieldMeta = 0;
    dcgmReturn_t st, retSt = DCGM_ST_OK;
    timeseries_p timeseries       = 0;
    dcgmcm_watch_info_p watchInfo = 0;

    if (!sample && !fvBuffer)
        return DCGM_ST_BADPARAM;

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
    {
        if (fvBuffer)
            fvBuffer->AddBlankValue(entityGroupId, entityId, dcgmFieldId, DCGM_ST_UNKNOWN_FIELD);
        return DCGM_ST_UNKNOWN_FIELD;
    }

    dcgm_field_entity_group_t watchEntityGroupId = entityGroupId;

    DcgmLockGuard dlg(m_mutex);

    if (fieldMeta->scope == DCGM_FS_GLOBAL && watchEntityGroupId != DCGM_FE_NONE)
    {
        DCGM_LOG_DEBUG << "Fixing entityGroupId for global field";
        watchEntityGroupId = DCGM_FE_NONE;
    }

    /* Don't need to GetIsValidEntityId(entityGroupId, entityId) here because Get*WatchInfo will
       return null if there isn't a valid watch */

    if (watchEntityGroupId == DCGM_FE_NONE)
        watchInfo = GetGlobalWatchInfo(fieldMeta->fieldId, 0);
    else
        watchInfo = GetEntityWatchInfo(watchEntityGroupId, entityId, fieldMeta->fieldId, 0);

    st = PrecheckWatchInfoForSamples(watchInfo);
    if (st != DCGM_ST_OK)
    {
        if (fvBuffer)
        {
            fvBuffer->AddBlankValue(entityGroupId, entityId, dcgmFieldId, st);
        }
        return st;
    }

    /* Data type is assumed to be a time series type */

    timeseries = watchInfo->timeSeries;
    kv_cursor_t cursor;
    timeseries_entry_p entry = (timeseries_entry_p)keyedvector_last(timeseries->keyedVector, &cursor);
    if (!entry)
    {
        /* No entries in time series. If NVML apis failed, return their error code */
        if (watchInfo->lastStatus != NVML_SUCCESS)
            retSt = DcgmNs::Utils::NvmlReturnToDcgmReturn(watchInfo->lastStatus);
        else if (!watchInfo->isWatched)
            retSt = DCGM_ST_NOT_WATCHED;
        else
            retSt = DCGM_ST_NO_DATA;

        if (fvBuffer)
        {
            fvBuffer->AddBlankValue(entityGroupId, entityId, dcgmFieldId, retSt);
        }
        return retSt;
    }

    /* Got an entry. Convert it to a sample */
    if (sample)
    {
        st    = DcgmcmTimeSeriesEntryToSample(sample, entry, timeseries);
        retSt = st;
    }
    /* If the user provided a FV buffer, append our sample to it */
    if (fvBuffer)
    {
        st    = DcgmcmWriteTimeSeriesEntryToFvBuffer(entityGroupId, entityId, dcgmFieldId, entry, fvBuffer, timeseries);
        retSt = st;
    }

    return retSt;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetMultipleLatestSamples(std::vector<dcgmGroupEntityPair_t> &entities,
                                                        std::vector<unsigned short> &fieldIds,
                                                        DcgmFvBuffer *fvBuffer)
{
    std::vector<dcgmGroupEntityPair_t>::iterator entityIt;
    std::vector<unsigned short>::iterator fieldIdIt;

    if (!fvBuffer)
        return DCGM_ST_BADPARAM;

    /* Lock the cache manager once for the whole request */
    dcgm_mutex_lock(m_mutex);

    for (entityIt = entities.begin(); entityIt != entities.end(); ++entityIt)
    {
        for (fieldIdIt = fieldIds.begin(); fieldIdIt != fieldIds.end(); ++fieldIdIt)
        {
            /* Buffer each sample. Errors are written as statuses for each fv in fvBuffer */
            dcgmReturn_t ret
                = GetLatestSample((*entityIt).entityGroupId, (*entityIt).entityId, (*fieldIdIt), 0, fvBuffer);
            if (ret == DCGM_ST_OK)
            {
                continue;
            }
            if (ret == DCGM_ST_NO_DATA)
            {
                log_debug("GetLatestSample returned {} for entityId {} groupId {} fieldId {}",
                          errorString(ret),
                          entityIt->entityId,
                          entityIt->entityGroupId,
                          *fieldIdIt);
            }
            else
            {
                log_error("GetLatestSample returned {} for entityId {} groupId {} fieldId {}",
                          errorString(ret),
                          entityIt->entityId,
                          entityIt->entityGroupId,
                          *fieldIdIt);
            }
        }
    }

    dcgm_mutex_unlock(m_mutex);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::SetWorkloadPowerProfile(SafeNvmlHandle nvmlDevice, dcgmcm_sample_t const &value)
{
    nvmlReturn_t nvmlReturn;
    // Try the new NVML API first
    nvmlWorkloadPowerProfileUpdateProfiles_v1_t updateProfiles {};

    if (static_cast<size_t>(value.val2.ptrSize) < sizeof(dcgmcmWorkloadPowerProfile_t))
    {
        log_error("Workload power profile blob too small: {} bytes", value.val2.ptrSize);
        return DCGM_ST_BADPARAM;
    }

    dcgmcmWorkloadPowerProfile_t *workloadPowerProfile = (dcgmcmWorkloadPowerProfile_t *)value.val.blob;
    switch (workloadPowerProfile->action)
    {
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_NONE:
            log_debug("No action specified for workload power profile");
            return DCGM_ST_OK;
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_CLEAR:
            updateProfiles.operation = NVML_POWER_PROFILE_OPERATION_CLEAR;
            break;
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_SET:
            updateProfiles.operation = NVML_POWER_PROFILE_OPERATION_SET;
            break;
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_SET_AND_OVERWRITE:
            updateProfiles.operation = NVML_POWER_PROFILE_OPERATION_SET_AND_OVERWRITE;
            break;
        default:
            log_error("Invalid workload power profile action: {}", workloadPowerProfile->action);
            return DCGM_ST_BADPARAM;
    }

    static_assert(sizeof(workloadPowerProfile->profileMask) == sizeof(updateProfiles.updateProfilesMask.mask),
                  "Size of profileMask and NVML updateProfilesMask.mask are different");

    memcpy(updateProfiles.updateProfilesMask.mask,
           workloadPowerProfile->profileMask,
           sizeof(updateProfiles.updateProfilesMask.mask));

    nvmlReturn = m_nvmlDriver->NvmlDeviceWorkloadPowerProfileUpdateProfiles_v1(nvmlDevice, &updateProfiles);

    if (nvmlReturn == NVML_SUCCESS)
    {
        log_debug("Successfully updated workload power profile with action {} and mask {}",
                  updateProfiles.operation,
                  DcgmNs::Utils::HelperDisplayPowerBitmask(updateProfiles.updateProfilesMask.mask));
        return DCGM_ST_OK;
    }

    if (nvmlReturn != NVML_ERROR_NOT_SUPPORTED && nvmlReturn != NVML_ERROR_FUNCTION_NOT_FOUND)
    {
        log_error("Failed to update workload power profile for GPU {}. Error: {}", nvmlDevice.nvmlDevice, nvmlReturn);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
    }

    log_debug(
        "NVML API nvmlDeviceWorkloadPowerProfileUpdateProfiles_v1 not supported, trying older deprecated NVML API");

    nvmlWorkloadPowerProfileRequestedProfiles_t nvmlProfile = {};

    nvmlProfile.version = nvmlWorkloadPowerProfileRequestedProfiles_v1;
    switch (workloadPowerProfile->action)
    {
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_NONE:
            break;
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_CLEAR:
            memcpy(nvmlProfile.requestedProfilesMask.mask,
                   workloadPowerProfile->profileMask,
                   sizeof(nvmlProfile.requestedProfilesMask.mask));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            nvmlReturn = m_nvmlDriver->NvmlDeviceWorkloadPowerProfileClearRequestedProfiles(nvmlDevice, &nvmlProfile);
            break;
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_SET:
            memcpy(nvmlProfile.requestedProfilesMask.mask,
                   workloadPowerProfile->profileMask,
                   sizeof(nvmlProfile.requestedProfilesMask.mask));
            nvmlReturn = m_nvmlDriver->NvmlDeviceWorkloadPowerProfileSetRequestedProfiles(nvmlDevice, &nvmlProfile);
            break;
        case DCGM_CM_WORKLOAD_POWER_PROFILE_ACTION_SET_AND_OVERWRITE:
            memset(nvmlProfile.requestedProfilesMask.mask, 0xff, sizeof(nvmlProfile.requestedProfilesMask.mask));
            nvmlReturn = m_nvmlDriver->NvmlDeviceWorkloadPowerProfileClearRequestedProfiles(nvmlDevice, &nvmlProfile);
            if (nvmlReturn != NVML_SUCCESS)
            {
                log_error("Failed to clear requested workload power profile during overwrite");
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            memcpy(nvmlProfile.requestedProfilesMask.mask,
                   workloadPowerProfile->profileMask,
                   sizeof(nvmlProfile.requestedProfilesMask.mask));
            nvmlReturn = m_nvmlDriver->NvmlDeviceWorkloadPowerProfileSetRequestedProfiles(nvmlDevice, &nvmlProfile);
#pragma GCC diagnostic pop
            break;
        default:
            return DCGM_ST_BADPARAM;
    }

    if (nvmlReturn != NVML_SUCCESS)
    {
        log_error("Failed to update workload power profile with action {} for GPU {}. Error: {}",
                  workloadPowerProfile->action,
                  nvmlDevice.nvmlDevice,
                  nvmlReturn);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::SetValue(int gpuId, unsigned short dcgmFieldId, dcgmcm_sample_p value)
{
    auto task = Enqueue(DcgmNs::make_task(
        "SetValueImpl", [this, gpuId, dcgmFieldId, value] { return SetValueImpl(gpuId, dcgmFieldId, value); }));
    if (!task)
    {
        log_error("Failed to enqueue SetValueImpl for gpuId {} fieldId {}", gpuId, dcgmFieldId);
        return DCGM_ST_GENERIC_ERROR;
    }
    return task->get();
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::SetValueImpl(int gpuId, unsigned short dcgmFieldId, dcgmcm_sample_p value)
{
    dcgm_field_meta_p fieldMeta = 0;
    nvmlReturn_t nvmlReturn;
    SafeNvmlHandle safeNvmlHandle;
    timelib64_t now, expireTime;
    dcgmcm_watch_info_p watchInfo = 0;
    dcgmcm_update_thread_t threadCtx;

    if (!value)
        return DCGM_ST_BADPARAM;

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
        return DCGM_ST_UNKNOWN_FIELD;

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_error("Cannot set NVML values: NVML isn't loaded.");
        return DCGM_ST_NVML_NOT_LOADED;
    }

    {
        DcgmLockGuard dlg(m_mutex);
        if (gpuId >= static_cast<int>(m_numGpus))
        {
            log_error("GPU {} is not in the cache.", gpuId);
            return DCGM_ST_BADPARAM;
        }
        if (GetGpuStatus(gpuId) != DcgmEntityStatusOk && GetGpuStatus(gpuId) != DcgmEntityStatusFake)
        {
            log_debug("GPU {} is not in ok or fake status, skipping", gpuId);
            return DCGM_ST_GPU_IS_LOST;
        }
        /* Do we need a device handle? */
        if (fieldMeta->scope == DCGM_FS_DEVICE)
        {
            safeNvmlHandle = m_gpus[gpuId].safeNvmlHandle;
        }
    }

    threadCtx.entityKey.entityGroupId = DCGM_FE_GPU;
    threadCtx.entityKey.entityId      = gpuId;
    threadCtx.entityKey.fieldId       = dcgmFieldId;

    if (fieldMeta->scope == DCGM_FS_ENTITY)
    {
        watchInfo = GetEntityWatchInfo(DCGM_FE_GPU, gpuId, dcgmFieldId, 1);
    }
    else
    {
        watchInfo = GetGlobalWatchInfo(dcgmFieldId, 1);
    }

    if (watchInfo == nullptr)
    {
        DCGM_LOG_ERROR << "Got watchInfo == null from GetGlobalWatchInfo";
        return DCGM_ST_GENERIC_ERROR;
    }

    now = timelib_usecSince1970();

    expireTime = 0;
    if (watchInfo->maxAgeUsec)
        expireTime = now - watchInfo->maxAgeUsec;

    /* Is the field watched? If so, cause live updates to occur */
    if (watchInfo->isWatched)
        threadCtx.watchInfo = watchInfo;

    switch (fieldMeta->fieldId)
    {
        case DCGM_FI_DEV_CLOCKS_AUTOBOOST_MODE:
        {
            nvmlEnableState_t enabledState;

            enabledState = value->val.i64 ? NVML_FEATURE_ENABLED : NVML_FEATURE_DISABLED;

            nvmlReturn = m_nvmlDriver->NvmlDeviceSetDefaultAutoBoostedClocksEnabled(safeNvmlHandle, enabledState, 0);
            if (NVML_SUCCESS != nvmlReturn)
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (watchInfo->isWatched)
            {
                AppendEntityInt64(threadCtx, value->val.i64, 0, now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS: /* Fall through is intentional */
        case DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS:
        {
            unsigned int currLimit, minLimit, maxLimit, newPowerLimit;

            newPowerLimit = (unsigned int)(value->val.d * 1000); // convert from W to mW

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetPowerManagementLimit(safeNvmlHandle, &currLimit);
            if (NVML_SUCCESS != nvmlReturn)
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            nvmlReturn
                = m_nvmlDriver->NvmlDeviceGetPowerManagementLimitConstraints(safeNvmlHandle, &minLimit, &maxLimit);
            if (NVML_SUCCESS != nvmlReturn)
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (newPowerLimit < minLimit || newPowerLimit > maxLimit)
            {
                log_warning("gpuId {}. Power limit {} is outside of range {} < x < {}",
                            gpuId,
                            newPowerLimit,
                            minLimit,
                            maxLimit);
                return DCGM_ST_BADPARAM;
            }

            nvmlReturn = m_nvmlDriver->NvmlDeviceSetPowerManagementLimit(safeNvmlHandle, newPowerLimit);
            if (NVML_SUCCESS != nvmlReturn)
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (watchInfo->isWatched)
            {
                AppendEntityDouble(threadCtx, newPowerLimit / 1000, 0, now, expireTime);
            }

            break;
        }

        case DCGM_FI_DEV_APP_SM_CLOCK: // Fall-through is intentional
        case DCGM_FI_DEV_APP_MEM_CLOCK:
        {
            /* Special Handling as two different values are set simultaneously in this case */
            dcgm_field_meta_p fieldMetaSM    = 0;
            dcgm_field_meta_p fieldMetaMEM   = 0;
            dcgmcm_watch_info_p watchInfoSM  = 0;
            dcgmcm_watch_info_p watchInfoMEM = 0;


            fieldMetaSM = DcgmFieldGetById(DCGM_FI_DEV_APP_SM_CLOCK);
            if (!fieldMetaSM)
                return DCGM_ST_UNKNOWN_FIELD;

            watchInfoSM = GetEntityWatchInfo(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_APP_SM_CLOCK, 1);

            fieldMetaMEM = DcgmFieldGetById(DCGM_FI_DEV_APP_MEM_CLOCK);
            if (!fieldMetaMEM)
                return DCGM_ST_UNKNOWN_FIELD;

            watchInfoMEM = GetEntityWatchInfo(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_APP_MEM_CLOCK, 1);

            /* Both blank means ignore */
            if (DCGM_INT64_IS_BLANK(value->val.i64) && DCGM_INT64_IS_BLANK(value->val2.i64))
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(NVML_SUCCESS);
            }
            else if ((value->val.i64 == 0) && (value->val2.i64 == 0))
            {
                /* Both 0s means reset application clocks */
                nvmlReturn = m_nvmlDriver->NvmlDeviceResetApplicationsClocks(safeNvmlHandle);
                if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
                {
                    // Retry with newer APIs
                    nvmlReturn = m_nvmlDriver->NvmlDeviceResetMemoryLockedClocks(safeNvmlHandle);
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }
                    nvmlReturn = m_nvmlDriver->NvmlDeviceResetGpuLockedClocks(safeNvmlHandle);
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }
                }
                if (NVML_SUCCESS != nvmlReturn)
                {
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
            }
            else
            {
                /* Set Memory clock and Proc clock pair via NVML */
                nvmlReturn
                    = m_nvmlDriver->NvmlDeviceSetApplicationsClocks(safeNvmlHandle, value->val.i64, value->val2.i64);
                if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
                {
                    // Retry with newer APIs
                    nvmlReturn
                        = m_nvmlDriver->NvmlDeviceSetMemoryLockedClocks(safeNvmlHandle, value->val.i64, value->val.i64);
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }
                    nvmlReturn
                        = m_nvmlDriver->NvmlDeviceSetGpuLockedClocks(safeNvmlHandle, value->val2.i64, value->val2.i64);
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }
                }
                if (NVML_SUCCESS != nvmlReturn)
                {
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
            }

            if (watchInfoMEM->isWatched)
            {
                threadCtx.watchInfo = watchInfoMEM;
                threadCtx.entityKey = watchInfoMEM->watchKey;
                AppendEntityInt64(threadCtx, value->val.i64, 0, now, expireTime);
            }

            if (watchInfoSM->isWatched)
            {
                threadCtx.watchInfo = watchInfoSM;
                threadCtx.entityKey = watchInfoSM->watchKey;
                AppendEntityInt64(threadCtx, value->val2.i64, 0, now, expireTime);
            }

            break;
        }

        case DCGM_FI_DEV_ECC_MODE: // Fall-through is intentional
        case DCGM_FI_DEV_ECC_PENDING:
        {
            nvmlEnableState_t nvmlState;
            nvmlState = (value->val.i64 == true) ? NVML_FEATURE_ENABLED : NVML_FEATURE_DISABLED;

            nvmlReturn = m_nvmlDriver->NvmlDeviceSetEccMode(safeNvmlHandle, nvmlState);
            if (NVML_SUCCESS != nvmlReturn)
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (watchInfo->isWatched)
            {
                AppendEntityInt64(threadCtx, value->val.i64, 0, now, expireTime);
            }

            break;
        }


        case DCGM_FI_DEV_GPU_COMPUTE_MODE:
        {
            nvmlComputeMode_t computeMode;

            if (value->val.i64 == DCGM_CONFIG_COMPUTEMODE_DEFAULT)
                computeMode = NVML_COMPUTEMODE_DEFAULT;
            else if (value->val.i64 == DCGM_CONFIG_COMPUTEMODE_PROHIBITED)
                computeMode = NVML_COMPUTEMODE_PROHIBITED;
            else if (value->val.i64 == DCGM_CONFIG_COMPUTEMODE_EXCLUSIVE_PROCESS)
                computeMode = NVML_COMPUTEMODE_EXCLUSIVE_PROCESS;
            else
                return DCGM_ST_BADPARAM;


            nvmlReturn = m_nvmlDriver->NvmlDeviceSetComputeMode(safeNvmlHandle, computeMode);
            if (NVML_SUCCESS != nvmlReturn)
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (watchInfo->isWatched)
            {
                AppendEntityInt64(threadCtx, value->val.i64, 0, now, expireTime);
            }

            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK:
        {
            dcgmReturn_t ret = SetWorkloadPowerProfile(safeNvmlHandle, *value);
            if (ret != DCGM_ST_OK)
            {
                return ret;
            }
            break;
        }

        default:
            log_warning("Unimplemented fieldId: {}", (int)fieldMeta->fieldId);
            return DCGM_ST_GENERIC_ERROR;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AppendSamples(DcgmFvBuffer *fvBuffer)
{
    if (!fvBuffer)
        return DCGM_ST_BADPARAM;

    dcgmcm_update_thread_t threadCtx;

    /* Lock the mutex for every FV so we only take it once */

    DcgmLockGuard dlg = DcgmLockGuard(m_mutex);

    timelib64_t now = timelib_usecSince1970();
    dcgmBufferedFv_t *fv;
    dcgmBufferedFvCursor_t cursor = 0;

    for (fv = fvBuffer->GetNextFv(&cursor); fv; fv = fvBuffer->GetNextFv(&cursor))
    {
        dcgm_field_meta_p fieldMeta = DcgmFieldGetById(fv->fieldId);
        if (!fieldMeta)
        {
            log_error("Unknown fieldId {} in fvBuffer", fv->fieldId);
            continue;
        }

        dcgmcm_watch_info_t *watchInfo;
        if (fieldMeta->scope == DCGM_FS_GLOBAL)
            watchInfo = GetGlobalWatchInfo(fv->fieldId, 1);
        else
        {
            /* This CoreCommunication API is only used by DCGM modules (profiling, nvswitch, etc),
               If no watchInfo is already created by other methods (fieldgroup, dmon, etc) then
               don't accept the values being sent by those modules */
            watchInfo = GetEntityWatchInfo((dcgm_field_entity_group_t)fv->entityGroupId, fv->entityId, fv->fieldId, 0);
        }

        if (watchInfo == nullptr)
        {
            log_warning("Got watchInfo == null from GetEntityWatchInfo");
            continue;
        }

        timelib64_t expireTime = 0;
        if (watchInfo->maxAgeUsec)
            expireTime = now - watchInfo->maxAgeUsec;

        bool const allowUnwatchedCacheWrite = fieldMeta->scope == DCGM_FS_GLOBAL;
        threadCtx.watchInfo                 = watchInfo;
        // Global module results are published without a client watch.
        threadCtx.entityKey = watchInfo->watchKey;

        switch (fv->fieldType)
        {
            case DCGM_FT_DOUBLE:
                AppendEntityDouble(threadCtx, fv->value.dbl, 0.0, fv->timestamp, expireTime, allowUnwatchedCacheWrite);
                break;

            case DCGM_FT_INT64:
                AppendEntityInt64(threadCtx, fv->value.i64, 0, fv->timestamp, expireTime, allowUnwatchedCacheWrite);
                break;

            case DCGM_FT_STRING:
                AppendEntityString(threadCtx, fv->value.str, fv->timestamp, expireTime, allowUnwatchedCacheWrite);
                break;

            case DCGM_FT_BINARY:
            {
                size_t valueSize = (size_t)fv->length - (sizeof(*fv) - sizeof(fv->value));
                AppendEntityBlob(
                    threadCtx, fv->value.blob, valueSize, fv->timestamp, expireTime, allowUnwatchedCacheWrite);
                break;
            }

            default:
                log_error("Unknown field type: {}", fv->fieldType);
                break;
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::InjectSamples(dcgm_field_entity_group_t entityGroupId,
                                             dcgm_field_eid_t entityId,
                                             unsigned short dcgmFieldId,
                                             dcgmcm_sample_p samples,
                                             int Nsamples)
{
    dcgm_field_meta_p fieldMeta = 0;
    int sampleIndex;
    dcgmcm_sample_p currentSample = 0;
    dcgmcm_watch_info_p watchInfo = 0;
    timelib64_t now;
    timelib64_t expireTime;
    dcgmReturn_t retVal = DCGM_ST_OK;

    dcgmcm_update_thread_t threadCtx;

    if (!dcgmFieldId || !samples || Nsamples < 1)
        return DCGM_ST_BADPARAM;

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
        return DCGM_ST_GENERIC_ERROR;

    if (fieldMeta->scope == DCGM_FS_GLOBAL)
    {
        watchInfo = GetGlobalWatchInfo(dcgmFieldId, 1);
    }
    else
    {
        /* Note: we can only validate entity types other than switches here, as those are tracked by
                 the switch module */
        if (entityGroupId != DCGM_FE_SWITCH && !GetIsValidEntityId(entityGroupId, entityId))
        {
            DCGM_LOG_ERROR << "Got fv injection for invalid entityId " << entityId << " in entityGroupId "
                           << entityGroupId;
            return DCGM_ST_BADPARAM;
        }

        watchInfo = GetEntityWatchInfo(entityGroupId, entityId, dcgmFieldId, 1);
    }

    if (!watchInfo)
    {
        log_debug("InjectSamples eg {}, eid {}, fieldId {} got NULL", entityGroupId, entityId, dcgmFieldId);
        return DCGM_ST_MEMORY;
    }

    /* If anyone is watching this watchInfo, we need to create a
       fv buffer for the resulting notifcations */
    if (watchInfo->hasSubscribedWatchers)
        threadCtx.initFvBuffer();

    bool const allowUnwatchedCacheWrite = true;
    threadCtx.watchInfo                 = watchInfo;
    threadCtx.entityKey.entityGroupId   = entityGroupId;
    threadCtx.entityKey.entityId        = entityId;
    threadCtx.entityKey.fieldId         = fieldMeta->fieldId;

    now        = timelib_usecSince1970();
    expireTime = 0;
    if (watchInfo->maxAgeUsec)
        expireTime = now - watchInfo->maxAgeUsec;
    /* Update the last queried timestamp to now so that a watch on this field doesn't
       update every single cycle. After all, we are injecting values. If the injected value
       is in the future, then this field won't update live until after the injected timestamp
       Note that we are also updating lastQueriedUsec in the loop below to achieve this. */
    watchInfo->lastQueriedUsec = now;

    /* A future optimization would be to Lock() + Unlock() around this loop
     * and inject all samples at once This is fine for now
     */
    for (sampleIndex = 0; sampleIndex < Nsamples; sampleIndex++)
    {
        currentSample = &samples[sampleIndex];

        /* Use the latest timestamp of the injected samples as the last queried time */
        watchInfo->lastQueriedUsec = std::max(now, currentSample->timestamp);

        switch (fieldMeta->fieldType)
        {
            case DCGM_FT_DOUBLE:
                AppendEntityDouble(threadCtx,
                                   currentSample->val.d,
                                   currentSample->val2.d,
                                   currentSample->timestamp,
                                   expireTime,
                                   allowUnwatchedCacheWrite);
                break;

            case DCGM_FT_INT64:
                AppendEntityInt64(threadCtx,
                                  currentSample->val.i64,
                                  currentSample->val2.i64,
                                  currentSample->timestamp,
                                  expireTime,
                                  allowUnwatchedCacheWrite);
                break;

            case DCGM_FT_STRING:
                if (!currentSample->val.str)
                {
                    log_error("InjectSamples: Null string at index {} of samples", sampleIndex);
                    /* Our injected samples before this one will still be in the data
                     * cache. We can't do anything about this if their timestamp field
                     * was 0 since it will assign a timestamp we won't know
                     */
                    return DCGM_ST_BADPARAM;
                }

                AppendEntityString(
                    threadCtx, currentSample->val.str, currentSample->timestamp, expireTime, allowUnwatchedCacheWrite);
                break;

            case DCGM_FT_BINARY:
                if (!currentSample->val.blob)
                {
                    log_error("InjectSamples: Null blob at index {} of samples", sampleIndex);
                    /* Our injected samples before this one will still be in the data
                     * cache. We can't do anything about this if their timestamp field
                     * was 0 since it will assign a timestamp we won't know
                     */
                    return DCGM_ST_BADPARAM;
                }

                AppendEntityBlob(threadCtx,
                                 currentSample->val.blob,
                                 currentSample->val2.ptrSize,
                                 currentSample->timestamp,
                                 expireTime,
                                 allowUnwatchedCacheWrite);
                break;

            default:
                log_error("InjectSamples: Unhandled field type: {}", fieldMeta->fieldType);
                return DCGM_ST_BADPARAM;
        }
    }

    /* Broadcast any accumulated notifications */
    if (threadCtx.fvBuffer && threadCtx.affectedSubscribers)
        UpdateFvSubscribers(threadCtx);

    return retVal;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::FreeSamples(dcgmcm_sample_p samples, int Nsamples, unsigned short dcgmFieldId)
{
    dcgm_field_meta_p fieldMeta = 0;
    int sampleIndex;
    dcgmcm_sample_p currentSample = 0;

    if (!dcgmFieldId || !samples || Nsamples < 1)
        return DCGM_ST_BADPARAM;

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta)
        return DCGM_ST_GENERIC_ERROR;

    /* Only strings/binary need their values freed. */
    if ((DCGM_FT_STRING != fieldMeta->fieldType) && (DCGM_FT_BINARY != fieldMeta->fieldType))
    {
        return DCGM_ST_OK;
    }

    for (sampleIndex = 0; sampleIndex < Nsamples; sampleIndex++)
    {
        currentSample = &samples[sampleIndex];

        if (fieldMeta->fieldType == DCGM_FT_STRING)
        {
            if (currentSample->val.str)
            {
                free(currentSample->val.str);
                currentSample->val.str      = 0;
                currentSample->val2.ptrSize = 0;
            }
        }

        if (fieldMeta->fieldType == DCGM_FT_BINARY)
        {
            if (currentSample->val.blob)
            {
                free(currentSample->val.blob);
                currentSample->val.blob     = 0;
                currentSample->val2.ptrSize = 0;
            }
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::UpdateFvSubscribers(dcgmcm_update_thread_t &threadCtx)
{
    int numWatcherTypes = 0;
    unsigned int i;
    DcgmWatcherType_t watchers[DcgmWatcherTypeCount];

    if (!threadCtx.fvBuffer || !threadCtx.affectedSubscribers)
        return DCGM_ST_OK; /* Nothing to do */

    /* Ok. We've got FVs and subscribers. Let's build the list */
    for (i = 0; i < DcgmWatcherTypeCount; i++)
    {
        if (threadCtx.affectedSubscribers & (1 << i))
        {
            watchers[numWatcherTypes] = (DcgmWatcherType_t)i;
            numWatcherTypes++;
        }
    }

    /* Locking the cache manager for now to protect m_subscriptions
       We can reevaluate this later if there are deadlock issues. Technically,
       we only modify this structure on start-up when we're single threaded. */
    dcgmMutexReturn_t mutexSt = dcgm_mutex_lock_me(m_mutex);

    std::vector<dcgmcmEventSubscription_t> localCopy(begin(m_subscriptions[DcgmcmEventTypeFvUpdate]),
                                                     end(m_subscriptions[DcgmcmEventTypeFvUpdate]));

    if (mutexSt != DCGM_MUTEX_ST_LOCKEDBYME)
        dcgm_mutex_unlock(m_mutex);

    for (auto &&entry : localCopy)
    {
        entry.fn.fvCb(threadCtx.fvBuffer, watchers, numWatcherTypes, entry.userData);
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::SubscribeForEvent(const dcgmcmEventSubscription_t &eventSub)
{
    switch (eventSub.type)
    {
        case DcgmcmEventTypeFvUpdate:
        {
            if (eventSub.fn.fvCb == nullptr)
            {
                DCGM_LOG_DEBUG << "Cannot subscribe to field value updates using a null callback function";
                return DCGM_ST_BADPARAM;
            }
            break;
        }

        case DcgmcmEventTypeMigReconfigure:
        {
            if (eventSub.fn.migCb == nullptr)
            {
                DCGM_LOG_DEBUG << "Cannot subscribe to mig reconfigure updates using a null callback function";
                return DCGM_ST_BADPARAM;
            }
            break;
        }

        default:
        {
            DCGM_LOG_DEBUG << "Cannot process cache manager event type " << eventSub.type;
            return DCGM_ST_BADPARAM;
        }
    }


    dcgm_mutex_lock(m_mutex);
    m_subscriptions[eventSub.type].push_back(eventSub);
    dcgm_mutex_unlock(m_mutex);

    return DCGM_ST_OK;
}

/*****************************************************************************/
bool DcgmCacheManager::IsModulePushedFieldId(unsigned int fieldId)
{
    /* Fields are module-pushed if they belong to a module that delivers values
     * independently (NvSwitch manager, profiling module, sysmon module).
     * All other fields — including GPU device fields with IDs above the
     * NvSwitch boundary — are polled by the cache manager itself and must return
     * false so the background update loop does not skip them.
     *
     * Defaulting to false (not module-pushed) is the safe direction: the worst
     * outcome is an unnecessary NVML call that returns NOT_SUPPORTED.  Defaulting
     * to true (module-pushed) silently drops fields from the update loop, which
     * was the root cause of DCGM-6546.
     */

    if ((fieldId >= DCGM_FI_SYSTEM_NVSWITCH_FIRST_ID && fieldId < DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L0)
        || (fieldId > DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_TOTAL && fieldId < DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L0)
        || (fieldId > DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_TOTAL && fieldId <= DCGM_FI_SYSTEM_NVSWITCH_LAST_ID)
        || (fieldId >= DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS && fieldId <= DCGM_FI_DEV_NVSWITCH_LINK_RX_BYTES_TOTAL)
        || (fieldId >= DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL && fieldId <= DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL))
    {
        return true;
    }

    if (DCGM_FIELD_ID_IS_PROF_FIELD(fieldId))
    {
        return true;
    }

    if (DCGM_FIELD_ID_IS_SYSMON_FIELD(fieldId))
    {
        return true;
    }

    if ((fieldId >= DCGM_FI_SYSTEM_CONNECTX_FIRST_ID && fieldId <= DCGM_FI_SYSTEM_CONNECTX_LAST_ID)
        || fieldId == DCGM_FI_DEV_CONNECTX_ACTIVE_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND
        || fieldId == DCGM_FI_DEV_CONNECTX_EXPECT_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND)
    {
        return true;
    }

    return false;
}

std::optional<SafeVgpuInstance> DcgmCacheManager::GetSafeVgpuInstance(nvmlVgpuInstance_t vgpuId)
{
    for (unsigned int gpuId = 0; gpuId < m_numGpus; gpuId++)
    {
        dcgmcm_vgpu_info_p curr = m_gpus[gpuId].vgpuList;

        while (curr)
        {
            if (curr->vgpuId.vgpuInstance == vgpuId)
            {
                return curr->vgpuId;
            }
            curr = curr->next;
        }
    }
    return std::nullopt;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ReadDeferredPrmTlv(dcgm_field_eid_t linkEntityId,
                                                  unsigned short fieldId,
                                                  DcgmFvBuffer *fvBuffer,
                                                  std::span<DeferredWatchGenerationSnapshot const> expectedGenerations,
                                                  dcgmcm_update_thread_t &threadCtx,
                                                  timelib64_t &readStart,
                                                  timelib64_t &readEnd,
                                                  nvmlReturn_t &readNvmlReturn)
{
    threadCtx.fvBuffer                = fvBuffer;
    threadCtx.entityKey.entityGroupId = DCGM_FE_LINK;
    threadCtx.entityKey.entityId      = linkEntityId;
    threadCtx.entityKey.fieldId       = fieldId;
    threadCtx.watchInfo               = nullptr;

    dcgm_field_meta_p prmFieldMeta = DcgmFieldGetById(fieldId);
    readStart                      = timelib_usecSince1970();
    dcgmReturn_t const ret
        = prmFieldMeta ? ReadAndCacheNvLinkPrm(threadCtx, prmFieldMeta, nullptr, expectedGenerations, &readNvmlReturn)
                       : DCGM_ST_UNKNOWN_FIELD;
    readEnd = timelib_usecSince1970();

    return ret;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ReadDeferredPrmCounter(dcgm_field_eid_t linkEntityId,
                                                      unsigned short fieldId,
                                                      DcgmFvBuffer *fvBuffer,
                                                      uint64_t expectedWatchGeneration,
                                                      dcgmcm_update_thread_t &threadCtx,
                                                      timelib64_t &readStart,
                                                      timelib64_t &readEnd)
{
    threadCtx.fvBuffer                = fvBuffer;
    threadCtx.entityKey.entityGroupId = DCGM_FE_LINK;
    threadCtx.entityKey.entityId      = linkEntityId;
    threadCtx.entityKey.fieldId       = fieldId;
    threadCtx.watchInfo               = nullptr;

    dcgm_field_meta_p prmFieldMeta = DcgmFieldGetById(fieldId);
    readStart                      = timelib_usecSince1970();
    dcgmReturn_t const ret
        = prmFieldMeta ? ReadAndCacheNvLinkPrmCounters(
                             threadCtx, prmFieldMeta, nullptr, std::optional<uint64_t> { expectedWatchGeneration })
                       : DCGM_ST_UNKNOWN_FIELD;
    readEnd = timelib_usecSince1970();

    return ret;
}

/*****************************************************************************/
void DcgmCacheManager::ApplyDeferredPrmTlvErrorLocked(dcgm_field_eid_t linkEntityId,
                                                      std::span<DeferredWatchGenerationSnapshot const> snapshots,
                                                      dcgmcm_update_thread_t &threadCtx,
                                                      timelib64_t readEnd,
                                                      timelib64_t execTimeUsec,
                                                      nvmlReturn_t nvmlStatus)
{
    for (auto const &[fieldId, watchGeneration] : snapshots)
    {
        dcgmcm_watch_info_p currentWatchInfo = GetEntityWatchInfo(DCGM_FE_LINK, linkEntityId, fieldId, 0);
        if (!currentWatchInfo || !currentWatchInfo->isWatched || currentWatchInfo->watchGeneration != watchGeneration)
        {
            continue;
        }

        dcgmcm_update_thread_t errorThreadCtx;
        errorThreadCtx.fvBuffer                = threadCtx.fvBuffer;
        errorThreadCtx.entityKey.entityGroupId = DCGM_FE_LINK;
        errorThreadCtx.entityKey.entityId      = linkEntityId;
        errorThreadCtx.entityKey.fieldId       = fieldId;
        errorThreadCtx.watchInfo               = currentWatchInfo;

        timelib64_t expireTime = 0;
        if (currentWatchInfo->maxAgeUsec)
        {
            expireTime = readEnd - currentWatchInfo->maxAgeUsec;
        }

        currentWatchInfo->lastStatus = nvmlStatus;
        AppendEntityInt64(errorThreadCtx, NvmlErrorToInt64Value(nvmlStatus), 0, readEnd, expireTime);
        threadCtx.affectedSubscribers |= errorThreadCtx.affectedSubscribers;

        currentWatchInfo->execTimeUsec += execTimeUsec;
        currentWatchInfo->fetchCount += 1;
        currentWatchInfo->lastQueriedUsec = readEnd;
    }
}

/*****************************************************************************/
void DcgmCacheManager::ApplyDeferredPrmTlvAccountingLocked(dcgm_field_eid_t linkEntityId,
                                                           std::span<DeferredWatchGenerationSnapshot const> snapshots,
                                                           timelib64_t readEnd,
                                                           timelib64_t execTimeUsec)
{
    for (auto const &[fieldId, watchGeneration] : snapshots)
    {
        dcgmcm_watch_info_p currentWatchInfo = GetEntityWatchInfo(DCGM_FE_LINK, linkEntityId, fieldId, 0);
        if (!currentWatchInfo || !currentWatchInfo->isWatched || currentWatchInfo->watchGeneration != watchGeneration)
        {
            continue;
        }

        currentWatchInfo->execTimeUsec += execTimeUsec;
        currentWatchInfo->fetchCount += 1;
        currentWatchInfo->lastQueriedUsec = readEnd;
        currentWatchInfo->lastStatus      = NVML_SUCCESS;
    }
}

/*****************************************************************************/
void DcgmCacheManager::ApplyDeferredPrmCounterWatchResultLocked(dcgmcm_update_thread_t &threadCtx,
                                                                dcgm_field_eid_t linkEntityId,
                                                                unsigned short fieldId,
                                                                int64_t value,
                                                                nvmlReturn_t nvmlStatus,
                                                                dcgmReturn_t liveStatus,
                                                                timelib64_t readStart,
                                                                timelib64_t readEnd,
                                                                uint64_t expectedGeneration)
{
    dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(DCGM_FE_LINK, linkEntityId, fieldId, 0);
    if (!watchInfo
        || !DcgmNs::Cache::CanApplyDeferredPrmCounterResult(
            { .isWatched = watchInfo->isWatched != 0, .generation = watchInfo->watchGeneration }, expectedGeneration))
    {
        return;
    }

    CachePrmCounterField(threadCtx, linkEntityId, fieldId, value, readEnd, nullptr, nvmlStatus, liveStatus);
    watchInfo->execTimeUsec += readEnd - readStart;
    watchInfo->fetchCount += 1;
    watchInfo->lastQueriedUsec = readEnd;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ActuallyUpdateAllFields(dcgmcm_update_thread_t &threadCtx,
                                                       timelib64_t *earliestNextUpdate)
{
    dcgmcm_watch_info_p watchInfo = 0;
    timelib64_t now, newNow, age, nextUpdate;
    int anyFieldValues          = 0; /* Have we queued any field values to be fetched from nvml? */
    dcgm_field_meta_p fieldMeta = 0;
    std::vector<DeferredPrmTlvRead> deferredPrmTlvCandidates;
    std::vector<PrmCounterReadKey> deferredPrmCounterCandidates;
    std::vector<NvLinkBandwidthReadRequest> cachedWatchNvLinkBandwidthCandidates;
    std::vector<NvLinkBerReadRequest> cachedWatchNvLinkBerCandidates;
    std::vector<NvLinkStateReadRequest> cachedWatchNvLinkStateCandidates;
    std::vector<NvLinkErrorCounterReadRequest> cachedWatchNvLinkErrorCounterCandidates;
    std::vector<NvLinkErrorCounterReadRequest> cachedWatchNvLinkErrorCounterUnsupportedCandidates;
    bool const nvmlLoaded     = m_nvmlLoaded.load(std::memory_order_acquire);
    bool const skipDriverCall = m_skipDriverCalls.load(std::memory_order_acquire);
    bool const canDeferNvLinkBandwidthReads
        = m_nvLinkBandwidthReader->CanRead(m_driverIsR450OrNewer, nvmlLoaded, skipDriverCall);
    bool const canDeferNvLinkBerReads          = m_nvLinkBerReader->CanRead(nvmlLoaded, skipDriverCall);
    bool const canDeferNvLinkStateReads        = m_nvLinkStateReader->CanRead(nvmlLoaded, skipDriverCall);
    bool const canDeferNvLinkErrorCounterReads = m_nvLinkErrorCounterReader->CanRead(nvmlLoaded, skipDriverCall);

    if (auto const mutexReturn = m_mutex->Poll(); mutexReturn != DCGM_MUTEX_ST_LOCKEDBYME)
    {
        log_error("Entered ActuallyUpdateAllFields() without the lock st {}", (int)mutexReturn);
        return DCGM_ST_GENERIC_ERROR; /* We need the lock in here */
    }

    threadCtx.Clear();

    *earliestNextUpdate = 0;
    now                 = timelib_usecSince1970();

    size_t const watchCount = m_entityWatchHashTable ? m_entityWatchHashTable->size : 0;
    size_t const cachedWatchNvLinkCandidateCapacity
        = watchCount <= std::numeric_limits<size_t>::max() / 2 ? std::max<size_t>(watchCount * 2, 1) : watchCount;
    size_t cachedWatchNvLinkCandidateOverflowCount = 0;
    dcgm_mutex_unlock(m_mutex);
    deferredPrmTlvCandidates.reserve(watchCount);
    deferredPrmCounterCandidates.reserve(watchCount);
    cachedWatchNvLinkBandwidthCandidates.reserve(cachedWatchNvLinkCandidateCapacity);
    cachedWatchNvLinkBerCandidates.reserve(cachedWatchNvLinkCandidateCapacity);
    cachedWatchNvLinkStateCandidates.reserve(cachedWatchNvLinkCandidateCapacity);
    cachedWatchNvLinkErrorCounterCandidates.reserve(cachedWatchNvLinkCandidateCapacity);
    cachedWatchNvLinkErrorCounterUnsupportedCandidates.reserve(cachedWatchNvLinkCandidateCapacity);
    dcgm_mutex_lock(m_mutex);

    auto failCachedWatchNvLinkCandidateUpdate = [&]() {
        watchInfo->lastStatus = NVML_ERROR_UNKNOWN;
        InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, NVML_ERROR_UNKNOWN, watchInfo->maxAgeUsec);
        ++cachedWatchNvLinkCandidateOverflowCount;
    };
    auto queueCachedWatchNvLinkCandidate = [&](auto &candidates, auto const &candidate) {
        if (candidates.size() >= candidates.capacity())
        {
            failCachedWatchNvLinkCandidateUpdate();
            return;
        }
        candidates.push_back(candidate);
    };

    /* Walk the hash table of watch objects, looking for any that have expired */
    for (void *hashIter = hashtable_iter(m_entityWatchHashTable); hashIter;
         hashIter       = hashtable_iter_next(m_entityWatchHashTable, hashIter))
    {
        watchInfo = (dcgmcm_watch_info_p)hashtable_iter_value(hashIter);
        if (watchInfo == nullptr)
        {
            continue;
        }

        if (!watchInfo->isWatched)
        {
            continue; /* Not watched */
        }

        /* Some fields or entities are pushed by modules. Don't handle those fields here
           Examples are prof fields for non-GPM GPUs and any NvSwitch fields */
        if (watchInfo->pushedByModule)
        {
            continue;
        }

        /* Last sample time old enough to take another? */
        age = now - watchInfo->lastQueriedUsec;
        if (age < watchInfo->monitorIntervalUsec)
        {
            nextUpdate = watchInfo->lastQueriedUsec + watchInfo->monitorIntervalUsec;
            if (!(*earliestNextUpdate) || nextUpdate < (*earliestNextUpdate))
            {
                *earliestNextUpdate = nextUpdate;
            }
            continue; /* Not old enough to update */
        }

        fieldMeta = DcgmFieldGetById(watchInfo->watchKey.fieldId);
        if (!fieldMeta)
        {
            log_error("Unexpected null fieldMeta for field {}", watchInfo->watchKey.fieldId);
            continue;
        }

        log_debug("Preparing to update watchInfo {}, eg {}, eid {}, fieldId {}",
                  (void *)watchInfo,
                  watchInfo->watchKey.entityGroupId,
                  watchInfo->watchKey.entityId,
                  watchInfo->watchKey.fieldId);

        if (watchInfo->practicalEntityGroupId == DCGM_FE_GPU)
        {
            /*
             * Don't cache GPU fields if the GPU is not available. Lost/Detached GPUs have blank
             * field values inserted later.
             */
            DcgmEntityStatus_t gpuStatus = GetGpuStatus(watchInfo->practicalEntityId);
            if (gpuStatus != DcgmEntityStatusOk && gpuStatus != DcgmEntityStatusLost
                && gpuStatus != DcgmEntityStatusDetached)
            {
                log_debug("Skipping gpuId {} in status {}", watchInfo->practicalEntityId, gpuStatus);
                continue;
            }
        }

        /* Base when we sync again on before the driver call so we don't continuously
         * get behind by how long the driver call took
         */
        nextUpdate = now + watchInfo->monitorIntervalUsec;
        if (!(*earliestNextUpdate) || nextUpdate < (*earliestNextUpdate))
        {
            *earliestNextUpdate = nextUpdate;
        }

        /* Set key information before we call child functions */
        threadCtx.entityKey.entityGroupId = watchInfo->practicalEntityGroupId;
        threadCtx.entityKey.entityId      = watchInfo->practicalEntityId;
        threadCtx.entityKey.fieldId       = watchInfo->watchKey.fieldId;
        threadCtx.watchInfo               = watchInfo;

        if (watchInfo->practicalEntityGroupId == DCGM_FE_LINK)
        {
            dcgm_link_t const link { .raw = watchInfo->watchKey.entityId };
            dcgmChipArchitecture_t arch = DCGM_CHIP_ARCH_UNKNOWN;
            if (link.parsed.type == DCGM_FE_GPU && GetIsValidEntityId(DCGM_FE_GPU, link.parsed.gpuId))
            {
                arch = m_gpus[link.parsed.gpuId].arch;
            }

            auto cachedWatchNvLinkErrorCounterRead
                = TryGetNvLinkCachedWatchErrorCounterRead(*watchInfo, fieldMeta->fieldId, arch);
            if (cachedWatchNvLinkErrorCounterRead)
            {
                if (m_nvLinkErrorCounterFieldValuesUnsupported)
                {
                    queueCachedWatchNvLinkCandidate(cachedWatchNvLinkErrorCounterUnsupportedCandidates,
                                                    *cachedWatchNvLinkErrorCounterRead);
                    continue;
                }
                else if (canDeferNvLinkErrorCounterReads)
                {
                    queueCachedWatchNvLinkCandidate(cachedWatchNvLinkErrorCounterCandidates,
                                                    *cachedWatchNvLinkErrorCounterRead);
                    continue;
                }
            }
        }

        if (canDeferNvLinkStateReads)
        {
            auto cachedWatchNvLinkStateRead = TryGetNvLinkCachedWatchStateRead(*watchInfo, fieldMeta->fieldId);
            if (cachedWatchNvLinkStateRead && GetIsValidEntityId(DCGM_FE_GPU, cachedWatchNvLinkStateRead->key.gpuId))
            {
                queueCachedWatchNvLinkCandidate(cachedWatchNvLinkStateCandidates, *cachedWatchNvLinkStateRead);
                continue;
            }
        }

        if (canDeferNvLinkBandwidthReads)
        {
            auto cachedWatchNvLinkBandwidthRead
                = TryGetNvLinkCachedWatchBandwidthRead(*watchInfo, fieldMeta->fieldId, now);
            if (cachedWatchNvLinkBandwidthRead
                && GetIsValidEntityId(DCGM_FE_GPU, cachedWatchNvLinkBandwidthRead->key.gpuId))
            {
                queueCachedWatchNvLinkCandidate(cachedWatchNvLinkBandwidthCandidates, *cachedWatchNvLinkBandwidthRead);
                continue;
            }
        }

        if (canDeferNvLinkBerReads && watchInfo->practicalEntityGroupId == DCGM_FE_GPU
            && GetGpuStatus(watchInfo->practicalEntityId) == DcgmEntityStatusOk)
        {
            bool const isNvLink5OrNewer = m_gpus[watchInfo->practicalEntityId].arch >= DCGM_CHIP_ARCH_BLACKWELL;
            auto cachedWatchNvLinkBerRead
                = TryGetNvLinkCachedWatchBerRead(*watchInfo, fieldMeta->fieldId, isNvLink5OrNewer);
            if (cachedWatchNvLinkBerRead && GetIsValidEntityId(DCGM_FE_GPU, cachedWatchNvLinkBerRead->key.gpuId))
            {
                queueCachedWatchNvLinkCandidate(cachedWatchNvLinkBerCandidates, *cachedWatchNvLinkBerRead);
                continue;
            }
        }

        if (watchInfo->practicalEntityGroupId == DCGM_FE_LINK)
        {
            auto deferredCounterRead = TryGetDeferredPrmCounterRead(watchInfo->watchKey.entityId, fieldMeta->fieldId);
            if (deferredCounterRead)
            {
                if (deferredPrmCounterCandidates.size() < deferredPrmCounterCandidates.capacity())
                {
                    deferredPrmCounterCandidates.push_back(*deferredCounterRead);
                    continue;
                }
            }

            if (GetPrmCounterId(fieldMeta->fieldId))
            {
                CacheUnsupportedNvLinkPrmPort(threadCtx, watchInfo->watchKey.entityId, fieldMeta->fieldId, now);
                continue;
            }

            auto deferredRead = TryGetDeferredPrmTlvRead(watchInfo->watchKey.entityId, fieldMeta->fieldId);
            if (deferredRead)
            {
                if (deferredPrmTlvCandidates.size() < deferredPrmTlvCandidates.capacity())
                {
                    deferredPrmTlvCandidates.push_back(*deferredRead);
                    continue;
                }
            }
        }

        /* Unlock the mutex before the driver call, unless we're just buffering a list of field values */
        bool needRelock = false;
        if ((watchInfo->practicalEntityGroupId != DCGM_FE_GPU || !fieldMeta->nvmlFieldId))
        {
            dcgm_mutex_unlock(m_mutex);
            needRelock = true;
        }
        DcgmNs::Defer deferRelock([needRelock, this]() {
            if (needRelock)
            {
                dcgm_mutex_lock(m_mutex);
            }
        });

        if (watchInfo->practicalEntityGroupId == DCGM_FE_NONE)
            BufferOrCacheLatestGpuValue(threadCtx, fieldMeta);
        else if (watchInfo->practicalEntityGroupId == DCGM_FE_GPU || watchInfo->practicalEntityGroupId == DCGM_FE_GPU_CI
                 || watchInfo->practicalEntityGroupId == DCGM_FE_GPU_I)
        {
            /* Is this a mapped field? Set aside the info for the field and handle it below */
            if (DcgmFieldIsMappedToNvmlField(fieldMeta, m_driverIsR520OrNewer))
            {
                unsigned int gpuId                                                    = watchInfo->practicalEntityId;
                threadCtx.fieldValueFields[gpuId][threadCtx.numFieldValues[gpuId]]    = fieldMeta;
                threadCtx.fieldValueWatchInfo[gpuId][threadCtx.numFieldValues[gpuId]] = watchInfo;
                threadCtx.numFieldValues[gpuId]++;
                anyFieldValues = 1;
                continue;
            }

            BufferOrCacheLatestGpuValue(threadCtx, fieldMeta);
        }
        else if (watchInfo->practicalEntityGroupId == DCGM_FE_LINK)
        {
            dcgmReturn_t ret = ReadAndCacheNvLinkFields(threadCtx, fieldMeta);
            if (ret != DCGM_ST_OK)
            {
                log_error("ReadAndCacheNvLinkFields failed for fieldId {} with error {}", fieldMeta->fieldId, ret);
            }
        }
        else if (watchInfo->practicalEntityGroupId == DCGM_FE_VGPU)
        {
            if (m_skipDriverCalls)
            {
                InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, NVML_ERROR_UNKNOWN, watchInfo->maxAgeUsec);
                log_error(
                    "Cannot retrieve value for fieldId {} due to detected XID error in /dev/kmsg; inserting blank value instead.",
                    fieldMeta->fieldId);
            }
            else
            {
                auto foundSafeVgpuInstance = GetSafeVgpuInstance(watchInfo->practicalEntityId);
                if (!foundSafeVgpuInstance)
                {
                    log_error("Received internal error trying to GetSafeVgpuInstance for vgpuId {}",
                              watchInfo->practicalEntityId);
                    InsertBlankValue(threadCtx, fieldMeta->fieldType, watchInfo->maxAgeUsec);
                    continue;
                }
                BufferOrCacheLatestVgpuValue(*this, threadCtx, *m_nvmlDriver, *foundSafeVgpuInstance, fieldMeta);
            }
        }
        else
        {
            log_debug("Unhandled entityGroupId {}", watchInfo->practicalEntityGroupId);
        }

        /* Resync clock after a value fetch since a driver call may take a while */
        newNow = timelib_usecSince1970();

        // accumulate the time spent retrieving this field
        watchInfo->execTimeUsec += newNow - now;
        watchInfo->fetchCount += 1;
        now = newNow;
    }

    dcgm_mutex_unlock(m_mutex);

    if (cachedWatchNvLinkCandidateOverflowCount > 0)
    {
        log_warning("Skipped {} cached-watch NVLink updates because deferred candidate capacity was exhausted.",
                    cachedWatchNvLinkCandidateOverflowCount);
    }

    auto applyNvLinkErrorCounterUnsupported
        = [&](std::span<NvLinkErrorCounterReadRequest const> requests, timelib64_t readEnd, timelib64_t execTimeUsec) {
              dcgm_mutex_lock(m_mutex);
              for (auto const &request : requests)
              {
                  dcgmcm_watch_info_p currentWatchInfo
                      = GetEntityWatchInfo(request.entityGroupId, request.entityId, request.fieldId, 0);
                  if (!currentWatchInfo
                      || !CanApplyNvLinkCachedWatchResult({ .isWatched  = currentWatchInfo->isWatched != 0,
                                                            .generation = currentWatchInfo->watchGeneration },
                                                          request.watchGeneration))
                  {
                      continue;
                  }

                  currentWatchInfo->execTimeUsec += execTimeUsec;
                  currentWatchInfo->fetchCount += 1;
                  currentWatchInfo->lastStatus = NVML_ERROR_NOT_SUPPORTED;

                  timelib64_t expireTime = 0;
                  if (request.maxAgeUsec)
                  {
                      expireTime = readEnd - request.maxAgeUsec;
                  }

                  dcgmcm_update_thread_t errorCounterThreadCtx;
                  errorCounterThreadCtx.fvBuffer                = threadCtx.fvBuffer;
                  errorCounterThreadCtx.entityKey.entityGroupId = request.entityGroupId;
                  errorCounterThreadCtx.entityKey.entityId      = request.entityId;
                  errorCounterThreadCtx.entityKey.fieldId       = request.fieldId;
                  errorCounterThreadCtx.watchInfo               = currentWatchInfo;

                  AppendEntityInt64(
                      errorCounterThreadCtx, NvmlErrorToInt64Value(NVML_ERROR_NOT_SUPPORTED), 0, readEnd, expireTime);
                  threadCtx.affectedSubscribers |= errorCounterThreadCtx.affectedSubscribers;
              }
              now = readEnd;
              dcgm_mutex_unlock(m_mutex);
          };

    if (!cachedWatchNvLinkErrorCounterUnsupportedCandidates.empty())
    {
        timelib64_t const readEnd = timelib_usecSince1970();
        applyNvLinkErrorCounterUnsupported(cachedWatchNvLinkErrorCounterUnsupportedCandidates, readEnd, 0);
    }

    auto [cachedWatchNvLinkErrorCounterReadSpecsByGpu, cachedWatchNvLinkErrorCounterRequests]
        = GroupNvLinkErrorCounterReads(cachedWatchNvLinkErrorCounterCandidates);

    for (auto const &[gpuId, readSpecs] : cachedWatchNvLinkErrorCounterReadSpecsByGpu)
    {
        timelib64_t const readStart = timelib_usecSince1970();
        std::map<DcgmNvLinkErrorCounterReadKey, DcgmNvLinkErrorCounterRawResult> results;
        std::vector<NvLinkErrorCounterCachedWatchLog> cachedWatchLogs;
        cachedWatchLogs.reserve(readSpecs.size());

        if (auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId); safeNvmlDeviceResult)
        {
            results = m_nvLinkErrorCounterReader->ReadBatch(*m_nvmlDriver, *safeNvmlDeviceResult, readSpecs);
        }
        else
        {
            for (auto const &readSpec : readSpecs)
            {
                results[readSpec.key].hasDeviceHandle = false;
            }
        }

        timelib64_t const readEnd = timelib_usecSince1970();
        dcgm_mutex_lock(m_mutex);

        bool sawTopLevelUnsupported = false;

        for (auto const &readSpec : readSpecs)
        {
            auto const requestsIter = cachedWatchNvLinkErrorCounterRequests.find(readSpec.key);
            if (requestsIter == cachedWatchNvLinkErrorCounterRequests.end())
            {
                continue;
            }

            auto resultIter = results.find(readSpec.key);
            DcgmNvLinkErrorCounterRawResult result;
            if (resultIter != results.end())
            {
                result = resultIter->second;
            }

            for (auto const &request : requestsIter->second)
            {
                dcgmcm_watch_info_p currentWatchInfo
                    = GetEntityWatchInfo(request.entityGroupId, request.entityId, request.fieldId, 0);
                if (!currentWatchInfo
                    || !CanApplyNvLinkCachedWatchResult({ .isWatched  = currentWatchInfo->isWatched != 0,
                                                          .generation = currentWatchInfo->watchGeneration },
                                                        request.watchGeneration))
                {
                    continue;
                }

                currentWatchInfo->execTimeUsec += readEnd - readStart;
                currentWatchInfo->fetchCount += 1;

                timelib64_t expireTime = 0;
                if (request.maxAgeUsec)
                {
                    expireTime = readEnd - request.maxAgeUsec;
                }

                dcgmcm_update_thread_t errorCounterThreadCtx;
                errorCounterThreadCtx.fvBuffer                = threadCtx.fvBuffer;
                errorCounterThreadCtx.entityKey.entityGroupId = request.entityGroupId;
                errorCounterThreadCtx.entityKey.entityId      = request.entityId;
                errorCounterThreadCtx.entityKey.fieldId       = request.fieldId;
                errorCounterThreadCtx.watchInfo               = currentWatchInfo;

                if (result.hasDeviceHandle && result.nvmlReturn != NVML_SUCCESS)
                {
                    cachedWatchLogs.push_back({ .nvmlReturn  = result.nvmlReturn,
                                                .fieldReturn = NVML_SUCCESS,
                                                .scopeId     = readSpec.key.scopeId,
                                                .nvmlFieldId = readSpec.key.nvmlFieldId });
                }
                else if (result.hasDeviceHandle && result.value.nvmlReturn != NVML_SUCCESS)
                {
                    cachedWatchLogs.push_back({ .nvmlReturn  = result.nvmlReturn,
                                                .fieldReturn = result.value.nvmlReturn,
                                                .scopeId     = readSpec.key.scopeId,
                                                .nvmlFieldId = readSpec.key.nvmlFieldId });
                }

                auto const intent = TranslateNvLinkErrorCounterResult(result, readEnd);
                if (intent.shouldSetLastStatus)
                {
                    currentWatchInfo->lastStatus = intent.lastStatus;
                }
                if (intent.sawTopLevelUnsupported)
                {
                    sawTopLevelUnsupported = true;
                }
                AppendEntityInt64(
                    errorCounterThreadCtx, intent.value, intent.rawValue, intent.timestampUsec, expireTime);
                threadCtx.affectedSubscribers |= errorCounterThreadCtx.affectedSubscribers;
            }
        }

        if (sawTopLevelUnsupported)
        {
            m_nvLinkErrorCounterFieldValuesUnsupported = true;
        }

        now = readEnd;
        dcgm_mutex_unlock(m_mutex);

        for (auto const &cachedWatchLog : cachedWatchLogs)
        {
            if (cachedWatchLog.nvmlReturn != NVML_SUCCESS)
            {
                if (IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.nvmlReturn))
                {
                    log_debug(
                        "nvmlDeviceGetFieldValues failed for cached-watch NVLink error counter field {} scope {} : {}",
                        cachedWatchLog.nvmlFieldId,
                        cachedWatchLog.scopeId,
                        cachedWatchLog.nvmlReturn);
                }
                else
                {
                    log_error(
                        "nvmlDeviceGetFieldValues failed for cached-watch NVLink error counter field {} scope {} : {}",
                        cachedWatchLog.nvmlFieldId,
                        cachedWatchLog.scopeId,
                        cachedWatchLog.nvmlReturn);
                }
            }
            else
            {
                if (IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.fieldReturn))
                {
                    log_debug("NVML field return error for cached-watch NVLink error counter field {} scope {} : {}",
                              cachedWatchLog.nvmlFieldId,
                              cachedWatchLog.scopeId,
                              cachedWatchLog.fieldReturn);
                }
                else
                {
                    log_error("NVML field return error for cached-watch NVLink error counter field {} scope {} : {}",
                              cachedWatchLog.nvmlFieldId,
                              cachedWatchLog.scopeId,
                              cachedWatchLog.fieldReturn);
                }
            }
        }
    }

    auto [cachedWatchNvLinkBandwidthReadSpecsByGpu, cachedWatchNvLinkBandwidthRequests]
        = GroupNvLinkBandwidthReads(cachedWatchNvLinkBandwidthCandidates);

    for (auto const &[gpuId, readSpecs] : cachedWatchNvLinkBandwidthReadSpecsByGpu)
    {
        timelib64_t const readStart = timelib_usecSince1970();
        std::map<DcgmNvLinkBandwidthReadKey, DcgmNvLinkBandwidthRawResult> results;
        std::vector<NvLinkBandwidthCachedWatchLog> cachedWatchLogs;
        cachedWatchLogs.reserve(cachedWatchNvLinkBandwidthCandidates.size() * 2);

        if (auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId); safeNvmlDeviceResult)
        {
            results = m_nvLinkBandwidthReader->ReadBatch(*m_nvmlDriver, *safeNvmlDeviceResult, readSpecs);
        }
        else
        {
            for (auto const &readSpec : readSpecs)
            {
                results[readSpec.key].hasDeviceHandle = false;
            }
        }

        timelib64_t const readEnd = timelib_usecSince1970();
        dcgm_mutex_lock(m_mutex);

        for (auto const &readSpec : readSpecs)
        {
            auto const requestsIter = cachedWatchNvLinkBandwidthRequests.find(readSpec.key);
            if (requestsIter == cachedWatchNvLinkBandwidthRequests.end())
            {
                continue;
            }

            auto resultIter = results.find(readSpec.key);
            DcgmNvLinkBandwidthRawResult result;
            if (resultIter != results.end())
            {
                result = resultIter->second;
            }

            for (auto const &request : requestsIter->second)
            {
                dcgmcm_watch_info_p currentWatchInfo
                    = GetEntityWatchInfo(request.entityGroupId, request.entityId, request.fieldId, 0);
                if (!currentWatchInfo
                    || !CanApplyNvLinkCachedWatchResult({ .isWatched  = currentWatchInfo->isWatched != 0,
                                                          .generation = currentWatchInfo->watchGeneration },
                                                        request.watchGeneration))
                {
                    continue;
                }

                currentWatchInfo->execTimeUsec += readEnd - readStart;
                currentWatchInfo->fetchCount += 1;
                if (request.updateLastQueriedUsec)
                {
                    currentWatchInfo->lastQueriedUsec = request.lastQueriedUsec ? request.lastQueriedUsec : readEnd;
                }

                timelib64_t expireTime = 0;
                if (request.maxAgeUsec)
                {
                    expireTime = readEnd - request.maxAgeUsec;
                }

                dcgmcm_update_thread_t bandwidthThreadCtx;
                bandwidthThreadCtx.fvBuffer                = threadCtx.fvBuffer;
                bandwidthThreadCtx.entityKey.entityGroupId = request.entityGroupId;
                bandwidthThreadCtx.entityKey.entityId      = request.entityId;
                bandwidthThreadCtx.entityKey.fieldId       = request.fieldId;
                bandwidthThreadCtx.watchInfo               = currentWatchInfo;

                std::optional<NvLinkBandwidthPreviousSample> previousSample;
                timeseries_entry_p prevValue = nullptr;
                timeseries_cursor_t cursor   = {};
                if (currentWatchInfo->timeSeries)
                {
                    prevValue = timeseries_last(currentWatchInfo->timeSeries, &cursor);
                    if (prevValue)
                    {
                        previousSample = { .rawValue = prevValue->val2.i64, .timestampUsec = prevValue->usecSince1970 };
                    }
                }

                auto const intent = TranslateNvLinkBandwidthResult(
                    result, request.direction, previousSample, readEnd, request.fieldId);
                if (intent.shouldSetLastStatus)
                {
                    currentWatchInfo->lastStatus = intent.lastStatus;
                }
                if (intent.logReason != NvLinkBandwidthLogReason::None)
                {
                    cachedWatchLogs.push_back({ .type        = intent.logReason,
                                                .nvmlReturn  = intent.logNvmlReturn,
                                                .nvmlFieldId = intent.logNvmlFieldId });
                }
                if (intent.shouldAppend)
                {
                    AppendEntityInt64(
                        bandwidthThreadCtx, intent.value, intent.rawValue, intent.timestampUsec, expireTime);
                    threadCtx.affectedSubscribers |= bandwidthThreadCtx.affectedSubscribers;
                }
            }
        }

        now = readEnd;
        dcgm_mutex_unlock(m_mutex);

        for (auto const &cachedWatchLog : cachedWatchLogs)
        {
            switch (cachedWatchLog.type)
            {
                case NvLinkBandwidthLogReason::None:
                    break;
                case NvLinkBandwidthLogReason::TopLevelError:
                    if (IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.nvmlReturn))
                    {
                        log_debug("Got nvmlSt {} from nvmlDeviceGetFieldValues", cachedWatchLog.nvmlReturn);
                    }
                    else
                    {
                        log_error("Got nvmlSt {} from nvmlDeviceGetFieldValues", cachedWatchLog.nvmlReturn);
                    }
                    break;
                case NvLinkBandwidthLogReason::FieldError:
                    if (IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.nvmlReturn))
                    {
                        log_debug("Got nvmlSt {} for field {} from nvmlDeviceGetFieldValues",
                                  cachedWatchLog.nvmlReturn,
                                  cachedWatchLog.nvmlFieldId);
                    }
                    else
                    {
                        log_error("Got nvmlSt {} for field {} from nvmlDeviceGetFieldValues",
                                  cachedWatchLog.nvmlReturn,
                                  cachedWatchLog.nvmlFieldId);
                    }
                    break;
                case NvLinkBandwidthLogReason::ZeroTimeDiff:
                    log_debug("Avoided division by zero in Nvlink bandwidth counters");
                    break;
            }
        }
    }

    auto [cachedWatchNvLinkStateReadSpecsByGpu, cachedWatchNvLinkStateRequests]
        = GroupNvLinkStateReads(cachedWatchNvLinkStateCandidates);

    for (auto const &[gpuId, readSpecs] : cachedWatchNvLinkStateReadSpecsByGpu)
    {
        timelib64_t const readStart = timelib_usecSince1970();
        std::map<DcgmNvLinkStateReadKey, DcgmNvLinkStateRawResult> results;
        std::vector<NvLinkStateCachedWatchLog> cachedWatchLogs;
        cachedWatchLogs.reserve(readSpecs.size());

        if (auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId); safeNvmlDeviceResult)
        {
            results = m_nvLinkStateReader->ReadBatch(*m_nvmlDriver, *safeNvmlDeviceResult, readSpecs);
        }
        else
        {
            for (auto const &readSpec : readSpecs)
            {
                results[readSpec.key].hasDeviceHandle = false;
            }
        }

        timelib64_t const readEnd = timelib_usecSince1970();
        dcgm_mutex_lock(m_mutex);

        for (auto const &readSpec : readSpecs)
        {
            auto const requestsIter = cachedWatchNvLinkStateRequests.find(readSpec.key);
            if (requestsIter == cachedWatchNvLinkStateRequests.end())
            {
                continue;
            }

            auto resultIter = results.find(readSpec.key);
            DcgmNvLinkStateRawResult result;
            if (resultIter != results.end())
            {
                result = resultIter->second;
            }

            for (auto const &request : requestsIter->second)
            {
                dcgmcm_watch_info_p currentWatchInfo
                    = GetEntityWatchInfo(request.entityGroupId, request.entityId, request.fieldId, 0);
                if (!currentWatchInfo
                    || !CanApplyNvLinkCachedWatchResult({ .isWatched  = currentWatchInfo->isWatched != 0,
                                                          .generation = currentWatchInfo->watchGeneration },
                                                        request.watchGeneration))
                {
                    continue;
                }

                currentWatchInfo->execTimeUsec += readEnd - readStart;
                currentWatchInfo->fetchCount += 1;

                dcgmcm_update_thread_t stateThreadCtx;
                stateThreadCtx.fvBuffer                = threadCtx.fvBuffer;
                stateThreadCtx.entityKey.entityGroupId = request.entityGroupId;
                stateThreadCtx.entityKey.entityId      = request.entityId;
                stateThreadCtx.entityKey.fieldId       = request.fieldId;
                stateThreadCtx.watchInfo               = currentWatchInfo;

                if (result.hasDeviceHandle && result.nvmlReturn != NVML_SUCCESS)
                {
                    cachedWatchLogs.push_back({ .nvmlReturn = result.nvmlReturn, .scopeId = readSpec.key.scopeId });
                }
                else if (result.hasDeviceHandle && result.state.nvmlReturn != NVML_SUCCESS)
                {
                    cachedWatchLogs.push_back({ .nvmlReturn  = result.nvmlReturn,
                                                .fieldReturn = result.state.nvmlReturn,
                                                .scopeId     = readSpec.key.scopeId });
                }

                auto const intent = TranslateNvLinkStateResult(result, readStart);
                AppendEntityInt64(stateThreadCtx, intent.value, intent.rawValue, intent.timestampUsec, 0);
                threadCtx.affectedSubscribers |= stateThreadCtx.affectedSubscribers;
            }
        }

        now = readEnd;
        dcgm_mutex_unlock(m_mutex);

        for (auto const &cachedWatchLog : cachedWatchLogs)
        {
            if (cachedWatchLog.nvmlReturn != NVML_SUCCESS)
            {
                if (IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.nvmlReturn))
                {
                    log_debug("nvmlDeviceGetFieldValues failed for cached-watch NVLink state scope {} : {}",
                              cachedWatchLog.scopeId,
                              cachedWatchLog.nvmlReturn);
                }
                else
                {
                    log_error("nvmlDeviceGetFieldValues failed for cached-watch NVLink state scope {} : {}",
                              cachedWatchLog.scopeId,
                              cachedWatchLog.nvmlReturn);
                }
            }
            else
            {
                if (IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.fieldReturn))
                {
                    log_debug("NVML field return error for cached-watch NVLink state scope {} : {}",
                              cachedWatchLog.scopeId,
                              cachedWatchLog.fieldReturn);
                }
                else
                {
                    log_error("NVML field return error for cached-watch NVLink state scope {} : {}",
                              cachedWatchLog.scopeId,
                              cachedWatchLog.fieldReturn);
                }
            }
        }
    }

    auto [cachedWatchNvLinkBerFieldMasks, cachedWatchNvLinkBerIsNvLink5OrNewer, cachedWatchNvLinkBerRequests]
        = GroupNvLinkBerReads(cachedWatchNvLinkBerCandidates);

    for (auto const &[key, requests] : cachedWatchNvLinkBerRequests)
    {
        timelib64_t const readStart = timelib_usecSince1970();
        DcgmNvLinkBerRawResult result;
        std::vector<NvLinkBerCachedWatchLog> cachedWatchLogs;
        cachedWatchLogs.reserve(requests.size());

        if (auto safeNvmlDeviceResult = GetSafeNvmlHandle(key.gpuId); safeNvmlDeviceResult)
        {
            result = m_nvLinkBerReader->Read(*m_nvmlDriver,
                                             *safeNvmlDeviceResult,
                                             key,
                                             cachedWatchNvLinkBerIsNvLink5OrNewer[key],
                                             cachedWatchNvLinkBerFieldMasks[key]);
        }
        else
        {
            result.hasDeviceHandle = false;
        }

        timelib64_t const readEnd = timelib_usecSince1970();
        dcgm_mutex_lock(m_mutex);

        for (auto const &request : requests)
        {
            dcgmcm_watch_info_p currentWatchInfo
                = GetEntityWatchInfo(request.entityGroupId, request.entityId, request.fieldId, 0);
            if (!currentWatchInfo
                || !CanApplyNvLinkCachedWatchResult(
                    { .isWatched = currentWatchInfo->isWatched != 0, .generation = currentWatchInfo->watchGeneration },
                    request.watchGeneration))
            {
                continue;
            }

            currentWatchInfo->execTimeUsec += readEnd - readStart;
            currentWatchInfo->fetchCount += 1;
            currentWatchInfo->lastQueriedUsec = readEnd;

            timelib64_t expireTime = 0;
            if (request.maxAgeUsec)
            {
                expireTime = readEnd - request.maxAgeUsec;
            }

            dcgmcm_update_thread_t berThreadCtx;
            berThreadCtx.fvBuffer                = threadCtx.fvBuffer;
            berThreadCtx.entityKey.entityGroupId = request.entityGroupId;
            berThreadCtx.entityKey.entityId      = request.entityId;
            berThreadCtx.entityKey.fieldId       = request.fieldId;
            berThreadCtx.watchInfo               = currentWatchInfo;

            auto const intent = TranslateNvLinkBerResult(result, request.fieldId, readEnd);
            if (intent.shouldSetLastStatus)
            {
                currentWatchInfo->lastStatus = intent.lastStatus;
            }
            switch (intent.logReason)
            {
                case NvLinkBerLogReason::None:
                    break;
                case NvLinkBerLogReason::TopLevelError:
                    cachedWatchLogs.push_back({ .nvmlReturn  = intent.logNvmlReturn,
                                                .fieldReturn = NVML_SUCCESS,
                                                .nvmlFieldId = intent.logNvmlFieldId });
                    break;
                case NvLinkBerLogReason::FieldError:
                    cachedWatchLogs.push_back({ .nvmlReturn  = intent.logNvmlReturn,
                                                .fieldReturn = intent.logFieldReturn,
                                                .nvmlFieldId = intent.logNvmlFieldId });
                    break;
            }
            if (intent.shouldAppend)
            {
                AppendEntityDouble(berThreadCtx, intent.value, intent.rawValue, intent.timestampUsec, expireTime);
                threadCtx.affectedSubscribers |= berThreadCtx.affectedSubscribers;
            }
        }

        now = readEnd;
        dcgm_mutex_unlock(m_mutex);

        for (auto const &cachedWatchLog : cachedWatchLogs)
        {
            if (IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.nvmlReturn)
                || IsExpectedNvLinkCachedWatchFieldValueError(cachedWatchLog.fieldReturn))
            {
                log_debug("Got nvmlSt {}, nvmlRet {} from nvmlDeviceGetFieldValues for nvml fieldId {}",
                          cachedWatchLog.nvmlReturn,
                          cachedWatchLog.fieldReturn,
                          cachedWatchLog.nvmlFieldId);
            }
            else
            {
                log_error("Got nvmlSt {}, nvmlRet {} from nvmlDeviceGetFieldValues for nvml fieldId {}",
                          cachedWatchLog.nvmlReturn,
                          cachedWatchLog.fieldReturn,
                          cachedWatchLog.nvmlFieldId);
            }
        }
    }

    std::map<PrmTlvReadKey, DeferredPrmTlvRead> deferredPrmTlvReads;
    for (auto const &candidate : deferredPrmTlvCandidates)
    {
        deferredPrmTlvReads.emplace(candidate.key, candidate);
    }

    std::set<PrmCounterReadKey> deferredPrmCounterReads;
    for (auto const &candidate : deferredPrmCounterCandidates)
    {
        deferredPrmCounterReads.emplace(candidate);
    }
    std::vector<std::pair<PrmCounterReadKey, uint64_t>> deferredPrmCounterSnapshots;
    deferredPrmCounterSnapshots.reserve(deferredPrmCounterReads.size());
    dcgm_mutex_lock(m_mutex);

    for (auto const &[key, deferredRead] : deferredPrmTlvReads)
    {
        std::array<DeferredWatchGenerationSnapshot, MaxPrmTlvCoveredFields> snapshots {};
        size_t snapshotCount = 0;
        ForEachPrmTlvCoveredFieldId(deferredRead.fieldId, [&](unsigned short fieldId) {
            if (snapshotCount >= snapshots.size())
            {
                return;
            }
            dcgmcm_watch_info_p currentWatchInfo = GetEntityWatchInfo(DCGM_FE_LINK, key.linkEntityId, fieldId, 0);
            if (currentWatchInfo && currentWatchInfo->isWatched)
            {
                snapshots[snapshotCount++] = { fieldId, currentWatchInfo->watchGeneration };
            }
        });

        if (snapshotCount == 0)
        {
            continue;
        }

        dcgm_mutex_unlock(m_mutex);

        dcgmcm_update_thread_t prmThreadCtx;
        timelib64_t readStart       = 0;
        timelib64_t readEnd         = 0;
        nvmlReturn_t readNvmlReturn = NVML_SUCCESS;
        dcgmReturn_t const ret      = ReadDeferredPrmTlv(key.linkEntityId,
                                                         deferredRead.fieldId,
                                                         threadCtx.fvBuffer,
                                                         std::span(snapshots).first(snapshotCount),
                                                         prmThreadCtx,
                                                         readStart,
                                                         readEnd,
                                                         readNvmlReturn);

        dcgm_mutex_lock(m_mutex);

        threadCtx.affectedSubscribers |= prmThreadCtx.affectedSubscribers;

        if (ret != DCGM_ST_OK)
        {
            timelib64_t const execTimeUsec = readEnd - readStart;
            ApplyDeferredPrmTlvErrorLocked(key.linkEntityId,
                                           std::span(snapshots).first(snapshotCount),
                                           threadCtx,
                                           readEnd,
                                           execTimeUsec,
                                           readNvmlReturn);

            now = readEnd;
            dcgm_mutex_unlock(m_mutex);
            log_error("ReadAndCacheNvLinkPrm failed for fieldId {} with error {}", deferredRead.fieldId, ret);
            dcgm_mutex_lock(m_mutex);
            continue;
        }

        timelib64_t const execTimeUsec = readEnd - readStart;
        ApplyDeferredPrmTlvAccountingLocked(
            key.linkEntityId, std::span(snapshots).first(snapshotCount), readEnd, execTimeUsec);

        now = readEnd;
    }

    for (auto const &key : deferredPrmCounterReads)
    {
        dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(DCGM_FE_LINK, key.linkEntityId, key.fieldId, 0);
        if (!watchInfo || !watchInfo->isWatched)
        {
            continue;
        }

        deferredPrmCounterSnapshots.emplace_back(key, watchInfo->watchGeneration);
    }

    dcgm_mutex_unlock(m_mutex);
    std::map<unsigned int, std::vector<PrmCounterReadKey>> deferredPrmCounterReadsByGpu;
    std::map<PrmCounterReadKey, uint64_t> deferredPrmCounterWatchGenerations;
    for (auto const &[key, watchGeneration] : deferredPrmCounterSnapshots)
    {
        deferredPrmCounterWatchGenerations.emplace(key, watchGeneration);
    }
    for (auto const &[key, watchGeneration] : deferredPrmCounterSnapshots)
    {
        // Dual-publish siblings share one NVML counter; request only one when both remain in the snapshot.
        if (ShouldOmitDualPublishSiblingFromBatch(deferredPrmCounterWatchGenerations, key))
        {
            continue;
        }

        dcgm_link_t link { .raw = key.linkEntityId };
        deferredPrmCounterReadsByGpu[link.parsed.gpuId].push_back(key);
    }

    for (auto const &[gpuId, requests] : deferredPrmCounterReadsByGpu)
    {
        timelib64_t const readStart = timelib_usecSince1970();
        std::map<PrmCounterReadKey, PrmCounterReadResult> results;

        if (auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId); safeNvmlDeviceResult)
        {
            results = ReadNvLinkPrmCounterBatch(*m_nvmlDriver, gpuId, *safeNvmlDeviceResult, requests);
        }
        else
        {
            log_warning("Failed to get NVML handle for deferred PRM counter batch on GPU {}: {}",
                        gpuId,
                        safeNvmlDeviceResult.error());
            for (auto const &request : requests)
            {
                results.emplace(request,
                                PrmCounterReadResult { .value      = NvmlErrorToInt64Value(NVML_ERROR_UNKNOWN),
                                                       .nvmlStatus = NVML_ERROR_UNKNOWN,
                                                       .liveStatus = safeNvmlDeviceResult.error() });
            }
        }

        timelib64_t const readEnd = timelib_usecSince1970();
        dcgm_mutex_lock(m_mutex);

        for (auto const &request : requests)
        {
            auto const &result = results.at(request);
            ApplyDeferredPrmCounterWatchResultLocked(threadCtx,
                                                     request.linkEntityId,
                                                     request.fieldId,
                                                     result.value,
                                                     result.nvmlStatus,
                                                     result.liveStatus,
                                                     readStart,
                                                     readEnd,
                                                     deferredPrmCounterWatchGenerations.at(request));

            // Dual-publish sibling was omitted from the NVML batch; apply independently of the representative.
            auto const siblingFieldId = TryGetDualPublishSiblingFieldId(request.fieldId);
            if (!siblingFieldId)
            {
                continue;
            }

            PrmCounterReadKey siblingKey   = request;
            siblingKey.fieldId             = *siblingFieldId;
            auto const siblingGenerationIt = deferredPrmCounterWatchGenerations.find(siblingKey);
            if (siblingGenerationIt == deferredPrmCounterWatchGenerations.end())
            {
                continue;
            }

            ApplyDeferredPrmCounterWatchResultLocked(threadCtx,
                                                     siblingKey.linkEntityId,
                                                     siblingKey.fieldId,
                                                     result.value,
                                                     result.nvmlStatus,
                                                     result.liveStatus,
                                                     readStart,
                                                     readEnd,
                                                     siblingGenerationIt->second);
        }

        now = readEnd;
        dcgm_mutex_unlock(m_mutex);
    }
    dcgm_mutex_lock(m_mutex);

    if (!anyFieldValues)
    {
        return DCGM_ST_OK;
    }

    auto const numGpus = m_numGpus;
    /* Unlock the mutex before the driver call */
    dcgm_mutex_unlock(m_mutex);
    DcgmNs::Defer deferRelock([this]() { dcgm_mutex_lock(m_mutex); });

    for (unsigned int gpuId = 0;
         gpuId < std::min(numGpus, static_cast<unsigned int>(std::size(threadCtx.numFieldValues)));
         gpuId++)
    {
        if (!threadCtx.numFieldValues[gpuId])
        {
            continue;
        }
        log_debug("Got {} field value fields for gpuId {}", threadCtx.numFieldValues[gpuId], gpuId);
        ActuallyUpdateGpuFieldValues(threadCtx, gpuId);
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
static bool FieldSupportsLiveUpdates(dcgm_field_entity_group_t entityGroupId, unsigned short fieldId)
{
    if (entityGroupId != DCGM_FE_NONE && entityGroupId != DCGM_FE_GPU && entityGroupId != DCGM_FE_GPU_I
        && entityGroupId != DCGM_FE_GPU_CI && entityGroupId != DCGM_FE_LINK)
    {
        return false;
    }

    /* Any fieldIds that result in multiple samples need to be excluded from live updates */
    switch (fieldId)
    {
        case DCGM_FI_DEV_VGPU_SUPPORTED_INFO:
        case DCGM_FI_DEV_GRAPHICS_PIDS:
        case DCGM_FI_DEV_GPU_COMPUTE_PIDS:
        case DCGM_FI_DEV_GPU_UTIL_SAMPLES:
        case DCGM_FI_DEV_MEM_COPY_UTIL_SAMPLES:
        case DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO:
        case DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO:
            return false;

        default:
            break;
    }

    return true;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetMultipleLatestLiveSamples(std::vector<dcgmGroupEntityPair_t> &entities,
                                                            std::vector<unsigned short> &fieldIds,
                                                            DcgmFvBuffer *fvBuffer)
{
    std::vector<dcgmGroupEntityPair_t>::iterator entityIt;
    std::vector<unsigned short>::iterator fieldIdIt;
    unsigned short fieldId;
    dcgm_field_meta_p fieldMeta = 0;
    std::map<PrmTlvReadKey, LiveRequestedFieldCounts> deferredLivePrmTlvReads;
    std::map<PrmCounterReadKey, LiveRequestedFieldCounts> deferredLivePrmCounterReads;

    if (!fvBuffer)
        return DCGM_ST_BADPARAM;

    /* Allocate a thread context in this function in case we're in a user thread (embeded host engine) */

    dcgmcm_update_thread_t threadCtx;

    threadCtx.fvBuffer = fvBuffer;

    /* Note: because we're handling fields that come from the NVML field value APIs out of order
             from those that don't, we don't guarantee any order of returned results */

    for (entityIt = entities.begin(); entityIt != entities.end(); ++entityIt)
    {
        dcgm_field_entity_group_t entityGroupId = (*entityIt).entityGroupId;
        dcgm_field_eid_t entityId               = (*entityIt).entityId;

        threadCtx.entityKey.entityGroupId = entityGroupId;
        threadCtx.entityKey.entityId      = entityId;

        for (fieldIdIt = fieldIds.begin(); fieldIdIt != fieldIds.end(); ++fieldIdIt)
        {
            fieldId                     = *fieldIdIt;
            threadCtx.entityKey.fieldId = fieldId;
            /* Restore entityGroupId since it may have been changed by a previous iteration */
            entityGroupId = (*entityIt).entityGroupId;

            fieldMeta = DcgmFieldGetById(fieldId);
            if (!fieldMeta)
            {
                log_error("Invalid field ID {} passed in.", fieldId);
                fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_UNKNOWN_FIELD);
                continue;
            }

            /* Handle if the user accidentally marked this field as an entity field if it's global */
            if (fieldMeta->scope == DCGM_FS_GLOBAL)
            {
                log_debug("Fixed entityGroupId to be DCGM_FE_NONE fieldId {}", fieldId);
                entityGroupId = DCGM_FE_NONE;
            }

            /* Does this entity + fieldId even support live updates?
               This will filter out VGPUs and NvSwitches */
            if (!FieldSupportsLiveUpdates(entityGroupId, fieldId))
            {
                log_debug("eg {} fieldId {} doesn't support live updates.", entityGroupId, fieldId);
                fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_FIELD_UNSUPPORTED_BY_API);
                continue;
            }

            if (entityGroupId == DCGM_FE_NONE)
            {
                BufferOrCacheLatestGpuValue(threadCtx, fieldMeta);
            }
            else if (entityGroupId == DCGM_FE_GPU || entityGroupId == DCGM_FE_GPU_I || entityGroupId == DCGM_FE_GPU_CI)
            {
                /* Is the entityId valid? */
                if (!GetIsValidEntityId(entityGroupId, entityId))
                {
                    log_warning("Got invalid eg {}, eid {}", entityGroupId, entityId);
                    fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_BADPARAM);
                    continue;
                }

                /* Is this a mapped field? Set aside the info for the field and handle it below */
                if (DcgmFieldIsMappedToNvmlField(fieldMeta, m_driverIsR520OrNewer))
                {
                    // If GPU_I or GPU_CI level fields are added, handle those cases below
                    if (fieldMeta->entityLevel != DCGM_FE_GPU)
                    {
                        log_warning("Field {} has entityLevel {} with NVML mapping",
                                    fieldMeta->fieldId,
                                    fieldMeta->entityLevel);
                        fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_NOT_SUPPORTED);
                        continue;
                    }

                    if (entityGroupId == DCGM_FE_GPU)
                    {
                        int idx = threadCtx.numFieldValues[entityId];
                        if (idx >= NVML_FI_MAX)
                        {
                            log_warning("idx {} > NVML_FI_MAX", idx);
                            fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_BADPARAM);
                            continue;
                        }

                        threadCtx.fieldValueFields[entityId][idx]    = fieldMeta;
                        threadCtx.fieldValueWatchInfo[entityId][idx] = 0;
                        // No need to store originalEntity - already querying the correct entity
                        threadCtx.numFieldValues[entityId]++;
                    }
                    else // DCGM_FE_GPU_I or DCGM_FE_GPU_CI - remap to parent GPU
                    {
                        unsigned int gpuId;
                        dcgmReturn_t remapRet = GetGpuId(entityGroupId, entityId, gpuId);
                        if (remapRet != DCGM_ST_OK)
                        {
                            log_error("Failed to get GPU ID for eg {}, eid {}: {}", entityGroupId, entityId, remapRet);
                            fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, remapRet);
                            continue;
                        }

                        if (!GetIsValidEntityId(DCGM_FE_GPU, gpuId))
                        {
                            log_warning(
                                "GetGpuId returned invalid GPU {} for eg {}, eid {}", gpuId, entityGroupId, entityId);
                            fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_BADPARAM);
                            continue;
                        }

                        int idx = threadCtx.numFieldValues[gpuId];
                        if (idx >= NVML_FI_MAX)
                        {
                            log_warning("idx {} > NVML_FI_MAX", idx);
                            fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_BADPARAM);
                            continue;
                        }

                        // Store original MIG entity for restoration after NVML query
                        threadCtx.fieldValueFields[gpuId][idx]                       = fieldMeta;
                        threadCtx.fieldValueWatchInfo[gpuId][idx]                    = 0;
                        threadCtx.fieldValueOriginalEntity[gpuId][idx].entityGroupId = entityGroupId;
                        threadCtx.fieldValueOriginalEntity[gpuId][idx].entityId      = entityId;
                        threadCtx.fieldValueOriginalEntity[gpuId][idx].fieldId       = fieldId;
                        threadCtx.numFieldValues[gpuId]++;
                    }
                }
                else
                    BufferOrCacheLatestGpuValue(threadCtx, fieldMeta);
            }
            else if (entityGroupId == DCGM_FE_LINK)
            {
                auto deferredCounterRead = TryGetDeferredPrmCounterRead(entityId, fieldMeta->fieldId);
                if (deferredCounterRead)
                {
                    deferredLivePrmCounterReads[*deferredCounterRead][fieldMeta->fieldId]++;
                    continue;
                }

                if (GetPrmCounterId(fieldMeta->fieldId))
                {
                    DcgmLockGuard lockGuard(m_mutex);
                    CacheUnsupportedNvLinkPrmPort(threadCtx, entityId, fieldMeta->fieldId, timelib_usecSince1970());
                    continue;
                }

                auto deferredRead = TryGetDeferredPrmTlvRead(entityId, fieldMeta->fieldId);
                if (deferredRead)
                {
                    deferredLivePrmTlvReads[deferredRead->key][fieldMeta->fieldId]++;
                    continue;
                }

                dcgmReturn_t ret = ReadAndCacheNvLinkFields(threadCtx, fieldMeta);
                if (ret != DCGM_ST_OK)
                {
                    log_error("ReadAndCacheNvLinkFields failed for fieldId {} with error {}", fieldMeta->fieldId, ret);
                    fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, ret);
                }
            }
            else
            {
                /* Unhandled entity group. Should have been caught by FieldSupportsLiveUpdates() */
                log_error("Didn't expect to get here for eg {}, eid {}, fieldId {}",
                          threadCtx.entityKey.entityGroupId,
                          threadCtx.entityKey.entityId,
                          fieldId);
                fvBuffer->AddInt64Value(entityGroupId, entityId, fieldId, 0, 0, DCGM_ST_FIELD_UNSUPPORTED_BY_API);
            }
        }
    }

    for (auto const &[key, requestedFieldCounts] : deferredLivePrmTlvReads)
    {
        unsigned short const representativeFieldId = requestedFieldCounts.begin()->first;
        dcgm_field_meta_p prmFieldMeta             = DcgmFieldGetById(representativeFieldId);

        threadCtx.entityKey.entityGroupId = DCGM_FE_LINK;
        threadCtx.entityKey.entityId      = key.linkEntityId;
        threadCtx.entityKey.fieldId       = representativeFieldId;
        threadCtx.watchInfo               = nullptr;

        dcgmReturn_t const ret = prmFieldMeta ? ReadAndCacheNvLinkPrm(threadCtx, prmFieldMeta, &requestedFieldCounts)
                                              : DCGM_ST_UNKNOWN_FIELD;
        if (ret != DCGM_ST_OK)
        {
            log_error("ReadAndCacheNvLinkPrm failed for live fieldId {} with error {}", representativeFieldId, ret);
            for (auto const &[requestedFieldId, requestCount] : requestedFieldCounts)
            {
                for (size_t i = 0; i < requestCount; ++i)
                {
                    fvBuffer->AddInt64Value(DCGM_FE_LINK, key.linkEntityId, requestedFieldId, 0, 0, ret);
                }
            }
        }
    }

    std::map<unsigned int, std::vector<PrmCounterReadKey>> deferredLivePrmCounterReadsByGpu;
    for (auto const &[key, requestedFieldCounts] : deferredLivePrmCounterReads)
    {
        // Dual-publish siblings share one NVML counter; request only one when both are queued.
        if (ShouldOmitDualPublishSiblingFromBatch(deferredLivePrmCounterReads, key))
        {
            continue;
        }

        dcgm_link_t link { .raw = key.linkEntityId };
        deferredLivePrmCounterReadsByGpu[link.parsed.gpuId].push_back(key);
    }
    for (auto const &[gpuId, requests] : deferredLivePrmCounterReadsByGpu)
    {
        std::map<PrmCounterReadKey, PrmCounterReadResult> results;
        if (auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId); safeNvmlDeviceResult)
        {
            results = ReadNvLinkPrmCounterBatch(*m_nvmlDriver, gpuId, *safeNvmlDeviceResult, requests);
        }
        else
        {
            for (auto const &request : requests)
            {
                results.emplace(request,
                                PrmCounterReadResult { .value      = NvmlErrorToInt64Value(NVML_ERROR_UNKNOWN),
                                                       .nvmlStatus = NVML_ERROR_UNKNOWN,
                                                       .liveStatus = safeNvmlDeviceResult.error() });
            }
        }

        DcgmLockGuard lockGuard(m_mutex);
        for (auto const &request : requests)
        {
            auto const &requestedFieldCounts = deferredLivePrmCounterReads.at(request);
            auto const &result               = results.at(request);
            timelib64_t const now            = timelib_usecSince1970();
            CachePrmCounterField(threadCtx,
                                 request.linkEntityId,
                                 request.fieldId,
                                 result.value,
                                 now,
                                 &requestedFieldCounts,
                                 result.nvmlStatus,
                                 result.liveStatus);

            auto const siblingFieldId = TryGetDualPublishSiblingFieldId(request.fieldId);
            if (!siblingFieldId)
            {
                continue;
            }

            PrmCounterReadKey siblingKey = request;
            siblingKey.fieldId           = *siblingFieldId;
            auto const siblingIt         = deferredLivePrmCounterReads.find(siblingKey);
            if (siblingIt == deferredLivePrmCounterReads.end())
            {
                continue;
            }

            CachePrmCounterField(threadCtx,
                                 siblingKey.linkEntityId,
                                 siblingKey.fieldId,
                                 result.value,
                                 now,
                                 &siblingIt->second,
                                 result.nvmlStatus,
                                 result.liveStatus);
        }
    }

    /* Handle any field values that come from the NVML FV APIs
       Process all GPUs that have accumulated fields (may include remapped MIG entities) */
    for (unsigned int gpuId = 0; gpuId < m_numGpus; gpuId++)
    {
        if (GetIsValidEntityId(DCGM_FE_GPU, gpuId) && threadCtx.numFieldValues[gpuId] > 0)
        {
            ActuallyUpdateGpuFieldValues(threadCtx, gpuId);
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
static double NvmlFieldValueToDouble(nvmlFieldValue_t *v)
{
    long long retVal = 0;

    switch (v->valueType)
    {
        case NVML_VALUE_TYPE_DOUBLE:
            return (double)v->value.dVal;

        case NVML_VALUE_TYPE_UNSIGNED_INT:
            return (double)v->value.uiVal;

        case NVML_VALUE_TYPE_UNSIGNED_LONG:
            return (double)v->value.ulVal;

        case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
            return (double)v->value.ullVal;

        case NVML_VALUE_TYPE_SIGNED_LONG_LONG:
            return (double)v->value.sllVal;

        default:
            log_error("Unhandled valueType: {}", (int)v->valueType);
            return retVal;
    }

    return retVal;
}

/*****************************************************************************/
long long NvmlFieldValueToInt64(nvmlFieldValue_t *v)
{
    long long retVal = 0;

    switch (v->valueType)
    {
        case NVML_VALUE_TYPE_DOUBLE:
            return (long long)v->value.dVal;

        case NVML_VALUE_TYPE_UNSIGNED_INT:
            return (long long)v->value.uiVal;

        case NVML_VALUE_TYPE_UNSIGNED_LONG:
            return (long long)v->value.ulVal;

        case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
            return (long long)v->value.ullVal;

        case NVML_VALUE_TYPE_SIGNED_LONG_LONG:
            return (long long)v->value.sllVal;

        default:
            log_error("Unhandled valueType: {}", (int)v->valueType);
            return retVal;
    }

    return retVal;
}

void DcgmCacheManager::InsertNvmlErrorValue(dcgmcm_update_thread_t &threadCtx,
                                            unsigned char fieldType,
                                            nvmlReturn_t err,
                                            timelib64_t maxAgeUsec)

{
    timelib64_t now            = timelib_usecSince1970();
    timelib64_t oldestKeepTime = 0;

    if (maxAgeUsec)
        oldestKeepTime = now - maxAgeUsec;

    /* Append a blank value of the correct type for our fieldId */
    switch (fieldType)
    {
        case DCGM_FT_DOUBLE:
            AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(err), 0, now, oldestKeepTime);
            break;

        case DCGM_FT_INT64:
            AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(err), 0, now, oldestKeepTime);
            break;

        case DCGM_FT_STRING:
            AppendEntityString(threadCtx, NvmlErrorToStringValue(err), now, oldestKeepTime);
            break;

        default:
            log_error("Field Type {} is unsupported for conversion from NVML errors", fieldType);
            break;
    }
}

void DcgmCacheManager::InsertBlankValue(dcgmcm_update_thread_t &threadCtx,
                                        unsigned char fieldType,
                                        timelib64_t maxAgeUsec)

{
    timelib64_t now            = timelib_usecSince1970();
    timelib64_t oldestKeepTime = 0;

    if (maxAgeUsec)
    {
        oldestKeepTime = now - maxAgeUsec;
    }

    /* Append a blank value of the correct type for our fieldId */
    switch (fieldType)
    {
        case DCGM_FT_DOUBLE:
            AppendEntityDouble(threadCtx, DCGM_FP64_BLANK, 0, now, oldestKeepTime);
            break;

        case DCGM_FT_INT64:
            AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, oldestKeepTime);
            break;

        case DCGM_FT_STRING:
            AppendEntityString(threadCtx, DCGM_STR_BLANK, now, oldestKeepTime);
            break;

        default:
            log_warning("Field Type {} is unsupported for conversion from NVML errors", fieldType);
            break;
    }
}


/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ActuallyUpdateGpuFieldValues(dcgmcm_update_thread_t &threadCtx, unsigned int gpuId)
{
    nvmlFieldValue_t values[NVML_FI_MAX]; /* Place to store actual NVML field values */
    nvmlFieldValue_t *fv;                 /* Cached field value pointer */
    int i;
    nvmlReturn_t nvmlReturn;
    timelib64_t expireTime;

    /* Make local variables for threadCtx members to simplify the code */
    int numFields                  = threadCtx.numFieldValues[gpuId];
    dcgm_field_meta_p *fieldMeta   = threadCtx.fieldValueFields[gpuId];
    dcgmcm_watch_info_p *watchInfo = threadCtx.fieldValueWatchInfo[gpuId];

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_debug("Cannot update NVML values: NVML isn't loaded.");
        return DCGM_ST_NVML_NOT_LOADED;
    }

    // Given that in current design, m_numGpus will never decrease, we can check this here without a lock.
    if (gpuId >= m_numGpus)
        return DCGM_ST_GENERIC_ERROR;

    if (numFields >= NVML_FI_MAX)
    {
        log_fatal("numFieldValueFields {} > NVML_FI_MAX", numFields);
        return DCGM_ST_BADPARAM;
    }

    /* Initialize the values[] array */
    memset(&values[0], 0, sizeof(values[0]) * numFields);
    bool const isNvLink5OrNewer = (m_gpus[gpuId].arch >= DCGM_CHIP_ARCH_BLACKWELL);

    for (i = 0; i < numFields; i++)
    {
        values[i].fieldId = fieldMeta[i]->nvmlFieldId;

        if (isNvLink5OrNewer && NvmlFieldRequiresNvLinkAggregate(fieldMeta[i]->nvmlFieldId))
        {
            values[i].scopeId = std::numeric_limits<unsigned>::max();
        }
    }

    if (m_skipDriverCalls)
    {
        threadCtx.entityKey.entityGroupId = DCGM_FE_GPU;
        threadCtx.entityKey.entityId      = gpuId;

        // Insert blank values in all requested fields
        for (i = 0; i < numFields; i++)
        {
            fv                          = &values[i];
            threadCtx.entityKey.fieldId = fieldMeta[i]->fieldId;
            threadCtx.watchInfo         = watchInfo[i];

            InsertNvmlErrorValue(threadCtx,
                                 fieldMeta[i]->fieldType,
                                 NVML_ERROR_UNKNOWN,
                                 watchInfo[i] != nullptr ? watchInfo[i]->maxAgeUsec : 0);
            log_error(
                "Cannot retrieve value for fieldId {} due to detected XID error in /dev/kmsg, inserting blank value instead.",
                fieldMeta[i]->fieldId);
        }
        return DCGM_ST_NVML_DRIVER_TIMEOUT;
    }

    bool canCallNvml = false;
    SafeNvmlHandle safeNvmlHandle;
    {
        DcgmLockGuard dlg(m_mutex);
        if (m_gpus[gpuId].status != DcgmEntityStatusDetached && m_gpus[gpuId].status != DcgmEntityStatusFake
            && m_gpus[gpuId].status != DcgmEntityStatusLost)
        {
            canCallNvml    = true;
            safeNvmlHandle = m_gpus[gpuId].safeNvmlHandle;
        }
    }

    // Do not attempt to poll NVML for values of detached GPUs
    if (canCallNvml)
    {
        /* The fieldId field of fieldValueValues[] was already populated above. Make the NVML call */
        nvmlReturn = m_nvmlDriver->NvmlDeviceGetFieldValues(safeNvmlHandle, numFields, &values[0]);
        if (nvmlReturn != NVML_SUCCESS)
        {
            /* Any given field failure will be on a single fieldValueValues[] entry. A global failure is
             * unexpected */
            log_error("Unexpected NVML return {} from nvmlDeviceGetFieldValues", nvmlReturn);
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
        }
    }

    /* Set thread context variables that won't change */
    threadCtx.entityKey.entityGroupId = DCGM_FE_GPU;
    threadCtx.entityKey.entityId      = gpuId;

    for (i = 0; i < numFields; i++)
    {
        fv = &values[i];

        /* Set threadCtx variables before we possibly use them */
        threadCtx.watchInfo = watchInfo[i];

        /* For live samples on MIG devices, we queried the parent GPU. Restore the MIG entity here so the samples are
           associated with that entity. For watches: the entity was set in threadCtx.entityKey above */
        dcgm_entity_key_t const &originalEntity = threadCtx.fieldValueOriginalEntity[gpuId][i];
        if (watchInfo[i] == nullptr
            && (originalEntity.entityGroupId == DCGM_FE_GPU_I || originalEntity.entityGroupId == DCGM_FE_GPU_CI))
        {
            threadCtx.entityKey = originalEntity;
        }
        else
        {
            threadCtx.entityKey.fieldId = fieldMeta[i]->fieldId;
        }

        if (!canCallNvml)
        {
            // Detached GPUs get an intentional NVML error and we're done
            // Treating Fake GPUs as lost GPUs too since NVML has no idea about them

            InsertNvmlErrorValue(threadCtx,
                                 fieldMeta[i]->fieldType,
                                 NVML_ERROR_GPU_IS_LOST,
                                 watchInfo[i] != nullptr ? watchInfo[i]->maxAgeUsec : 0);
            DCGM_LOG_WARNING << "Wrote blank value for fieldId " << fieldMeta[i]->fieldId << ", gpuId " << gpuId
                             << ", status " << m_gpus[gpuId].status;
            continue;
        }

        /* We need a timestamp on every FV or we'll just keep saving it over and over */
        if (!fv->timestamp)
        {
            log_debug("gpuId {}, fieldId {}, index {} had a null timestamp.", gpuId, fv->fieldId, i);
            fv->timestamp = timelib_usecSince1970();

            /* WaR for NVML bug 2009232 where fields ECC can be left uninitialized if ECC is disabled */

            if (!fv->latencyUsec
                && fv->valueType == NVML_VALUE_TYPE_DOUBLE /* 0 */ && fv->fieldId >= NVML_FI_DEV_ECC_CURRENT
                && fv->fieldId <= NVML_FI_DEV_RETIRED_PENDING)
            {
                if (fv->fieldId > NVML_FI_DEV_ECC_PENDING)
                    fv->nvmlReturn = NVML_ERROR_NOT_SUPPORTED;
                else
                {
                    /* Read current/pending manually so that they have a valid value */
                    nvmlEnableState_t currentIsEnabled, pendingIsEnabled;
                    fv->nvmlReturn
                        = m_nvmlDriver->NvmlDeviceGetEccMode(safeNvmlHandle, &currentIsEnabled, &pendingIsEnabled);
                    fv->valueType = NVML_VALUE_TYPE_UNSIGNED_LONG_LONG;
                    if (fv->fieldId == NVML_FI_DEV_ECC_CURRENT)
                        fv->value.ullVal = currentIsEnabled;
                    else
                        fv->value.ullVal = pendingIsEnabled;
                }
            }
        }

        /* Expiration is either measured in absolute time or 0 */
        expireTime = 0;
        if (watchInfo[i])
        {
            if (watchInfo[i]->maxAgeUsec)
            {
                expireTime = fv->timestamp - watchInfo[i]->maxAgeUsec;
            }
            watchInfo[i]->execTimeUsec += fv->latencyUsec;
            watchInfo[i]->fetchCount++;
            watchInfo[i]->lastQueriedUsec = fv->timestamp;
            watchInfo[i]->lastStatus      = fv->nvmlReturn;
        }

        /* WAR for NVML Bug 2032468. Force the valueType to unsigned long long for ECC fields, because NVML
         * isn't setting them and it's defaulting to a double which doesn't get stored properly. */
        if ((threadCtx.entityKey.fieldId <= DCGM_FI_DEV_ECC_DBE_AGG_TEX)
            && (threadCtx.entityKey.fieldId >= DCGM_FI_DEV_ECC_MODE))
        {
            fv->valueType = NVML_VALUE_TYPE_UNSIGNED_LONG_LONG;
        }

        if (fv->nvmlReturn != NVML_SUCCESS)
        {
            /* Store an appropriate error for the destination type */
            timelib64_t maxAgeUsec = DCGM_MAX_AGE_USEC_DEFAULT;
            if (watchInfo[i])
                maxAgeUsec = watchInfo[i]->maxAgeUsec;
            InsertNvmlErrorValue(threadCtx, fieldMeta[i]->fieldType, fv->nvmlReturn, maxAgeUsec);
        }
        else /* NVML_SUCCESS */
        {
            log_debug("fieldId {} got good value type {}, value {:#X}", fv->fieldId, fv->valueType, fv->value.ullVal);

            /* Store an appropriate error for the destination type */
            switch (fieldMeta[i]->fieldType)
            {
                case DCGM_FT_INT64:
                {
                    long long value = NvmlFieldValueToInt64(fv);
                    switch (fieldMeta[i]->fieldId)
                    {
                        case DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL:
                            value /= 1000;
                            break;
                        case DCGM_FI_DEV_C2C_MAX_BANDWIDTH_BYTES_PER_SECOND:
                            value *= static_cast<long long>(1e6); /* NVML reports MB/s */
                            break;
                        default:
                            break;
                    }
                    AppendEntityInt64(threadCtx, value, 0, (timelib64_t)fv->timestamp, expireTime);
                    break;
                }

                case DCGM_FT_DOUBLE:
                {
                    double value = NvmlFieldValueToDouble(fv);
                    switch (fieldMeta[i]->fieldId)
                    {
                        case DCGM_FI_DEV_GPU_POWER_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_SYNC_BOOST_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_LIMIT_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_LOW_UTIL_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_RELIABILITY_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_APP_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_BASE_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_SW_THERMAL_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_HW_THERMAL_THROTTLE_SECONDS_TOTAL:
                        case DCGM_FI_DEV_GPU_HW_POWER_BRAKE_THROTTLE_SECONDS_TOTAL:
                            value /= 1e9; /* NVML throttle counters are nanoseconds */
                            break;
                        case DCGM_FI_DEV_PWR_SMOOTHING_MAX_TMP_FLOOR_RATIO:
                        case DCGM_FI_DEV_PWR_SMOOTHING_MIN_TMP_FLOOR_RATIO:
                        case DCGM_FI_DEV_PWR_SMOOTHING_LIFETIME_REMAINING_RATIO:
                        case DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_TMP_FLOOR_RATIO:
                        case DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_TMP_FLOOR_RATIO:
                            value /= 100.0; /* NVML power smoothing fields report percentages */
                            break;
                        case DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_SECONDS:
                        case DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_SECONDS:
                            value /= 1e3; /* NVML power smoothing hysteresis is milliseconds */
                            break;
                        default:
                            break;
                    }
                    AppendEntityDouble(threadCtx, value, 0.0, (timelib64_t)fv->timestamp, expireTime);
                    break;
                }

                default:
                    log_error("Unhandled field value output type: {}", fieldMeta[i]->fieldType);
                    break;
            }
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
void DcgmCacheManager::ClearWatchInfo(dcgmcm_watch_info_p watchInfo, int clearCache)
{
    if (!watchInfo)
    {
        return;
    }

    watchInfo->watchers.clear();
    watchInfo->isWatched = 0;
    watchInfo->watchGeneration += 1;
    watchInfo->hasSubscribedWatchers = 0;
    watchInfo->pushedByModule        = false;
    watchInfo->lastStatus            = NVML_SUCCESS;
    watchInfo->lastQueriedUsec       = 0;
    watchInfo->monitorIntervalUsec   = 0;
    watchInfo->maxAgeUsec            = DCGM_MAX_AGE_USEC_DEFAULT;
    if (watchInfo->timeSeries && clearCache)
    {
        timeseries_destroy(watchInfo->timeSeries);
        watchInfo->timeSeries = 0;
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ClearAllEntities(int clearCache)
{
    dcgmcm_watch_info_p watchInfo = 0;
    dcgmMutexReturn_t mutexReturn;
    int numCleared = 0;

    mutexReturn = dcgm_mutex_lock_me(m_mutex);

    /* Walk the watch table and clear every entry */
    for (void *hashIter = hashtable_iter(m_entityWatchHashTable); hashIter;
         hashIter       = hashtable_iter_next(m_entityWatchHashTable, hashIter))
    {
        numCleared++;
        watchInfo = (dcgmcm_watch_info_p)hashtable_iter_value(hashIter);
        ClearWatchInfo(watchInfo, clearCache);
    }

    if (mutexReturn == DCGM_MUTEX_ST_OK)
        dcgm_mutex_unlock(m_mutex);

    log_debug("ClearAllEntities clearCache {}, numCleared {}", clearCache, numCleared);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ClearEntity(dcgm_field_entity_group_t entityGroupId,
                                           dcgm_field_eid_t entityId,
                                           int clearCache)
{
    dcgmcm_watch_info_p watchInfo = 0;
    dcgmMutexReturn_t mutexReturn;
    int numMatched = 0;
    int numScanned = 0;

    mutexReturn = dcgm_mutex_lock_me(m_mutex);

    /* Walk the watch table and clear anything that points at this entityGroup + entityId combo */
    for (void *hashIter = hashtable_iter(m_entityWatchHashTable); hashIter;
         hashIter       = hashtable_iter_next(m_entityWatchHashTable, hashIter))
    {
        numScanned++;
        watchInfo = (dcgmcm_watch_info_p)hashtable_iter_value(hashIter);
        if (watchInfo == nullptr)
        {
            continue;
        }

        if (watchInfo->watchKey.entityGroupId != entityGroupId || watchInfo->watchKey.entityId != entityId)
        {
            continue; /* Not a match */
        }

        numMatched++;
        ClearWatchInfo(watchInfo, clearCache);
    }

    if (mutexReturn == DCGM_MUTEX_ST_OK)
        dcgm_mutex_unlock(m_mutex);

    log_debug("ClearEntity eg {}, eid {}, clearCache {}, numScanned {}, numMatched {}",
              entityGroupId,
              entityId,
              clearCache,
              numScanned,
              numMatched);

    return DCGM_ST_OK;
}

/*****************************************************************************/
timelib64_t DcgmCacheManager::DoOneUpdateAllFields(void)
{
    timelib64_t earliestNextUpdate = 0;

    assert(m_updateThreadCtx != nullptr);

    /* If we haven't allocated fvBuffer yet, do so only if there are any live subscribers */
    if (!m_updateThreadCtx->fvBuffer && m_haveAnyLiveSubscribers)
    {
        /* Buffer live updates for subscribers */
        m_updateThreadCtx->initFvBuffer();
    }

    /* ActuallyUpdateAllFields needs a locked mutex */
    {
        DcgmLockGuard dlg = DcgmLockGuard(m_mutex);

        /* Try to update all fields */
        earliestNextUpdate = 0;
        ActuallyUpdateAllFields(*m_updateThreadCtx, &earliestNextUpdate);
    }

    if (m_updateThreadCtx->fvBuffer)
        UpdateFvSubscribers(*m_updateThreadCtx);

    m_runStats.updateCycleFinished++;

    return earliestNextUpdate;
}

/*****************************************************************************/
void DcgmCacheManager::RunWrapped(void)
{
    timelib64_t now, maxNextWakeTime, diff, earliestNextUpdate, startOfLoop;
    timelib64_t wakeTimeInterval = 10000000;
    unsigned int sleepAtATimeMs  = 1000;

    /* On the first iteration, wake up right away */
    SetRunInterval(std::chrono::milliseconds(0));

    while (!ShouldStop())
    {
        timelib64_t sleepStart = timelib_usecSince1970();

        /* Run any queued tasks first. This also sleeps */
        auto rr = TaskRunner::Run(true);

        startOfLoop = timelib_usecSince1970();

        /* Measure how long we were in Run() as our sleep time. We could have been running tasks too,
           but we're really trying to measure how active our timed loop is. */
        m_runStats.sleepTimeUsec += startOfLoop - sleepStart;

        /* Possibly exit the loop after we've recorded how long we were asleep */
        if (rr != TaskRunner::RunResult::Ok)
        {
            break;
        }

        /* Maximum time of 10 second between loops */
        maxNextWakeTime = startOfLoop + wakeTimeInterval;

        earliestNextUpdate = DoOneUpdateAllFields();

        /* Resync */
        now = timelib_usecSince1970();
        m_runStats.awakeTimeUsec += (now - startOfLoop);

        /* Don't timed wake for lock-step mode */
        if (m_pollInLockStep)
        {
            SetRunInterval(std::chrono::milliseconds(3600 * 1000)); /* 1 hour */
            continue;
        }

        /* Only bother if we are supposed to sleep for > 100 usec. Sleep takes 60+ usec */
        /* Are we past our maximum time between loops? */
        if (now > maxNextWakeTime - 100)
        {
            m_runStats.numSleepsSkipped++;
            SetRunInterval(std::chrono::milliseconds(0));
            continue;
        }

        /* If we need to update something earlier than max time, sleep until we know
         * we have to update something
         */
        diff = maxNextWakeTime - now;
        if (earliestNextUpdate && earliestNextUpdate < maxNextWakeTime)
            diff = earliestNextUpdate - now;

        if (diff < 1000)
        {
            m_runStats.numSleepsSkipped++;
            SetRunInterval(std::chrono::milliseconds(0));
            continue;
        }

        sleepAtATimeMs       = diff / 1000;
        m_runStats.lockCount = m_mutex->GetLockCount();
        m_runStats.numSleepsDone++;
        /* Note: sleepTimeUsec is measured above in the loop */
        SetRunInterval(std::chrono::milliseconds(sleepAtATimeMs));
    }
}

/*****************************************************************************/
void DcgmCacheManager::run(void)
{
    m_updateThreadCtx = std::make_unique<dcgmcm_update_thread_t>();

    log_info("Cache manager update thread starting");

    RunWrapped();

    log_info("Cache manager update thread ending");
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetCacheManagerFieldInfo(dcgmCacheManagerFieldInfo_v4_t *fieldInfo)
{
    dcgmcm_watch_info_p watchInfo = 0;
    dcgm_field_meta_p fieldMeta   = 0;
    timeseries_p timeseries       = 0;

    if (!fieldInfo)
        return DCGM_ST_BADPARAM;

    if (fieldInfo->version != dcgmCacheManagerFieldInfo_version4)
    {
        log_error("Got GetCacheManagerFieldInfo ver {} != expected {}",
                  (int)fieldInfo->version,
                  (int)dcgmCacheManagerFieldInfo_version4);
        return DCGM_ST_VER_MISMATCH;
    }

    fieldMeta = DcgmFieldGetById(fieldInfo->fieldId);
    if (!fieldMeta)
    {
        log_error("Invalid fieldId {} passed to GetCacheManagerFieldInfo", (unsigned int)fieldInfo->fieldId);
        return DCGM_ST_BADPARAM;
    }


    if (fieldMeta->scope == DCGM_FS_ENTITY)
    {
        watchInfo = GetEntityWatchInfo(
            (dcgm_field_entity_group_t)fieldInfo->entityGroupId, fieldInfo->entityId, fieldMeta->fieldId, 0);
    }
    else
    {
        watchInfo = GetGlobalWatchInfo(fieldMeta->fieldId, 0);
    }
    if (!watchInfo)
    {
        log_debug("not watched.");
        return DCGM_ST_NOT_WATCHED;
    }

    dcgm_mutex_lock(m_mutex);
    /* UNLOCK AFTER HERE */

    /* Populate the fields we can */
    fieldInfo->flags = 0;
    if (watchInfo->isWatched)
        fieldInfo->flags |= DCGM_CMI_F_WATCHED;

    fieldInfo->version             = dcgmCacheManagerFieldInfo_version4;
    fieldInfo->lastStatus          = (short)watchInfo->lastStatus;
    fieldInfo->maxAgeUsec          = watchInfo->maxAgeUsec;
    fieldInfo->monitorIntervalUsec = watchInfo->monitorIntervalUsec;
    fieldInfo->fetchCount          = watchInfo->fetchCount;
    fieldInfo->execTimeUsec        = watchInfo->execTimeUsec;

    fieldInfo->numWatchers = 0;
    std::vector<dcgm_watch_watcher_info_t>::iterator it;
    for (it = watchInfo->watchers.begin();
         it != watchInfo->watchers.end() && fieldInfo->numWatchers < DCGM_CM_FIELD_INFO_NUM_WATCHERS;
         ++it)
    {
        dcgm_cm_field_info_watcher_t *watcher = &fieldInfo->watchers[fieldInfo->numWatchers];
        watcher->watcherType                  = it->watcher.watcherType;
        watcher->connectionId                 = it->watcher.connectionId;
        watcher->monitorIntervalUsec          = it->monitorIntervalUsec;
        watcher->maxAgeUsec                   = it->maxAgeUsec;
        fieldInfo->numWatchers++;
    }

    if (!watchInfo->timeSeries)
    {
        /* No values yet */
        dcgm_mutex_unlock(m_mutex);
        fieldInfo->newestTimestamp = 0;
        fieldInfo->oldestTimestamp = 0;
        fieldInfo->numSamples      = 0;
        return DCGM_ST_OK;
    }

    timeseries = watchInfo->timeSeries;
    kv_cursor_t cursor;
    timeseries_entry_p entry = 0;

    fieldInfo->numSamples = keyedvector_size(timeseries->keyedVector);
    if (!fieldInfo->numSamples)
    {
        /* No values yet */
        dcgm_mutex_unlock(m_mutex);
        fieldInfo->newestTimestamp = 0;
        fieldInfo->oldestTimestamp = 0;
        return DCGM_ST_OK;
    }

    /* Get the first and last records to get their timestamps */
    entry                      = (timeseries_entry_p)keyedvector_first(timeseries->keyedVector, &cursor);
    fieldInfo->oldestTimestamp = entry == nullptr ? 0 : entry->usecSince1970;
    entry                      = (timeseries_entry_p)keyedvector_last(timeseries->keyedVector, &cursor);
    fieldInfo->newestTimestamp = entry->usecSince1970;

    dcgm_mutex_unlock(m_mutex);
    return DCGM_ST_OK;
}

/*****************************************************************************/
void DcgmCacheManager::MarkSubscribersInThreadCtx(dcgmcm_update_thread_t &threadCtx, dcgmcm_watch_info_p watchInfo)
{
    if (!watchInfo)
        return;

    /* Fast path exit if there are no subscribers */
    if (!watchInfo->hasSubscribedWatchers)
        return;

    std::vector<dcgm_watch_watcher_info_t>::iterator it;

    for (it = watchInfo->watchers.begin(); it != watchInfo->watchers.end(); ++it)
    {
        if (!it->isSubscribed)
            continue;

        threadCtx.affectedSubscribers |= 1 << it->watcher.watcherType;

        log_debug("watcherType {} has a subscribed update to eg {}, eid {}, fieldId {}",
                  it->watcher.watcherType,
                  watchInfo->watchKey.entityGroupId,
                  watchInfo->watchKey.entityId,
                  watchInfo->watchKey.fieldId);
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AppendEntityDouble(dcgmcm_update_thread_t &threadCtx,
                                                  double value1,
                                                  double value2,
                                                  timelib64_t timestamp,
                                                  timelib64_t oldestKeepTimestamp,
                                                  bool allowUnwatchedCacheWrite)
{
    dcgmReturn_t dcgmReturn;
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    if (threadCtx.fvBuffer)
    {
        threadCtx.fvBuffer->AddDoubleValue((dcgm_field_entity_group_t)threadCtx.entityKey.entityGroupId,
                                           threadCtx.entityKey.entityId,
                                           threadCtx.entityKey.fieldId,
                                           value1,
                                           timestamp,
                                           DCGM_ST_OK);
        MarkSubscribersInThreadCtx(threadCtx, watchInfo);
    }

    /* Should we cache the value? */
    if (watchInfo)
    {
        dcgmMutexReturn_t mutexSt = dcgm_mutex_lock_me(m_mutex);

        bool const shouldCache = allowUnwatchedCacheWrite || watchInfo->isWatched || watchInfo->timeSeries;
        if (shouldCache && !watchInfo->timeSeries)
        {
            dcgmReturn = AllocWatchInfoTimeSeries(watchInfo, TS_TYPE_DOUBLE);
            if (dcgmReturn != DCGM_ST_OK)
            {
                /* Already logged by AllocWatchInfoTimeSeries. Return the error */
                dcgm_mutex_unlock(m_mutex);
                return dcgmReturn;
            }
        }

        if (shouldCache)
        {
            timeseries_insert_double_coerce(watchInfo->timeSeries, timestamp, value1, value2);
            EnforceWatchInfoQuota(watchInfo, timestamp, oldestKeepTimestamp);
        }

        if (mutexSt == DCGM_MUTEX_ST_OK)
            dcgm_mutex_unlock(m_mutex);
    }

    log_debug("Appended entity double eg {}, eid {}, fieldId {}, ts {}, value1 {}, value2 {}, cached {}, buffered {}",
              threadCtx.entityKey.entityGroupId,
              threadCtx.entityKey.entityId,
              threadCtx.entityKey.fieldId,
              (long long)timestamp,
              value1,
              value2,
              watchInfo ? 1 : 0,
              threadCtx.fvBuffer ? 1 : 0);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AllocWatchInfoTimeSeries(dcgmcm_watch_info_p watchInfo, int tsType)
{
    if (watchInfo == nullptr)
    {
        DCGM_LOG_DEBUG << "Called AllocWatchInfoTimeSeries with watchInfo == null";
        return DCGM_ST_NOT_WATCHED;
    }

    if (watchInfo->timeSeries)
        return DCGM_ST_OK; /* Already alloc'd */

    int errorSt           = 0;
    watchInfo->timeSeries = timeseries_alloc(tsType, &errorSt);
    if (!watchInfo->timeSeries)
    {
        log_error("timeseries_alloc(tsType={}) failed with {}", tsType, errorSt);
        return DCGM_ST_MEMORY; /* Assuming it's a memory alloc error */
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::EnforceWatchInfoQuota(dcgmcm_watch_info_p watchInfo,
                                                     timelib64_t /* timestamp */,
                                                     timelib64_t oldestKeepTimestamp)
{
    if (!watchInfo || !watchInfo->timeSeries)
        return DCGM_ST_OK; /* Nothing to do */

    /* Passing count quota as 0 since we enforce quota by time alone */
    int st = timeseries_enforce_quota(watchInfo->timeSeries, oldestKeepTimestamp, 0);
    if (st)
    {
        log_error("timeseries_enforce_quota returned {}", st);
        return DCGM_ST_GENERIC_ERROR;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AppendEntityInt64(dcgmcm_update_thread_t &threadCtx,
                                                 long long value1,
                                                 long long value2,
                                                 timelib64_t timestamp,
                                                 timelib64_t oldestKeepTimestamp,
                                                 bool allowUnwatchedCacheWrite)
{
    dcgmReturn_t dcgmReturn;
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    if (threadCtx.fvBuffer)
    {
        threadCtx.fvBuffer->AddInt64Value((dcgm_field_entity_group_t)threadCtx.entityKey.entityGroupId,
                                          threadCtx.entityKey.entityId,
                                          threadCtx.entityKey.fieldId,
                                          value1,
                                          timestamp,
                                          DCGM_ST_OK);
        MarkSubscribersInThreadCtx(threadCtx, watchInfo);
    }

    if (watchInfo)
    {
        dcgmMutexReturn_t mutexSt = dcgm_mutex_lock_me(m_mutex);

        bool const shouldCache = allowUnwatchedCacheWrite || watchInfo->isWatched || watchInfo->timeSeries;
        if (shouldCache && !watchInfo->timeSeries)
        {
            dcgmReturn = AllocWatchInfoTimeSeries(watchInfo, TS_TYPE_INT64);
            if (dcgmReturn != DCGM_ST_OK)
            {
                /* Already logged by AllocWatchInfoTimeSeries. Return the error */
                dcgm_mutex_unlock(m_mutex);
                return dcgmReturn;
            }
        }

        if (shouldCache)
        {
            timeseries_insert_int64_coerce(watchInfo->timeSeries, timestamp, value1, value2);
            EnforceWatchInfoQuota(watchInfo, timestamp, oldestKeepTimestamp);
        }

        if (mutexSt == DCGM_MUTEX_ST_OK)
            dcgm_mutex_unlock(m_mutex);
    }

    log_debug("Appended entity i64 eg {}, eid {}, fieldId {}, ts {}, value1 {}, value2 {}, cached {}, buffered {}",
              threadCtx.entityKey.entityGroupId,
              threadCtx.entityKey.entityId,
              threadCtx.entityKey.fieldId,
              (long long)timestamp,
              value1,
              value2,
              watchInfo ? 1 : 0,
              threadCtx.fvBuffer ? 1 : 0);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AppendEntityString(dcgmcm_update_thread_t &threadCtx,
                                                  const char *value,
                                                  timelib64_t timestamp,
                                                  timelib64_t oldestKeepTimestamp,
                                                  bool allowUnwatchedCacheWrite)
{
    dcgmReturn_t dcgmReturn;
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    if (threadCtx.fvBuffer)
    {
        threadCtx.fvBuffer->AddStringValue((dcgm_field_entity_group_t)threadCtx.entityKey.entityGroupId,
                                           threadCtx.entityKey.entityId,
                                           threadCtx.entityKey.fieldId,
                                           value,
                                           timestamp,
                                           DCGM_ST_OK);
        MarkSubscribersInThreadCtx(threadCtx, watchInfo);
    }

    if (watchInfo)
    {
        dcgmMutexReturn_t mutexSt = dcgm_mutex_lock_me(m_mutex);

        bool const shouldCache = allowUnwatchedCacheWrite || watchInfo->isWatched || watchInfo->timeSeries;
        if (shouldCache && !watchInfo->timeSeries)
        {
            dcgmReturn = AllocWatchInfoTimeSeries(watchInfo, TS_TYPE_STRING);
            if (dcgmReturn != DCGM_ST_OK)
            {
                /* Already logged by AllocWatchInfoTimeSeries. Return the error */
                dcgm_mutex_unlock(m_mutex);
                return dcgmReturn;
            }
        }

        if (shouldCache)
        {
            timeseries_insert_string(watchInfo->timeSeries, timestamp, value);
            EnforceWatchInfoQuota(watchInfo, timestamp, oldestKeepTimestamp);
        }

        if (mutexSt == DCGM_MUTEX_ST_OK)
            dcgm_mutex_unlock(m_mutex);
    }

    log_debug("Appended entity string eg {}, eid {}, fieldId {}, ts {}, value \"{}\", cached {}, buffered {}",
              threadCtx.entityKey.entityGroupId,
              threadCtx.entityKey.entityId,
              threadCtx.entityKey.fieldId,
              (long long)timestamp,
              value,
              watchInfo ? 1 : 0,
              threadCtx.fvBuffer ? 1 : 0);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AppendEntityBlob(dcgmcm_update_thread_t &threadCtx,
                                                void *value,
                                                int valueSize,
                                                timelib64_t timestamp,
                                                timelib64_t oldestKeepTimestamp,
                                                bool allowUnwatchedCacheWrite)
{
    dcgmReturn_t dcgmReturn;
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    if (threadCtx.fvBuffer)
    {
        threadCtx.fvBuffer->AddBlobValue((dcgm_field_entity_group_t)threadCtx.entityKey.entityGroupId,
                                         threadCtx.entityKey.entityId,
                                         threadCtx.entityKey.fieldId,
                                         value,
                                         valueSize,
                                         timestamp,
                                         DCGM_ST_OK);
        MarkSubscribersInThreadCtx(threadCtx, watchInfo);
    }

    if (watchInfo)
    {
        dcgmMutexReturn_t mutexSt = dcgm_mutex_lock_me(m_mutex);

        bool const shouldCache = allowUnwatchedCacheWrite || watchInfo->isWatched || watchInfo->timeSeries;
        if (shouldCache && !watchInfo->timeSeries)
        {
            dcgmReturn = AllocWatchInfoTimeSeries(watchInfo, TS_TYPE_BLOB);
            if (dcgmReturn != DCGM_ST_OK)
            {
                /* Already logged by AllocWatchInfoTimeSeries. Return the error */
                dcgm_mutex_unlock(m_mutex);
                return dcgmReturn;
            }
        }

        if (shouldCache)
        {
            timeseries_insert_blob(watchInfo->timeSeries, timestamp, value, valueSize);
            EnforceWatchInfoQuota(watchInfo, timestamp, oldestKeepTimestamp);
        }

        if (mutexSt == DCGM_MUTEX_ST_OK)
            dcgm_mutex_unlock(m_mutex);
    }

    log_debug("Appended entity blob eg {}, eid {}, fieldId {}, ts {}, valueSize {}, cached {}, buffered {}",
              threadCtx.entityKey.entityGroupId,
              threadCtx.entityKey.entityId,
              threadCtx.entityKey.fieldId,
              (long long)timestamp,
              valueSize,
              watchInfo ? 1 : 0,
              threadCtx.fvBuffer ? 1 : 0);
    return DCGM_ST_OK;
}

/*****************************************************************************/

const unsigned int DCGM_BLANK_ENTITY_ID = 0xFFFFFFFF;

std::optional<unsigned int> DcgmCacheManager::GetGpuIdForEntity(dcgm_field_entity_group_t entityGroupId,
                                                                dcgm_field_eid_t entityId)
{
    DcgmLockGuard dlg(m_mutex);
    switch (entityGroupId)
    {
        case DCGM_FE_GPU:
            return entityId;
        case DCGM_FE_GPU_I:
            for (auto const &gpu : m_gpus)
            {
                for (auto const &instance : gpu.instances)
                {
                    if (instance.GetInstanceId().id == entityId)
                    {
                        return gpu.gpuId;
                    };
                }
            }
            break;
        case DCGM_FE_GPU_CI:
            for (auto const &gpu : m_gpus)
            {
                for (auto const &instance : gpu.instances)
                {
                    if (instance.HasComputeInstance(DcgmNs::Mig::ComputeInstanceId { entityId }))
                    {
                        return gpu.gpuId;
                    }
                }
            }
            break;
        case DCGM_FE_VGPU:
            for (auto &gpu : m_gpus | std::views::take(m_numGpus))
            {
                for (dcgmcm_vgpu_info_p vgpu = gpu.vgpuList; vgpu != nullptr; vgpu = vgpu->next)
                {
                    if (vgpu->vgpuId.vgpuInstance == entityId)
                    {
                        return gpu.gpuId;
                    }
                }
            }
            break;
        default:
            return std::nullopt;
    }

    return std::nullopt;
}

/*****************************************************************************/
dcgm_field_eid_t DcgmCacheManager::GetComputeInstanceEntityId(
    unsigned int gpuId,
    DcgmNs::Mig::Nvml::ComputeInstanceId const &nvmlComputeInstanceId,
    DcgmNs::Mig::Nvml::GpuInstanceId const &nvmlGpuInstanceId)
{
    DCGM_LOG_DEBUG << "[CacheManager][MIG] Entering GetComputeInstanceEntityId(gpuId: " << gpuId
                   << ", nvmlComputeInstanceId: " << nvmlComputeInstanceId
                   << ", nvmlGpuInstanceId: " << nvmlGpuInstanceId << ")";

    {
        DcgmLockGuard dlg(m_mutex);
        for (auto const &instance : m_gpus[gpuId].instances)
        {
            if (instance.GetNvmlInstanceId() == nvmlGpuInstanceId)
            {
                auto val = instance.ConvertCIIdNvmlToDcgm(nvmlComputeInstanceId);
                if (!val)
                {
                    break;
                }
                return val.value().id;
            }
        }
    }

    DCGM_LOG_ERROR << "[CacheManager][MIG] Unable to find proper entityId for the given nvml values";
    return DCGM_BLANK_ENTITY_ID;
}

/*****************************************************************************/
dcgm_field_eid_t DcgmCacheManager::GetInstanceEntityId(unsigned int gpuId,
                                                       DcgmNs::Mig::Nvml::GpuInstanceId const &nvmlGpuInstanceId)
{
    DCGM_LOG_DEBUG << "[CacheManager][MIG] Entering GetInstanceEntityId(gpuId: " << gpuId
                   << ", nvmlGpuInstanceId: " << nvmlGpuInstanceId << ")";

    {
        DcgmLockGuard dlg(m_mutex);
        for (auto const &instance : m_gpus[gpuId].instances)
        {
            if (instance.GetNvmlInstanceId() == nvmlGpuInstanceId)
            {
                return instance.GetInstanceId().id;
            }
        }
    }

    DCGM_LOG_ERROR << "[CacheManager][MIG] Unable to find proper entityId for the given nvml values";
    return DCGM_BLANK_ENTITY_ID;
}

dcgmMigProfile_t DcgmCacheManager::GetInstanceProfile(unsigned int gpuId,
                                                      DcgmNs::Mig::Nvml::GpuInstanceId const &nvmlGpuInstanceId)
{
    DCGM_LOG_DEBUG << "[CacheManager][MIG] Entering GetInstanceProfile(gpuId: " << gpuId
                   << ", nvmlGpuInstanceId: " << nvmlGpuInstanceId << ")";
    {
        DcgmLockGuard dlg(m_mutex);
        for (auto const &instance : m_gpus[gpuId].instances)
        {
            if (instance.GetNvmlInstanceId() == nvmlGpuInstanceId)
            {
                return instance.GetMigProfileType();
            }
        }
    }

    DCGM_LOG_ERROR << "[CacheManager][MIG] Unable to find requested GPU Instance";
    return DcgmMigProfileNone;
}

/*****************************************************************************/
void DcgmCacheManager::GetProfModuleServicedEntities(std::vector<dcgmGroupEntityPair_t> &entities)
{
    if (m_forceProfMetricsThroughGpm)
    {
        DCGM_LOG_DEBUG << "Cleared entities[] due to m_forceProfMetricsThroughGpm == true";
        entities.clear();
        return;
    }

    auto endIt = std::remove_if(entities.begin(), entities.end(), [this](dcgmGroupEntityPair_t const &ePair) {
        return EntityPairSupportsGpm(ePair);
    });

    entities.erase(endIt, entities.end());
    log_debug("Number of entities serviced by Profiling: {}", entities.size());
}

/*****************************************************************************/
void DcgmCacheManager::NotifyMigUpdateSubscribers(unsigned int gpuId)
{
    dcgmMutexReturn_t mutexSt = dcgm_mutex_lock_me(m_mutex);

    std::vector<dcgmcmEventSubscription_t> localCopy(begin(m_subscriptions[DcgmcmEventTypeMigReconfigure]),
                                                     end(m_subscriptions[DcgmcmEventTypeMigReconfigure]));

    if (mutexSt != DCGM_MUTEX_ST_LOCKEDBYME)
        dcgm_mutex_unlock(m_mutex);

    for (auto &&entry : localCopy)
    {
        entry.fn.migCb(gpuId, entry.userData);
    }
}

/*****************************************************************************/
void DcgmCacheManager::RecordXidForGpu(unsigned int gpuId,
                                       dcgmcm_update_thread_t &threadCtx,
                                       long long eventData,
                                       nvmlReturn_t nvmlReturn,
                                       timelib64_t now)
{
    // If the instance and compute instance IDs are set to blank, that means the XID is
    // at the GPU level, so store it there.
    dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_XID_ERROR, 1);
    if (watchInfo == nullptr)
    {
        DCGM_LOG_ERROR << "Got watchInfo == null from GetEntityWatchInfo";
        return;
    }
    threadCtx.entityKey    = watchInfo->watchKey;
    threadCtx.watchInfo    = watchInfo;
    timelib64_t expireTime = 0;
    if (watchInfo->maxAgeUsec)
        expireTime = now - watchInfo->maxAgeUsec;

    /* Only update once we have a valid watchInfo. This is always NVML_SUCCESS
     * because of the for loop condition */
    watchInfo->lastStatus = nvmlReturn;

    AppendEntityInt64(threadCtx, eventData, 0, now, expireTime, true);
}

/*****************************************************************************/
void DcgmCacheManager::RecordXidForComputeInstance(unsigned int gpuId,
                                                   dcgmcm_update_thread_t &threadCtx,
                                                   nvmlEventData_t const &eventData,
                                                   nvmlReturn_t nvmlReturn,
                                                   timelib64_t now)
{
    using DcgmNs::Mig::Nvml::ComputeInstanceId;
    using DcgmNs::Mig::Nvml::GpuInstanceId;
    // The XID is for a compute instance, find and add it there
    dcgm_field_eid_t entityId = GetComputeInstanceEntityId(
        gpuId, ComputeInstanceId { eventData.computeInstanceId }, GpuInstanceId { eventData.gpuInstanceId });
    if (entityId != DCGM_BLANK_ENTITY_ID)
    {
        dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(DCGM_FE_GPU_CI, entityId, DCGM_FI_DEV_XID_ERROR, 1);
        if (watchInfo != nullptr)
        {
            threadCtx.entityKey    = watchInfo->watchKey;
            threadCtx.watchInfo    = watchInfo;
            timelib64_t expireTime = 0;
            if (watchInfo->maxAgeUsec)
            {
                expireTime = now - watchInfo->maxAgeUsec;
            }

            watchInfo->lastStatus = nvmlReturn;

            AppendEntityInt64(threadCtx, eventData.eventData, 0, now, expireTime, true);
        }
    }
    else
    {
        DCGM_LOG_DEBUG << "Somehow got XID error for compute instance " << eventData.computeInstanceId
                       << " and GPU instance " << eventData.gpuInstanceId << " (NVML IDs) which do not exist in DCGM";
    }
}

/*****************************************************************************/
void DcgmCacheManager::RecordXidForGpuInstance(unsigned int gpuId,
                                               dcgmcm_update_thread_t &threadCtx,
                                               nvmlEventData_t const &eventData,
                                               nvmlReturn_t nvmlReturn,
                                               timelib64_t now)
{
    using DcgmNs::Mig::Nvml::GpuInstanceId;
    // The XID is for a GPU instance, find and add it there
    dcgm_field_eid_t entityId = GetInstanceEntityId(gpuId, GpuInstanceId { eventData.gpuInstanceId });
    if (entityId != DCGM_BLANK_ENTITY_ID)
    {
        dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(DCGM_FE_GPU_I, entityId, DCGM_FI_DEV_XID_ERROR, 1);
        if (watchInfo != nullptr)
        {
            threadCtx.entityKey    = watchInfo->watchKey;
            threadCtx.watchInfo    = watchInfo;
            timelib64_t expireTime = 0;
            if (watchInfo->maxAgeUsec)
            {
                expireTime = now - watchInfo->maxAgeUsec;
            }

            watchInfo->lastStatus = nvmlReturn;

            AppendEntityInt64(threadCtx, eventData.eventData, 0, now, expireTime, true);
        }
    }
    else
    {
        DCGM_LOG_DEBUG << "Somehow got an XID error for GPU instance " << eventData.gpuInstanceId
                       << " (NVML ID) which does not exist in DCGM";
    }
}

/*****************************************************************************/
std::unordered_set<uint32_t> ReadEnvForFatalXids()
{
    std::unordered_set<uint32_t> defaultFatalXids = { 119 };
    ReadEnvXidAndUpdate("__DCGM_FATAL_XIDS__", defaultFatalXids);
    return defaultFatalXids;
}

/*****************************************************************************/
void DcgmCacheManager::UpdateLostGpus()
{
    nvmlReturn_t nvmlReturn;
    unsigned int attachedGpusCount = 0;
    unsigned int lostGpusCount     = 0;

    {
        DcgmLockGuard dlg(m_mutex);
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (gpu.status == DcgmEntityStatusOk)
            {
                attachedGpusCount++;
            }
        }
        // m_lostGpus is only updated within this function so that its size can be copied for later use.
        lostGpusCount = m_lostGpus.size();
    }

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return;
    }

    auto safeNvmlHandles = m_nvmlDriver->GetSafeNvmlHandles();
    if (safeNvmlHandles.is_error())
    {
        log_error("Got error {} from GetSafeNvmlHandles", (int)safeNvmlHandles.error());
        return;
    }
    auto const &safeNvmlHandlesValue = *safeNvmlHandles;
    unsigned int nvmlFoundGpusCount  = 0;
    for (auto &[handle, status] : safeNvmlHandlesValue)
    {
        if (status == DcgmEntityStatusOk)
        {
            nvmlFoundGpusCount++;
        }
    }

    if (attachedGpusCount == nvmlFoundGpusCount && lostGpusCount == 0)
    {
        // Nothing to update given NVML detects the cached number of GPUs,
        // and we do not need to check the status of any lost GPUs.
        return;
    }

    // Get list of GPU UUIDs currently reported by NVML
    struct nvml_updates_t
    {
        SafeNvmlHandle safeNvmlHandle;
        unsigned int nvmlIndex;
    };
    std::unordered_map<std::string, nvml_updates_t> detectedGpus;
    log_debug("Device count returned by NVML is {}", safeNvmlHandlesValue.size());
    for (unsigned int i = 0; i < safeNvmlHandlesValue.size(); i++)
    {
        auto &[handle, status] = safeNvmlHandlesValue[i];
        char uuid[128];

        if (status != DcgmEntityStatusOk)
        {
            continue;
        }

        nvmlReturn = m_nvmlDriver->NvmlDeviceGetUUID(handle, uuid, sizeof(uuid));
        if (nvmlReturn != NVML_SUCCESS)
        {
            log_debug("Got nvml error {} from nvmlDeviceGetUUID of nvmlIndex {}", (int)nvmlReturn, handle.nvmlIndex);
            continue;
        }
        log_debug("UUID of detected GPU with NVML index {} is : {}", handle.nvmlIndex, uuid);
        detectedGpus[uuid] = { handle, handle.nvmlIndex };
    }

    {
        DcgmLockGuard dlg(m_mutex);
        // Update status of GPUs missing from detectedGpus to DcgmEntityStatusLost (if
        // not already tracked), and restore status of lost GPUs to DcgmEntityStatusOk.
        // There is a possibility for a GPU to be injected after detectedGpus is
        // populated. In this case, the status of that GPU will be momentarily set to
        // DcgmEntityStatusLost, and the next update will reset it to DcgmEntityStatusOk.
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (!detectedGpus.contains(gpu.uuid))
            {
                if (gpu.status == DcgmEntityStatusOk && !m_lostGpus.contains(gpu.uuid))
                {
                    gpu.status = DcgmEntityStatusLost;
                    log_warning("GPU {} is lost. Updating status of GPU to: {}", gpu.gpuId, gpu.status);
                    m_lostGpus.insert(gpu.uuid);
                }
            }
            else
            {
                if (gpu.status == DcgmEntityStatusLost)
                {
                    gpu.status         = DcgmEntityStatusOk;
                    gpu.safeNvmlHandle = detectedGpus[gpu.uuid].safeNvmlHandle;
                    log_warning(
                        "A lost GPU {} has been redetected. Updating status of GPU to: {}", gpu.gpuId, gpu.status);
                    m_lostGpus.erase(gpu.uuid);
                }
            }
        }
    }
}

/*****************************************************************************/
void DcgmCacheManager::EventThreadMain(DcgmCacheManagerEventThread *eventThread)
{
    if (m_useGoeEventThread)
    {
        log_debug("Using GOE event thread");
        EventThreadMainV3(eventThread);
    }
    else
    {
        log_debug("Using legacy event thread");
        EventThreadMainV2(eventThread);
    }
}

/*****************************************************************************/
void DcgmCacheManager::EventThreadMainV2(DcgmCacheManagerEventThread *eventThread)
{
    static constexpr auto EVENT_LOOP_INTERVAL_SEC    = std::chrono::seconds { 1 };
    static constexpr auto eventLoopSleepIntervalUsec = DcgmNs::Timelib::ToLegacyTimestamp(EVENT_LOOP_INTERVAL_SEC);

    nvmlReturn_t nvmlReturn;
    nvmlEventData_t eventData = {};
    unsigned int nvmlGpuIndex;
    timelib64_t now;
    unsigned int gpuId;
    int numErrors          = 0;
    unsigned int timeoutMs = 0; // Do not block in the NVML event call
    dcgmcm_update_thread_t threadCtx;

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        // Do not log a message here - NVML not being loaded should be logged already, and this is called in a loop
        return;
    }

    if (!m_nvmlEventSetInitialized)
    {
        log_error("event set not initialized");
        TaskRunner::Stop(); /* Skip the next loop */
    }

    auto fatalXids         = ReadEnvForFatalXids();
    auto nextLostGpuUpdate = std::chrono::steady_clock::time_point::min();

    while (!eventThread->ShouldStop())
    {
        unsigned int updatedMigGpuId = DCGM_MAX_NUM_DEVICES;

        /* Clear fvBuffer if it exists */
        threadCtx.Clear();

        /* If we haven't allocated fvBuffer yet, do so only if there are any live subscribers */
        if (!threadCtx.fvBuffer && m_haveAnyLiveSubscribers)
        {
            /* Buffer live updates for subscribers */
            threadCtx.initFvBuffer();
        }

        std::vector<std::unique_ptr<KmsgXidData>> kmsgXids = m_kmsgThread->GetParsedKmsgXids();
        if (!kmsgXids.empty())
        {
            for (auto const &kmsgXid : kmsgXids)
            {
                if (!pciBusGpuIdMap.contains(dcgmStrToLower(kmsgXid->pciBdf)))
                {
                    log_error("PCI slot information parsed from /dev/kmsg is invalid: {}", kmsgXid->pciBdf);
                }
                else
                {
                    auto gpuId = pciBusGpuIdMap[kmsgXid->pciBdf];
                    RecordXidForGpu(gpuId, threadCtx, kmsgXid->xid, NVML_SUCCESS, kmsgXid->timestamp);
                    if (fatalXids.contains(kmsgXid->xid))
                    {
                        m_skipDriverCalls = true;
                        log_error(
                            "XID {} detected in /dev/kmsg. Hostengine restart required. Ensure nvidia-smi is responsive before attempting to restart the hostengine.",
                            kmsgXid->xid);
                    }
                    else
                    {
                        log_error("XID {} detected on GPU {}({}) in /dev/kmsg.", kmsgXid->xid, gpuId, kmsgXid->pciBdf);
                    }
                }
            }
        }
        if (!m_skipDriverCalls)
        {
            // Verify that all the GPUs being tracked by the CM are still detected by NVML.
            // Update status of GPUs that may have fallen off the bus.
            // Keep GPU discovery periodic while queued events drain without sleeping.
            if (std::chrono::steady_clock::now() >= nextLostGpuUpdate)
            {
                UpdateLostGpus();
                nextLostGpuUpdate = std::chrono::steady_clock::now() + EVENT_LOOP_INTERVAL_SEC;
            }

            if (!m_nvmlEventSetInitialized)
            {
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }

            nvmlReturn = m_nvmlDriver->NvmlEventSetWait_v2(m_nvmlEventSet, &eventData, timeoutMs);
            if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED || nvmlReturn == NVML_ERROR_FUNCTION_NOT_FOUND)
            {
                DCGM_LOG_DEBUG << "nvmlEventSetWait_v2 returned " << nvmlReturn << ". Calling nvmlEventSetWait";
                nvmlReturn = m_nvmlDriver->NvmlEventSetWait(m_nvmlEventSet, &eventData, timeoutMs);
            }
            if (nvmlReturn == NVML_ERROR_TIMEOUT)
            {
                // This happens often and is expected to. Only log if set to verbose to reduce noise
                DCGM_LOG_VERBOSE << "nvmlEventSetWait timeout.";
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue; /* We expect to get this 99.9% of the time. Keep on reading */
            }
            else if (nvmlReturn != NVML_SUCCESS)
            {
                log_warning("Got st {} from nvmlEventSetWait", (int)nvmlReturn);
                numErrors++;
                if (numErrors >= 1000)
                {
                    /* If we get an excessive number of errors, quit instead of spinning in a hot loop
                    this will cripple event reading, but it will prevent DCGM from using 100% CPU */
                    log_fatal("Quitting EventThreadMain() after {} errors.", numErrors);
                }
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }

            now = timelib_usecSince1970();

            // We can build safe nvml handle manually here is because the fact that we will stop event thread first
            // during the detach process. Therefore, it is impossible to have a generation mismatch.
            SafeNvmlHandle safeNvmlHandle = { eventData.device, 0, m_nvmlDriver->GetGeneration() };
            nvmlReturn                    = m_nvmlDriver->NvmlDeviceGetIndex(safeNvmlHandle, &nvmlGpuIndex);
            if (nvmlReturn != NVML_SUCCESS)
            {
                log_warning("Unable to convert device handle to index");
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }

            auto gpuIdOpt = NvmlIndexToGpuId(nvmlGpuIndex);
            if (!gpuIdOpt)
            {
                log_warning("failed to get the gpu id from nvml index: {}.", nvmlGpuIndex);
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }

            gpuId = *gpuIdOpt;
            log_debug("Got nvmlEvent {} for gpuId {}", eventData.eventType, gpuId);

            ProcessNvmlEvent(eventData, gpuId, threadCtx, now, updatedMigGpuId);

            if (threadCtx.fvBuffer)
            {
                UpdateFvSubscribers(threadCtx);
            }

            if (updatedMigGpuId != DCGM_MAX_NUM_DEVICES)
            {
                NotifyMigUpdateSubscribers(updatedMigGpuId);
            }
        }
        else
        {
            eventThread->Sleep(eventLoopSleepIntervalUsec);
        }
    }
}

/*****************************************************************************/
std::optional<unsigned int> DcgmCacheManager::GetGpuIdFromUuid(std::string_view uuid) const
{
    DcgmLockGuard dlg(m_mutex);
    for (auto const &gpu : m_gpus | std::views::take(m_numGpus))
    {
        if (uuid == gpu.uuid)
        {
            return gpu.gpuId;
        }
    }
    return std::nullopt;
}

/*****************************************************************************/
void DcgmCacheManager::ProcessNvmlEvent(nvmlEventData_t const &eventData,
                                        unsigned int gpuId,
                                        dcgmcm_update_thread_t &threadCtx,
                                        timelib64_t now,
                                        unsigned int &updatedMigGpuId)
{
    static constexpr auto migReconfigDelayTimeout = DcgmNs::Timelib::ToLegacyTimestamp(std::chrono::seconds { 10 });

    switch (eventData.eventType)
    {
        case nvmlEventTypeXidCriticalError:
            if (!m_driverIsR450OrNewer || !IsGpuMigEnabled(gpuId))
            {
                RecordXidForGpu(gpuId, threadCtx, eventData.eventData, NVML_SUCCESS, now);
            }
            else if (eventData.gpuInstanceId == DCGM_BLANK_ENTITY_ID
                     && eventData.computeInstanceId == DCGM_BLANK_ENTITY_ID)
            {
                RecordXidForGpu(gpuId, threadCtx, eventData.eventData, NVML_SUCCESS, now);
            }
            else if (eventData.computeInstanceId != DCGM_BLANK_ENTITY_ID)
            {
                RecordXidForComputeInstance(gpuId, threadCtx, eventData, NVML_SUCCESS, now);
            }
            else
            {
                RecordXidForGpuInstance(gpuId, threadCtx, eventData, NVML_SUCCESS, now);
            }
            break;

        case nvmlEventMigConfigChange:
        {
            updatedMigGpuId = gpuId;

            dcgmMutexReturn_t mutexSt = dcgm_mutex_lock_me(m_mutex);
            // If the user has requested that we delay processing this event within a reasonable timeout, then do so.
            dcgmReturn_t ret = DCGM_ST_OK;
            if (now - m_delayedMigReconfigProcessingTimestamp >= migReconfigDelayTimeout)
            {
                ClearGpuMigInfo(m_gpus[gpuId]);
                ret = InitializeGpuInstances(m_gpus[gpuId]);
            }
            if (mutexSt != DCGM_MUTEX_ST_LOCKEDBYME)
            {
                dcgm_mutex_unlock(m_mutex);
            }

            if (ret != DCGM_ST_OK)
            {
                DCGM_LOG_ERROR << "Could not re-initialize MIG information for GPU " << gpuId << ": "
                               << errorString(ret);
            }
            break;
        }

        default:
            log_warning("Unhandled event type {:X}", eventData.eventType);
            break;
    }
}

/*****************************************************************************/
bool DcgmCacheManager::ShouldRecordXidEvent(unsigned int gpuId,
                                            unsigned long long xidCode,
                                            XidEventSource source,
                                            std::chrono::steady_clock::time_point observedAt)
{
    auto &unmatchedEvents = m_unmatchedXidEvents[gpuId];

    std::erase_if(unmatchedEvents, [observedAt](UnmatchedXidEvent const &event) {
        return observedAt - event.observedAt > c_xidDedupWindow;
    });

    bool duplicateFound = false;
    DcgmNs::Utils::EraseIf(unmatchedEvents, [&duplicateFound, xidCode, source](UnmatchedXidEvent const &event) {
        if (duplicateFound)
        {
            return false;
        }

        duplicateFound = event.xidCode == xidCode && event.source != source;
        return duplicateFound;
    });
    if (duplicateFound)
    {
        log_debug("Matched duplicate XID {} for gpuId {} across the legacy and GOE event APIs", xidCode, gpuId);
        return false;
    }

    if (unmatchedEvents.size() == c_maxUnmatchedXidEventsPerGpu)
    {
        unmatchedEvents.pop_front();
    }
    unmatchedEvents.push_back(UnmatchedXidEvent {
        .xidCode    = xidCode,
        .source     = source,
        .observedAt = observedAt,
    });
    return true;
}

/*****************************************************************************/
std::optional<unsigned int> DcgmCacheManager::GetGoeLegacyXid(nvmlEventSetGetContextInfo_v1_t const &contextInfo,
                                                              unsigned int gpuId)
{
    nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1_t legacyXidContext {
        .index   = contextInfo.index,
        .xidCode = 0,
    };
    auto nvmlReturn
        = m_nvmlDriver->NvmlEventSetGetGpuOperationalEventContextLegacyXid_v1(m_nvmlEventSet, &legacyXidContext);
    if (nvmlReturn == NVML_ERROR_NOT_FOUND || nvmlReturn == NVML_ERROR_NOT_SUPPORTED
        || nvmlReturn == NVML_ERROR_FUNCTION_NOT_FOUND)
    {
        // Driver 616.15 returns NOT_FOUND for valid legacy-XID contexts due to a bad size check;
        // older drivers may not provide the decoded accessor.
        log_debug("Falling back to raw GOE legacy XID context {} for gpuId {}", contextInfo.index, gpuId);

        unsigned int constexpr maxAllowedPayloadSize = 4096;
        if (contextInfo.dataSize < sizeof(legacyXidContext.xidCode) || contextInfo.dataSize > maxAllowedPayloadSize)
        {
            log_warning("GOE legacy XID context {} for gpuId {} has invalid payload size {}",
                        contextInfo.index,
                        gpuId,
                        contextInfo.dataSize);
            return std::nullopt;
        }

        std::vector<std::byte> rawPayload(contextInfo.dataSize);
        nvmlEventSetGetContextData_v1_t contextData {
            .data     = rawPayload.data(),
            .index    = contextInfo.index,
            .dataSize = static_cast<unsigned int>(rawPayload.size()),
        };
        nvmlReturn = m_nvmlDriver->NvmlEventSetGetContextData_v1(m_nvmlEventSet, &contextData);
        if (nvmlReturn != NVML_SUCCESS)
        {
            log_warning("Failed to get raw GOE legacy XID fallback context {} for gpuId {}: {}",
                        contextInfo.index,
                        gpuId,
                        nvmlReturn);
            return std::nullopt;
        }

        std::memcpy(&legacyXidContext.xidCode, rawPayload.data(), sizeof(legacyXidContext.xidCode));
    }
    else if (nvmlReturn != NVML_SUCCESS)
    {
        log_warning(
            "Failed to get decoded GOE legacy XID context {} for gpuId {}: {}", contextInfo.index, gpuId, nvmlReturn);
        return std::nullopt;
    }

    return legacyXidContext.xidCode;
}

/*****************************************************************************/
void DcgmCacheManager::EventThreadMainV3(DcgmCacheManagerEventThread *eventThread)
{
    static constexpr auto EVENT_LOOP_INTERVAL_SEC    = std::chrono::seconds { 1 };
    static constexpr auto eventLoopSleepIntervalUsec = DcgmNs::Timelib::ToLegacyTimestamp(EVENT_LOOP_INTERVAL_SEC);

    int numErrors          = 0;
    unsigned int timeoutMs = 0; // Do not block in the NVML event call
    dcgmcm_update_thread_t threadCtx;

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return;
    }

    if (!m_nvmlEventSetInitialized)
    {
        log_error("event set not initialized");
        TaskRunner::Stop();
    }

    auto fatalXids         = ReadEnvForFatalXids();
    auto nextLostGpuUpdate = std::chrono::steady_clock::time_point::min();

    while (!eventThread->ShouldStop())
    {
        unsigned int updatedMigGpuId = DCGM_MAX_NUM_DEVICES;

        threadCtx.Clear();
        if (!threadCtx.fvBuffer && m_haveAnyLiveSubscribers)
        {
            threadCtx.initFvBuffer();
        }

        std::vector<std::unique_ptr<KmsgXidData>> kmsgXids = m_kmsgThread->GetParsedKmsgXids();
        for (auto const &kmsgXid : kmsgXids)
        {
            if (!pciBusGpuIdMap.contains(dcgmStrToLower(kmsgXid->pciBdf)))
            {
                log_error("PCI slot information parsed from /dev/kmsg is invalid: {}", kmsgXid->pciBdf);
                continue;
            }

            auto gpuId = pciBusGpuIdMap[kmsgXid->pciBdf];
            RecordXidForGpu(gpuId, threadCtx, kmsgXid->xid, NVML_SUCCESS, kmsgXid->timestamp);
            if (fatalXids.contains(kmsgXid->xid))
            {
                m_skipDriverCalls = true;
                log_error(
                    "XID {} detected in /dev/kmsg. Hostengine restart required. Ensure nvidia-smi is responsive before attempting to restart the hostengine.",
                    kmsgXid->xid);
            }
            else
            {
                log_error("XID {} detected on GPU {}({}) in /dev/kmsg.", kmsgXid->xid, gpuId, kmsgXid->pciBdf);
            }
        }

        if (!m_skipDriverCalls)
        {
            // Keep GPU discovery periodic while queued events drain without sleeping.
            if (std::chrono::steady_clock::now() >= nextLostGpuUpdate)
            {
                UpdateLostGpus();
                nextLostGpuUpdate = std::chrono::steady_clock::now() + EVENT_LOOP_INTERVAL_SEC;
            }

            if (!m_nvmlEventSetInitialized)
            {
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }

            nvmlEventSetWait_v3_t eventData {};
            eventData.timeoutMs     = timeoutMs;
            nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlEventSetWait_v3(m_nvmlEventSet, &eventData);
            if (nvmlReturn == NVML_ERROR_TIMEOUT)
            {
                DCGM_LOG_VERBOSE << "nvmlEventSetWait_v3 timeout.";
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }
            else if (nvmlReturn != NVML_SUCCESS)
            {
                log_warning("Got st {} from nvmlEventSetWait_v3", static_cast<int>(nvmlReturn));
                numErrors++;
                if (numErrors >= 1000)
                {
                    log_fatal("Quitting EventThreadMainV3() after {} errors.", numErrors);
                    return;
                }
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }

            auto const uuidLength = strnlen(eventData.uuid, sizeof(eventData.uuid));
            auto const gpuId      = GetGpuIdFromUuid(std::string_view { eventData.uuid, uuidLength });
            if (!gpuId)
            {
                log_warning("Failed to get the gpu id from NVML event UUID '{}'.",
                            std::string_view { eventData.uuid, uuidLength });
                eventThread->Sleep(eventLoopSleepIntervalUsec);
                continue;
            }

            auto const receivedAt        = timelib_usecSince1970();
            bool const isFutureTimestamp = eventData.timestampUsec > static_cast<unsigned long long>(receivedAt);
            // Default to host receipt time when the event timestamp is zero or in the future (DCGM-8352).
            timelib64_t const eventTimestamp = eventData.timestampUsec == 0 || isFutureTimestamp
                                                   ? receivedAt
                                                   : static_cast<timelib64_t>(eventData.timestampUsec);
            if (isFutureTimestamp)
            {
                log_debug("NVML event for gpuId {} has future timestamp {} usec; using host receipt time {} usec.",
                          *gpuId,
                          eventData.timestampUsec,
                          receivedAt);
            }
            // Event timestamps use wall-clock time; XID deduplication uses monotonic time to avoid host-clock
            // adjustments.
            auto const observedAt = std::chrono::steady_clock::now();

            switch (eventData.dataType)
            {
                case NVML_EVENT_DATA_TYPE_NVML_EVENT:
                {
                    nvmlEventData_t legacyEvent {
                        .device            = nullptr,
                        .eventType         = eventData.eventType,
                        .eventData         = eventData.eventData,
                        .gpuInstanceId     = eventData.gpuInstanceId,
                        .computeInstanceId = eventData.computeInstanceId,
                    };
                    log_debug("Got nvmlEvent {} for gpuId {}", legacyEvent.eventType, *gpuId);
                    if (legacyEvent.eventType == nvmlEventTypeXidCriticalError
                        && !ShouldRecordXidEvent(*gpuId, legacyEvent.eventData, XidEventSource::Legacy, observedAt))
                    {
                        break;
                    }
                    ProcessNvmlEvent(legacyEvent, *gpuId, threadCtx, eventTimestamp, updatedMigGpuId);
                    break;
                }
                case NVML_EVENT_DATA_TYPE_GPU_OPERATIONAL_EVENT:
                {
                    nvmlEventSetGetContextCount_v1_t contextCount {};
                    nvmlReturn = m_nvmlDriver->NvmlEventSetGetContextCount_v1(m_nvmlEventSet, &contextCount);
                    if (nvmlReturn != NVML_SUCCESS)
                    {
                        log_warning("Failed to get GOE context count for gpuId {}: {}", *gpuId, nvmlReturn);
                        break;
                    }

                    for (unsigned int index = 0; index < contextCount.count; ++index)
                    {
                        nvmlEventSetGetContextInfo_v1_t contextInfo {};
                        contextInfo.index = index;
                        nvmlReturn        = m_nvmlDriver->NvmlEventSetGetContextInfo_v1(m_nvmlEventSet, &contextInfo);
                        if (nvmlReturn != NVML_SUCCESS)
                        {
                            log_warning("Failed to get GOE context {} for gpuId {}: {}", index, *gpuId, nvmlReturn);
                            continue;
                        }
                        if (contextInfo.nvmlGpuOperationalEventContextType
                            != NVML_GPU_OPERATIONAL_EVENT_CONTEXT_TYPE_LEGACY_XID)
                        {
                            continue;
                        }

                        auto const xidCode = GetGoeLegacyXid(contextInfo, *gpuId);
                        if (!xidCode)
                        {
                            continue;
                        }
                        log_debug("Got GOE legacy XID {} for gpuId {}", *xidCode, *gpuId);
                        if (ShouldRecordXidEvent(*gpuId, *xidCode, XidEventSource::Goe, observedAt))
                        {
                            RecordXidForGpu(*gpuId, threadCtx, *xidCode, NVML_SUCCESS, eventTimestamp);
                        }
                    }
                    break;
                }
                default:
                    log_warning("Unhandled NVML event data type {}", eventData.dataType);
                    break;
            }

            if (threadCtx.fvBuffer)
            {
                UpdateFvSubscribers(threadCtx);
            }

            if (updatedMigGpuId != DCGM_MAX_NUM_DEVICES)
            {
                NotifyMigUpdateSubscribers(updatedMigGpuId);
            }
        }
        else
        {
            eventThread->Sleep(eventLoopSleepIntervalUsec);
        }
    }
}

/*****************************************************************************/
bool DcgmCacheManager::ShouldSkipDriverCalls() const
{
    return m_skipDriverCalls.load(std::memory_order_acquire);
}

bool IsAllGpusMetaGroup(dcgmGpuGrp_t groupId)
{
    switch (groupId)
    {
        case DCGM_GROUP_ALL_GPUS:
            return true;
        case DCGM_GROUP_ALL_NVSWITCHES:
        // The following meta groups are not implemented yet,
        // i.e., I cannot watch fields on them.
        case DCGM_GROUP_ALL_INSTANCES:
        case DCGM_GROUP_ALL_COMPUTE_INSTANCES:
        case DCGM_GROUP_ALL_ENTITIES:
        default:
            return false;
    }
    return false;
}

void DcgmCacheManager::AddMetaGroupWatchedField(dcgmGpuGrp_t groupId,
                                                unsigned short fieldId,
                                                timelib64_t monitorIntervalUsec,
                                                double maxSampleAge,
                                                int maxKeepSamples,
                                                DcgmWatcher watcher)
{
    if (!IsAllGpusMetaGroup(groupId))
    {
        return;
    }

    DcgmWatchedFieldInfo watchedFieldInfo { fieldId, monitorIntervalUsec, maxSampleAge, maxKeepSamples, watcher };
    DcgmLockGuard dlg(m_mutex);
    for (auto &watchedField : m_metaGroupWatchedFields[groupId])
    {
        if (watchedField.fieldId == fieldId && watchedField.watcher == watcher)
        {
            watchedField = watchedFieldInfo;
            return;
        }
    }
    m_metaGroupWatchedFields[groupId].push_back(watchedFieldInfo);
}

void DcgmCacheManager::RemoveMetaGroupWatchedField(dcgmGpuGrp_t groupId, unsigned short fieldId, DcgmWatcher watcher)
{
    if (!IsAllGpusMetaGroup(groupId))
    {
        return;
    }

    DcgmLockGuard dlg(m_mutex);
    for (auto it = m_metaGroupWatchedFields[groupId].begin(); it != m_metaGroupWatchedFields[groupId].end();)
    {
        if (it->fieldId == fieldId && it->watcher == watcher)
        {
            it = m_metaGroupWatchedFields[groupId].erase(it);
        }
        else
        {
            it++;
        }
    }
}

/*****************************************************************************/
void DcgmCacheManager::RecordBindUnbindEvent(dcgmBindUnbindEventState_t state)
{
    dcgmcm_watch_info_p watchInfo = GetEntityWatchInfo(DCGM_FE_NONE, DCGM_FE_NONE, DCGM_FI_SYSTEM_GPU_BIND_EVENT, 1);
    if (watchInfo == nullptr)
    {
        log_error("Got watchInfo == null from GetEntityWatchInfo");
        return;
    }

    dcgmcm_update_thread_t threadCtx;
    threadCtx.entityKey    = watchInfo->watchKey;
    threadCtx.watchInfo    = watchInfo;
    timelib64_t expireTime = 0;
    timelib64_t now        = timelib_usecSince1970();
    if (watchInfo->maxAgeUsec)
    {
        expireTime = now - watchInfo->maxAgeUsec;
    }
    AppendEntityInt64(threadCtx, state, 0, now, expireTime, true);
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::CacheTopologyAffinity(dcgmcm_update_thread_t &threadCtx,
                                                     timelib64_t now,
                                                     timelib64_t expireTime)
{
    dcgmAffinity_t affinity = {};

    PopulateTopologyAffinity(*m_nvmlDriver, GetTopologyHelper(), affinity);

    AppendEntityBlob(threadCtx, &affinity, sizeof(dcgmAffinity_t), now, expireTime);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::CacheTopologyNvLink(dcgmcm_update_thread_t &threadCtx,
                                                   timelib64_t now,
                                                   timelib64_t expireTime)
{
    dcgmTopology_t *topology_p = NULL;
    unsigned int topologySize  = 0;
    dcgmReturn_t ret = PopulateTopologyNvLink(*m_nvmlDriver, GetTopologyHelper(true), &topology_p, topologySize);

    if (ret == DCGM_ST_NOT_SUPPORTED && threadCtx.watchInfo)
    {
        threadCtx.watchInfo->lastStatus = NVML_ERROR_NOT_SUPPORTED;
    }

    AppendEntityBlob(threadCtx, topology_p, topologySize, now, expireTime);

    if (topology_p != NULL)
        free(topology_p);

    return ret;
}

dcgmReturn_t DcgmCacheManager::GetFMStatusFromStruct(nvmlGpuFabricInfoV_t const &gpuFabricInfo,
                                                     dcgmFabricManagerStatus_t &status,
                                                     uint64_t &fmError)
{
    // Only set an fmError if the state is completed and an error was found
    fmError = DCGM_INT64_BLANK;

    switch (gpuFabricInfo.state)
    {
        case NVML_GPU_FABRIC_STATE_NOT_SUPPORTED:
            status = DcgmFMStatusNotSupported;
            break;
        case NVML_GPU_FABRIC_STATE_NOT_STARTED:
            status = DcgmFMStatusNotStarted;
            break;
        case NVML_GPU_FABRIC_STATE_IN_PROGRESS:
            status = DcgmFMStatusInProgress;
            break;
        case NVML_GPU_FABRIC_STATE_COMPLETED:
            if (gpuFabricInfo.status == NVML_SUCCESS)
            {
                status  = DcgmFMStatusSuccess;
                fmError = DCGM_ST_OK;
            }
            else
            {
                status  = DcgmFMStatusFailure;
                fmError = DcgmNs::Utils::NvmlReturnToDcgmReturn(gpuFabricInfo.status);
            }
            break;
        default:
            log_error("Unrecognized fabric manager state returned from NVML: {}", gpuFabricInfo.state);
            status = DcgmFMStatusUnrecognized;
            return DCGM_ST_BADPARAM;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetGpuId(unsigned int entityGroupId, unsigned int entityId, unsigned int &gpuId)
{
    dcgmReturn_t ret = DCGM_ST_OK;

    switch (entityGroupId)
    {
        case DCGM_FE_GPU_I:
        {
            ret = m_migManager.GetGpuIdFromInstanceId(DcgmNs::Mig::GpuInstanceId { entityId }, gpuId);
            break;
        }

        case DCGM_FE_GPU_CI:
        {
            ret = m_migManager.GetGpuIdFromComputeInstanceId(DcgmNs::Mig::ComputeInstanceId { entityId }, gpuId);
            break;
        }

        case DCGM_FE_GPU:
        default:
            // Just copy the entityId
            gpuId = entityId;
            break;
    }

    return ret;
}

/*****************************************************************************/
void DcgmCacheManager::GenerateCudaVisibleDevicesValue(unsigned int gpuId,
                                                       unsigned int entityGroupId,
                                                       unsigned int entityId,
                                                       std::stringstream &valbuf)
{
    valbuf.str("");

    std::unique_ptr<DcgmLockGuard> lockGuard = std::make_unique<DcgmLockGuard>(m_mutex);
    switch (entityGroupId)
    {
        case DCGM_FE_GPU:
        {
            if (entityId >= m_numGpus)
            {
                lockGuard.reset(nullptr);
                valbuf << "Invalid GPU id: " << entityId;
                DCGM_LOG_ERROR << "Cannot create CUDA_VISIBLE_DEVICES value for GPU: " << valbuf.str();
            }
            else
            {
                const char *uuid = m_gpus[gpuId].uuid;

                if (std::strncmp(uuid, "GPU-", 4) == 0)
                {
                    uuid += 4;
                }

                if (IsGpuMigEnabled(gpuId))
                {
                    valbuf << "MIG-";
                }

                valbuf << "GPU-" << uuid;
            }
            break;
        }
        case DCGM_FE_GPU_I:
        {
            unsigned int localGIIndex = entityId % m_gpus[gpuId].maxGpcs;
            const char *uuid          = m_gpus[gpuId].uuid;

            if (std::strncmp(uuid, "GPU-", 4) == 0)
            {
                uuid += 4;
            }

            valbuf << "MIG-GPU-" << uuid << "/" << m_gpus[gpuId].instances[localGIIndex].GetNvmlInstanceId().id;
            break;
        }
        case DCGM_FE_GPU_CI:
        {
            DcgmNs::Mig::GpuInstanceId gpuInstanceId {};
            dcgmReturn_t ret
                = m_migManager.GetCIParentIds(DcgmNs::Mig::ComputeInstanceId { entityId }, gpuId, gpuInstanceId);
            if (ret != DCGM_ST_OK)
            {
                lockGuard.reset(nullptr);
                valbuf << errorString(ret);
                DCGM_LOG_ERROR << "Cannot create CUDA_VISIBLE_DEVICES value for compute instance " << entityId << ": "
                               << valbuf.str();
            }
            else
            {
                unsigned int localGIIndex = gpuInstanceId.id % m_gpus[gpuId].maxGpcs;
                dcgmcm_gpu_compute_instance_t ci {};
                ret = m_gpus[gpuId].instances[localGIIndex].GetComputeInstanceById(
                    DcgmNs::Mig::ComputeInstanceId { entityId }, ci);
                if (ret == DCGM_ST_OK)
                {
                    const char *uuid = m_gpus[gpuId].uuid;

                    if (std::strncmp(uuid, "GPU-", 4) == 0)
                    {
                        uuid += 4;
                    }

                    valbuf << "MIG-GPU-" << uuid << "/" << m_gpus[gpuId].instances[localGIIndex].GetNvmlInstanceId().id
                           << "/" << ci.nvmlComputeInstanceId.id;
                }
                else
                {
                    lockGuard.reset(nullptr);
                    valbuf << errorString(ret);
                    DCGM_LOG_ERROR << "Cannot create CUDA_VISIBLE_DEVICES value for compute instance " << entityId
                                   << ": " << valbuf.str();
                }
            }
            break;
        }

        default:
            lockGuard.reset(nullptr);
            valbuf << "Unsupported";
            break;
    }
}

static std::string getGuidString(const std::array<unsigned char, 16> &guid)
{
    return fmt::format("{:02x}{:02x}{:02x}{:02x}-"
                       "{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-"
                       "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                       guid[0],
                       guid[1],
                       guid[2],
                       guid[3],
                       guid[4],
                       guid[5],
                       guid[6],
                       guid[7],
                       guid[8],
                       guid[9],
                       guid[10],
                       guid[11],
                       guid[12],
                       guid[13],
                       guid[14],
                       guid[15]);
}

dcgmReturn_t DcgmCacheManager::ReadFabricManagerStatusField(dcgmcm_update_thread_t &threadCtx,
                                                            SafeNvmlHandle nvmlDevice,
                                                            dcgm_field_meta_p fieldMeta,
                                                            timelib64_t now,
                                                            timelib64_t expireTime)
{
    nvmlGpuFabricInfoV_t gpuFabricInfo {};
    gpuFabricInfo.version   = m_driverSupportsFabricInfoV3 ? nvmlGpuFabricInfo_v3 : nvmlGpuFabricInfo_v2;
    nvmlReturn_t nvmlReturn = (nvmlDevice.nvmlDevice == nullptr)
                                  ? NVML_ERROR_INVALID_ARGUMENT
                                  : m_nvmlDriver->NvmlDeviceGetGpuFabricInfoV(nvmlDevice, &gpuFabricInfo);

    if (m_driverSupportsFabricInfoV3
        && (nvmlReturn == NVML_ERROR_ARGUMENT_VERSION_MISMATCH || nvmlReturn == NVML_ERROR_FUNCTION_NOT_FOUND))
    {
        log_debug("The v3 Fabric Info struct is not supported by the driver, falling back to v2.");
        m_driverSupportsFabricInfoV3 = false;
        gpuFabricInfo.version        = nvmlGpuFabricInfo_v2;
        nvmlReturn                   = m_nvmlDriver->NvmlDeviceGetGpuFabricInfoV(nvmlDevice, &gpuFabricInfo);
    }

    if (threadCtx.watchInfo)
    {
        threadCtx.watchInfo->lastStatus = nvmlReturn;
    }

    if (nvmlReturn == NVML_SUCCESS)
    {
        if (fieldMeta->fieldId == DCGM_FI_DEV_FABRIC_CLUSTER_UUID)
        {
            std::array<unsigned char, 16> uuid;
            std::copy(std::begin(gpuFabricInfo.clusterUuid), std::end(gpuFabricInfo.clusterUuid), std::begin(uuid));
            std::string uuidStr = getGuidString(uuid);
            AppendEntityString(threadCtx, uuidStr.c_str(), now, expireTime);
        }
        else if (fieldMeta->fieldId == DCGM_FI_DEV_FABRIC_CLIQUE_ID)
        {
            AppendEntityInt64(threadCtx, gpuFabricInfo.cliqueId, 0, now, expireTime);
        }
        else if (fieldMeta->fieldId == DCGM_FI_DEV_FABRIC_HEALTH_MASK)
        {
            AppendEntityInt64(threadCtx, gpuFabricInfo.healthMask, 0, now, expireTime);
        }
        else if (fieldMeta->fieldId == DCGM_FI_DEV_FABRIC_HEALTH_SUMMARY)
        {
            if (gpuFabricInfo.version == nvmlGpuFabricInfo_v3)
            {
                AppendEntityInt64(threadCtx, gpuFabricInfo.healthSummary, 0, now, expireTime);
            }
            else
            {
                log_debug("v3 health summary field is not supported, reporting NOT_SUPPORTED.");
                AppendEntityInt64(threadCtx, DCGM_INT64_NOT_SUPPORTED, 0, now, expireTime);
            }
        }
        else
        {
            dcgmFabricManagerStatus_t status;
            uint64_t fmError;

            // Either FM status or failure code
            dcgmReturn_t ret = GetFMStatusFromStruct(gpuFabricInfo, status, fmError);

            if (ret == DCGM_ST_OK)
            {
                if (fieldMeta->fieldId == DCGM_FI_DEV_FABRIC_MANAGER_STATUS)
                {
                    AppendEntityInt64(threadCtx, (long long)status, 0, now, expireTime);
                }
                else
                {
                    AppendEntityInt64(threadCtx, (long long)fmError, 0, now, expireTime);
                }
            }
            else
            {
                AppendEntityInt64(threadCtx, ret, 0, now, expireTime);
                log_error("Couldn't read the fabric manager status from NVML: {}", errorString(ret));
                return ret;
            }
        }
    }
    else if (nvmlReturn == NVML_ERROR_FUNCTION_NOT_FOUND)
    {
        log_debug("This version of NVML doesn't support querying the fabric manager status.");
        // Status field sets the value to DcgmFMStatusNvmlTooOld for NVML_ERROR_FUNCTION_NOT_FOUND error. Others set the
        // value to blank.
        if (fieldMeta->fieldId == DCGM_FI_DEV_FABRIC_MANAGER_STATUS)
        {
            AppendEntityInt64(threadCtx, DcgmFMStatusNvmlTooOld, 0, now, expireTime);
        }
        else
        {
            InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, nvmlReturn, expireTime);
        }
    }
    else
    {
        log_debug("Couldn't read field {}; received NVML error {}", fieldMeta->tag, nvmlReturn);
        InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, nvmlReturn, expireTime);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::CreateNvlinkP2PStatusBitmap(SafeNvmlHandle nvmlDevice,
                                                           unsigned int sourceGpuId,
                                                           long long &p2pBitmap,
                                                           nvmlReturn_t &nvmlReturn)
{
    auto const activeGpuHandles  = GetActiveGpuHandles();
    nvmlGpuP2PStatus_t p2pStatus = NVML_P2P_STATUS_UNKNOWN;

    p2pBitmap = 0;

    for (unsigned int i = 0; i < activeGpuHandles.size(); i++)
    {
        auto &[gpuId, safeNvmlHandle] = activeGpuHandles[i];
        if (nvmlDevice.nvmlDevice == safeNvmlHandle.nvmlDevice)
        {
            continue;
        }

        nvmlReturn
            = m_nvmlDriver->NvmlDeviceGetP2PStatus(nvmlDevice, safeNvmlHandle, NVML_P2P_CAPS_INDEX_NVLINK, &p2pStatus);
        if (nvmlReturn != NVML_SUCCESS)
        {
            log_error("nvmlDeviceGetP2PStatus returned {} when source GPU {} and target GPU {}",
                      nvmlReturn,
                      sourceGpuId,
                      gpuId);
            return (DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn));
        }
        else if (p2pStatus == NVML_P2P_STATUS_OK)
        {
            p2pBitmap |= 0x1 << gpuId;
        }
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::CreateNvlinkP2PStatus(SafeNvmlHandle nvmlDevice,
                                                     dcgmNvLinkGpuP2PStatus_t linkStatus[DCGM_MAX_NUM_DEVICES])
{
    nvmlGpuP2PStatus_t p2pStatus = NVML_P2P_STATUS_UNKNOWN;
    auto numGpus                 = m_numGpus;

    if (numGpus > DCGM_MAX_NUM_DEVICES)
    {
        numGpus = DCGM_MAX_NUM_DEVICES;
        log_warning(
            "CreateNvlinkP2PStatus when too many GPUs: {}, truncating to max {}.", numGpus, DCGM_MAX_NUM_DEVICES);
    }

    for (unsigned int i = 0; i < numGpus; i++)
    {
        linkStatus[i] = DcgmNvLinkP2pStatusNotSupported;
    }
    auto const activeGpuHandles = GetActiveGpuHandles();
    for (unsigned int i = 0; i < activeGpuHandles.size(); i++)
    {
        auto &[gpuId, safeNvmlHandle] = activeGpuHandles[i];
        if (nvmlDevice.nvmlDevice == safeNvmlHandle.nvmlDevice || gpuId >= DCGM_MAX_NUM_DEVICES)
        {
            continue;
        }

        auto nvmlReturn
            = m_nvmlDriver->NvmlDeviceGetP2PStatus(nvmlDevice, safeNvmlHandle, NVML_P2P_CAPS_INDEX_NVLINK, &p2pStatus);

        if (nvmlReturn != NVML_SUCCESS)
        {
            log_warning("CreateNvlinkP2PStatus call to nvmlDeviceGetP2PStatus for {} to {} failed with {}.",
                        nvmlDevice.nvmlIndex,
                        safeNvmlHandle.nvmlIndex,
                        nvmlReturn);
            return (DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn));
        }
        else
        {
            /* The DCGM enum mirrors the NVML enum. */
            linkStatus[gpuId] = (dcgmNvLinkGpuP2PStatus_t)p2pStatus;
        }
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::CreateAllNvlinksP2PStatus(dcgmNvLinkP2PStatus_t &status)
{
    auto numGpus      = status.numGpus;
    auto queryAllGpus = numGpus == 0;

    if (queryAllGpus || (numGpus > m_numGpus))
    {
        numGpus = m_numGpus; /* Zero is a wildcard for all. */

        if (!queryAllGpus)
        {
            log_warning("CreateAllNvlinksP2PStatus called for too many GPUs: {}, truncating to max {}.",
                        numGpus,
                        DCGM_MAX_NUM_DEVICES);
        }
    }

    if (numGpus > DCGM_MAX_NUM_DEVICES)
    {
        numGpus = DCGM_MAX_NUM_DEVICES;
        log_warning("CreateAllNvlinksP2PStatus called when too many GPUs: {}, truncating to max {}.",
                    numGpus,
                    DCGM_MAX_NUM_DEVICES);
    }

    /**
     * If we were called with a request for no GPUs, we interpreted as a request
     * for ALL GPUs, and return both the number of GPUs for which we got data
     * (i.e. all of them), as well as the GPU Ids of each GPU. If a number of
     * GPUs is specified in the call, get the data for those specified.
     */
    for (unsigned int i = 0; i < numGpus; i++)
    {
        dcgm_field_eid_t entityId = queryAllGpus ? i : status.gpus[i].entityId;
        SafeNvmlHandle safeNvmlDevice;

        if (queryAllGpus)
        {
            status.gpus[i].entityId = entityId;
        }

        {
            DcgmLockGuard dlg(m_mutex);
            if (m_gpus[entityId].status == DcgmEntityStatusDetached)
            {
                for (unsigned int j = 0; j < DCGM_MAX_NUM_DEVICES; j++)
                {
                    status.gpus[i].linkStatus[j] = DcgmNvLinkP2pStatusNotSupported;
                }
                continue;
            }
            safeNvmlDevice = m_gpus[entityId].safeNvmlHandle;
        }

        auto dcgmReturn = CreateNvlinkP2PStatus(safeNvmlDevice, status.gpus[i].linkStatus);

        if (dcgmReturn != DCGM_ST_OK)
        {
            status.numGpus = i;
            /* Error already logged in CreateNvLinkP2PStatus. */
            return dcgmReturn;
        }
    }

    if (queryAllGpus)
    {
        status.numGpus = numGpus;
    }

    return DCGM_ST_OK;
}

std::string DcgmCacheManager::GetDriverVersion()
{
    DcgmLockGuard dlg(m_mutex);
    return m_driverFullVersion;
}

dcgmReturn_t DcgmCacheManager::ReadPlatformInfoFields(dcgmcm_update_thread_t &threadCtx,
                                                      SafeNvmlHandle nvmlDevice,
                                                      dcgm_field_meta_p fieldMeta,
                                                      timelib64_t now,
                                                      timelib64_t expireTime)
{
    static unsigned int const SHORT_HEX_STRING_LEN      = 32;
    static unsigned int const CHASSIS_SERIAL_NUMBER_LEN = 16;
    nvmlPlatformInfo_v2_t platformInfo {};
    platformInfo.version = nvmlPlatformInfo_v2;

    nvmlReturn_t nvmlReturn = (nvmlDevice.nvmlDevice == nullptr)
                                  ? NVML_ERROR_INVALID_ARGUMENT
                                  : m_nvmlDriver->NvmlDeviceGetPlatformInfo(nvmlDevice, &platformInfo);

    if (threadCtx.watchInfo)
    {
        threadCtx.watchInfo->lastStatus = nvmlReturn;
    }

    if (nvmlReturn == NVML_SUCCESS)
    {
        switch (fieldMeta->fieldId)
        {
            case DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID:
            {
                char guidbuf[SHORT_HEX_STRING_LEN];
                // Copy the way NVML formats the GUID
                snprintf(
                    guidbuf, sizeof(guidbuf), "0x%016llx", (unsigned long long)((uint64_t *)platformInfo.ibGuid)[0]);
                AppendEntityString(threadCtx, guidbuf, now, expireTime);
                break;
            }
            case DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER:
            {
                // Check if chassis serial number isn't empty (for unsupported GPUs it's empty)
                if (!platformInfo.chassisSerialNumber[0])
                {
                    log_debug("Empty chassis serial number returned from NVML.");
                    AppendEntityString(threadCtx, DCGM_STR_BLANK, now, expireTime);
                }
                // An invalid chassis serial number has all bytes set to 0xff i.e. UINT8_MAX
                else if (std::all_of(std::begin(platformInfo.chassisSerialNumber),
                                     std::end(platformInfo.chassisSerialNumber),
                                     [](unsigned char c) { return c == UINT8_MAX; }))
                {
                    log_warning("Invalid chassis serial number returned from NVML.");
                    AppendEntityString(threadCtx, DCGM_STR_BLANK, now, expireTime);
                }
                else
                {
                    char chassisSerialNumberBuf[CHASSIS_SERIAL_NUMBER_LEN + 1] = { 0 };
                    memcpy(chassisSerialNumberBuf, platformInfo.chassisSerialNumber, CHASSIS_SERIAL_NUMBER_LEN);
                    AppendEntityString(threadCtx, chassisSerialNumberBuf, now, expireTime);
                }
                break;
            }
            case DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER:
            {
                if (platformInfo.slotNumber == UINT8_MAX)
                {
                    log_warning("Invalid rack chassis physical slot number returned from NVML.");
                    AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
                }
                else
                {
                    AppendEntityInt64(threadCtx, static_cast<long long>(platformInfo.slotNumber), 0, now, expireTime);
                }
                break;
            }
            case DCGM_FI_DEV_PLATFORM_TRAY_INDEX:
            {
                if (platformInfo.trayIndex == UINT8_MAX)
                {
                    log_warning("Invalid rack compute slot index returned from NVML.");
                    AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
                }
                else
                {
                    AppendEntityInt64(threadCtx, static_cast<long long>(platformInfo.trayIndex), 0, now, expireTime);
                }
                break;
            }
            case DCGM_FI_DEV_PLATFORM_HOST_ID:
            {
                AppendEntityInt64(threadCtx, static_cast<long long>(platformInfo.hostId), 0, now, expireTime);
                break;
            }
            case DCGM_FI_DEV_PLATFORM_PEER_TYPE:
            {
                AppendEntityInt64(threadCtx, static_cast<long long>(platformInfo.peerType), 0, now, expireTime);
                break;
            }
            case DCGM_FI_DEV_PLATFORM_MODULE_ID:
            {
                AppendEntityInt64(threadCtx, static_cast<long long>(platformInfo.moduleId), 0, now, expireTime);
                break;
            }
            default:
            {
                log_debug("Unsupported field - id {}, tag {}.", fieldMeta->fieldId, fieldMeta->tag);
                break;
            }
        }
    }
    else if (nvmlReturn == NVML_ERROR_FUNCTION_NOT_FOUND)
    {
        log_debug("This version of NVML does not support querying the field - id {}, tag {}.",
                  fieldMeta->fieldId,
                  fieldMeta->tag);
        InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, nvmlReturn, expireTime);
    }
    else
    {
        log_error("Received NVML error {} querying the field - id {}, tag {}.",
                  nvmlReturn,
                  fieldMeta->fieldId,
                  fieldMeta->tag);
        InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, nvmlReturn, expireTime);
    }

    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
}

/*****************************************************************************/
/* vGPU Index key space for gpuId */
#define DCGMCM_START_VGPU_IDX_FOR_GPU(gpuId) ((gpuId) * DCGM_MAX_VGPU_INSTANCES_PER_PGPU)
#define DCGMCM_END_VGPU_IDX_FOR_GPU(gpuId)   (((gpuId) + 1) * DCGM_MAX_VGPU_INSTANCES_PER_PGPU)

/**
 * Read and cache the BER for a given field
 *
 * @param threadCtx The update thread context
 * @param nvmlDevice The NVML device
 * @param fieldId The field ID to read
 * @param expireTime The expiration time
 * @param gpuId The GPU ID
 */
dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkBer(dcgmcm_update_thread_t &threadCtx,
                                                     SafeNvmlHandle const nvmlDevice,
                                                     unsigned short const fieldId,
                                                     timelib64_t const expireTime,
                                                     unsigned int const gpuId)
{
    timelib64_t now               = timelib_usecSince1970();
    unsigned short rawNvmlFieldId = 0;

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_error("Cannot retrieve value for field ID {} because NVML isn't loaded.", fieldId);
        return DCGM_ST_NVML_NOT_LOADED;
    }

    switch (fieldId)
    {
        case DCGM_FI_DEV_NVLINK_SYMBOL_BER_RATIO:
            rawNvmlFieldId = NVML_FI_DEV_NVLINK_COUNT_SYMBOL_BER;
            break;
        case DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RATIO:
            rawNvmlFieldId = NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_BER;
            break;
        default:
            log_error("Invalid fieldId {}", fieldId);
            return DCGM_ST_BADPARAM;
    }

    nvmlFieldValue_t fv = {};
    fv.fieldId          = rawNvmlFieldId;

    /* NVLink5+ requires scopeId = UINT_MAX for aggregate data */
    bool const isNvLink5OrNewer = (m_gpus[gpuId].arch >= DCGM_CHIP_ARCH_BLACKWELL);
    if (isNvLink5OrNewer && NvmlFieldRequiresNvLinkAggregate(rawNvmlFieldId))
    {
        fv.scopeId = std::numeric_limits<unsigned>::max();
    }

    auto watchInfo  = threadCtx.watchInfo;
    auto nvmlReturn = nvmlDevice.nvmlDevice == nullptr ? NVML_ERROR_INVALID_ARGUMENT
                                                       : m_nvmlDriver->NvmlDeviceGetFieldValues(nvmlDevice, 1, &fv);
    if (watchInfo)
    {
        watchInfo->lastStatus = nvmlReturn;
    }
    if (nvmlReturn != NVML_SUCCESS || fv.nvmlReturn != NVML_SUCCESS)
    {
        nvmlReturn_t nvmlErr = nvmlReturn == NVML_SUCCESS ? fv.nvmlReturn : nvmlReturn;
        log_error("Got nvmlSt {}, nvmlRet {} from nvmlDeviceGetFieldValues for nvml fieldId {}",
                  (int)nvmlReturn,
                  fv.nvmlReturn,
                  rawNvmlFieldId);
        {
            DcgmLockGuard lg(m_mutex);
            AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlErr), 0, now, expireTime);
        }
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlErr);
    }

    log_debug("Retrieved raw ber {} valueType {} nvmlReturn {} for NVML fieldId {}",
              fv.value.ullVal,
              fv.valueType,
              fv.nvmlReturn,
              rawNvmlFieldId);

    auto const [mantissa, exponent, ber] = DcgmNs::Utils::NvmlBerParser(fv.value.ullVal);
    // Cast to void to indicate intentional non-use of mantissa and exponent
    (void)mantissa;
    (void)exponent;
    {
        DcgmLockGuard lg(m_mutex);
        AppendEntityDouble(threadCtx, ber, 0, timelib_usecSince1970(), expireTime);
    }
    return DCGM_ST_OK;
}

/*
 * NOTE: these UPHY fields will become field IDs starting in CUDA 13.1. At that point, we can delete all of this
 *       code and retrieve this information using NVML field IDs.
 */


/**
 * Create an Operation TLV for register access
 *
 * @deprecated This function is expected to be removed in the near future.
 */
static OpTLV createOpTLV(unsigned regID, bool isRead)
{
    OpTLV opTLV = {};

    // Set base TLV fields
    opTLV.base.u.fields.length = OP_TLV_LEN_DWORDS;
    opTLV.base.u.fields.type   = TLV_TYPE_OP;

    // Set operation fields
    opTLV.u.fields.emadClass  = OP_TLV_CLASS_REG;
    opTLV.u.fields.method     = isRead ? OP_TLV_METHOD_QUERY : OP_TLV_METHOD_WRITE;
    opTLV.u.fields.r          = OP_TLV_REQUEST;
    opTLV.u.fields.registerID = regID;

    return opTLV;
}

/**
 * Create a Register TLV for data payload
 *
 * @deprecated This function is expected to be removed in the near future.
 */
static RegTLV createRegTLV(unsigned sizeInBytes)
{
    RegTLV regTLV = {};

    regTLV.base.u.fields.length = sizeInBytes / sizeof(uint32_t) + REG_TLV_HEADER_LEN_DWORDS;
    regTLV.base.u.fields.type   = TLV_TYPE_REG;

    return regTLV;
}

/**
 * Pack TLV header into buffer with network byte order conversion
 *
 * @deprecated This function is expected to be removed in the near future.
 */
static size_t packTLVHeader_i(uint8_t *buffer, TLVBase const *base, unsigned headerLenDWords)
{
    uint32_t *dst       = (uint32_t *)buffer;
    uint32_t const *src = (uint32_t const *)base;

    for (unsigned i = 0; i < headerLenDWords; ++i)
    {
        *dst++ = htonl(*src++);
    }

    return headerLenDWords * sizeof(uint32_t);
}

/**
 * Pack PPCNT register data with network byte order conversion
 *
 * @deprecated This function is expected to be removed in the near future.
 */
static void ppcntPackFunc_i(uint8_t *buffer, unsigned localPort, unsigned grp)
{
    nvmlPpcnt_t ppcnt = {};

    // Only interested in local_port and grp
    ppcnt.local_port = localPort;
    ppcnt.grp        = grp;

    // Convert to network byte order
    uint32_t const *src = (uint32_t *)&ppcnt;
    uint32_t *dst       = (uint32_t *)buffer;

    for (unsigned i = 0; i < sizeof(nvmlPpcnt_t); i += sizeof(uint32_t), ++dst, ++src)
    {
        *dst = htonl(*src);
    }
}

/**
 * Creates and concatenates OpTLV and RegTLV into an output buffer for PPCNT register access.
 *
 * The request can be configured to read different PPCNT counter groups including:
 * - Group 0x12: Physical Layer Counters (FEC errors, symbol errors, etc.)
 * - Group 0x1A: Physical Layer Recovery Counters (recovery events, timeouts)
 * - Group 0x22: PLR counters
 *
 * @deprecated This function is expected to be removed in the near future.
 *
 * @param[in] regId Register ID (typically 0x5008 for PPCNT)
 * @param[in] grp Counter group ID (0x12, 0x1A, or 0x22)
 * @param[in] localPort Local port number for multi-port hardware
 * @param[in] sizeBytes Size of the register data structure in bytes
 * @param[out] outputBuffer Buffer to receive the packed TLV data (must be large enough)
 * @return Size in bytes of the packed TLV data
 */
static size_t packPpcntTlv(unsigned const regId,
                           unsigned const grp,
                           unsigned const localPort,
                           unsigned const sizeBytes,
                           uint8_t *outputBuffer)
{
    // Create TLVs
    OpTLV opTLV   = createOpTLV(regId, true /*is read*/);
    RegTLV regTLV = createRegTLV(sizeBytes);

    // Copy TLVs to output buffer
    size_t packedSize = 0;

    // Pack OpTLV
    // coverity[overrun]: We are passing an OpTLV, not a TLV base
    packedSize += packTLVHeader_i(&outputBuffer[packedSize], &opTLV.base, OP_TLV_LEN_DWORDS);

    // Pack RegTLV header
    // coverity[overrun]: We are passing a RegTLV, not a TLV base
    packedSize += packTLVHeader_i(&outputBuffer[packedSize], &regTLV.base, REG_TLV_HEADER_LEN_DWORDS);

    // Pack RegTLV data
    ppcntPackFunc_i(&outputBuffer[packedSize], localPort, grp);
    packedSize += sizeBytes;

    // EndTLV packing omitted (optional)

    return packedSize;
}

/**
 * Helper function to unpack TLV header from network byte order
 * @deprecated This function is expected to be removed in the near future.
 */
static size_t unpackTLVHeader_i(TLVBase *tlvHeader, uint8_t const *inputBuffer, unsigned lengthDWords)
{
    uint32_t const *src = (uint32_t const *)inputBuffer;
    uint32_t *dst       = (uint32_t *)tlvHeader;

    for (unsigned i = 0; i < lengthDWords; ++i)
    {
        *dst++ = ntohl(*src++);
    }

    return lengthDWords * sizeof(uint32_t);
}

/**
 * Helper function to extract operation status from OpTLV
 *
 * The reserved field contains a packed structure:
 * - bits 0-7: status field
 * - bits 8-15: other fields
 */
static unsigned getOpStatus(TLVBase const *opTLV)
{
    uint32_t reserved = opTLV->u.fields.reserved;
    return (reserved >> 8) & 0x7F;
}

/**
 * Unpack and validate TLV response for PPCNT register data
 *
 * @param[in] inputBuffer Binary buffer containing TLV response from GPU
 * @param[out] recovery Extracted recovery counter data
 * @return DCGM_ST_OK on successful parsing, DCGM_ST_GENERIC_ERROR on validation failure
 */
static dcgmReturn_t unpackPpcntTlvWithRecoveryData(uint8_t const *inputBuffer,
                                                   nvmlPhysicalLayerRecoveryCounters_t *recovery)
{
    if (!inputBuffer || !recovery)
    {
        return DCGM_ST_BADPARAM;
    }

    size_t unpackedSize = 0;
    OpTLV opTLV         = {};
    RegTLV regTLV       = {};

    // Unpack and validate OpTLV
    unpackedSize += unpackTLVHeader_i((TLVBase *)&opTLV, &inputBuffer[unpackedSize], OP_TLV_LEN_DWORDS);
    if (opTLV.base.u.fields.type != TLV_TYPE_OP || getOpStatus((TLVBase *)&opTLV) != OP_TLV_STATUS_OK)
    {
        log_warning("OpTLV validation failed: status=0x{:X}", getOpStatus((TLVBase *)&opTLV));
        return DCGM_ST_GENERIC_ERROR;
    }

    // Unpack and validate RegTLV header
    unpackedSize += unpackTLVHeader_i((TLVBase *)&regTLV, &inputBuffer[unpackedSize], REG_TLV_HEADER_LEN_DWORDS);
    if (regTLV.base.u.fields.type != TLV_TYPE_REG)
    {
        uint32_t const regType = regTLV.base.u.fields.type;
        log_warning("RegTLV validation failed: type=0x{:X}", regType);
        return DCGM_ST_GENERIC_ERROR;
    }

    // Parse PPCNT header to validate group
    nvmlPpcnt_t ppcnt   = {};
    uint32_t const *src = (uint32_t const *)&inputBuffer[unpackedSize];
    uint32_t *dst       = (uint32_t *)&ppcnt;

    // Convert PPCNT header from network byte order
    for (unsigned i = 0; i < 2; ++i) // Header is 2 DWords
    {
        *dst++ = ntohl(*src++);
    }

    if (ppcnt.grp != PPCNT_GRP_RECOVERY)
    {
        auto const grp = ppcnt.grp;
        log_warning("Expected recovery group 0x{:X}, got 0x{:X}", PPCNT_GRP_RECOVERY, grp);
        return DCGM_ST_GENERIC_ERROR;
    }

    // Extract recovery counter data from counter_set array
    uint32_t *recoveryDst = (uint32_t *)recovery;
    for (unsigned i = 0; i < sizeof(nvmlPhysicalLayerRecoveryCounters_t) / sizeof(uint32_t); ++i)
    {
        *recoveryDst++ = ntohl(*src++);
    }

    return DCGM_ST_OK;
}

/**
 * Unpack and validate TLV response for PPCNT register data with physical layer
 *
 * @param[in] inputBuffer Binary buffer containing TLV response from GPU
 * @param[out] physical Extracted physical layer counter data
 * @return DCGM_ST_OK on successful parsing, DCGM_ST_GENERIC_ERROR on validation failure
 */
static dcgmReturn_t unpackPpcntTlvWithPhysicalData(uint8_t const *inputBuffer, nvmlPhysicalLayerCounters_t *physical)
{
    if (!inputBuffer || !physical)
    {
        return DCGM_ST_BADPARAM;
    }

    size_t unpackedSize = 0;
    OpTLV opTLV         = {};
    RegTLV regTLV       = {};

    // Unpack and validate OpTLV
    unpackedSize += unpackTLVHeader_i((TLVBase *)&opTLV, &inputBuffer[unpackedSize], OP_TLV_LEN_DWORDS);
    if (opTLV.base.u.fields.type != TLV_TYPE_OP || getOpStatus((TLVBase *)&opTLV) != OP_TLV_STATUS_OK)
    {
        log_warning("OpTLV validation failed: status=0x{:X}", getOpStatus((TLVBase *)&opTLV));
        return DCGM_ST_GENERIC_ERROR;
    }

    // Unpack and validate RegTLV header
    unpackedSize += unpackTLVHeader_i((TLVBase *)&regTLV, &inputBuffer[unpackedSize], REG_TLV_HEADER_LEN_DWORDS);
    if (regTLV.base.u.fields.type != TLV_TYPE_REG)
    {
        auto const type = regTLV.base.u.fields.type;
        log_warning("RegTLV validation failed: type=0x{:X}", type);
        return DCGM_ST_GENERIC_ERROR;
    }

    // Parse PPCNT header to validate group
    nvmlPpcnt_t ppcnt   = {};
    uint32_t const *src = (uint32_t const *)&inputBuffer[unpackedSize];
    uint32_t *dst       = (uint32_t *)&ppcnt;

    // Convert PPCNT header from network byte order
    for (unsigned i = 0; i < 2; ++i) // Header is 2 DWords
    {
        *dst++ = ntohl(*src++);
    }

    if (ppcnt.grp != PPCNT_GRP_PHYSICAL_LAYER_CTRS)
    {
        auto const grp = ppcnt.grp;
        log_warning("Expected physical layer group 0x{:X}, got 0x{:X}", PPCNT_GRP_PHYSICAL_LAYER_CTRS, grp);
        return DCGM_ST_GENERIC_ERROR;
    }

    // Extract physical layer counter data from counter_set array
    uint32_t *physicalDst = (uint32_t *)physical;
    for (unsigned i = 0; i < sizeof(nvmlPhysicalLayerCounters_t) / sizeof(uint32_t); ++i)
    {
        *physicalDst++ = ntohl(*src++);
    }

    return DCGM_ST_OK;
}

/**
 * Unpack and validate TLV response for PPCNT register data with PLR
 *
 * @param[in] inputBuffer Binary buffer containing TLV response from GPU
 * @param[out] plrCounters Extracted PLR counter data in structured format
 * @return DCGM_ST_OK on successful parsing, DCGM_ST_GENERIC_ERROR on validation failure
 */
static dcgmReturn_t unpackPpcntTlvWithPlrData(uint8_t const *inputBuffer, nvmlPlrCounters_t *plrCounters)
{
    if (!inputBuffer || !plrCounters)
    {
        return DCGM_ST_BADPARAM;
    }

    size_t unpackedSize = 0;
    OpTLV opTLV         = {};
    RegTLV regTLV       = {};

    // Unpack and validate OpTLV
    unpackedSize += unpackTLVHeader_i((TLVBase *)&opTLV, &inputBuffer[unpackedSize], OP_TLV_LEN_DWORDS);
    if (opTLV.base.u.fields.type != TLV_TYPE_OP || getOpStatus((TLVBase *)&opTLV) != OP_TLV_STATUS_OK)
    {
        log_warning("OpTLV validation failed: status=0x{:X}", getOpStatus((TLVBase *)&opTLV));
        return DCGM_ST_GENERIC_ERROR;
    }

    // Unpack and validate RegTLV header
    unpackedSize += unpackTLVHeader_i((TLVBase *)&regTLV, &inputBuffer[unpackedSize], REG_TLV_HEADER_LEN_DWORDS);
    if (regTLV.base.u.fields.type != TLV_TYPE_REG)
    {
        auto const regType = regTLV.base.u.fields.type;
        log_warning("RegTLV validation failed: type=0x{:X}", regType);
        return DCGM_ST_GENERIC_ERROR;
    }

    // Unpack PPCNT header to validate the group (first 2 DWords only)
    nvmlPpcnt_t ppcntHeader = {};
    uint32_t const *src     = (uint32_t const *)&inputBuffer[unpackedSize];
    uint32_t *headerDst     = (uint32_t *)&ppcntHeader;

    // Convert header from network byte order (first 2 DWords)
    for (unsigned i = 0; i < 2; ++i)
    {
        *headerDst++ = ntohl(*src++);
    }

    // Validate that this is PLR group data
    if (ppcntHeader.grp != PPCNT_GRP_PLR)
    {
        uint32_t const grp = ppcntHeader.grp;
        log_warning("Expected PLR group 0x{:X}, got 0x{:X}", PPCNT_GRP_PLR, grp);
        return DCGM_ST_GENERIC_ERROR;
    }

    // Direct cast and convert PLR counter data from counter_set area
    // src now points to the counter_set data (after the 2-DWord header)
    uint32_t *plrDst = (uint32_t *)plrCounters;
    for (unsigned i = 0; i < sizeof(nvmlPlrCounters_t) / sizeof(uint32_t); ++i)
    {
        *plrDst++ = ntohl(*src++);
    }

    return DCGM_ST_OK;
}

// PRM Register Group Metadata
namespace
{

// Field definition within a register group
struct PrmFieldDef
{
    unsigned short fieldId;
    std::function<uint64_t(void const *)> getValue;
};

// Register group structure containing field definitions
struct PrmRegisterGroup
{
    uint32_t registerId;
    uint32_t groupId;
    size_t structSize;
    std::function<dcgmReturn_t(uint8_t const *, void *)> unpackFunc;
    std::vector<PrmFieldDef> fields;
};

// Single data structure defining all PRM register groups and their fields
static std::vector<PrmRegisterGroup> const prmRegisterGroups = {
    // PPCNT Recovery counter group
    { PRM_REG_PPCNT,
      PPCNT_GRP_RECOVERY,
      sizeof(nvmlPhysicalLayerRecoveryCounters_t),
      [](uint8_t const *data, void *out) {
          return unpackPpcntTlvWithRecoveryData(data, (nvmlPhysicalLayerRecoveryCounters_t *)out);
      },
      { { DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SINCE_LAST_SECONDS,
          [](void const *data) {
              return static_cast<uint64_t>(
                  ((nvmlPhysicalLayerRecoveryCounters_t const *)data)->time_since_last_recovery);
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_TIME_BETWEEN_LAST_TWO,
          [](void const *data) {
              return static_cast<uint64_t>(
                  ((nvmlPhysicalLayerRecoveryCounters_t const *)data)->time_between_last_2_recoveries);
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SUCCESSFUL_TOTAL,
          [](void const *data) {
              return static_cast<uint64_t>(
                  ((nvmlPhysicalLayerRecoveryCounters_t const *)data)->total_successful_recovery_events);
          } } } },

    // PPCNT Physical layer counter group
    { PRM_REG_PPCNT,
      PPCNT_GRP_PHYSICAL_LAYER_CTRS,
      sizeof(nvmlPhysicalLayerCounters_t),
      [](uint8_t const *data, void *out) {
          return unpackPpcntTlvWithPhysicalData(data, (nvmlPhysicalLayerCounters_t *)out);
      },
      { { DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_RECOVERY_SUCCESSFUL_TOTAL,
          [](void const *data) {
              return static_cast<uint64_t>(((nvmlPhysicalLayerCounters_t const *)data)->successful_recovery_events);
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_LINK_DOWN_TOTAL,
          [](void const *data) {
              return static_cast<uint64_t>(((nvmlPhysicalLayerCounters_t const *)data)->link_down_events);
          } } } },

    // PPCNT PLR counter group
    { PRM_REG_PPCNT,
      PPCNT_GRP_PLR,
      sizeof(nvmlPlrCounters_t),
      [](uint8_t const *data, void *out) { return unpackPpcntTlvWithPlrData(data, (nvmlPlrCounters_t *)out); },
      { { DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_TOTAL,
          [](void const *data) {
              auto const *plr = (nvmlPlrCounters_t const *)data;
              return (static_cast<uint64_t>(plr->plr_rcv_codes_high) << 32) | plr->plr_rcv_codes_low;
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_ERROR_TOTAL,
          [](void const *data) {
              auto const *plr = (nvmlPlrCounters_t const *)data;
              return (static_cast<uint64_t>(plr->plr_rcv_code_err_high) << 32) | plr->plr_rcv_code_err_low;
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_UNCORRECTABLE_TOTAL,
          [](void const *data) {
              auto const *plr = (nvmlPlrCounters_t const *)data;
              return (static_cast<uint64_t>(plr->plr_rcv_uncorrectable_code_high) << 32)
                     | plr->plr_rcv_uncorrectable_code_low;
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_CODE_TOTAL,
          [](void const *data) {
              auto const *plr = (nvmlPlrCounters_t const *)data;
              return (static_cast<uint64_t>(plr->plr_xmit_codes_high) << 32) | plr->plr_xmit_codes_low;
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_CODE_TOTAL,
          [](void const *data) {
              auto const *plr = (nvmlPlrCounters_t const *)data;
              return (static_cast<uint64_t>(plr->plr_xmit_retry_codes_high) << 32) | plr->plr_xmit_retry_codes_low;
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_EVENT_TOTAL,
          [](void const *data) {
              auto const *plr = (nvmlPlrCounters_t const *)data;
              return (static_cast<uint64_t>(plr->plr_xmit_retry_events_high) << 32) | plr->plr_xmit_retry_events_low;
          } },
        { DCGM_FI_DEV_NVLINK_PPCNT_PLR_SYNC_EVENT_TOTAL,
          [](void const *data) {
              auto const *plr = (nvmlPlrCounters_t const *)data;
              return (static_cast<uint64_t>(plr->plr_sync_events_high) << 32) | plr->plr_sync_events_low;
          } } } }
};

/**
 * Fast lookup map: fieldId -> register group pointer
 * Built once at startup for O(1) field lookups
 */
static std::map<unsigned short, PrmRegisterGroup const *> buildprmFieldToGroupMap()
{
    std::map<unsigned short, PrmRegisterGroup const *> fieldMap;
    for (auto const &group : prmRegisterGroups)
    {
        for (auto const &field : group.fields)
        {
            fieldMap[field.fieldId] = &group;
        }
    }
    return fieldMap;
}

static std::map<unsigned short, PrmRegisterGroup const *> const fieldToGroupMap = buildprmFieldToGroupMap();

/**
 * Convert an INT64 millisecond value to floating-point seconds.
 *
 * Blank sentinels are preserved as the matching FP64 blank values.
 */
double ScaleInt64MsToDoubleSeconds(long long valueMs)
{
    if (DCGM_INT64_IS_BLANK(valueMs))
    {
        return nvcmvalue_int64_to_double(valueMs);
    }
    return static_cast<double>(valueMs) / 1000.0;
}

// DCGM FE_LINK GPU ports map to PRM local_port + 1; the IB PRM field uses unshifted ports.
unsigned int constexpr NVLINK_PRM_MAX_ENTITY_PORT    = DCGM_NVLINK_MAX_LINKS_PER_GPU - 1;
unsigned int constexpr NVLINK_PRM_IB_MAX_ENTITY_PORT = DCGM_NVLINK_MAX_LINKS_PER_GPU;

/**
 * Return the NVML PRM counter ID used by a DCGM PRM counter field.
 *
 * @param[in] fieldId DCGM field ID to classify.
 * @return The matching NVML PRM counter ID, or std::nullopt when fieldId is not a PRM counter field.
 */
std::optional<nvmlPRMCounterId_t> GetPrmCounterId(unsigned short fieldId)
{
    switch (fieldId)
    {
        case DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SINCE_LAST_SECONDS:
            return NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TIME_SINCE_LAST_RECOVERY;
        case DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_TIME_BETWEEN_LAST_TWO:
        case DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_LAST_GAP_SECONDS:
            return NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TIME_BETWEEN_LAST_TWO_RECOVERIES;
        case DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SUCCESSFUL_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TOTAL_SUCCESSFUL_RECOVERY_EVENTS;
        case DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_RECOVERY_SUCCESSFUL_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PHYSICAL_LAYER_CTRS_SUCCESSFUL_RECOVERY_EVENTS;
        case DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_LINK_DOWN_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PHYSICAL_LAYER_CTRS_LINK_DOWN_EVENTS;
        case DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PLR_RCV_CODES;
        case DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_ERROR_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PLR_RCV_CODE_ERR;
        case DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_UNCORRECTABLE_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PLR_RCV_UNCORRECTABLE_CODE;
        case DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_CODE_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PLR_XMIT_CODES;
        case DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_CODE_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PLR_XMIT_RETRY_CODES;
        case DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_EVENT_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PLR_XMIT_RETRY_EVENTS;
        case DCGM_FI_DEV_NVLINK_PPCNT_PLR_SYNC_EVENT_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PLR_SYNC_EVENTS;
        case DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL:
            return NVML_PRM_COUNTER_ID_PPCNT_PORTCOUNTERS_PORT_XMIT_WAIT;
        case DCGM_FI_DEV_NVLINK_PPRM_OPER_RECOVERY:
            return NVML_PRM_COUNTER_ID_PPRM_OPER_RECOVERY;
        default:
            return std::nullopt;
    }
}

/**
 * Return the NVML PRM local port for a DCGM FE_LINK entity port.
 *
 * Most PRM counter fields use DCGM link entity ports 0..17 and NVML local ports 1..18. The IB counter
 * field keeps the unshifted 0..18 port contract.
 *
 * @param[in] fieldId DCGM field ID whose PRM port-addressing contract should be applied.
 * @param[in] entityPortIndex Port index decoded from the DCGM FE_LINK entity ID.
 * @return The matching NVML PRM local port, or std::nullopt when the entity port is invalid for fieldId.
 */
std::optional<unsigned int> TryGetPrmCounterLocalPort(unsigned short fieldId, unsigned int entityPortIndex)
{
    if (fieldId == DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL)
    {
        if (entityPortIndex > NVLINK_PRM_IB_MAX_ENTITY_PORT)
        {
            return std::nullopt;
        }
        return entityPortIndex;
    }

    if (entityPortIndex > NVLINK_PRM_MAX_ENTITY_PORT)
    {
        return std::nullopt;
    }

    unsigned int const localPort = entityPortIndex + PRM_LOCAL_PORT_MIN;
    if (localPort > PRM_LOCAL_PORT_MAX)
    {
        return std::nullopt;
    }

    return localPort;
}

/**
 * Return the deferred TLV read request for a link field.
 *
 * Fields in the same PRM TLV register group share one hardware read. The returned value contains the
 * coalescing key and the representative field ID to use for the read.
 *
 * @param[in] linkEntityId DCGM FE_LINK entity ID to read.
 * @param[in] fieldId DCGM field ID to classify.
 * @return Deferred PRM TLV read information, or std::nullopt when the field/entity cannot use this path.
 */
std::optional<DeferredPrmTlvRead> TryGetDeferredPrmTlvRead(dcgm_field_eid_t linkEntityId, unsigned short fieldId)
{
    auto groupIt = fieldToGroupMap.find(fieldId);
    if (groupIt == fieldToGroupMap.end())
    {
        return std::nullopt;
    }

    dcgm_link_t link { .raw = linkEntityId };
    if (link.parsed.type != DCGM_FE_GPU || link.parsed.index > NVLINK_PRM_MAX_ENTITY_PORT)
    {
        return std::nullopt;
    }

    PrmRegisterGroup const &group = *(groupIt->second);
    return DeferredPrmTlvRead {
        .key = PrmTlvReadKey { .linkEntityId = linkEntityId, .registerId = group.registerId, .groupId = group.groupId },
        .fieldId = fieldId
    };
}

/**
 * Return the deferred PRM counter read key for a link field.
 *
 * Counter fields are deduplicated by link entity, translated NVML local port, NVML counter ID, and DCGM
 * field ID.
 *
 * @param[in] linkEntityId DCGM FE_LINK entity ID to read.
 * @param[in] fieldId DCGM field ID to classify.
 * @return Deferred PRM counter read key, or std::nullopt when the field/entity cannot use this path.
 */
std::optional<PrmCounterReadKey> TryGetDeferredPrmCounterRead(dcgm_field_eid_t linkEntityId, unsigned short fieldId)
{
    auto counterId = GetPrmCounterId(fieldId);
    if (!counterId)
    {
        return std::nullopt;
    }

    dcgm_link_t link { .raw = linkEntityId };
    if (link.parsed.type != DCGM_FE_GPU)
    {
        return std::nullopt;
    }

    auto localPort = TryGetPrmCounterLocalPort(fieldId, link.parsed.index);
    if (!localPort)
    {
        return std::nullopt;
    }

    return PrmCounterReadKey {
        .linkEntityId = linkEntityId, .localPort = *localPort, .counterId = *counterId, .fieldId = fieldId
    };
}

/**
 * Invoke a callback for each DCGM field in the same PRM TLV register group.
 *
 * @param[in] fieldId DCGM field ID that selects the PRM TLV register group.
 * @param[in,out] callback Callable invoked once per covered field ID.
 */
template <typename Callback>
void ForEachPrmTlvCoveredFieldId(unsigned short fieldId, Callback &&callback)
{
    auto groupIt = fieldToGroupMap.find(fieldId);
    if (groupIt == fieldToGroupMap.end())
    {
        return;
    }

    for (auto const &field : groupIt->second->fields)
    {
        callback(field.fieldId);
    }
}

/**
 * Find the captured watch generation for a field ID.
 *
 * @param[in] expectedGenerations Field IDs and watch generations captured before an unlocked backend call.
 * @param[in] fieldId DCGM field ID to find.
 * @return Captured watch generation, or `std::nullopt` when `fieldId` was not captured.
 */
std::optional<uint64_t> FindExpectedWatchGeneration(
    std::span<std::pair<unsigned short, uint64_t> const> expectedGenerations,
    unsigned short fieldId)
{
    for (auto const &[snapshotFieldId, watchGeneration] : expectedGenerations)
    {
        if (snapshotFieldId == fieldId)
        {
            return watchGeneration;
        }
    }

    return std::nullopt;
}

} // anonymous namespace

bool DcgmCacheManager::IsNvLinkPrmIbField(unsigned short fieldId) const
{
    return fieldId == DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL;
}

DcgmResult<unsigned int> DcgmCacheManager::TranslateNvLinkPrmEntityPortToLocalPort(unsigned short fieldId,
                                                                                   unsigned int entityPortIndex) const
{
    unsigned int localPort = 0;

    if (IsNvLinkPrmIbField(fieldId))
    {
        if (entityPortIndex > NVLINK_PRM_IB_MAX_ENTITY_PORT)
        {
            log_warning("Port {} outside valid DCGM PRM range 0..{} for field {}",
                        entityPortIndex,
                        NVLINK_PRM_IB_MAX_ENTITY_PORT,
                        fieldId);
            return std::unexpected(DCGM_ST_BADPARAM);
        }

        localPort = entityPortIndex;
    }
    else
    {
        if (entityPortIndex > NVLINK_PRM_MAX_ENTITY_PORT)
        {
            log_warning("Port {} outside valid DCGM PRM range 0..{} for field {}",
                        entityPortIndex,
                        NVLINK_PRM_MAX_ENTITY_PORT,
                        fieldId);
            return std::unexpected(DCGM_ST_BADPARAM);
        }

        localPort = entityPortIndex + PRM_LOCAL_PORT_MIN;
    }

    if (localPort > PRM_LOCAL_PORT_MAX)
    {
        log_debug("Translated NVML localPort {} exceeds valid PRM local_port max {} for field {}",
                  localPort,
                  PRM_LOCAL_PORT_MAX,
                  fieldId);
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    return localPort;
}

/**
 * Helper function to cache a single PRM field value if it's actively watched
 *
 * This function checks if the specified field is actively watched and caches
 * the value only if a watch exists. For live data requests, it adds the
 * requested field value to the fvBuffer.
 *
 * @param[in] threadCtx Thread context containing fvBuffer for live data requests
 * @param[in] linkEntityId Link entity ID for the field
 * @param[in] fieldId DCGM field ID to potentially cache
 * @param[in] requestedFieldId Originally requested field ID (to avoid duplication)
 * @param[in] value Field value to cache
 * @param[in] now Current timestamp
 */
void DcgmCacheManager::CachePrmField(dcgmcm_update_thread_t &threadCtx,
                                     dcgm_field_eid_t linkEntityId,
                                     unsigned short fieldId,
                                     unsigned short requestedFieldId,
                                     uint64_t value,
                                     timelib64_t now,
                                     LiveRequestedFieldCounts const *liveRequestedFieldCounts,
                                     std::span<DeferredWatchGenerationSnapshot const> expectedGenerations)
{
    size_t liveRequestCount = 0;
    if (liveRequestedFieldCounts)
    {
        if (auto const liveRequestIt = liveRequestedFieldCounts->find(fieldId);
            liveRequestIt != liveRequestedFieldCounts->end())
        {
            liveRequestCount = liveRequestIt->second;
        }
    }

    dcgmcm_watch_info_p wi = GetEntityWatchInfo(DCGM_FE_LINK, linkEntityId, fieldId, 0);
    if (!expectedGenerations.empty())
    {
        std::optional<uint64_t> const expectedWatchGeneration
            = FindExpectedWatchGeneration(expectedGenerations, fieldId);
        if (!expectedWatchGeneration || !wi || !wi->isWatched || wi->watchGeneration != *expectedWatchGeneration)
        {
            return;
        }
    }

    if (fieldId != requestedFieldId && !wi && liveRequestCount == 0)
    {
        return;
    }

    timelib64_t expireTime     = (wi && wi->maxAgeUsec) ? now - wi->maxAgeUsec : 0;
    DcgmFvBuffer *liveFvBuffer = nullptr;
    if (liveRequestCount > 0)
    {
        liveFvBuffer = threadCtx.fvBuffer;
        if (!liveFvBuffer)
        {
            log_error("Missing fvBuffer for live PRM fan-out, linkEntityId {}, fieldId {}", linkEntityId, fieldId);
            return;
        }
    }

    dcgmcm_update_thread_t tempCtx {};
    tempCtx.watchInfo               = wi;
    tempCtx.entityKey.entityGroupId = DCGM_FE_LINK;
    tempCtx.entityKey.entityId      = linkEntityId;
    tempCtx.entityKey.fieldId       = fieldId;
    if (!liveRequestedFieldCounts && fieldId == requestedFieldId)
    {
        tempCtx.fvBuffer = threadCtx.fvBuffer;
    }

    AppendEntityInt64(tempCtx, static_cast<long long>(value), 0, now, expireTime);
    threadCtx.affectedSubscribers |= tempCtx.affectedSubscribers;

    for (size_t i = 0; i < liveRequestCount; ++i)
    {
        liveFvBuffer->AddInt64Value(
            DCGM_FE_LINK, linkEntityId, fieldId, static_cast<long long>(value), now, DCGM_ST_OK);
    }
}

void DcgmCacheManager::CachePrmCounterField(dcgmcm_update_thread_t &threadCtx,
                                            dcgm_field_eid_t linkEntityId,
                                            unsigned short fieldId,
                                            int64_t value,
                                            timelib64_t now,
                                            LiveRequestedFieldCounts const *liveRequestedFieldCounts,
                                            nvmlReturn_t nvmlStatus,
                                            dcgmReturn_t liveStatus,
                                            std::optional<uint64_t> expectedWatchGeneration)
{
    size_t liveRequestCount = 0;
    if (liveRequestedFieldCounts)
    {
        if (auto const liveRequestIt = liveRequestedFieldCounts->find(fieldId);
            liveRequestIt != liveRequestedFieldCounts->end())
        {
            liveRequestCount = liveRequestIt->second;
        }
    }

    dcgmcm_watch_info_p wi = GetEntityWatchInfo(DCGM_FE_LINK, linkEntityId, fieldId, 0);
    if (expectedWatchGeneration && (!wi || !wi->isWatched || wi->watchGeneration != *expectedWatchGeneration))
    {
        return;
    }

    if (!wi && liveRequestCount == 0)
    {
        return;
    }

    timelib64_t expireTime     = (wi && wi->maxAgeUsec) ? now - wi->maxAgeUsec : 0;
    DcgmFvBuffer *liveFvBuffer = nullptr;
    if (liveRequestCount > 0)
    {
        liveFvBuffer = threadCtx.fvBuffer;
        if (!liveFvBuffer)
        {
            log_error(
                "Missing fvBuffer for live PRM counter fan-out, linkEntityId {}, fieldId {}", linkEntityId, fieldId);
            return;
        }
    }

    dcgmcm_update_thread_t tempCtx {};
    tempCtx.watchInfo               = wi;
    tempCtx.entityKey.entityGroupId = DCGM_FE_LINK;
    tempCtx.entityKey.entityId      = linkEntityId;
    tempCtx.entityKey.fieldId       = fieldId;
    if (!liveRequestedFieldCounts)
    {
        tempCtx.fvBuffer = threadCtx.fvBuffer;
    }

    if (wi)
    {
        wi->lastStatus = nvmlStatus;
    }

    if (fieldId == DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_LAST_GAP_SECONDS)
    {
        // NVML reports time_between_last_2_recoveries in milliseconds.
        double const scaledSeconds = ScaleInt64MsToDoubleSeconds(value);
        AppendEntityDouble(tempCtx, scaledSeconds, 0.0, now, expireTime);
        threadCtx.affectedSubscribers |= tempCtx.affectedSubscribers;

        for (size_t i = 0; i < liveRequestCount; ++i)
        {
            liveFvBuffer->AddDoubleValue(DCGM_FE_LINK, linkEntityId, fieldId, scaledSeconds, now, liveStatus);
        }
        return;
    }

    AppendEntityInt64(tempCtx, value, 0, now, expireTime);
    threadCtx.affectedSubscribers |= tempCtx.affectedSubscribers;

    for (size_t i = 0; i < liveRequestCount; ++i)
    {
        liveFvBuffer->AddInt64Value(DCGM_FE_LINK, linkEntityId, fieldId, value, now, liveStatus);
    }
}

dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkFields(dcgmcm_update_thread_t &threadCtx, dcgm_field_meta_p fieldMeta)
{
    if (!fieldMeta)
    {
        log_error("fieldMeta is null");
        return DCGM_ST_BADPARAM;
    }

    // COUNT fields are FE_GPU (aggregate) but also support FE_LINK; do not reject here.
    bool const isNvLinkCountField   = DcgmFieldIsNvLinkCountField(fieldMeta->fieldId);
    bool const isOverloadedGpmField = fieldMeta->fieldId == DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND
                                      || fieldMeta->fieldId == DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND;
    if (fieldMeta->entityLevel != DCGM_FE_LINK && !isOverloadedGpmField && !isNvLinkCountField)
    {
        log_debug("Field {} with entity level {} does not support LINK entity reads",
                  fieldMeta->fieldId,
                  fieldMeta->entityLevel);
        return DCGM_ST_NOT_SUPPORTED;
    }

    if (fieldMeta->fieldId == DCGM_FI_DEV_NVLINK_LINK_STATUS)
    {
        return ReadAndCacheNvLinkState(threadCtx, fieldMeta);
    }

    switch (fieldMeta->fieldId)
    {
        case DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK:
        case DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK_BYTES_PER_SECOND:
        case DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_PER_LINK:
        case DCGM_FI_DEV_NVLINK_TX_PER_LINK_BYTES_PER_SECOND:
        case DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_PER_LINK:
        case DCGM_FI_DEV_NVLINK_RX_PER_LINK_BYTES_PER_SECOND:
        case DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_PER_LINK_TOTAL:
        case DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_PER_LINK_TOTAL:
        case DCGM_FI_DEV_NVLINK_REPLAY_ERROR_PER_LINK_TOTAL:
        case DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_PER_LINK_TOTAL:
            return ReadAndCacheNvLinkPerLinkMetric(threadCtx, fieldMeta);
        case DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID:
        case DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID:
            return ReadAndCacheNvLinkGpmBytes(threadCtx, fieldMeta);
        default:
            break;
    }

    if (DcgmFieldIsNvLinkCountField(fieldMeta->fieldId))
    {
        return ReadAndCacheNvLinkCountField(threadCtx, fieldMeta);
    }

    return ReadAndCacheNvLinkPrm(threadCtx, fieldMeta);
}

dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkPerLinkMetric(dcgmcm_update_thread_t &threadCtx,
                                                               dcgm_field_meta_p fieldMeta)
{
    /* Caller already validated fieldMeta */
    timelib64_t const now = timelib_usecSince1970();
    auto watchInfo        = threadCtx.watchInfo;

    timelib64_t expireTime = 0;
    if (watchInfo && watchInfo->maxAgeUsec > 0)
    {
        expireTime = now - watchInfo->maxAgeUsec;
    }

    // Live FE_LINK reads must write exactly one FV and return DCGM_ST_OK so that
    // GetMultipleLatestLiveSamples does not write a second FV on non-OK return.
    auto cacheBlank = [&](long long value = DCGM_INT64_BLANK) {
        AppendEntityInt64(threadCtx, value, 0, now, expireTime);
    };

    auto getBufferedElementCount = [&]() {
        size_t elementCount = 0;
        if (threadCtx.fvBuffer)
        {
            threadCtx.fvBuffer->GetSize(nullptr, &elementCount);
        }
        return elementCount;
    };

    auto cacheBlankIfLiveReadDidNotAppend = [&](size_t elementCountBefore) {
        if (threadCtx.fvBuffer && getBufferedElementCount() == elementCountBefore)
        {
            cacheBlank();
        }
    };

    if (!m_nvmlLoaded.load(std::memory_order_acquire)) [[unlikely]]
    {
        log_info("Cannot retrieve value for field ID {} because NVML isn't loaded.", fieldMeta->fieldId);
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_UNINITIALIZED;
        }
        cacheBlank();
        return DCGM_ST_OK;
    }

    if (m_skipDriverCalls.load(std::memory_order_acquire)) [[unlikely]]
    {
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_UNKNOWN;
        }
        cacheBlank();
        return DCGM_ST_OK;
    }

    /* Decode the GPU and link index from the dcgm_link_t entity */
    dcgm_field_eid_t const linkEntityId = watchInfo ? watchInfo->watchKey.entityId : threadCtx.entityKey.entityId;
    dcgm_link_t const link { .raw = linkEntityId };

    if (link.parsed.type != DCGM_FE_GPU)
    {
        log_warning("Invalid link type {} for NVLink field {}",
                    static_cast<uint8_t>(link.parsed.type & 0xFF),
                    fieldMeta->fieldId);
        cacheBlank(DCGM_INT64_NOT_SUPPORTED);
        return DCGM_ST_OK;
    }

    unsigned int const gpuId     = link.parsed.gpuId;
    unsigned int const linkIndex = link.parsed.index;

    if (!GetIsValidEntityId(DCGM_FE_GPU, gpuId))
    {
        log_error("Invalid GPU ID {} for NVLink field {}", gpuId, fieldMeta->fieldId);
        cacheBlank();
        return DCGM_ST_OK;
    }

    auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId);
    if (safeNvmlDeviceResult.is_error())
    {
        cacheBlank();
        return DCGM_ST_OK;
    }
    SafeNvmlHandle safeNvmlDevice = *safeNvmlDeviceResult;

    size_t const elementCountBefore = getBufferedElementCount();

    if (auto const direction = DcgmNs::Cache::GetNvLinkPerLinkBandwidthDirection(fieldMeta->fieldId))
    {
        ReadAndCacheNvLinkBandwidth(threadCtx, safeNvmlDevice, linkIndex, *direction, expireTime);
    }
    else
    {
        switch (fieldMeta->fieldId)
        {
            case DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_PER_LINK_TOTAL:
                ReadAndCacheNvLinkData(threadCtx, NVML_NVLINK_ERROR_DL_CRC_FLIT, safeNvmlDevice, linkIndex, expireTime);
                break;
            case DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_PER_LINK_TOTAL:
                ReadAndCacheNvLinkData(threadCtx, NVML_NVLINK_ERROR_DL_CRC_DATA, safeNvmlDevice, linkIndex, expireTime);
                break;
            case DCGM_FI_DEV_NVLINK_REPLAY_ERROR_PER_LINK_TOTAL:
                ReadAndCacheNvLinkData(threadCtx, NVML_NVLINK_ERROR_DL_REPLAY, safeNvmlDevice, linkIndex, expireTime);
                break;
            case DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_PER_LINK_TOTAL:
                ReadAndCacheNvLinkData(threadCtx, NVML_NVLINK_ERROR_DL_RECOVERY, safeNvmlDevice, linkIndex, expireTime);
                break;
            default:
                return DCGM_ST_NOT_SUPPORTED;
        }
    }

    cacheBlankIfLiveReadDidNotAppend(elementCountBefore);

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkGpmBytes(dcgmcm_update_thread_t &threadCtx,
                                                          dcgm_field_meta_p fieldMeta)
{
    /* Caller already validated fieldMeta. These are per-link GPM throughput byte counters keyed by
       a dcgm_link_t entity; the GPM sample is taken on the underlying GPU and the link index in the
       entity selects the per-link metric (handled inside DcgmGpmManager). */
    timelib64_t const now = timelib_usecSince1970();
    auto watchInfo        = threadCtx.watchInfo;

    /* GPM samples are only produced for watched entities. A live, unwatched request has no GPM
       watch in the gpm manager, so emit a blank value (matching the GPU-entity GPM behavior). */
    if (watchInfo == nullptr)
    {
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, 0);
        return DCGM_ST_OK;
    }

    timelib64_t expireTime = 0;
    if (watchInfo->maxAgeUsec > 0)
    {
        expireTime = now - watchInfo->maxAgeUsec;
    }

    if (!m_nvmlLoaded.load(std::memory_order_acquire)) [[unlikely]]
    {
        log_info("Cannot retrieve value for field ID {} because NVML isn't loaded.", fieldMeta->fieldId);
        watchInfo->lastStatus = NVML_ERROR_UNINITIALIZED;
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
        return DCGM_ST_OK;
    }

    if (m_skipDriverCalls.load(std::memory_order_acquire)) [[unlikely]]
    {
        watchInfo->lastStatus = NVML_ERROR_UNKNOWN;
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
        return DCGM_ST_OK;
    }

    if (!EntityKeySupportsGpm(watchInfo->watchKey))
    {
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
        return DCGM_ST_OK;
    }

    dcgm_link_t const link { .raw = watchInfo->watchKey.entityId };
    if (link.parsed.type != DCGM_FE_GPU)
    {
        log_warning("Invalid link type {} for NVLink GPM field {}",
                    static_cast<uint8_t>(link.parsed.type & 0xFF),
                    fieldMeta->fieldId);
        AppendEntityInt64(threadCtx, DCGM_INT64_NOT_SUPPORTED, 0, now, expireTime);
        return DCGM_ST_OK;
    }

    if (link.parsed.index >= DCGM_NVLINK_MAX_LINKS_PER_GPU)
    {
        log_warning("Invalid link index {} for NVLink GPM field {}", link.parsed.index, fieldMeta->fieldId);
        AppendEntityInt64(threadCtx, DCGM_INT64_NOT_SUPPORTED, 0, now, expireTime);
        return DCGM_ST_OK;
    }

    unsigned int const gpuId = link.parsed.gpuId;
    if (!GetIsValidEntityId(DCGM_FE_GPU, gpuId))
    {
        log_error("Invalid GPU ID {} for NVLink GPM field {}", gpuId, fieldMeta->fieldId);
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
        return DCGM_ST_OK;
    }

    auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId);
    if (safeNvmlDeviceResult.is_error())
    {
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
        return DCGM_ST_OK;
    }
    SafeNvmlHandle safeNvmlDevice = *safeNvmlDeviceResult;

    double value = DCGM_FP64_BLANK;
    {
        DcgmLockGuard dlg(m_mutex);
        dcgmReturn_t dcgmReturn
            = m_gpmManager.GetLatestSample(*m_nvmlDriver, watchInfo->watchKey, safeNvmlDevice, nullptr, value, now);
        if (dcgmReturn != DCGM_ST_OK)
        {
            log_debug("GetLatestSample returned {} for NVLink GPM field {}", dcgmReturn, fieldMeta->fieldId);
        }

        long long i64Value = DCGM_INT64_BLANK;
        if (value != DCGM_FP64_BLANK)
        {
            /* NVML returns per-link NVLink throughput in MiB/s; scale to bytes to match the
               other GPM byte counters (DCGM_FIELD_ID_IS_GPM_MIB_BANDWIDTH). */
            i64Value = static_cast<long long>(value * 1024.0 * 1024.0);
        }
        AppendEntityInt64(threadCtx, i64Value, 0, now, expireTime);
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkCountField(dcgmcm_update_thread_t &threadCtx,
                                                            dcgm_field_meta_p fieldMeta)
{
    auto const now     = timelib_usecSince1970();
    auto const isFloat = (fieldMeta->fieldType == DCGM_FT_DOUBLE);
    auto watchInfo     = threadCtx.watchInfo;
    dcgm_link_t link { .raw = watchInfo ? watchInfo->watchKey.entityId : threadCtx.entityKey.entityId };

    // Calculate expiry time based on maxAgeUsec
    timelib64_t expireTime = 0;
    if (watchInfo && watchInfo->maxAgeUsec > 0)
    {
        expireTime = now - watchInfo->maxAgeUsec;
    }

    // Always writes exactly one FV and returns DCGM_ST_OK so that
    // GetMultipleLatestLiveSamples does not write a second FV on non-OK return.
    auto cacheBlank = [&](int64_t i64, double fp64) {
        isFloat ? AppendEntityDouble(threadCtx, fp64, 0, now, expireTime)
                : AppendEntityInt64(threadCtx, i64, 0, now, expireTime);
    };

    if (!m_nvmlLoaded.load(std::memory_order_acquire)) [[unlikely]]
    {
        log_error("Cannot retrieve value for field ID {} because NVML isn't loaded.", fieldMeta->fieldId);
        cacheBlank(DCGM_INT64_BLANK, DCGM_FP64_BLANK);
        return DCGM_ST_OK;
    }

    if (m_skipDriverCalls.load(std::memory_order_acquire)) [[unlikely]]
    {
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_UNKNOWN;
        }
        cacheBlank(DCGM_INT64_BLANK, DCGM_FP64_BLANK);
        return DCGM_ST_OK;
    }

    // Validate link entity type
    if (link.parsed.type != DCGM_FE_GPU) [[unlikely]]
    {
        log_warning("Invalid link type {} for field {}", link.parsed.type & 0xFF, fieldMeta->fieldId);
        cacheBlank(DCGM_INT64_NOT_SUPPORTED, DCGM_FP64_NOT_SUPPORTED);
        return DCGM_ST_OK;
    }

    unsigned int const gpuId     = link.parsed.gpuId;
    unsigned int const linkIndex = link.parsed.index;

    // Validate GPU ID
    if (!GetIsValidEntityId(DCGM_FE_GPU, gpuId)) [[unlikely]]
    {
        log_error("Invalid GPU ID {}", gpuId);
        cacheBlank(DCGM_INT64_BLANK, DCGM_FP64_BLANK);
        return DCGM_ST_OK;
    }

    // Check NVLink5+ architecture required for per-link queries
    if (m_gpus[gpuId].arch < DCGM_CHIP_ARCH_BLACKWELL)
    {
        log_debug("Per-link queries unsupported on pre-NVLink5 for GPU {}", gpuId);
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_NOT_SUPPORTED;
        }
        cacheBlank(DCGM_INT64_NOT_SUPPORTED, DCGM_FP64_NOT_SUPPORTED);
        return DCGM_ST_OK;
    }

    // Get NVML device handle
    auto nvmlHandle = GetSafeNvmlHandle(gpuId);
    if (nvmlHandle.is_error())
    {
        log_error("Failed to get NVML device handle for GPU while ReadAndCacheNvLinkCountField for field {}: {}",
                  fieldMeta->fieldId,
                  nvmlHandle.error());
        cacheBlank(DCGM_INT64_BLANK, DCGM_FP64_BLANK);
        return DCGM_ST_OK;
    }

    // Map DCGM BER_FLOAT fields to raw NVML BER fields
    unsigned short nvmlFieldId = fieldMeta->nvmlFieldId;
    if (fieldMeta->fieldId == DCGM_FI_DEV_NVLINK_SYMBOL_BER_RATIO)
    {
        nvmlFieldId = NVML_FI_DEV_NVLINK_COUNT_SYMBOL_BER;
    }
    else if (fieldMeta->fieldId == DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RATIO)
    {
        nvmlFieldId = NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_BER;
    }

    // Validate NVML field mapping exists
    if (nvmlFieldId == 0) [[unlikely]]
    {
        log_error("Field {} has no NVML mapping", fieldMeta->fieldId);
        cacheBlank(DCGM_INT64_NOT_SUPPORTED, DCGM_FP64_NOT_SUPPORTED);
        return DCGM_ST_OK;
    }

    // Query NVML with scopeId = linkIndex for per-link value
    nvmlFieldValue_t fv = {};
    fv.fieldId          = nvmlFieldId;
    fv.scopeId          = linkIndex;
    auto nvmlDev        = *nvmlHandle;
    auto nvmlRet
        = nvmlDev.nvmlDevice ? m_nvmlDriver->NvmlDeviceGetFieldValues(nvmlDev, 1, &fv) : NVML_ERROR_INVALID_ARGUMENT;

    // Handle NVML errors
    if (nvmlRet != NVML_SUCCESS || fv.nvmlReturn != NVML_SUCCESS) [[unlikely]]
    {
        auto err = (nvmlRet == NVML_SUCCESS) ? fv.nvmlReturn : nvmlRet;
        log_error("nvmlDeviceGetFieldValues failed GPU {} link {}: nvmlRet={} fv.nvmlReturn={}",
                  gpuId,
                  linkIndex,
                  int(nvmlRet),
                  int(fv.nvmlReturn));
        if (watchInfo)
        {
            watchInfo->lastStatus = err;
        }
        cacheBlank(NvmlErrorToInt64Value(err), NvmlErrorToDoubleValue(err));
        return DCGM_ST_OK;
    }

    // Update lastStatus on success
    if (watchInfo)
    {
        watchInfo->lastStatus = NVML_SUCCESS;
    }

    // Use NVML timestamp if available, otherwise use host time
    timelib64_t timestamp = (fv.timestamp != 0) ? fv.timestamp : now;

    // Cache the retrieved value
    if (isFloat)
    {
        AppendEntityDouble(
            threadCtx, std::get<2>(DcgmNs::Utils::NvmlBerParser(fv.value.ullVal)), 0, timestamp, expireTime);
    }
    else
    {
        AppendEntityInt64(threadCtx, static_cast<int64_t>(fv.value.ullVal), 0, timestamp, expireTime);
    }
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::CacheUnsupportedNvLinkPrmPort(dcgmcm_update_thread_t &threadCtx,
                                                             dcgm_field_eid_t linkEntityId,
                                                             unsigned short fieldId,
                                                             timelib64_t now)
{
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;
    if (!watchInfo)
    {
        watchInfo = GetEntityWatchInfo(DCGM_FE_LINK, linkEntityId, fieldId, 0);
    }

    timelib64_t expireTime = (watchInfo && watchInfo->maxAgeUsec) ? now - watchInfo->maxAgeUsec : 0;

    if (watchInfo)
    {
        watchInfo->lastStatus = NVML_ERROR_INVALID_ARGUMENT;
    }

    dcgmcm_update_thread_t tempCtx {};
    tempCtx.watchInfo               = watchInfo;
    tempCtx.entityKey.entityGroupId = DCGM_FE_LINK;
    tempCtx.entityKey.entityId      = linkEntityId;
    tempCtx.entityKey.fieldId       = fieldId;
    tempCtx.fvBuffer                = threadCtx.fvBuffer;

    if (fieldId == DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_LAST_GAP_SECONDS)
    {
        AppendEntityDouble(tempCtx, DCGM_FP64_NOT_SUPPORTED, 0.0, now, expireTime);
    }
    else
    {
        AppendEntityInt64(tempCtx, DCGM_INT64_NOT_SUPPORTED, 0, now, expireTime);
    }
    threadCtx.affectedSubscribers |= tempCtx.affectedSubscribers;

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkPrm(dcgmcm_update_thread_t &threadCtx, dcgm_field_meta_p fieldMeta)
{
    return ReadAndCacheNvLinkPrm(threadCtx, fieldMeta, nullptr);
}

dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkPrm(
    dcgmcm_update_thread_t &threadCtx,
    dcgm_field_meta_p fieldMeta,
    LiveRequestedFieldCounts const *liveRequestedFieldCounts,
    std::span<DeferredWatchGenerationSnapshot const> expectedGenerations,
    nvmlReturn_t *readNvmlReturn)
{
    /* Caller already validated fieldMeta */
    if (readNvmlReturn)
    {
        *readNvmlReturn = NVML_SUCCESS;
    }

    if (!m_nvmlLoaded.load(std::memory_order_acquire)) [[unlikely]]
    {
        log_error("Cannot retrieve value for field ID {} because NVML isn't loaded.", fieldMeta->fieldId);
        if (readNvmlReturn)
        {
            *readNvmlReturn = NVML_ERROR_UNINITIALIZED;
        }
        if (!expectedGenerations.empty())
        {
            return DCGM_ST_NVML_NOT_LOADED;
        }
        timelib64_t now = timelib_usecSince1970();
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, 0);
        return DCGM_ST_OK;
    }

    // Fast O(1) lookup using pre-built field-to-group map
    auto groupIt = fieldToGroupMap.find(fieldMeta->fieldId);
    if (groupIt == fieldToGroupMap.end())
    {
        if (fieldMeta->fieldId == DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL
            || fieldMeta->fieldId == DCGM_FI_DEV_NVLINK_PPRM_OPER_RECOVERY)
        {
            return ReadAndCacheNvLinkPrmCounters(threadCtx, fieldMeta, liveRequestedFieldCounts);
        }
        else
        {
            log_error("Unsupported PRM field ID {}", fieldMeta->fieldId);
            return DCGM_ST_NOT_SUPPORTED;
        }
    }

    PrmRegisterGroup const &group = *(groupIt->second);

    // Setup timing
    timelib64_t now = timelib_usecSince1970();

    // Get entity info
    dcgm_field_eid_t linkEntityId
        = threadCtx.watchInfo ? threadCtx.watchInfo->watchKey.entityId : threadCtx.entityKey.entityId;

    // Validate and decode link
    dcgm_link_t link { .raw = linkEntityId };

    if (link.parsed.type != DCGM_FE_GPU)
    {
        log_warning(
            "Invalid link type {} for PRM field {}", static_cast<uint8_t>(link.parsed.type & 0xFF), fieldMeta->fieldId);
        return DCGM_ST_NOT_SUPPORTED;
    }

    // Get NVML device - extract bit-fields to avoid reference issues
    unsigned int gpuId     = link.parsed.gpuId;
    unsigned int portIndex = link.parsed.index;

    if (!GetIsValidEntityId(DCGM_FE_GPU, gpuId))
    {
        log_error("Invalid GPU ID {}", gpuId);
        return DCGM_ST_BADPARAM;
    }

    auto localPortResult = TranslateNvLinkPrmEntityPortToLocalPort(fieldMeta->fieldId, portIndex);
    if (localPortResult.is_error())
    {
        if (!expectedGenerations.empty())
        {
            if (readNvmlReturn)
            {
                *readNvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
            }
            return localPortResult.error();
        }
        return CacheUnsupportedNvLinkPrmPort(threadCtx, linkEntityId, fieldMeta->fieldId, now);
    }
    unsigned int localPort = *localPortResult;

    auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId);
    if (safeNvmlDeviceResult.is_error())
    {
        if (readNvmlReturn)
        {
            *readNvmlReturn = NVML_ERROR_UNKNOWN;
        }
        if (!expectedGenerations.empty())
        {
            return safeNvmlDeviceResult.error();
        }
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, 0);
        return safeNvmlDeviceResult.error();
    }
    SafeNvmlHandle safeNvmlDevice = *safeNvmlDeviceResult;

    log_debug(
        "fieldId {} with entityId {} decodes to gpuId {} port {}", fieldMeta->fieldId, linkEntityId, gpuId, portIndex);

    // Prepare and execute hardware read
    nvmlPRMTLV_v1_t tlvBuffer = {};
    tlvBuffer.dataSize = packPpcntTlv(group.registerId, group.groupId, localPort, group.structSize, tlvBuffer.inData);

    nvmlReturn_t nvmlResult = m_nvmlDriver->NvmlDeviceReadWritePRM_v1(safeNvmlDevice, &tlvBuffer);
    if (nvmlResult != NVML_SUCCESS)
    {
        log_error("nvmlDeviceReadWritePRM_v1 failed for GPU {} port {} : {}", gpuId, portIndex, nvmlResult);
        if (readNvmlReturn)
        {
            *readNvmlReturn = nvmlResult;
        }
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlResult);
    }

    // Unpack data using aligned buffer
    alignas(8) std::byte dataBuffer[256] {}; // Max size of any PRM struct with proper alignment
    dcgmReturn_t ret = group.unpackFunc(tlvBuffer.outData, dataBuffer);
    if (ret != DCGM_ST_OK)
    {
        log_warning("Failed to unpack PRM data for GPU {} port {}", gpuId, portIndex);
        if (readNvmlReturn)
        {
            *readNvmlReturn = NVML_ERROR_UNKNOWN;
        }
        return ret;
    }

    // Cache all fields in this register group
    {
        DcgmLockGuard lg(m_mutex);
        for (auto const &field : group.fields)
        {
            uint64_t value = field.getValue(dataBuffer);
            CachePrmField(threadCtx,
                          linkEntityId,
                          field.fieldId,
                          fieldMeta->fieldId,
                          value,
                          now,
                          liveRequestedFieldCounts,
                          expectedGenerations);
        }
    }

    log_debug("Successfully read and cached PRM group data for GPU {} port {} (triggered by field {})",
              gpuId,
              portIndex,
              fieldMeta->fieldId);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkState(dcgmcm_update_thread_t &threadCtx, dcgm_field_meta_p fieldMeta)
{
    /* Caller already validated fieldMeta */

    timelib64_t now = timelib_usecSince1970();
    auto watchInfo  = threadCtx.watchInfo;

    if (!m_nvmlLoaded.load(std::memory_order_acquire)) [[unlikely]]
    {
        log_error("Cannot retrieve value for field ID {} because NVML isn't loaded.", fieldMeta->fieldId);
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_UNKNOWN;
        }
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, 0);
        return DCGM_ST_OK;
    }

    if (m_skipDriverCalls.load(std::memory_order_acquire)) [[unlikely]]
    {
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_UNKNOWN;
        }
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, 0);
        return DCGM_ST_OK;
    }

    // Get entity info
    dcgm_field_eid_t linkEntityId = watchInfo ? watchInfo->watchKey.entityId : threadCtx.entityKey.entityId;

    dcgm_link_t link { .raw = linkEntityId };

    if (link.parsed.type != DCGM_FE_GPU)
    {
        log_warning("Invalid link type {} for NVLink state field {}",
                    static_cast<uint8_t>(link.parsed.type & 0xFF),
                    fieldMeta->fieldId);
        return DCGM_ST_NOT_SUPPORTED;
    }

    // Get NVML device - extract bit-fields to avoid reference issues
    unsigned int const gpuId     = link.parsed.gpuId;
    unsigned int const linkIndex = link.parsed.index;

    if (!GetIsValidEntityId(DCGM_FE_GPU, gpuId))
    {
        log_error("Invalid GPU ID {}", gpuId);
        return DCGM_ST_BADPARAM;
    }

    auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId);
    if (safeNvmlDeviceResult.is_error())
    {
        AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, 0);
        return safeNvmlDeviceResult.error();
    }
    SafeNvmlHandle safeNvmlDevice = *safeNvmlDeviceResult;

    log_verbose("NVLink state fieldId {} with entityId {} decodes to gpuId {} linkIndex {}",
                fieldMeta->fieldId,
                linkEntityId,
                gpuId,
                linkIndex);

    nvmlFieldValue_t val = {};
    val.fieldId          = NVML_FI_DEV_NVLINK_GET_STATE;
    val.scopeId          = linkIndex;

    nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlDeviceGetFieldValues(safeNvmlDevice, 1, &val);
    if (nvmlReturn != NVML_SUCCESS)
    {
        log_error("nvmlDeviceGetFieldValues failed for GPU {} link {} : {}", gpuId, linkIndex, nvmlReturn);
        DcgmLockGuard lg(m_mutex);
        AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, 0);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
    }

    if (val.nvmlReturn != NVML_SUCCESS)
    {
        log_error("NVML field return error for GPU {} link {} : {}", gpuId, linkIndex, val.nvmlReturn);
        DcgmLockGuard lg(m_mutex);
        AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(val.nvmlReturn), 0, now, 0);
        return DcgmNs::Utils::NvmlReturnToDcgmReturn(val.nvmlReturn);
    }

    int64_t stateValue = static_cast<int64_t>(val.value.uiVal);

    {
        DcgmLockGuard lg(m_mutex);
        AppendEntityInt64(threadCtx, stateValue, 0, now, 0);
    }

    log_debug("Successfully read NVLink state {} for GPU {} link {}", stateValue, gpuId, linkIndex);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ReadAndCacheNvLinkPrmCounters(dcgmcm_update_thread_t &threadCtx,
                                                             dcgm_field_meta_p fieldMeta,
                                                             LiveRequestedFieldCounts const *liveRequestedFieldCounts,
                                                             std::optional<uint64_t> expectedWatchGeneration)
{
    /* Caller already validated fieldMeta */

    timelib64_t now = timelib_usecSince1970();

    dcgm_field_eid_t linkEntityId
        = threadCtx.watchInfo ? threadCtx.watchInfo->watchKey.entityId : threadCtx.entityKey.entityId;

    dcgm_link_t link { .raw = linkEntityId };

    if (link.parsed.type != DCGM_FE_GPU)
    {
        log_warning("Invalid link type {} for PRM counter field {}",
                    static_cast<uint8_t>(link.parsed.type & 0xFF),
                    fieldMeta->fieldId);
        return DCGM_ST_NOT_SUPPORTED;
    }

    unsigned int gpuId     = link.parsed.gpuId;
    unsigned int portIndex = link.parsed.index;

    if (!GetIsValidEntityId(DCGM_FE_GPU, gpuId))
    {
        log_error("Invalid GPU ID {}", gpuId);
        return DCGM_ST_BADPARAM;
    }

    auto localPortResult = TranslateNvLinkPrmEntityPortToLocalPort(fieldMeta->fieldId, portIndex);
    if (localPortResult.is_error())
    {
        if (expectedWatchGeneration)
        {
            DcgmLockGuard lg(m_mutex);
            CachePrmCounterField(threadCtx,
                                 linkEntityId,
                                 fieldMeta->fieldId,
                                 DCGM_INT64_NOT_SUPPORTED,
                                 now,
                                 liveRequestedFieldCounts,
                                 NVML_ERROR_INVALID_ARGUMENT,
                                 DCGM_ST_OK,
                                 expectedWatchGeneration);
            return DCGM_ST_OK;
        }
        return CacheUnsupportedNvLinkPrmPort(threadCtx, linkEntityId, fieldMeta->fieldId, now);
    }
    unsigned int localPort = *localPortResult;

    auto safeNvmlDeviceResult = GetSafeNvmlHandle(gpuId);
    if (safeNvmlDeviceResult.is_error())
    {
        DcgmLockGuard lg(m_mutex);
        CachePrmCounterField(threadCtx,
                             linkEntityId,
                             fieldMeta->fieldId,
                             NvmlErrorToInt64Value(NVML_ERROR_UNKNOWN),
                             now,
                             liveRequestedFieldCounts,
                             NVML_ERROR_UNKNOWN,
                             safeNvmlDeviceResult.error(),
                             expectedWatchGeneration);
        return DCGM_ST_OK;
    }
    SafeNvmlHandle safeNvmlDevice = *safeNvmlDeviceResult;

    log_debug("Reading PRM counter for field {} on GPU {} entity port {} (NVML localPort {})",
              fieldMeta->fieldId,
              gpuId,
              portIndex,
              localPort);

    nvmlPRMCounter_v1_t counter = {};
    counter.inData.localPort    = localPort;
    auto counterId              = GetPrmCounterId(fieldMeta->fieldId);
    if (!counterId)
    {
        log_error("Unsupported PRM counter field ID {}", fieldMeta->fieldId);
        return DCGM_ST_NOT_SUPPORTED;
    }
    counter.counterId = *counterId;

    nvmlPRMCounterList_v1_t counterList = {};
    counterList.numCounters             = 1;
    counterList.counters                = &counter;

    nvmlReturn_t nvmlResult = m_nvmlDriver->NvmlDeviceReadPRMCounters_v1(safeNvmlDevice, &counterList);
    if (nvmlResult != NVML_SUCCESS)
    {
        log_error("NvmlDeviceReadPRMCounters_v1 failed for GPU {} port {}: {}", gpuId, portIndex, nvmlResult);
        DcgmLockGuard lg(m_mutex);
        CachePrmCounterField(threadCtx,
                             linkEntityId,
                             fieldMeta->fieldId,
                             NvmlErrorToInt64Value(nvmlResult),
                             now,
                             liveRequestedFieldCounts,
                             nvmlResult,
                             DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlResult),
                             expectedWatchGeneration);
        return DCGM_ST_OK;
    }

    if (!counterList.counters || counterList.numCounters < 1)
    {
        log_warning("NVML returned no PRM counter data for GPU {} port {}", gpuId, portIndex);
        DcgmLockGuard lg(m_mutex);
        CachePrmCounterField(threadCtx,
                             linkEntityId,
                             fieldMeta->fieldId,
                             NvmlErrorToInt64Value(NVML_ERROR_UNKNOWN),
                             now,
                             liveRequestedFieldCounts,
                             NVML_ERROR_UNKNOWN,
                             DCGM_ST_NVML_ERROR,
                             expectedWatchGeneration);
        return DCGM_ST_OK;
    }

    nvmlPRMCounter_v1_t const &counterResult = counterList.counters[0];

    if (counterResult.counterValue.status != NVML_SUCCESS)
    {
        log_warning("Counter status error for GPU {} port {}: {}", gpuId, portIndex, counterResult.counterValue.status);
        DcgmLockGuard lg(m_mutex);
        CachePrmCounterField(threadCtx,
                             linkEntityId,
                             fieldMeta->fieldId,
                             NvmlErrorToInt64Value(counterResult.counterValue.status),
                             now,
                             liveRequestedFieldCounts,
                             counterResult.counterValue.status,
                             DcgmNs::Utils::NvmlReturnToDcgmReturn(counterResult.counterValue.status),
                             expectedWatchGeneration);
        return DCGM_ST_OK;
    }

    uint64_t value = 0;
    switch (counterResult.counterValue.outputType)
    {
        case NVML_VALUE_TYPE_UNSIGNED_INT:
            value = counterResult.counterValue.outputValue.uiVal;
            break;
        case NVML_VALUE_TYPE_UNSIGNED_LONG:
            value = counterResult.counterValue.outputValue.ulVal;
            break;
        case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
            value = counterResult.counterValue.outputValue.ullVal;
            break;
        default:
            log_warning("Unexpected value type {} for PRM counter field {}",
                        counterResult.counterValue.outputType,
                        fieldMeta->fieldId);
            DcgmLockGuard lg(m_mutex);
            CachePrmCounterField(threadCtx,
                                 linkEntityId,
                                 fieldMeta->fieldId,
                                 NvmlErrorToInt64Value(NVML_ERROR_UNKNOWN),
                                 now,
                                 liveRequestedFieldCounts,
                                 NVML_ERROR_UNKNOWN,
                                 DCGM_ST_NVML_ERROR,
                                 expectedWatchGeneration);
            return DCGM_ST_OK;
    }

    {
        DcgmLockGuard lg(m_mutex);
        CachePrmCounterField(threadCtx,
                             linkEntityId,
                             fieldMeta->fieldId,
                             static_cast<long long>(value),
                             now,
                             liveRequestedFieldCounts,
                             NVML_SUCCESS,
                             DCGM_ST_OK,
                             expectedWatchGeneration);
    }

    log_debug("Successfully read PRM counter for GPU {} port {}: value = {}", gpuId, portIndex, value);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::BufferOrCacheLatestGpuValue(dcgmcm_update_thread_t &threadCtx,
                                                           dcgm_field_meta_p fieldMeta)
{
    timelib64_t now               = 0;
    timelib64_t expireTime        = 0;
    timelib64_t previousQueryUsec = 0;
    nvmlReturn_t nvmlReturn;
    SafeNvmlHandle safeNvmlDevice = { nullptr, 0, 0 };

    if (!fieldMeta)
        return DCGM_ST_BADPARAM;

    unsigned int entityId      = threadCtx.entityKey.entityId;
    unsigned int entityGroupId = threadCtx.entityKey.entityGroupId;
    unsigned int gpuId         = m_numGpus; // Initialize to an invalid value for check below

    if (m_skipDriverCalls)
    {
        InsertNvmlErrorValue(threadCtx,
                             fieldMeta->fieldType,
                             NVML_ERROR_UNKNOWN,
                             threadCtx.watchInfo != nullptr ? threadCtx.watchInfo->maxAgeUsec : 0);
        log_error(
            "Cannot retrieve value for fieldId {} due to detected XID error in /dev/kmsg; inserting blank value instead.",
            fieldMeta->fieldId);
        return DCGM_ST_NVML_DRIVER_TIMEOUT;
    }

    dcgmReturn_t ret;
    {
        std::unique_ptr<DcgmLockGuard> lockGuard = std::make_unique<DcgmLockGuard>(m_mutex);
        ret                                      = GetGpuId(entityGroupId, entityId, gpuId);
        if (ret != DCGM_ST_OK)
        {
            return ret;
        }

        if (fieldMeta->scope != DCGM_FS_GLOBAL)
        {
            if (gpuId >= m_numGpus)
            {
                lockGuard.reset(nullptr);
                LOG_VERBOSE << "Cannot retrieve GPU value for invalid GPU index: " << gpuId;
                return DCGM_ST_GENERIC_ERROR;
            }

            if (entityGroupId == DCGM_FE_GPU && (m_gpus[gpuId].status == DcgmEntityStatusLost))
            {
                timelib64_t const maxAgeUsec = threadCtx.watchInfo != nullptr ? threadCtx.watchInfo->maxAgeUsec : 0;
                lockGuard.reset(nullptr);
                InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, NVML_ERROR_GPU_IS_LOST, maxAgeUsec);
                DCGM_LOG_WARNING << "Wrote blank value for fieldId " << fieldMeta->fieldId << ", gpuId " << gpuId
                                 << ", status " << m_gpus[gpuId].status;
                return DCGM_ST_OK;
            }

            if ((entityGroupId == DCGM_FE_GPU || entityGroupId == DCGM_FE_GPU_I || entityGroupId == DCGM_FE_GPU_CI)
                && (m_gpus[gpuId].status == DcgmEntityStatusDetached
                    || m_gpus[gpuId].status == DcgmEntityStatusInaccessible))
            {
                // For detached/inaccessible GPUs, return cached values for UUID, name, and PCI Bus ID
                timelib64_t now        = timelib_usecSince1970();
                timelib64_t expireTime = 0; // Cached values don't expire

                if (fieldMeta->fieldId == DCGM_FI_DEV_GPU_UUID && m_gpus[gpuId].uuid[0] != '\0')
                {
                    UnlockAndAppendEntityString(std::move(lockGuard), threadCtx, m_gpus[gpuId].uuid, now, expireTime);
                    return DCGM_ST_OK;
                }
                else if (fieldMeta->fieldId == DCGM_FI_DEV_GPU_NAME && m_gpus[gpuId].deviceName[0] != '\0')
                {
                    UnlockAndAppendEntityString(
                        std::move(lockGuard), threadCtx, m_gpus[gpuId].deviceName, now, expireTime);
                    return DCGM_ST_OK;
                }
                else if (fieldMeta->fieldId == DCGM_FI_DEV_PCI_BUS_ID && m_gpus[gpuId].pciInfo.busId[0] != '\0')
                {
                    UnlockAndAppendEntityString(
                        std::move(lockGuard), threadCtx, m_gpus[gpuId].pciInfo.busId, now, expireTime);
                    return DCGM_ST_OK;
                }

                auto const status            = m_gpus[gpuId].status;
                timelib64_t const maxAgeUsec = threadCtx.watchInfo != nullptr ? threadCtx.watchInfo->maxAgeUsec : 0;
                lockGuard.reset(nullptr);
                // For all other fields, return blank value
                InsertBlankValue(threadCtx, fieldMeta->fieldType, maxAgeUsec);
                log_warning(
                    "Wrote blank value for fieldId {} on entityGroupId {}, entityId {} and gpuId {} with status {}",
                    fieldMeta->fieldId,
                    entityGroupId,
                    entityId,
                    gpuId,
                    status);
                return DCGM_ST_OK;
            }
            safeNvmlDevice = m_gpus[gpuId].safeNvmlHandle;
        }
    }

    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    now = timelib_usecSince1970();

    /* Expiration is measured in absolute time */
    if (watchInfo && watchInfo->maxAgeUsec)
        expireTime = now - watchInfo->maxAgeUsec;

    /* Set without lock before we possibly return on error so we don't get in a hot
     * polling loop on something that is unsupported or errors. Not getting the lock
     * ahead of time because we don't want to hold the lock across a driver call that
     * could be long */
    if (watchInfo)
    {
        previousQueryUsec          = watchInfo->lastQueriedUsec;
        watchInfo->lastQueriedUsec = now;
    }

    unsigned int nvLinkId                 = 0;
    DcgmcmDirection_t nvLinkDirection     = DcgmcmDirectionAll;
    nvmlNvLinkErrorCounter_t errorCounter = NVML_NVLINK_ERROR_DL_CRC_FLIT;

    if (DcgmNs::Cache::TryGetNvLinkBandwidthFieldInfo(fieldMeta->fieldId, nvLinkId, nvLinkDirection))
    {
        ReadAndCacheNvLinkBandwidth(threadCtx, safeNvmlDevice, nvLinkId, nvLinkDirection, expireTime);
        return DCGM_ST_OK;
    }

    if (TryGetNvLinkErrorFieldInfo(fieldMeta->fieldId, nvLinkId, errorCounter))
    {
        ReadAndCacheNvLinkData(threadCtx, errorCounter, safeNvmlDevice, nvLinkId, expireTime);
        return DCGM_ST_OK;
    }

    // Legacy IDs use the shared GPM dispatch case only; watchInfo->watchKey retains the original field ID for metric
    // selection.
    unsigned short fieldIdForDispatch = fieldMeta->fieldId;
    if (fieldMeta->fieldId >= DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_FIRST_ID
        && fieldMeta->fieldId <= DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_LAST_ID)
    {
        fieldIdForDispatch = DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND;
        if (watchInfo == nullptr)
        {
            DCGM_LOG_ERROR << "WatchInfo is unexpectedly null";
            return DCGM_ST_GENERIC_ERROR;
        }
    }

    switch (fieldIdForDispatch)
    {
        case DCGM_FI_SYSTEM_DRIVER_VERSION:
        {
            char buf[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = { 0 };
            nvmlReturn = m_nvmlDriver->NvmlSystemGetDriverVersion(buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_SYSTEM_NVML_VERSION:
        {
            char buf[NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE] = { 0 };
            nvmlReturn                                     = m_nvmlDriver->NvmlSystemGetNVMLVersion(buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_SYSTEM_PROCESS_NAME:
        {
            char buf[128] = { 0 };
            nvmlReturn    = m_nvmlDriver->NvmlSystemGetProcessName((unsigned int)getpid(), buf, sizeof(buf) - 1);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_SYSTEM_GPU_QUANTITY:
        {
            unsigned int deviceCount = 0;

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetCount_v2(&deviceCount);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityInt64(threadCtx, (long long)deviceCount, 0, now, expireTime);
            break;
        }

        case DCGM_FI_CUDA_DRIVER_VERSION:
        {
            int systemCudaVersion = 0;
            nvmlReturn            = m_nvmlDriver->NvmlSystemGetCudaDriverVersion_v2(&systemCudaVersion);

            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, (long long)systemCudaVersion, 0, now, expireTime);
            break;
        }

        case DCGM_FI_IMEX_DOMAIN_STATUS:
        {
            // NOTE: This field, and the subsequent field, push cached values which are updated
            // every 60 seconds.
            std::string domainStatus = m_imexManager.GetDomainStatus();
            AppendEntityString(threadCtx, domainStatus.c_str(), now, expireTime);
            break;
        }

        case DCGM_FI_IMEX_DAEMON_STATUS:
        {
            // NOTE: See DCGM_FI_IMEX_DOMAIN_STATUS comment above regarding cache behavior.
            int64_t daemonStatus = m_imexManager.GetDaemonStatus();
            AppendEntityInt64(threadCtx, daemonStatus, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_GPU_NAME:
        {
            char buf[NVML_DEVICE_NAME_BUFFER_SIZE] = { 0 };

            switch (entityGroupId)
            {
                case DCGM_FE_GPU:
                    nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                                     ? NVML_ERROR_INVALID_ARGUMENT
                                     : m_nvmlDriver->NvmlDeviceGetName(safeNvmlDevice, buf, sizeof(buf));
                    if (watchInfo)
                    {
                        watchInfo->lastStatus = nvmlReturn;
                    }

                    if (nvmlReturn != NVML_SUCCESS)
                    {
                        AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }
                    AppendEntityString(threadCtx, buf, now, expireTime);
                    break;

                case DCGM_FE_GPU_I:
                {
                    {
                        std::unique_ptr<DcgmLockGuard> lockGuard = std::make_unique<DcgmLockGuard>(m_mutex);
                        if (!m_gpus[gpuId].migEnabled)
                        {
                            lockGuard.reset(nullptr);
                            DCGM_LOG_ERROR << "A MIG related fields is requested for GPU without enabled MIG";
                            return DCGM_ST_NOT_SUPPORTED;
                        }
                        unsigned int localGIIndex      = entityId % m_gpus[gpuId].maxGpcs;
                        std::string const &profileName = m_gpus[gpuId].instances[localGIIndex].GetProfileName();
                        if (profileName.empty())
                        {
                            snprintf(buf, sizeof(buf), "%s", DCGM_STR_BLANK);
                        }
                        else
                        {
                            snprintf(buf, sizeof(buf), "%s", profileName.c_str());
                        }
                    }
                    AppendEntityString(threadCtx, buf, now, expireTime);
                    break;
                }

                case DCGM_FE_GPU_CI:
                {
                    std::unique_ptr<DcgmLockGuard> lockGuard = std::make_unique<DcgmLockGuard>(m_mutex);
                    if (!m_gpus[gpuId].migEnabled)
                    {
                        lockGuard.reset(nullptr);
                        DCGM_LOG_ERROR << "A MIG related fields is requested for GPU without enabled MIG";
                        return DCGM_ST_NOT_SUPPORTED;
                    }
#if defined(NV_VMWARE)
                    std::string migName;
                    std::vector<std::string> migTempName;
                    char nameBuf[NVML_DEVICE_NAME_BUFFER_SIZE] = { 0 };
                    nvmlReturn                                 = NVML_ERROR_INVALID_ARGUMENT;

                    auto instanceDevice = GetComputeInstanceNvmlDevice(
                        gpuId,
                        static_cast<dcgm_field_entity_group_t>(threadCtx.entityKey.entityGroupId),
                        threadCtx.entityKey.entityId);
                    lockGuard.reset(nullptr);
                    if (instanceDevice.nvmlDevice != nullptr)
                    {
                        nvmlReturn = m_nvmlDriver->NvmlDeviceGetName(instanceDevice, nameBuf, sizeof(buf));
                    }
                    if (watchInfo)
                    {
                        watchInfo->lastStatus = nvmlReturn;
                    }
                    if (nvmlReturn != NVML_SUCCESS)
                    {
                        AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }

                    // Extract MIG device name from the full device name. These are prefixed with "MIG".
                    migName = strstr(nameBuf, "MIG");
                    if (migName.empty())
                    {
                        snprintf(buf, sizeof(buf), "%s", DCGM_STR_BLANK);
                    }
                    else
                    {
                        // Remove the MIG prefix from the name.
                        dcgmTokenizeString(migName, " ", migTempName);
                        snprintf(buf, NVML_DEVICE_NAME_BUFFER_SIZE, "%s", migTempName[1].c_str());
                    }
                    AppendEntityString(threadCtx, buf, now, expireTime);
#else
                    DcgmNs::Mig::GpuInstanceId gpuInstanceId {};
                    ret = m_migManager.GetInstanceIdFromComputeInstanceId(DcgmNs::Mig::ComputeInstanceId { entityId },
                                                                          gpuInstanceId);
                    if (ret != DCGM_ST_OK)
                    {
                        snprintf(buf, sizeof(buf), "%s", DCGM_STR_BLANK);
                    }
                    else
                    {
                        unsigned int localGIIndex = gpuInstanceId.id % m_gpus[gpuId].maxGpcs;
                        dcgmcm_gpu_compute_instance_t ci {};
                        ret = m_gpus[gpuId].instances[localGIIndex].GetComputeInstanceById(
                            DcgmNs::Mig::ComputeInstanceId { entityId }, ci);
                        if (ret != DCGM_ST_OK || ci.profileName.empty())
                        {
                            snprintf(buf, sizeof(buf), "%s", DCGM_STR_BLANK);
                        }
                        else
                        {
                            snprintf(buf, sizeof(buf), "%s", ci.profileName.c_str());
                        }
                    }
                    lockGuard.reset(nullptr);
                    AppendEntityString(threadCtx, buf, now, expireTime);
#endif
                    break;
                }

                default:
                {
                    snprintf(buf, sizeof(buf), "Unsupported entity group");
                    AppendEntityString(threadCtx, buf, now, expireTime);
                    break;
                }
            }
            break;
        }

        case DCGM_FI_DEV_GPU_BRAND:
        {
            nvmlBrandType_t brand;
            const char *brandString = nullptr;
            nvmlReturn              = (safeNvmlDevice.nvmlDevice == nullptr)
                                          ? NVML_ERROR_INVALID_ARGUMENT
                                          : m_nvmlDriver->NvmlDeviceGetBrand(safeNvmlDevice, &brand);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* String constants stolen from nvsmi/reporting.c. Using switch instead
             * of table in case more are added */
            switch (brand)
            {
                case NVML_BRAND_QUADRO:
                    brandString = "Quadro";
                    break;
                case NVML_BRAND_TESLA:
                    brandString = "Tesla";
                    break;
                case NVML_BRAND_NVS:
                    brandString = "NVS";
                    break;
                case NVML_BRAND_GRID:
                    brandString = "Grid";
                    break;
                case NVML_BRAND_NVIDIA_VAPPS:
                    brandString = "NVIDIA Virtual Applications";
                    break;
                case NVML_BRAND_NVIDIA_VPC:
                    brandString = "NVIDIA Virtual PC";
                    break;
                case NVML_BRAND_NVIDIA_VCS:
                    brandString = "NVIDIA Virtual Compute Server";
                    break;
                case NVML_BRAND_NVIDIA_VWS:
                    brandString = "NVIDIA RTX Virtual Workstation";
                    break;
                case NVML_BRAND_NVIDIA_VGAMING:
                    brandString = "NVIDIA vGaming";
                    break;
                case NVML_BRAND_GEFORCE:
                    brandString = "GeForce";
                    break;
                case NVML_BRAND_TITAN:
                    brandString = "Titan";
                    break;
                case NVML_BRAND_QUADRO_RTX:
                    brandString = "Quadro RTX";
                    break;
                case NVML_BRAND_NVIDIA_RTX:
                    brandString = "NVIDIA RTX";
                    break;
                case NVML_BRAND_NVIDIA:
                    brandString = "NVIDIA";
                    break;
                case NVML_BRAND_GEFORCE_RTX:
                    brandString = "GeForce RTX";
                    break;
                case NVML_BRAND_TITAN_RTX:
                    brandString = "Titan RTX";
                    break;
                case NVML_BRAND_UNKNOWN:
                default:
                    brandString = "Unknown";
                    break;
            }

            /* DCGM-2363 tracks making AppendEntityString() use const char * rather than char * */
            AppendEntityString(threadCtx, (char *)brandString, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_NVML_INDEX:
        {
            /* There's really no point in making the call since we passed in what we want */
            if (watchInfo)
            {
                watchInfo->lastStatus = NVML_SUCCESS;
            }
            auto nvmlIdxOpt = GpuIdToNvmlIndex(gpuId);
            if (!nvmlIdxOpt)
            {
                log_error("failed to get the nvml index from gpu id: {}.", gpuId);
                AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
            }
            else
            {
                AppendEntityInt64(threadCtx, *nvmlIdxOpt, 0, now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_BOARD_SERIAL:
        {
            char buf[NVML_DEVICE_SERIAL_BUFFER_SIZE] = { 0 };

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSerial(safeNvmlDevice, buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_CPU_AFFINITY_0:
        case DCGM_FI_DEV_CPU_AFFINITY_1:
        case DCGM_FI_DEV_CPU_AFFINITY_2:
        case DCGM_FI_DEV_CPU_AFFINITY_3:
        {
            // We request eight 64-bit values from nvml despite only having enum
            // entries for the first four. This is to match
            // DCGM_AFFINITY_BITMASK_ARRAY_SIZE and the behavior of NVML
            // injection, which will write eight values into whatever buffer we pass in
            unsigned long saveValue = 0;
            unsigned long values[8] = { 0 };
            unsigned int Nlongs     = 8;
            int affinityIndex       = fieldMeta->fieldId - DCGM_FI_DEV_CPU_AFFINITY_0;

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetCpuAffinity(safeNvmlDevice, Nlongs, (unsigned long *)&values[0]);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* Save the value that corresponds with the requested field */
            saveValue = values[affinityIndex];

            AppendEntityInt64(threadCtx, saveValue, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_MEMORY_AFFINITY_0:
        case DCGM_FI_DEV_MEMORY_AFFINITY_1:
        case DCGM_FI_DEV_MEMORY_AFFINITY_2:
        case DCGM_FI_DEV_MEMORY_AFFINITY_3:
        {
            // We request eight 64-bit values from nvml despite only having enum
            // entries for the first four. This is to match
            // DCGM_AFFINITY_BITMASK_ARRAY_SIZE and the behavior of NVML
            // injection, which will write eight values into whatever buffer we pass in
            unsigned long values[8] = { 0 };
            unsigned int Nlongs     = 8;
            int affinityIndex       = fieldMeta->fieldId - DCGM_FI_DEV_MEMORY_AFFINITY_0;

            if (safeNvmlDevice.nvmlDevice == nullptr)
            {
                nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
            }
            else
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetMemoryAffinity(
                    safeNvmlDevice, Nlongs, (unsigned long *)&values[0], NVML_AFFINITY_SCOPE_NODE);
            }

            if (watchInfo)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, values[affinityIndex], 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_GPU_UUID:
        {
            if (m_gpus[gpuId].status == DcgmEntityStatusFake)
            {
                AppendEntityString(threadCtx, m_gpus[gpuId].uuid, now, expireTime);
            }
            else
            {
                char buf[NVML_DEVICE_UUID_V2_BUFFER_SIZE] = { 0 };

                nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
                switch (threadCtx.entityKey.entityGroupId)
                {
                    case DCGM_FE_GPU:
                    {
                        if (safeNvmlDevice.nvmlDevice != nullptr)
                        {
                            nvmlReturn = m_nvmlDriver->NvmlDeviceGetUUID(safeNvmlDevice, buf, sizeof(buf));
                        }
                        break;
                    }
                    case DCGM_FE_GPU_I: // Fall through
                    case DCGM_FE_GPU_CI:
                    {
                        SafeNvmlHandle instanceDevice;
                        {
                            DcgmLockGuard dlg(m_mutex);
                            instanceDevice = GetComputeInstanceNvmlDevice(
                                gpuId,
                                static_cast<dcgm_field_entity_group_t>(threadCtx.entityKey.entityGroupId),
                                threadCtx.entityKey.entityId);
                        }
                        if (instanceDevice.nvmlDevice != nullptr)
                        {
                            nvmlReturn = m_nvmlDriver->NvmlDeviceGetUUID(instanceDevice, buf, sizeof(buf));
                        }
                        break;
                    }
                    default:
                    {
                        nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
                        break;
                    }
                }
                if (watchInfo)
                {
                    watchInfo->lastStatus = nvmlReturn;
                }

                if (nvmlReturn != NVML_SUCCESS)
                {
                    AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
                AppendEntityString(threadCtx, buf, now, expireTime);
            }

            break;
        }

        case DCGM_FI_DEV_GPU_MINOR_NUMBER:
        {
            unsigned int minorNumber = 0;
            nvmlReturn               = (safeNvmlDevice.nvmlDevice == nullptr)
                                           ? NVML_ERROR_INVALID_ARGUMENT
                                           : m_nvmlDriver->NvmlDeviceGetMinorNumber(safeNvmlDevice, &minorNumber);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, (long long)minorNumber, 1, now, expireTime);
            break;
        }

        case DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY:
        {
            int major     = 0;
            int minor     = 0;
            long long ccc = 0;
            nvmlReturn    = (safeNvmlDevice.nvmlDevice == nullptr)
                                ? NVML_ERROR_INVALID_ARGUMENT
                                : m_nvmlDriver->NvmlDeviceGetCudaComputeCapability(safeNvmlDevice, &major, &minor);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return (DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn));
            }

            // Store the major version in the upper 16 bits, and the minor version in the lower 16 bits
            ccc = ((long long)major << 16) | minor;
            AppendEntityInt64(threadCtx, ccc, 1, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_NVLINK_P2P_STATUS:
        {
            long long p2pBitmap = 0;
            dcgmReturn_t ret    = CreateNvlinkP2PStatusBitmap(safeNvmlDevice, gpuId, p2pBitmap, nvmlReturn);

            if (ret != DCGM_ST_OK)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return ret;
            }
            else
            {
                AppendEntityInt64(threadCtx, p2pBitmap, 0, now, expireTime);
            }

            break;
        }

        case DCGM_FI_DEV_INFOROM_OEM_VERSION:
        {
            char buf[NVML_DEVICE_INFOROM_VERSION_BUFFER_SIZE] = { 0 };

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetInforomVersion(safeNvmlDevice, NVML_INFOROM_OEM, buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_INFOROM_ECC_VERSION:
        {
            char buf[NVML_DEVICE_INFOROM_VERSION_BUFFER_SIZE] = { 0 };

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetInforomVersion(safeNvmlDevice, NVML_INFOROM_ECC, buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_INFOROM_POWER_VERSION:
        {
            char buf[NVML_DEVICE_INFOROM_VERSION_BUFFER_SIZE] = { 0 };

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetInforomVersion(safeNvmlDevice, NVML_INFOROM_POWER, buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_INFOROM_IMAGE_VERSION:
        {
            char buf[NVML_DEVICE_INFOROM_VERSION_BUFFER_SIZE] = { 0 };

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetInforomImageVersion(safeNvmlDevice, buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_INFOROM_CHECKSUM:
        {
            unsigned int checksum = 0;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetInforomConfigurationChecksum(safeNvmlDevice, &checksum);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, (long long)checksum, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_INFOROM_VALID:
        {
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceValidateInforom(safeNvmlDevice);

            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS && nvmlReturn != NVML_ERROR_CORRUPTED_INFOROM)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            unsigned long long valid = ((nvmlReturn == NVML_SUCCESS) ? 1 : 0);

            AppendEntityInt64(threadCtx, valid, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_VBIOS_VERSION:
        {
            char buf[NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE] = { 0 };

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetVbiosVersion(safeNvmlDevice, buf, sizeof(buf));
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityString(threadCtx, buf, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_LICENSE_STATUS:
        {
            nvmlGridLicensableFeatures_t licFeat {};

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetGridLicensableFeatures(safeNvmlDevice, &licFeat);

            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, VgpuLicenseStatusFromGridFeatures(licFeat), 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_PCI_BUS_ID:
        case DCGM_FI_DEV_PCI_COMBINED_ID:
        case DCGM_FI_DEV_PCI_SUBSYS_ID:
        {
            nvmlPciInfo_t pciInfo;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetPciInfo_v3(safeNvmlDevice, &pciInfo);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                /* Append a blank value of the correct type for our fieldId */
                switch (fieldMeta->fieldType)
                {
                    case DCGM_FT_STRING:
                        AppendEntityString(threadCtx, NvmlErrorToStringValue(nvmlReturn), now, expireTime);
                        break;
                    case DCGM_FT_INT64:
                        AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                        break;
                    default:
                        log_error("Unhandled field type: {}", fieldMeta->fieldType);
                        break;
                }

                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* Success. Append the correct value */
            switch (fieldMeta->fieldId)
            {
                case DCGM_FI_DEV_PCI_BUS_ID:
                    AppendEntityString(threadCtx, pciInfo.busId, now, expireTime);
                    break;
                case DCGM_FI_DEV_PCI_COMBINED_ID:
                    AppendEntityInt64(threadCtx, (long long)pciInfo.pciDeviceId, 0, now, expireTime);
                    break;
                case DCGM_FI_DEV_PCI_SUBSYS_ID:
                    AppendEntityInt64(threadCtx, (long long)pciInfo.pciSubSystemId, 0, now, expireTime);
                    break;
                default:
                    log_error("Unhandled fieldId {}", (int)fieldMeta->fieldId);
                    break;
            }


            break;
        }

        case DCGM_FI_DEV_GPU_TEMP_CELSIUS:
        {
            unsigned int tempUint;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetTemperature(safeNvmlDevice, NVML_TEMPERATURE_GPU, &tempUint);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            constexpr unsigned int MAX_TEMPUINT { 200 };
            if (tempUint > MAX_TEMPUINT)
            {
                log_warning(
                    "Value out of range on GPU {}. GPU Temperature returned from NVML: {}; expected range: [0, {}].",
                    gpuId,
                    tempUint,
                    MAX_TEMPUINT);
                return DCGM_ST_OK;
            }

            AppendEntityInt64(threadCtx, (long long)tempUint, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_MEMORY_TEMP_CELSIUS:
        {
            unsigned int temp;
            nvmlFieldValue_t value = {};
            value.fieldId          = NVML_FI_DEV_MEMORY_TEMP;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetFieldValues(safeNvmlDevice, 1, &value);
            if (nvmlReturn != NVML_SUCCESS || value.nvmlReturn != NVML_SUCCESS)
            {
                nvmlReturn_t nvmlErr = nvmlReturn == NVML_SUCCESS ? value.nvmlReturn : nvmlReturn;
                if (watchInfo)
                    watchInfo->lastStatus = nvmlErr;
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlErr), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlErr);
            }

            if (watchInfo)
                watchInfo->lastStatus = NVML_SUCCESS;

            if (value.value.uiVal > 200)
            {
                log_debug("Memory temperature {} exceeds 200C threshold for GPU {}; blanking value",
                          value.value.uiVal,
                          gpuId);
                AppendEntityInt64(threadCtx, DCGM_INT64_BLANK, 0, now, expireTime);
                return DCGM_ST_OK;
            }

            /* Ignore value.valueType, WaR for nvml setting type as double */
            /* See nvbugs/4300930 affecting r545 */
            temp = value.value.uiVal;
            AppendEntityInt64(threadCtx, temp, 0, now, expireTime);

            break;
        }

        case DCGM_FI_DEV_MEMORY_UNREPAIRABLE:
        {
            nvmlUnrepairableMemoryStatus_v1_t unrepairableMemoryStatus {};
            unrepairableMemoryStatus.version = nvmlUnrepairableMemoryStatus_v1;
            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetUnrepairableMemoryFlag(safeNvmlDevice, &unrepairableMemoryStatus);
            if (watchInfo)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, (long long)unrepairableMemoryStatus.bUnrepairableMemory, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_GPU_MAX_OP_TEMP_CELSIUS:    // Fall through is intentional
        case DCGM_FI_DEV_MEMORY_MAX_OP_TEMP_CELSIUS: // Fall through is intentional
        case DCGM_FI_DEV_GPU_TEMP_SLOWDOWN_CELSIUS:  /* Fall through is intentional */
        case DCGM_FI_DEV_GPU_TEMP_SHUTDOWN_CELSIUS:
        {
            nvmlTemperatureThresholds_t thresholdType = NVML_TEMPERATURE_THRESHOLD_COUNT;
            unsigned int temp;

            switch (fieldMeta->fieldId)
            {
                case DCGM_FI_DEV_GPU_MAX_OP_TEMP_CELSIUS:
                    thresholdType = NVML_TEMPERATURE_THRESHOLD_GPU_MAX;
                    break;
                case DCGM_FI_DEV_MEMORY_MAX_OP_TEMP_CELSIUS:
                    thresholdType = NVML_TEMPERATURE_THRESHOLD_MEM_MAX;
                    break;
                case DCGM_FI_DEV_GPU_TEMP_SLOWDOWN_CELSIUS:
                    thresholdType = NVML_TEMPERATURE_THRESHOLD_SLOWDOWN;
                    break;
                case DCGM_FI_DEV_GPU_TEMP_SHUTDOWN_CELSIUS:
                    thresholdType = NVML_TEMPERATURE_THRESHOLD_SHUTDOWN;
                    break;
                default:
                    log_error("Unexpected temperature threshold type: {}", fieldMeta->fieldId);
                    AppendEntityInt64(threadCtx, 0, 0, now, expireTime);
                    return DCGM_ST_NVML_ERROR;
            }

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetTemperatureThreshold(safeNvmlDevice, thresholdType, &temp);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, temp, 0, now, expireTime);

            break;
        }
        case DCGM_FI_DEV_GPU_TEMP_MARGIN_CELSIUS:
        {
            nvmlMarginTemperature_v1_t temp {};

            temp.version         = nvmlMarginTemperature_v1;
            nvmlReturn_t nvmlRet = (safeNvmlDevice.nvmlDevice == nullptr)
                                       ? NVML_ERROR_INVALID_ARGUMENT
                                       : m_nvmlDriver->NvmlDeviceGetMarginTemperature(safeNvmlDevice, &temp);
            if (nvmlRet != NVML_SUCCESS)
            {
                log_error("Could not read margin temperature. NVML return {}", m_nvmlDriver->NvmlErrorString(nvmlRet));
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlRet), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet);
            }

            log_debug("Read margin temperature {}", temp.marginTemperature);
            int celsiusValue = temp.marginTemperature;
            AppendEntityInt64(threadCtx, celsiusValue, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_WATTS:
        {
            unsigned int powerUint;
            double powerDbl;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetPowerUsage(safeNvmlDevice, &powerUint);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            powerDbl = ((double)powerUint) / 1000.0; /* Convert to watts */
            AppendEntityDouble(threadCtx, powerDbl, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_RAW_WATTS:
        {
            double powerDbl;

            nvmlFieldValue_t value = {};
            value.fieldId          = NVML_FI_DEV_POWER_INSTANT;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetFieldValues(safeNvmlDevice, 1, &value);
            if (nvmlReturn != NVML_SUCCESS || value.nvmlReturn != NVML_SUCCESS)
            {
                nvmlReturn_t nvmlErr = nvmlReturn == NVML_SUCCESS ? value.nvmlReturn : nvmlReturn;
                if (watchInfo)
                    watchInfo->lastStatus = nvmlErr;
                AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlErr), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlErr);
            }

            if (watchInfo)
                watchInfo->lastStatus = NVML_SUCCESS;

            powerDbl = ((double)value.value.uiVal) / 1000.0; /* Convert to watts */
            AppendEntityDouble(threadCtx, powerDbl, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_SM_CLOCK:
        case DCGM_FI_DEV_SM_CLOCK_HERTZ:
        {
            unsigned int valueI32 = 0;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetClockInfo(safeNvmlDevice, NVML_CLOCK_SM, &valueI32);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            long long value = (long long)valueI32;
            if (fieldMeta->fieldId == DCGM_FI_DEV_SM_CLOCK_HERTZ)
                value *= 1000000LL;

            AppendEntityInt64(threadCtx, value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_MEM_CLOCK:
        case DCGM_FI_DEV_MEMORY_CLOCK_HERTZ:
        {
            unsigned int valueI32 = 0;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetClockInfo(safeNvmlDevice, NVML_CLOCK_MEM, &valueI32);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            long long value = (long long)valueI32;
            if (fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_CLOCK_HERTZ)
                value *= 1000000LL;

            AppendEntityInt64(threadCtx, value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_VIDEO_CLOCK:
        case DCGM_FI_DEV_VIDEO_CLOCK_HERTZ:
        {
            unsigned int valueI32 = 0;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetClockInfo(safeNvmlDevice, NVML_CLOCK_VIDEO, &valueI32);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            long long value = (long long)valueI32;
            if (fieldMeta->fieldId == DCGM_FI_DEV_VIDEO_CLOCK_HERTZ)
                value *= 1000000LL;

            AppendEntityInt64(threadCtx, value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_MAX_SM_CLOCK: /* Intentional fall-through */
        case DCGM_FI_DEV_MAX_MEM_CLOCK:
        case DCGM_FI_DEV_MAX_VIDEO_CLOCK:
        case DCGM_FI_DEV_SM_MAX_CLOCK_HERTZ:
        case DCGM_FI_DEV_MEMORY_MAX_CLOCK_HERTZ:
        case DCGM_FI_DEV_VIDEO_MAX_CLOCK_HERTZ:
        {
            unsigned int valueI32 = 0;
            nvmlClockType_t clockType;

            if (fieldMeta->fieldId == DCGM_FI_DEV_MAX_SM_CLOCK || fieldMeta->fieldId == DCGM_FI_DEV_SM_MAX_CLOCK_HERTZ)
                clockType = NVML_CLOCK_SM;
            else if (fieldMeta->fieldId == DCGM_FI_DEV_MAX_MEM_CLOCK
                     || fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_MAX_CLOCK_HERTZ)
                clockType = NVML_CLOCK_MEM;
            else
                clockType = NVML_CLOCK_VIDEO;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetMaxClockInfo(safeNvmlDevice, clockType, &valueI32);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            long long value = (long long)valueI32;
            if (fieldMeta->fieldId == DCGM_FI_DEV_SM_MAX_CLOCK_HERTZ
                || fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_MAX_CLOCK_HERTZ
                || fieldMeta->fieldId == DCGM_FI_DEV_VIDEO_MAX_CLOCK_HERTZ)
                value *= 1000000LL;

            AppendEntityInt64(threadCtx, value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_FAN_SPEED:
        case DCGM_FI_DEV_FAN_SPEED_RATIO:
        {
            unsigned int valueI32 = 0;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetFanSpeed(safeNvmlDevice, &valueI32);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                if (fieldMeta->fieldId == DCGM_FI_DEV_FAN_SPEED_RATIO)
                {
                    AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                }
                else
                {
                    AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                }
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (fieldMeta->fieldId == DCGM_FI_DEV_FAN_SPEED_RATIO)
            {
                AppendEntityDouble(threadCtx, valueI32 / 100.0, 0, now, expireTime);
            }
            else
            {
                AppendEntityInt64(threadCtx, static_cast<long long>(valueI32), 0, now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_PCIE_TX_THROUGHPUT:
        {
            /* Not supported */
            nvmlReturn = NVML_ERROR_NOT_SUPPORTED;
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
        }

        case DCGM_FI_DEV_PCIE_RX_THROUGHPUT:
        {
            /* Not supported */
            nvmlReturn = NVML_ERROR_NOT_SUPPORTED;
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
        }

        case DCGM_FI_DEV_PCIE_REPLAY_TOTAL:
        {
            unsigned int counter = 0;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetPcieReplayCounter(safeNvmlDevice, &counter);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, (long long)counter, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_GPU_UTIL:
        case DCGM_FI_DEV_GPU_UTIL_RATIO:
        case DCGM_FI_DEV_MEM_COPY_UTIL:
        case DCGM_FI_DEV_MEMORY_UTIL_RATIO:
        {
            nvmlUtilization_t utilization;
            unsigned int valueI32;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetUtilizationRates(safeNvmlDevice, &utilization);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                if (fieldMeta->fieldId == DCGM_FI_DEV_GPU_UTIL_RATIO
                    || fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_UTIL_RATIO)
                {
                    AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                }
                else
                {
                    AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                }
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (fieldMeta->fieldId == DCGM_FI_DEV_GPU_UTIL || fieldMeta->fieldId == DCGM_FI_DEV_GPU_UTIL_RATIO)
                valueI32 = utilization.gpu;
            else
                valueI32 = utilization.memory;
            if (valueI32 > 100)
            {
                log_error("Utilization of field [{}] is larger than 100, val: [{}].", fieldMeta->fieldId, valueI32);
            }

            if (fieldMeta->fieldId == DCGM_FI_DEV_GPU_UTIL_RATIO || fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_UTIL_RATIO)
            {
                AppendEntityDouble(threadCtx, valueI32 / 100.0, 0, now, expireTime);
            }
            else
            {
                AppendEntityInt64(threadCtx, static_cast<long long>(valueI32), 0, now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_ENC_UTIL:
        case DCGM_FI_DEV_ENC_UTIL_RATIO:
        {
            unsigned int encUtil;
            unsigned int samplingPeriodUs;

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetEncoderUtilization(safeNvmlDevice, &encUtil, &samplingPeriodUs);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                if (fieldMeta->fieldId == DCGM_FI_DEV_ENC_UTIL_RATIO)
                {
                    AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                }
                else
                {
                    AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                }
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (encUtil > 100)
            {
                log_error("Utilization of field [{}] is larger than 100, val: [{}].", fieldMeta->fieldId, encUtil);
            }
            if (fieldMeta->fieldId == DCGM_FI_DEV_ENC_UTIL_RATIO)
            {
                AppendEntityDouble(threadCtx, encUtil / 100.0, 0, now, expireTime);
            }
            else
            {
                AppendEntityInt64(threadCtx, encUtil, 0, now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_DEC_UTIL:
        case DCGM_FI_DEV_DEC_UTIL_RATIO:
        {
            unsigned int decUtil;
            unsigned int samplingPeriodUs;

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetDecoderUtilization(safeNvmlDevice, &decUtil, &samplingPeriodUs);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                if (fieldMeta->fieldId == DCGM_FI_DEV_DEC_UTIL_RATIO)
                {
                    AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                }
                else
                {
                    AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                }
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (decUtil > 100)
            {
                log_error("Utilization of field [{}] is larger than 100, val: [{}].", fieldMeta->fieldId, decUtil);
            }
            if (fieldMeta->fieldId == DCGM_FI_DEV_DEC_UTIL_RATIO)
            {
                AppendEntityDouble(threadCtx, decUtil / 100.0, 0, now, expireTime);
            }
            else
            {
                AppendEntityInt64(threadCtx, decUtil, 0, now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_CLOCKS_AUTOBOOST_MODE:
        {
            nvmlEnableState_t isEnabled, defaultIsEnabled;
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr) ? NVML_ERROR_INVALID_ARGUMENT
                                                                : m_nvmlDriver->NvmlDeviceGetAutoBoostedClocksEnabled(
                                                                      safeNvmlDevice, &isEnabled, &defaultIsEnabled);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, isEnabled, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS:
        {
            unsigned int powerLimitInt;
            double powerLimitDbl;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetPowerManagementLimit(safeNvmlDevice, &powerLimitInt);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            powerLimitDbl = powerLimitInt / 1000;
            AppendEntityDouble(threadCtx, powerLimitDbl, 0, now, expireTime);

            break;
        }


        case DCGM_FI_DEV_BOARD_POWER_LIMIT_DEFAULT_WATTS:
        {
            unsigned int defaultPowerLimitInt;
            double defaultPowerLimitDbl;

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetPowerManagementDefaultLimit(safeNvmlDevice, &defaultPowerLimitInt);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            defaultPowerLimitDbl = defaultPowerLimitInt / 1000;
            AppendEntityDouble(threadCtx, defaultPowerLimitDbl, 0, now, expireTime);

            break;
        }


        case DCGM_FI_DEV_BOARD_POWER_LIMIT_MAX_WATTS: /* fall-through is intentional */
        case DCGM_FI_DEV_BOARD_POWER_LIMIT_MIN_WATTS:
        {
            unsigned int maxLimitInt, minLimitInt;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetPowerManagementLimitConstraints(
                                   safeNvmlDevice, &minLimitInt, &maxLimitInt);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (fieldMeta->fieldId == DCGM_FI_DEV_BOARD_POWER_LIMIT_MAX_WATTS)
            {
                AppendEntityDouble(threadCtx, maxLimitInt / 1000, 0, now, expireTime);
            }
            else
            {
                AppendEntityDouble(threadCtx, minLimitInt / 1000, 0, now, expireTime);
            }


            break;
        }

        case DCGM_FI_DEV_APP_SM_CLOCK:
        case DCGM_FI_DEV_SM_APP_CLOCK_HERTZ:
        {
            unsigned int procClk;

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetApplicationsClock(safeNvmlDevice, NVML_CLOCK_GRAPHICS, &procClk);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            long long value = (long long)procClk;
            if (fieldMeta->fieldId == DCGM_FI_DEV_SM_APP_CLOCK_HERTZ)
                value *= 1000000LL;

            AppendEntityInt64(threadCtx, value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_APP_MEM_CLOCK:
        case DCGM_FI_DEV_MEMORY_APP_CLOCK_HERTZ:
        {
            unsigned int memClk;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetApplicationsClock(safeNvmlDevice, NVML_CLOCK_MEM, &memClk);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            long long value = (long long)memClk;
            if (fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_APP_CLOCK_HERTZ)
                value *= 1000000LL;

            AppendEntityInt64(threadCtx, value, 0, now, expireTime);
            break;
        }

        // DCGM_FI_DEV_CLOCKS_EVENT_REASONS is the canonical field for the deprecated throttle-reasons alias.
        case DCGM_FI_DEV_CLOCKS_EVENT_REASONS:
        {
            unsigned long long clocksEventReasons = 0;

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceGetCurrentClocksEventReasons(safeNvmlDevice, &clocksEventReasons);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, clocksEventReasons, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_CLOCKS_SUPPORTED:
        {
            AppendDeviceSupportedClocks(threadCtx, safeNvmlDevice, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_BAR1_TOTAL:
        case DCGM_FI_DEV_BAR1_USED:
        case DCGM_FI_DEV_BAR1_FREE:
        case DCGM_FI_DEV_BAR1_CAPACITY_BYTES:
        case DCGM_FI_DEV_BAR1_USED_BYTES:
        case DCGM_FI_DEV_BAR1_FREE_BYTES:
        {
            nvmlBAR1Memory_t bar1Memory;
            long long value;

            switch (threadCtx.entityKey.entityGroupId)
            {
                case DCGM_FE_GPU:
                {
                    nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                                     ? NVML_ERROR_INVALID_ARGUMENT
                                     : m_nvmlDriver->NvmlDeviceGetBAR1MemoryInfo(safeNvmlDevice, &bar1Memory);
                    break;
                }
                case DCGM_FE_GPU_I: // Fall through
                case DCGM_FE_GPU_CI:
                {
                    // Pass NVML the NVML device for the GPU instance
                    SafeNvmlHandle instanceDevice;
                    {
                        DcgmLockGuard dlg(m_mutex);
                        instanceDevice = GetComputeInstanceNvmlDevice(
                            gpuId,
                            static_cast<dcgm_field_entity_group_t>(threadCtx.entityKey.entityGroupId),
                            threadCtx.entityKey.entityId);
                    }
                    nvmlReturn = (instanceDevice.nvmlDevice == nullptr)
                                     ? NVML_ERROR_INVALID_ARGUMENT
                                     : m_nvmlDriver->NvmlDeviceGetBAR1MemoryInfo(instanceDevice, &bar1Memory);
                    break;
                }
                default:
                {
                    nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
                    break;
                }
            }
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (fieldMeta->fieldId == DCGM_FI_DEV_BAR1_TOTAL || fieldMeta->fieldId == DCGM_FI_DEV_BAR1_CAPACITY_BYTES)
                value = (long long)bar1Memory.bar1Total;
            else if (fieldMeta->fieldId == DCGM_FI_DEV_BAR1_USED || fieldMeta->fieldId == DCGM_FI_DEV_BAR1_USED_BYTES)
                value = (long long)bar1Memory.bar1Used;
            else // DCGM_FI_DEV_BAR1_FREE or DCGM_FI_DEV_BAR1_FREE_BYTES
                value = (long long)bar1Memory.bar1Free;

            if (fieldMeta->fieldId == DCGM_FI_DEV_BAR1_TOTAL || fieldMeta->fieldId == DCGM_FI_DEV_BAR1_USED
                || fieldMeta->fieldId == DCGM_FI_DEV_BAR1_FREE)
            {
                value = value / 1024 / 1024;
            }

            AppendEntityInt64(threadCtx, value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_FB_TOTAL:
        case DCGM_FI_DEV_FB_USED:
        case DCGM_FI_DEV_FB_FREE:
        case DCGM_FI_DEV_FB_RESERVED:
        case DCGM_FI_DEV_FB_USED_RATIO:
        case DCGM_FI_DEV_FB_CAPACITY_BYTES:
        case DCGM_FI_DEV_FB_USED_BYTES:
        case DCGM_FI_DEV_FB_FREE_BYTES:
        case DCGM_FI_DEV_FB_RESERVED_BYTES:

            ReadAndCacheFBMemoryInfo(gpuId, safeNvmlDevice, threadCtx, watchInfo, expireTime, fieldMeta->fieldId);
            break;

        case DCGM_FI_DEV_GPU_VIRTUAL_MODE:
        {
            /* Just save the static property of the GPU */
            if (watchInfo)
            {
                watchInfo->lastStatus = NVML_SUCCESS;
            }
            dcgmGpuVirtualizationMode_t virtualizationMode;
            {
                DcgmLockGuard dlg(m_mutex);
                virtualizationMode = m_gpus[gpuId].virtualizationMode;
            }
            AppendEntityInt64(threadCtx, (long long)virtualizationMode, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_SUPPORTED_INFO:
        {
            unsigned int vgpuCount = 0, i;
            std::vector<SafeVgpuTypeId> supportedVgpuTypeIds;
            dcgmDeviceVgpuTypeInfo_t *vgpuTypeInfo = NULL;
            nvmlReturn_t errorCode                 = NVML_SUCCESS;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSupportedVgpus(safeNvmlDevice, &vgpuCount, NULL);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;

            supportedVgpuTypeIds.resize(vgpuCount);
            vgpuTypeInfo = (dcgmDeviceVgpuTypeInfo_t *)malloc(sizeof(dcgmDeviceVgpuTypeInfo_t) * (vgpuCount + 1));
            if (!vgpuTypeInfo)
            {
                log_error("malloc of {} bytes failed", (int)(sizeof(*vgpuTypeInfo) * (vgpuCount + 1)));
                return DCGM_ST_MEMORY;
            }

            vgpuTypeInfo[0].version = dcgmDeviceVgpuTypeInfo_version2;

            if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                vgpuTypeInfo[0].vgpuTypeInfo.supportedVgpuTypeCount = 0;
                AppendEntityBlob(
                    threadCtx, vgpuTypeInfo, (int)(sizeof(*vgpuTypeInfo) * (vgpuCount + 1)), now, expireTime);
                free(vgpuTypeInfo);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* First element of the array holds the count */
            vgpuTypeInfo[0].vgpuTypeInfo.supportedVgpuTypeCount = vgpuCount;

            if (vgpuCount != 0)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetSupportedVgpus(
                    safeNvmlDevice, &vgpuCount, supportedVgpuTypeIds.data());
                if (watchInfo)
                    watchInfo->lastStatus = nvmlReturn;
                if (nvmlReturn != NVML_SUCCESS)
                {
                    log_error("nvmlDeviceGetSupportedVgpus failed with status {} for gpuId {}", (int)nvmlReturn, gpuId);
                    free(vgpuTypeInfo);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
            }

            for (i = 0; i < vgpuCount; i++)
            {
                vgpuTypeInfo[i + 1].version = dcgmDeviceVgpuTypeInfo_version2;

                unsigned int nameBufferSize = NVML_VGPU_NAME_BUFFER_SIZE;
                unsigned long long fbTotal;

                vgpuTypeInfo[i + 1].vgpuTypeInfo.vgpuTypeId = supportedVgpuTypeIds[i].vgpuTypeId;

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetName(
                    supportedVgpuTypeIds[i], vgpuTypeInfo[i + 1].vgpuTypeName, &nameBufferSize);
                if (nvmlReturn != NVML_SUCCESS)
                {
                    errorCode = nvmlReturn;
                    strcpy(vgpuTypeInfo[i + 1].vgpuTypeName, "Unknown");
                }

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetClass(
                    supportedVgpuTypeIds[i], vgpuTypeInfo[i + 1].vgpuTypeClass, &nameBufferSize);
                if (nvmlReturn != NVML_SUCCESS)
                {
                    errorCode = nvmlReturn;
                    strcpy(vgpuTypeInfo[i + 1].vgpuTypeClass, "Unknown");
                }

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetLicense(
                    supportedVgpuTypeIds[i], vgpuTypeInfo[i + 1].vgpuTypeLicense, NVML_GRID_LICENSE_BUFFER_SIZE);
                if (nvmlReturn != NVML_SUCCESS)
                {
                    errorCode = nvmlReturn;
                    strcpy(vgpuTypeInfo[i + 1].vgpuTypeLicense, "Unknown");
                }

                nvmlReturn
                    = m_nvmlDriver->NvmlVgpuTypeGetDeviceID(supportedVgpuTypeIds[i],
                                                            (unsigned long long *)&vgpuTypeInfo[i + 1].deviceId,
                                                            (unsigned long long *)&vgpuTypeInfo[i + 1].subsystemId);
                if ((NVML_SUCCESS != nvmlReturn))
                {
                    errorCode                       = nvmlReturn;
                    vgpuTypeInfo[i + 1].deviceId    = -1;
                    vgpuTypeInfo[i + 1].subsystemId = -1;
                }

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetNumDisplayHeads(
                    supportedVgpuTypeIds[i], (unsigned int *)&vgpuTypeInfo[i + 1].numDisplayHeads);
                if ((NVML_SUCCESS != nvmlReturn))
                {
                    errorCode                           = nvmlReturn;
                    vgpuTypeInfo[i + 1].numDisplayHeads = -1;
                }

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetMaxInstances(
                    safeNvmlDevice, supportedVgpuTypeIds[i], (unsigned int *)&vgpuTypeInfo[i + 1].maxInstances);
                if ((NVML_SUCCESS != nvmlReturn))
                {
                    errorCode                        = nvmlReturn;
                    vgpuTypeInfo[i + 1].maxInstances = -1;
                }

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetFrameRateLimit(
                    supportedVgpuTypeIds[i], (unsigned int *)&vgpuTypeInfo[i + 1].frameRateLimit);
                if ((NVML_SUCCESS != nvmlReturn))
                {
                    errorCode                          = nvmlReturn;
                    vgpuTypeInfo[i + 1].frameRateLimit = -1;
                }

                nvmlReturn
                    = m_nvmlDriver->NvmlVgpuTypeGetResolution(supportedVgpuTypeIds[i],
                                                              0,
                                                              (unsigned int *)&vgpuTypeInfo[i + 1].maxResolutionX,
                                                              (unsigned int *)&vgpuTypeInfo[i + 1].maxResolutionY);
                if ((NVML_SUCCESS != nvmlReturn))
                {
                    errorCode                          = nvmlReturn;
                    vgpuTypeInfo[i + 1].maxResolutionX = -1;
                    vgpuTypeInfo[i + 1].maxResolutionY = -1;
                }

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetFramebufferSize(supportedVgpuTypeIds[i], &fbTotal);
                fbTotal    = fbTotal / (1024 * 1024);
                vgpuTypeInfo[i + 1].fbTotal = fbTotal;
                if ((NVML_SUCCESS != nvmlReturn))
                {
                    errorCode                   = nvmlReturn;
                    vgpuTypeInfo[i + 1].fbTotal = -1;
                }

                nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetGpuInstanceProfileId(
                    supportedVgpuTypeIds[i], (unsigned int *)&vgpuTypeInfo[i + 1].gpuInstanceProfileId);
                if ((NVML_SUCCESS != nvmlReturn))
                {
                    errorCode                                = nvmlReturn;
                    vgpuTypeInfo[i + 1].gpuInstanceProfileId = INVALID_GPU_INSTANCE_PROFILE_ID;
                }
            }

            if (watchInfo)
                watchInfo->lastStatus = errorCode;
            AppendEntityBlob(threadCtx, vgpuTypeInfo, (int)(sizeof(*vgpuTypeInfo) * (vgpuCount + 1)), now, expireTime);
            free(vgpuTypeInfo);
            break;
        }

        case DCGM_FI_DEV_VGPU_SUPPORTED_IDS:
        {
            unsigned int vgpuCount = 0;
            unsigned int i;
            std::vector<SafeVgpuTypeId> supportedVgpuTypeIds;
            std::vector<nvmlVgpuTypeId_t> dcgmSupportedVgpuTypeIds;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSupportedVgpus(safeNvmlDevice, &vgpuCount, nullptr);
            if (watchInfo != nullptr)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                nvmlVgpuTypeId_t dummySupportedVgpuTypeIds {};
                memset(&dummySupportedVgpuTypeIds, 0, sizeof(dummySupportedVgpuTypeIds));
                AppendEntityBlob(
                    threadCtx, &dummySupportedVgpuTypeIds, (int)(sizeof(nvmlVgpuTypeId_t)), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            supportedVgpuTypeIds.resize(vgpuCount);
            dcgmSupportedVgpuTypeIds.resize(vgpuCount + 1);

            /* First element of the array holds the count */
            dcgmSupportedVgpuTypeIds[0] = vgpuCount;

            if (vgpuCount != 0)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetSupportedVgpus(
                    safeNvmlDevice, &vgpuCount, supportedVgpuTypeIds.data());
                if (watchInfo)
                {
                    watchInfo->lastStatus = nvmlReturn;
                }
                if (nvmlReturn != NVML_SUCCESS)
                {
                    nvmlVgpuTypeId_t dummySupportedVgpuTypeIds {};
                    memset(&dummySupportedVgpuTypeIds, 0, sizeof(dummySupportedVgpuTypeIds));
                    AppendEntityBlob(
                        threadCtx, &dummySupportedVgpuTypeIds, (int)(sizeof(nvmlVgpuTypeId_t)), now, expireTime);
                    log_error("nvmlDeviceGetSupportedVgpus failed with status {} for gpuId {}", (int)nvmlReturn, gpuId);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }

                for (i = 0; i < vgpuCount; i++)
                {
                    dcgmSupportedVgpuTypeIds[i + 1] = supportedVgpuTypeIds[i].vgpuTypeId;
                }
            }

            AppendEntityBlob(threadCtx,
                             dcgmSupportedVgpuTypeIds.data(),
                             (int)(sizeof(nvmlVgpuTypeId_t) * (vgpuCount + 1)),
                             now,
                             expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_TYPE_INFO:
        {
            unsigned int vgpuCount = 0;
            unsigned int i;
            nvmlReturn_t errorCode     = NVML_SUCCESS;
            unsigned long long fbTotal = 0;

            std::vector<SafeVgpuTypeId> supportedVgpuTypeIds;
            std::vector<dcgmDeviceSupportedVgpuTypeInfo_t> dcgmSupportedVgpuTypeInfo;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSupportedVgpus(safeNvmlDevice, &vgpuCount, nullptr);
            if (watchInfo != nullptr)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                dcgmDeviceSupportedVgpuTypeInfo_t dummySupportedVgpuTypeInfo {};
                memset(&dummySupportedVgpuTypeInfo, 0, sizeof(dummySupportedVgpuTypeInfo));
                AppendEntityBlob(threadCtx,
                                 &dummySupportedVgpuTypeInfo,
                                 (int)(sizeof(dcgmDeviceSupportedVgpuTypeInfo_t)),
                                 now,
                                 expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            supportedVgpuTypeIds.resize(vgpuCount);
            dcgmSupportedVgpuTypeInfo.resize(vgpuCount);

            if (vgpuCount != 0)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetSupportedVgpus(
                    safeNvmlDevice, &vgpuCount, supportedVgpuTypeIds.data());
                if (watchInfo)
                {
                    watchInfo->lastStatus = nvmlReturn;
                }
                if (nvmlReturn != NVML_SUCCESS)
                {
                    dcgmDeviceSupportedVgpuTypeInfo_t dummySupportedVgpuTypeInfo {};
                    memset(&dummySupportedVgpuTypeInfo, 0, sizeof(dummySupportedVgpuTypeInfo));
                    AppendEntityBlob(threadCtx,
                                     &dummySupportedVgpuTypeInfo,
                                     (int)(sizeof(dcgmDeviceSupportedVgpuTypeInfo_t)),
                                     now,
                                     expireTime);
                    log_error("nvmlDeviceGetSupportedVgpus failed with status {} for gpuId {}", (int)nvmlReturn, gpuId);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }

                for (i = 0; i < vgpuCount; i++)
                {
                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetDeviceID(supportedVgpuTypeIds[i],
                                                                       &dcgmSupportedVgpuTypeInfo[i].deviceId,
                                                                       &dcgmSupportedVgpuTypeInfo[i].subsystemId);
                    if ((NVML_SUCCESS != nvmlReturn))
                    {
                        errorCode                                = nvmlReturn;
                        dcgmSupportedVgpuTypeInfo[i].deviceId    = 0xFFFFFFFFFFFFFFFF;
                        dcgmSupportedVgpuTypeInfo[i].subsystemId = 0xFFFFFFFFFFFFFFFF;
                    }

                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetNumDisplayHeads(
                        supportedVgpuTypeIds[i], &dcgmSupportedVgpuTypeInfo[i].numDisplayHeads);
                    if ((NVML_SUCCESS != nvmlReturn))
                    {
                        errorCode                                    = nvmlReturn;
                        dcgmSupportedVgpuTypeInfo[i].numDisplayHeads = 0xFFFFFFFF;
                    }

                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetMaxInstances(
                        safeNvmlDevice, supportedVgpuTypeIds[i], &dcgmSupportedVgpuTypeInfo[i].maxInstances);
                    if ((NVML_SUCCESS != nvmlReturn))
                    {
                        errorCode                                 = nvmlReturn;
                        dcgmSupportedVgpuTypeInfo[i].maxInstances = 0xFFFFFFFF;
                    }

                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetFrameRateLimit(
                        supportedVgpuTypeIds[i], &dcgmSupportedVgpuTypeInfo[i].frameRateLimit);
                    if ((NVML_SUCCESS != nvmlReturn))
                    {
                        errorCode                                   = nvmlReturn;
                        dcgmSupportedVgpuTypeInfo[i].frameRateLimit = 0xFFFFFFFF;
                    }

                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetResolution(supportedVgpuTypeIds[i],
                                                                         0,
                                                                         &dcgmSupportedVgpuTypeInfo[i].maxResolutionX,
                                                                         &dcgmSupportedVgpuTypeInfo[i].maxResolutionY);
                    if ((NVML_SUCCESS != nvmlReturn))
                    {
                        errorCode                                   = nvmlReturn;
                        dcgmSupportedVgpuTypeInfo[i].maxResolutionX = 0xFFFFFFFF;
                        dcgmSupportedVgpuTypeInfo[i].maxResolutionY = 0xFFFFFFFF;
                    }

                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetFramebufferSize(supportedVgpuTypeIds[i], &fbTotal);
                    fbTotal    = fbTotal / (1024 * 1024);
                    dcgmSupportedVgpuTypeInfo[i].fbTotal = fbTotal;
                    if ((NVML_SUCCESS != nvmlReturn))
                    {
                        errorCode                            = nvmlReturn;
                        dcgmSupportedVgpuTypeInfo[i].fbTotal = 0xFFFFFFFFFFFFFFFF;
                    }

                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetGpuInstanceProfileId(
                        supportedVgpuTypeIds[i], &dcgmSupportedVgpuTypeInfo[i].gpuInstanceProfileId);
                    if ((NVML_SUCCESS != nvmlReturn))
                    {
                        errorCode                                         = nvmlReturn;
                        dcgmSupportedVgpuTypeInfo[i].gpuInstanceProfileId = INVALID_GPU_INSTANCE_PROFILE_ID;
                    }
                    if (watchInfo)
                    {
                        watchInfo->lastStatus = errorCode;
                    }
                }
            }

            AppendEntityBlob(threadCtx,
                             dcgmSupportedVgpuTypeInfo.data(),
                             (int)(sizeof(dcgmDeviceSupportedVgpuTypeInfo_t) * (vgpuCount)),
                             now,
                             expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_TYPE_NAME:
        {
            unsigned int vgpuCount = 0;

            std::vector<SafeVgpuTypeId> supportedVgpuTypeIds;
            char vgpuTypeNames[DCGM_MAX_VGPU_TYPES_PER_PGPU][DCGM_VGPU_NAME_BUFFER_SIZE];
            memset(vgpuTypeNames, '\0', sizeof(vgpuTypeNames)); // do not leak stack data
            for (auto &vgpuTypeName : std::span(vgpuTypeNames))
            {
                SafeCopyTo(vgpuTypeName, (char const *)"Unknown");
            }

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSupportedVgpus(safeNvmlDevice, &vgpuCount, nullptr);
            if (watchInfo != nullptr)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                log_debug("nvmlDeviceGetSupportedVgpus does not return supported vgpu types, using fallback names");
                AppendEntityBlob(threadCtx, vgpuTypeNames, sizeof(vgpuTypeNames), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            log_debug("nvmlDeviceGetSupportedVgpus returned supported {} vgpu types", vgpuCount);

            const size_t maxVgpuCount = std::min<size_t>(vgpuCount, DCGM_MAX_VGPU_TYPES_PER_PGPU);
            if (maxVgpuCount != vgpuCount)
            {
                log_warning("vgpuCount {} exceeds DCGM_MAX_VGPU_TYPES_PER_PGPU {}, capping",
                            vgpuCount,
                            DCGM_MAX_VGPU_TYPES_PER_PGPU);
            }

            // We must allocate the actual vgpuCount elements without capping, otherwise NVML will return not-sufficient
            // buffer size error again.
            supportedVgpuTypeIds.resize(vgpuCount);

            if (maxVgpuCount != 0)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetSupportedVgpus(
                    safeNvmlDevice, &vgpuCount, supportedVgpuTypeIds.data());
                if (watchInfo)
                {
                    watchInfo->lastStatus = nvmlReturn;
                }
                if (nvmlReturn != NVML_SUCCESS)
                {
                    log_error("nvmlDeviceGetSupportedVgpus failed with status ({}) {} for gpuId {}",
                              nvmlReturn,
                              nvmlErrorString(nvmlReturn),
                              gpuId);
                    for (auto &vgpuTypeName : std::span(vgpuTypeNames, maxVgpuCount))
                    {
                        SafeCopyTo(vgpuTypeName, (char const *)"Unknown");
                    }
                    AppendEntityBlob(threadCtx, vgpuTypeNames, sizeof(vgpuTypeNames), now, expireTime);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }

                std::vector<char> nvmlValueBuffer(DCGM_VGPU_NAME_BUFFER_SIZE);
                // note: std::views::zip will stop iterating when the shortest span is exhausted.
                for (auto [vgpuTypeName, vgpuTypeId] :
                     std::views::zip(std::span(vgpuTypeNames, maxVgpuCount), std::span(supportedVgpuTypeIds)))
                {
                    std::fill(nvmlValueBuffer.begin(), nvmlValueBuffer.end(), 0);
                    unsigned int nameBufferSize = nvmlValueBuffer.size();
                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetName(vgpuTypeId, nvmlValueBuffer.data(), &nameBufferSize);
                    if (nvmlReturn != NVML_SUCCESS)
                    {
                        log_error("nvmlVgpuTypeGetName returned an error: ({}) {} for gpuId {}",
                                  nvmlReturn,
                                  nvmlErrorString(nvmlReturn),
                                  gpuId);
                        if (watchInfo)
                        {
                            watchInfo->lastStatus = nvmlReturn;
                        }
                        SafeCopyTo(vgpuTypeName, (char const *)"Unknown");
                    }
                    else
                    {
                        SafeCopyTo(vgpuTypeName, nvmlValueBuffer.data());
                    }
                }
            }

            AppendEntityBlob(threadCtx, vgpuTypeNames, sizeof(vgpuTypeNames), now, expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_TYPE_CLASS:
        {
            unsigned int vgpuCount = 0;

            std::vector<SafeVgpuTypeId> supportedVgpuTypeIds;
            char vgpuTypeClasses[DCGM_MAX_VGPU_TYPES_PER_PGPU][DCGM_VGPU_NAME_BUFFER_SIZE];
            memset(vgpuTypeClasses, '\0', sizeof(vgpuTypeClasses)); // do not leak stack data
            for (auto &vgpuTypeClass : std::span(vgpuTypeClasses))
            {
                SafeCopyTo(vgpuTypeClass, (char const *)"Unknown");
            }

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSupportedVgpus(safeNvmlDevice, &vgpuCount, nullptr);
            if (watchInfo != nullptr)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                log_debug("nvmlDeviceGetSupportedVgpus does not return supported vgpu types, using fallback names");
                AppendEntityBlob(threadCtx, vgpuTypeClasses, sizeof(vgpuTypeClasses), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            log_debug("nvmlDeviceGetSupportedVgpus returned supported {} vgpu types", vgpuCount);

            const size_t maxVgpuCount = std::min<size_t>(vgpuCount, DCGM_MAX_VGPU_TYPES_PER_PGPU);
            if (maxVgpuCount != vgpuCount)
            {
                log_warning("vgpuCount {} exceeds DCGM_MAX_VGPU_TYPES_PER_PGPU {}, capping",
                            vgpuCount,
                            DCGM_MAX_VGPU_TYPES_PER_PGPU);
            }

            // We must allocate the actual vgpuCount elements without capping, otherwise NVML will return not-sufficient
            // buffer size error again.
            supportedVgpuTypeIds.resize(vgpuCount);

            if (maxVgpuCount != 0)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetSupportedVgpus(
                    safeNvmlDevice, &vgpuCount, supportedVgpuTypeIds.data());
                if (watchInfo)
                {
                    watchInfo->lastStatus = nvmlReturn;
                }
                if (nvmlReturn != NVML_SUCCESS)
                {
                    log_error("nvmlDeviceGetSupportedVgpus failed with status ({}) {} for gpuId {}",
                              nvmlReturn,
                              nvmlErrorString(nvmlReturn),
                              gpuId);
                    for (auto &vgpuTypeClass : std::span(vgpuTypeClasses, maxVgpuCount))
                    {
                        SafeCopyTo(vgpuTypeClass, (char const *)"Unknown");
                    }
                    AppendEntityBlob(threadCtx, vgpuTypeClasses, sizeof(vgpuTypeClasses), now, expireTime);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }

                std::vector<char> nvmlValueBuffer(DCGM_VGPU_NAME_BUFFER_SIZE);
                // note: std::views::zip will stop iterating when the shortest span is exhausted.
                for (auto [vgpuTypeClass, vgpuTypeId] :
                     std::views::zip(std::span(vgpuTypeClasses, maxVgpuCount), std::span(supportedVgpuTypeIds)))
                {
                    std::fill(nvmlValueBuffer.begin(), nvmlValueBuffer.end(), 0);
                    unsigned int nameBufferSize = nvmlValueBuffer.size();
                    nvmlReturn
                        = m_nvmlDriver->NvmlVgpuTypeGetClass(vgpuTypeId, nvmlValueBuffer.data(), &nameBufferSize);
                    if (nvmlReturn != NVML_SUCCESS)
                    {
                        log_error("nvmlVgpuTypeGetClass returned an error: ({}) {} for gpuId {}",
                                  nvmlReturn,
                                  nvmlErrorString(nvmlReturn),
                                  gpuId);
                        if (watchInfo)
                        {
                            watchInfo->lastStatus = nvmlReturn;
                        }
                        SafeCopyTo(vgpuTypeClass, (char const *)"Unknown");
                    }
                    else
                    {
                        SafeCopyTo(vgpuTypeClass, nvmlValueBuffer.data());
                    }
                }
            }

            AppendEntityBlob(threadCtx, vgpuTypeClasses, sizeof(vgpuTypeClasses), now, expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_TYPE_LICENSE:
        {
            unsigned int vgpuCount = 0;

            std::vector<SafeVgpuTypeId> supportedVgpuTypeIds;
            char vgpuTypeLicenses[DCGM_MAX_VGPU_TYPES_PER_PGPU][DCGM_GRID_LICENSE_BUFFER_SIZE];
            memset(vgpuTypeLicenses, '\0', sizeof(vgpuTypeLicenses)); // do not leak stack data
            for (auto &vgpuTypeLicense : std::span(vgpuTypeLicenses))
            {
                SafeCopyTo(vgpuTypeLicense, (char const *)"Unknown");
            }

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSupportedVgpus(safeNvmlDevice, &vgpuCount, nullptr);
            if (watchInfo != nullptr)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                log_debug("nvmlDeviceGetSupportedVgpus does not return supported vgpu types, using fallback names");
                AppendEntityBlob(threadCtx, vgpuTypeLicenses, sizeof(vgpuTypeLicenses), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            log_debug("nvmlDeviceGetSupportedVgpus returned supported {} vgpu types", vgpuCount);

            const size_t maxVgpuCount = std::min<size_t>(vgpuCount, DCGM_MAX_VGPU_TYPES_PER_PGPU);
            if (maxVgpuCount != vgpuCount)
            {
                log_warning("vgpuCount {} exceeds DCGM_MAX_VGPU_TYPES_PER_PGPU {}, capping",
                            vgpuCount,
                            DCGM_MAX_VGPU_TYPES_PER_PGPU);
            }

            // We must allocate the actual vgpuCount elements without capping, otherwise NVML will return not-sufficient
            // buffer size error again.
            supportedVgpuTypeIds.resize(vgpuCount);

            if (maxVgpuCount != 0)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetSupportedVgpus(
                    safeNvmlDevice, &vgpuCount, supportedVgpuTypeIds.data());
                if (watchInfo)
                {
                    watchInfo->lastStatus = nvmlReturn;
                }
                if (nvmlReturn != NVML_SUCCESS)
                {
                    log_error("nvmlDeviceGetSupportedVgpus failed with status ({}) {} for gpuId {}",
                              nvmlReturn,
                              nvmlErrorString(nvmlReturn),
                              gpuId);
                    for (auto &vgpuTypeLicense : std::span(vgpuTypeLicenses, maxVgpuCount))
                    {
                        SafeCopyTo(vgpuTypeLicense, (char const *)"Unknown");
                    }
                    AppendEntityBlob(threadCtx, vgpuTypeLicenses, sizeof(vgpuTypeLicenses), now, expireTime);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
                std::vector<char> nvmlValueBuffer(DCGM_GRID_LICENSE_BUFFER_SIZE);
                // note: std::views::zip will stop iterating when the shortest span is exhausted.
                for (auto [vgpuTypeLicense, vgpuTypeId] :
                     std::views::zip(std::span(vgpuTypeLicenses, maxVgpuCount), std::span(supportedVgpuTypeIds)))
                {
                    std::fill(nvmlValueBuffer.begin(), nvmlValueBuffer.end(), 0);
                    nvmlReturn = m_nvmlDriver->NvmlVgpuTypeGetLicense(
                        vgpuTypeId, nvmlValueBuffer.data(), (unsigned int)nvmlValueBuffer.size());
                    if (nvmlReturn != NVML_SUCCESS)
                    {
                        log_error("nvmlVgpuTypeGetLicense returned an error: ({}) {} for gpuId {}",
                                  nvmlReturn,
                                  nvmlErrorString(nvmlReturn),
                                  gpuId);
                        if (watchInfo)
                        {
                            watchInfo->lastStatus = nvmlReturn;
                        }
                        SafeCopyTo(vgpuTypeLicense, (char const *)"Unknown");
                    }
                    else
                    {
                        SafeCopyTo(vgpuTypeLicense, nvmlValueBuffer.data());
                    }
                }
            }

            AppendEntityBlob(threadCtx, vgpuTypeLicenses, sizeof(vgpuTypeLicenses), now, expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_CREATABLE_IDS:
        {
            unsigned int vgpuCount                 = 0;
            nvmlVgpuTypeId_t *creatableVgpuTypeIds = NULL;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetCreatableVgpus(safeNvmlDevice, &vgpuCount, NULL);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;

            // Add 1 to the count because the first spot is used to hold the count
            creatableVgpuTypeIds = (nvmlVgpuTypeId_t *)malloc(sizeof(*creatableVgpuTypeIds) * (vgpuCount + 1));
            if (!creatableVgpuTypeIds)
            {
                log_error("malloc of {} bytes failed", (int)(sizeof(*creatableVgpuTypeIds) * (vgpuCount + 1)));
                return DCGM_ST_MEMORY;
            }

            if (NVML_ERROR_INSUFFICIENT_SIZE != nvmlReturn)
            {
                creatableVgpuTypeIds[0] = 0;
                AppendEntityBlob(
                    threadCtx, creatableVgpuTypeIds, (int)(sizeof(creatableVgpuTypeIds[0])), now, expireTime);
                free(creatableVgpuTypeIds);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* First element of the array holds the count */
            creatableVgpuTypeIds[0] = vgpuCount;

            if (vgpuCount != 0)
            {
                nvmlReturn
                    = m_nvmlDriver->NvmlDeviceGetCreatableVgpus(safeNvmlDevice, &vgpuCount, creatableVgpuTypeIds + 1);
                if (watchInfo)
                    watchInfo->lastStatus = nvmlReturn;
                if (nvmlReturn != NVML_SUCCESS)
                {
                    log_error("nvmlDeviceGetCreatableVgpus failed with status {} for gpuId {}", (int)nvmlReturn, gpuId);
                    free(creatableVgpuTypeIds);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
            }

            AppendEntityBlob(threadCtx,
                             creatableVgpuTypeIds,
                             (int)(sizeof(*creatableVgpuTypeIds) * (vgpuCount + 1)),
                             now,
                             expireTime);

            free(creatableVgpuTypeIds);
            break;
        }

        case DCGM_FI_DEV_VGPU_INSTANCE_INFO:
        {
            unsigned int vgpuCount = 0;
            std::vector<SafeVgpuInstance> vgpuInstanceIds;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetActiveVgpus(safeNvmlDevice, &vgpuCount, nullptr);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;

            vgpuInstanceIds.resize(vgpuCount + 1);
            if ((vgpuCount > 0 && nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
                || (vgpuCount == 0 && nvmlReturn != NVML_SUCCESS))
            {
                nvmlVgpuInstance_t vgpuInstanceId = 0;
                AppendEntityBlob(threadCtx, &vgpuInstanceId, (int)(sizeof(nvmlVgpuInstance_t)), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* First element of the array holds the count */
            vgpuInstanceIds[0].vgpuInstance = vgpuCount;

            if (vgpuCount != 0)
            {
                nvmlReturn
                    = m_nvmlDriver->NvmlDeviceGetActiveVgpus(safeNvmlDevice, &vgpuCount, (vgpuInstanceIds.data() + 1));
                if (watchInfo)
                    watchInfo->lastStatus = nvmlReturn;
                if (nvmlReturn != NVML_SUCCESS)
                {
                    log_error("nvmlDeviceGetActiveVgpus failed with status {} for gpuId {}", (int)nvmlReturn, gpuId);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
            }

            std::vector<nvmlVgpuInstance_t> raw;
            raw.resize(vgpuCount + 1);
            for (unsigned int i = 0; i < vgpuCount + 1; ++i)
            {
                raw[i] = vgpuInstanceIds[i].vgpuInstance;
            }

            AppendEntityBlob(
                threadCtx, raw.data(), (int)(sizeof(nvmlVgpuInstance_t) * (vgpuCount + 1)), now, expireTime);

            /* Dynamic handling of add/remove vGPUs */
            ManageVgpuList(gpuId, vgpuInstanceIds.data());
            break;
        }

        case DCGM_FI_DEV_VGPU_UTIL_INFO:
        {
            unsigned int vgpuSamplesCount        = 0;
            unsigned long long lastSeenTimeStamp = 0;
            nvmlValueType_t sampleValType;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetVgpuUtilization(
                                   safeNvmlDevice, lastSeenTimeStamp, &sampleValType, &vgpuSamplesCount, NULL);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;

            if ((nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE) && !(nvmlReturn == NVML_SUCCESS && vgpuSamplesCount == 0))
            {
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            std::unique_ptr<nvmlVgpuInstanceUtilizationSample_t[]> vgpuUtilization
                = std::make_unique<nvmlVgpuInstanceUtilizationSample_t[]>(vgpuSamplesCount);
            nvmlReturn = m_nvmlDriver->NvmlDeviceGetVgpuUtilization(
                safeNvmlDevice, lastSeenTimeStamp, &sampleValType, &vgpuSamplesCount, vgpuUtilization.get());
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;

            if ((nvmlReturn != NVML_SUCCESS) && !(nvmlReturn == NVML_ERROR_INVALID_ARGUMENT && vgpuSamplesCount == 0))
            {
                log_warning(
                    "Unexpected return {} from nvmlDeviceGetVgpuUtilization on gpuId {}", (int)nvmlReturn, gpuId);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            std::unique_ptr<dcgmDeviceVgpuUtilInfo_t[]> vgpuUtilInfo
                = std::make_unique<dcgmDeviceVgpuUtilInfo_t[]>(vgpuSamplesCount);

            for (unsigned int i = 0; i < vgpuSamplesCount; i++)
            {
                vgpuUtilInfo[i].vgpuId  = vgpuUtilization[i].vgpuInstance;
                vgpuUtilInfo[i].smUtil  = vgpuUtilization[i].smUtil.uiVal;
                vgpuUtilInfo[i].memUtil = vgpuUtilization[i].memUtil.uiVal;
                vgpuUtilInfo[i].encUtil = vgpuUtilization[i].encUtil.uiVal;
                vgpuUtilInfo[i].decUtil = vgpuUtilization[i].decUtil.uiVal;
            }

            AppendEntityBlob(threadCtx,
                             vgpuUtilInfo.get(),
                             (int)(sizeof(dcgmDeviceVgpuUtilInfo_t) * vgpuSamplesCount),
                             now,
                             expireTime);
            break;
        }

        case DCGM_FI_DEV_VGPU_PROCESS_UTIL_INFO:
        {
            unsigned int vgpuProcessSamplesCount                       = 0;
            unsigned long long lastSeenTimeStamp                       = 0;
            nvmlVgpuProcessUtilizationSample_t *vgpuProcessUtilization = NULL;
            dcgmDeviceVgpuProcessUtilInfo_t *vgpuProcessUtilInfo       = NULL;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetVgpuProcessUtilization(
                                   safeNvmlDevice, lastSeenTimeStamp, &vgpuProcessSamplesCount, NULL);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;

            vgpuProcessUtilization = (nvmlVgpuProcessUtilizationSample_t *)malloc(sizeof(*vgpuProcessUtilization)
                                                                                  * vgpuProcessSamplesCount);
            if (!vgpuProcessUtilization)
            {
                log_error("malloc of {} bytes failed",
                          (int)(sizeof(*vgpuProcessUtilization) * vgpuProcessSamplesCount));
                return DCGM_ST_MEMORY;
            }

            /* First element of the array holds the vgpuProcessSamplesCount, so allocating memory for
             * (vgpuProcessSamplesCount + 1) elements. */
            vgpuProcessUtilInfo = (dcgmDeviceVgpuProcessUtilInfo_t *)malloc(sizeof(*vgpuProcessUtilInfo)
                                                                            * (vgpuProcessSamplesCount + 1));
            if (!vgpuProcessUtilInfo)
            {
                log_error("malloc of {} bytes failed",
                          (int)(sizeof(*vgpuProcessUtilization) * (vgpuProcessSamplesCount + 1)));
                free(vgpuProcessUtilization);
                return DCGM_ST_MEMORY;
            }

            if ((nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
                && !(nvmlReturn == NVML_SUCCESS && vgpuProcessSamplesCount == 0))
            {
                vgpuProcessUtilInfo[0].vgpuProcessUtilInfo.vgpuProcessSamplesCount = 0;
                AppendEntityBlob(threadCtx,
                                 vgpuProcessUtilInfo,
                                 (int)(sizeof(*vgpuProcessUtilInfo) * (vgpuProcessSamplesCount + 1)),
                                 now,
                                 expireTime);
                free(vgpuProcessUtilization);
                free(vgpuProcessUtilInfo);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (vgpuProcessSamplesCount != 0)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetVgpuProcessUtilization(
                    safeNvmlDevice, lastSeenTimeStamp, &vgpuProcessSamplesCount, vgpuProcessUtilization);
                if (watchInfo)
                    watchInfo->lastStatus = nvmlReturn;

                if ((nvmlReturn != NVML_SUCCESS)
                    && !(nvmlReturn == NVML_ERROR_INVALID_ARGUMENT && vgpuProcessSamplesCount == 0))
                {
                    vgpuProcessUtilInfo[0].vgpuProcessUtilInfo.vgpuProcessSamplesCount = 0;
                    log_warning("Unexpected return {} from nvmlDeviceGetVgpuProcessUtilization on gpuId {}",
                                (int)nvmlReturn,
                                gpuId);
                    free(vgpuProcessUtilization);
                    free(vgpuProcessUtilInfo);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
            }

            /* First element of the array holds the vgpuProcessSamplesCount */
            vgpuProcessUtilInfo[0].vgpuProcessUtilInfo.vgpuProcessSamplesCount = vgpuProcessSamplesCount;

            for (unsigned int i = 0; i < vgpuProcessSamplesCount; i++)
            {
                vgpuProcessUtilInfo[i + 1].vgpuProcessUtilInfo.vgpuId = vgpuProcessUtilization[i].vgpuInstance;
                vgpuProcessUtilInfo[i + 1].pid                        = vgpuProcessUtilization[i].pid;
                SafeCopyTo(vgpuProcessUtilInfo[i + 1].processName, vgpuProcessUtilization[i].processName);
                vgpuProcessUtilInfo[i + 1].smUtil  = vgpuProcessUtilization[i].smUtil;
                vgpuProcessUtilInfo[i + 1].memUtil = vgpuProcessUtilization[i].memUtil;
                vgpuProcessUtilInfo[i + 1].encUtil = vgpuProcessUtilization[i].encUtil;
                vgpuProcessUtilInfo[i + 1].decUtil = vgpuProcessUtilization[i].decUtil;
            }

            AppendEntityBlob(threadCtx,
                             vgpuProcessUtilInfo,
                             (int)(sizeof(*vgpuProcessUtilInfo) * (vgpuProcessSamplesCount + 1)),
                             now,
                             expireTime);
            free(vgpuProcessUtilization);
            free(vgpuProcessUtilInfo);
            break;
        }

        case DCGM_FI_DEV_ENC_STATS:
        {
            dcgmDeviceEncStats_t devEncStats;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetEncoderStats(safeNvmlDevice,
                                                                       &devEncStats.sessionCount,
                                                                       &devEncStats.averageFps,
                                                                       &devEncStats.averageLatency);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                memset(&devEncStats, 0, sizeof(devEncStats));
                AppendEntityBlob(threadCtx, &devEncStats, (int)(sizeof(devEncStats)), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityBlob(threadCtx, &devEncStats, (int)(sizeof(devEncStats)), now, expireTime);
            break;
        }

        case DCGM_FI_DEV_FBC_STATS:
        {
            dcgmDeviceFbcStats_t devFbcStats;
            nvmlFBCStats_t fbcStats;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetFBCStats(safeNvmlDevice, &fbcStats);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                memset(&devFbcStats, 0, sizeof(devFbcStats));
                AppendEntityBlob(threadCtx, &devFbcStats, (int)(sizeof(devFbcStats)), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            devFbcStats.version        = dcgmDeviceFbcStats_version;
            devFbcStats.sessionCount   = fbcStats.sessionsCount;
            devFbcStats.averageFps     = fbcStats.averageFPS;
            devFbcStats.averageLatency = fbcStats.averageLatency;
            AppendEntityBlob(threadCtx, &devFbcStats, (int)(sizeof(devFbcStats)), now, expireTime);
            break;
        }

        case DCGM_FI_DEV_FBC_SESSIONS_INFO:
        {
            dcgmReturn_t status
                = GetDeviceFBCSessionsInfo(*this, *m_nvmlDriver, safeNvmlDevice, threadCtx, watchInfo, now, expireTime);
            if (DCGM_ST_OK != status)
                return status;

            break;
        }

        case DCGM_FI_DEV_GRAPHICS_PIDS:
        {
            int i;
            unsigned int infoCount      = 0;
            nvmlProcessInfo_v1_t *infos = 0;

            /* First, get the capacity we need */
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetGraphicsRunningProcesses(safeNvmlDevice, &infoCount, 0);
            if (nvmlReturn == NVML_SUCCESS)
            {
                log_debug("No graphics PIDs running on gpuId {}", gpuId);
                break;
            }
            else if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                log_warning(
                    "Unexpected st {} from nvmlDeviceGetGraphicsRunningProcesses on gpuId {}", (int)nvmlReturn, gpuId);
                if (watchInfo)
                    watchInfo->lastStatus = nvmlReturn;
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* Alloc space for PIDs */
            infos = (nvmlProcessInfo_v1_t *)malloc(sizeof(*infos) * infoCount);
            if (!infos)
            {
                log_error("malloc of {} bytes failed", (int)(sizeof(*infos) * infoCount));
                return DCGM_ST_MEMORY;
            }

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetGraphicsRunningProcesses(safeNvmlDevice, &infoCount, infos);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                log_warning(
                    "Unexpected st {} from nvmlDeviceGetGraphicsRunningProcesses on gpuId {}", (int)nvmlReturn, gpuId);
                free(infos);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            for (i = 0; i < (int)infoCount; i++)
            {
                dcgmRunningProcess_t runProc = {};

                runProc.version = dcgmRunningProcess_version;
                runProc.pid     = infos[i].pid;

                if (infos[i].usedGpuMemory == (unsigned long long)NVML_VALUE_NOT_AVAILABLE)
                    runProc.memoryUsed = DCGM_INT64_NOT_SUPPORTED;
                else
                    runProc.memoryUsed = infos[i].usedGpuMemory;

                /* Append a value for each pid */
                AppendEntityBlob(threadCtx, &runProc, sizeof(runProc), now, expireTime);

                log_debug(
                    "Appended graphics pid {}, usedMemory {} to gpuId {}", runProc.pid, runProc.memoryUsed, gpuId);
            }

            free(infos);
            break;
        }

        case DCGM_FI_DEV_GPU_COMPUTE_PIDS:
        {
            int i;
            unsigned int infoCount      = 0;
            nvmlProcessInfo_v1_t *infos = 0;

            /* First, get the capacity we need */
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetComputeRunningProcesses(safeNvmlDevice, &infoCount, 0);
            if (nvmlReturn == NVML_SUCCESS)
            {
                log_debug("No compute PIDs running on gpuId {}", gpuId);
                break;
            }
            else if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                log_warning(
                    "Unexpected st {} from nvmlDeviceGetComputeRunningProcesses on gpuId {}", (int)nvmlReturn, gpuId);
                if (watchInfo)
                    watchInfo->lastStatus = nvmlReturn;
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* Alloc space for PIDs */
            infos = (nvmlProcessInfo_v1_t *)malloc(sizeof(*infos) * infoCount);
            if (!infos)
            {
                log_error("malloc of {} bytes failed", (int)(sizeof(*infos) * infoCount));
                return DCGM_ST_MEMORY;
            }

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetComputeRunningProcesses(
                safeNvmlDevice, &infoCount, (nvmlProcessInfo_v1_t *)infos);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                log_warning(
                    "Unexpected st {} from nvmlDeviceGetComputeRunningProcesses on gpuId {}", (int)nvmlReturn, gpuId);
                free(infos);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            for (i = 0; i < (int)infoCount; i++)
            {
                dcgmRunningProcess_t runProc = {};

                runProc.version = dcgmRunningProcess_version;
                runProc.pid     = infos[i].pid;


                if (infos[i].usedGpuMemory == (unsigned long long)NVML_VALUE_NOT_AVAILABLE)
                    runProc.memoryUsed = DCGM_INT64_NOT_SUPPORTED;
                else
                    runProc.memoryUsed = infos[i].usedGpuMemory;

                /* Append a value for each pid */
                AppendEntityBlob(threadCtx, &runProc, sizeof(runProc), now, expireTime);

                log_debug("Appended compute pid {}, usedMemory {} to gpuId {}", runProc.pid, runProc.memoryUsed, gpuId);
            }

            free(infos);
            break;
        }

        case DCGM_FI_DEV_GPU_COMPUTE_MODE:
        {
            nvmlComputeMode_t currentComputeMode;

            // Get the current compute mode
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetComputeMode(safeNvmlDevice, &currentComputeMode);
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (currentComputeMode == NVML_COMPUTEMODE_PROHIBITED)
                currentComputeMode = NVML_COMPUTEMODE_EXCLUSIVE_THREAD; // Mapped to 1 since exclusive thread removed
            else if (currentComputeMode == NVML_COMPUTEMODE_EXCLUSIVE_PROCESS)
                currentComputeMode = NVML_COMPUTEMODE_PROHIBITED; // Mapped to 2 since Exclusive thread removed

            AppendEntityInt64(threadCtx, currentComputeMode, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_GPU_PERSISTENCE_MODE:
        {
            nvmlEnableState_t persistenceMode;
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetPersistenceMode(safeNvmlDevice, &persistenceMode);

            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, persistenceMode, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_MIG_MODE:
        {
            bool migEnabled = false;
            {
                DcgmLockGuard dlg(m_mutex);
                migEnabled = m_gpus[gpuId].migEnabled;
            }
#if defined(NV_VMWARE)
            if (migEnabled == false)
            {
                unsigned int currentMode = 0;
                unsigned int pendingMode = 0;
                nvmlReturn_t nvmlRet = m_nvmlDriver->NvmlDeviceGetMigMode(safeNvmlDevice, &currentMode, &pendingMode);
                if (nvmlRet == NVML_SUCCESS)
                {
                    AppendEntityInt64(threadCtx, currentMode, 0, now, expireTime);
                }
                else if (nvmlRet == NVML_ERROR_NOT_SUPPORTED)
                {
                    // Older hardware or some GPUs may not support this query
                    log_debug("Cannot check for MIG devices: {}", m_nvmlDriver->NvmlErrorString(nvmlRet));
                    AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlRet), 0, now, expireTime);
                }
                else
                {
                    log_error("Error {} from nvmlDeviceGetMigMode", m_nvmlDriver->NvmlErrorString(nvmlRet));
                    AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlRet), 0, now, expireTime);
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet);
                }
            }
            else
            {
                AppendEntityInt64(threadCtx, migEnabled, 0, now, expireTime);
            }
#else
            AppendEntityInt64(threadCtx, migEnabled, 0, now, expireTime);
#endif
            break;
        }

        case DCGM_FI_DEV_CC_MODE:
        {
            unsigned int ccMode = 0;
            {
                DcgmLockGuard dlg(m_mutex);
                ccMode = m_gpus[gpuId].ccMode;
            }
            AppendEntityInt64(threadCtx, ccMode, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_GPM_SUPPORT:
        {
            bool supportGpm = false;
            {
                DcgmLockGuard dlg(m_mutex);
                supportGpm = m_gpus[gpuId].supportGpm;
            }
            AppendEntityInt64(threadCtx, supportGpm, 0, now, expireTime);
            break;
        }

        case DCGM_FI_CUDA_GPU_VISIBLE_DEVICES:
        {
            std::stringstream valbuf;
            char buffer[512];
            GenerateCudaVisibleDevicesValue(gpuId, entityGroupId, entityId, valbuf);
            // Write this string to a buffer because AppendEntityString takes a char *.
            // Update this once the function is made const correct.
            snprintf(buffer, sizeof(buffer), "%s", valbuf.str().c_str());
            AppendEntityString(threadCtx, buffer, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_MIG_MAX_SLICES:
        {
            unsigned int maxGpcs = 0;
            {
                DcgmLockGuard dlg(m_mutex);
                if (m_gpus[gpuId].arch >= DCGM_CHIP_ARCH_AMPERE && m_driverIsR450OrNewer && IsGpuMigEnabled(gpuId))
                {
                    maxGpcs = m_gpus[gpuId].maxGpcs;
                }
                else
                {
                    // We aren't in MIG mode so we don't allow any slices
                    maxGpcs = 0;
                }
            }
            AppendEntityInt64(threadCtx, maxGpcs, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_MIG_GI_INFO:
        {
            std::unique_ptr<dcgmGpuInstanceProfiles_t[]> dcgmProfiles;
            unsigned int currentMode = 0;
            unsigned int pendingMode = 0;

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetMigMode(safeNvmlDevice, &currentMode, &pendingMode);
            if ((nvmlReturn == NVML_SUCCESS) && (currentMode == NVML_DEVICE_MIG_ENABLE))
            {
                std::vector<dcgmGpuInstanceProfileInfo_t> dcgmProfileInfo;

                for (auto const &[profileIndex, profileInfo, profileName] :
                     GpuInstanceProfiles { safeNvmlDevice, *m_nvmlDriver })
                {
                    auto &profile = dcgmProfileInfo.emplace_back(dcgmGpuInstanceProfileInfo_t {});

                    profile.version             = dcgmGpuInstanceProfileInfo_version;
                    profile.id                  = profileInfo.id;
                    profile.isP2pSupported      = profileInfo.isP2pSupported;
                    profile.sliceCount          = profileInfo.sliceCount;
                    profile.instanceCount       = profileInfo.instanceCount;
                    profile.multiprocessorCount = profileInfo.multiprocessorCount;
                    profile.copyEngineCount     = profileInfo.copyEngineCount;
                    profile.decoderCount        = profileInfo.decoderCount;
                    profile.encoderCount        = profileInfo.encoderCount;
                    profile.jpegCount           = profileInfo.jpegCount;
                    profile.ofaCount            = profileInfo.ofaCount;
                    profile.memorySizeMB        = profileInfo.memorySizeMB;
                }

                dcgmProfiles = std::make_unique<dcgmGpuInstanceProfiles_t[]>((dcgmProfileInfo.size() + 1));
                dcgmProfiles[0].profileCount = dcgmProfileInfo.size();

                for (unsigned int i = 0; i < dcgmProfileInfo.size(); i++)
                {
                    dcgmProfiles[i + 1].profileInfo.id                  = dcgmProfileInfo[i].id;
                    dcgmProfiles[i + 1].profileInfo.isP2pSupported      = dcgmProfileInfo[i].isP2pSupported;
                    dcgmProfiles[i + 1].profileInfo.sliceCount          = dcgmProfileInfo[i].sliceCount;
                    dcgmProfiles[i + 1].profileInfo.instanceCount       = dcgmProfileInfo[i].instanceCount;
                    dcgmProfiles[i + 1].profileInfo.multiprocessorCount = dcgmProfileInfo[i].multiprocessorCount;
                    dcgmProfiles[i + 1].profileInfo.copyEngineCount     = dcgmProfileInfo[i].copyEngineCount;
                    dcgmProfiles[i + 1].profileInfo.decoderCount        = dcgmProfileInfo[i].decoderCount;
                    dcgmProfiles[i + 1].profileInfo.encoderCount        = dcgmProfileInfo[i].encoderCount;
                    dcgmProfiles[i + 1].profileInfo.jpegCount           = dcgmProfileInfo[i].jpegCount;
                    dcgmProfiles[i + 1].profileInfo.ofaCount            = dcgmProfileInfo[i].ofaCount;
                    dcgmProfiles[i + 1].profileInfo.memorySizeMB        = dcgmProfileInfo[i].memorySizeMB;
                }
                AppendEntityBlob(threadCtx,
                                 dcgmProfiles.get(),
                                 (dcgmProfileInfo.size() + 1) * sizeof(dcgmGpuInstanceProfiles_t),
                                 now,
                                 expireTime);
            }
            else
            {
                dcgmGpuInstanceProfiles_t dummyProfiles {};
                dummyProfiles.profileCount = 0;
                AppendEntityBlob(threadCtx, &dummyProfiles, (int)(sizeof(dcgmGpuInstanceProfiles_t)), now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_MIG_CI_INFO:
        {
            std::unique_ptr<dcgmComputeInstanceProfiles_t[]> dcgmProfiles;
            unsigned int currentMode = 0;
            unsigned int pendingMode = 0;

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetMigMode(safeNvmlDevice, &currentMode, &pendingMode);
            if ((nvmlReturn == NVML_SUCCESS) && (currentMode == NVML_DEVICE_MIG_ENABLE))
            {
                std::vector<dcgmComputeInstanceProfileInfo_t> dcgmProfileInfo;

                for (auto const &[profileIndex, profileInfo, profileName] :
                     GpuInstanceProfiles { safeNvmlDevice, *m_nvmlDriver })
                {
                    for (auto const &[gpuInstance, gpuInstanceInfo] :
                         GpuInstances(safeNvmlDevice, profileInfo, *m_nvmlDriver))
                    {
                        for (auto const &[cpIndex, ciProfileInfo] : ComputeInstanceProfiles(gpuInstance, *m_nvmlDriver))
                        {
                            auto &profile = dcgmProfileInfo.emplace_back(dcgmComputeInstanceProfileInfo_t {});

                            profile.version               = dcgmComputeInstanceProfileInfo_version;
                            profile.gpuInstanceId         = gpuInstanceInfo.id;
                            profile.id                    = ciProfileInfo.id;
                            profile.sliceCount            = ciProfileInfo.sliceCount;
                            profile.instanceCount         = ciProfileInfo.instanceCount;
                            profile.multiprocessorCount   = ciProfileInfo.multiprocessorCount;
                            profile.sharedCopyEngineCount = ciProfileInfo.sharedCopyEngineCount;
                            profile.sharedDecoderCount    = ciProfileInfo.sharedDecoderCount;
                            profile.sharedEncoderCount    = ciProfileInfo.sharedEncoderCount;
                            profile.sharedJpegCount       = ciProfileInfo.sharedJpegCount;
                            profile.sharedOfaCount        = ciProfileInfo.sharedOfaCount;
                        }
                    }
                }
                dcgmProfiles = std::make_unique<dcgmComputeInstanceProfiles_t[]>(dcgmProfileInfo.size() + 1);
                dcgmProfiles[0].profileCount = dcgmProfileInfo.size();

                for (unsigned int i = 0; i < dcgmProfileInfo.size(); i++)
                {
                    dcgmProfiles[i + 1].profileInfo.gpuInstanceId         = dcgmProfileInfo[i].gpuInstanceId;
                    dcgmProfiles[i + 1].profileInfo.id                    = dcgmProfileInfo[i].id;
                    dcgmProfiles[i + 1].profileInfo.sliceCount            = dcgmProfileInfo[i].sliceCount;
                    dcgmProfiles[i + 1].profileInfo.instanceCount         = dcgmProfileInfo[i].instanceCount;
                    dcgmProfiles[i + 1].profileInfo.multiprocessorCount   = dcgmProfileInfo[i].multiprocessorCount;
                    dcgmProfiles[i + 1].profileInfo.sharedCopyEngineCount = dcgmProfileInfo[i].sharedCopyEngineCount;
                    dcgmProfiles[i + 1].profileInfo.sharedDecoderCount    = dcgmProfileInfo[i].sharedDecoderCount;
                    dcgmProfiles[i + 1].profileInfo.sharedEncoderCount    = dcgmProfileInfo[i].sharedEncoderCount;
                    dcgmProfiles[i + 1].profileInfo.sharedJpegCount       = dcgmProfileInfo[i].sharedJpegCount;
                    dcgmProfiles[i + 1].profileInfo.sharedOfaCount        = dcgmProfileInfo[i].sharedOfaCount;
                }
                AppendEntityBlob(threadCtx,
                                 dcgmProfiles.get(),
                                 (dcgmProfileInfo.size() + 1) * sizeof(dcgmComputeInstanceProfiles_t),
                                 now,
                                 expireTime);
            }
            else
            {
                dcgmComputeInstanceProfiles_t dummyProfiles {};
                dummyProfiles.profileCount = 0;
                AppendEntityBlob(
                    threadCtx, &dummyProfiles, (int)(sizeof(dcgmComputeInstanceProfiles_t)), now, expireTime);
            }
            break;
        }

        case DCGM_FI_DEV_MIG_ATTRIBUTES:
        {
            unsigned int maxMigDevices     = 0;
            unsigned int gpuInstanceId     = 0;
            unsigned int computeInstanceId = 0;
            unsigned int currentMode       = 0;
            unsigned int pendingMode       = 0;

            std::unique_ptr<dcgmDeviceMigAttributes_t[]> dcgmMigAttrs;

            nvmlReturn = m_nvmlDriver->NvmlDeviceGetMigMode(safeNvmlDevice, &currentMode, &pendingMode);
            if ((nvmlReturn == NVML_SUCCESS) && (currentMode == NVML_DEVICE_MIG_ENABLE))
            {
                std::vector<dcgmDeviceMigAttributesInfo_t> dcgmMigAttrsInfo;
                std::vector<nvmlDeviceAttributes_t> migAttrs;

                maxMigDevices = m_gpus[gpuId].maxGpcs;
                migAttrs.resize(maxMigDevices);

                for (unsigned int i = 0; i < maxMigDevices; i++)
                {
                    auto safeMigNvmlHandle = m_nvmlDriver->GetSafeMigNvmlHandle(safeNvmlDevice, i);
                    if (!safeMigNvmlHandle.has_value())
                    {
                        continue;
                    }
                    auto &migSafeNvmlHandle = *safeMigNvmlHandle;
                    nvmlReturn = m_nvmlDriver->NvmlDeviceGetAttributes_v2(migSafeNvmlHandle, migAttrs.data());
                    if (watchInfo != nullptr)
                    {
                        watchInfo->lastStatus = nvmlReturn;
                    }
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        dcgmDeviceMigAttributes_t tempMigAttrs {};
                        tempMigAttrs.migDevicesCount = 0;
                        AppendEntityBlob(
                            threadCtx, &tempMigAttrs, (int)(sizeof(dcgmDeviceMigAttributes_t)), now, expireTime);
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }

                    nvmlReturn = m_nvmlDriver->NvmlDeviceGetGpuInstanceId(migSafeNvmlHandle, &gpuInstanceId);
                    if (watchInfo != nullptr)
                    {
                        watchInfo->lastStatus = nvmlReturn;
                    }
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        dcgmDeviceMigAttributes_t tempMigAttrs {};
                        tempMigAttrs.migDevicesCount = 0;
                        AppendEntityBlob(
                            threadCtx, &tempMigAttrs, (int)(sizeof(dcgmDeviceMigAttributes_t)), now, expireTime);
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }

                    nvmlReturn = m_nvmlDriver->NvmlDeviceGetComputeInstanceId(migSafeNvmlHandle, &computeInstanceId);
                    if (watchInfo != nullptr)
                    {
                        watchInfo->lastStatus = nvmlReturn;
                    }
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        dcgmDeviceMigAttributes_t tempMigAttrs {};
                        tempMigAttrs.migDevicesCount = 0;
                        AppendEntityBlob(
                            threadCtx, &tempMigAttrs, (int)(sizeof(dcgmDeviceMigAttributes_t)), now, expireTime);
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }

                    auto &dcgmMigAttrInfo = dcgmMigAttrsInfo.emplace_back(dcgmDeviceMigAttributesInfo_t {});
                    auto *migAttr         = migAttrs.data();

                    dcgmMigAttrInfo.version                   = dcgmDeviceMigAttributesInfo_version;
                    dcgmMigAttrInfo.gpuInstanceId             = gpuInstanceId;
                    dcgmMigAttrInfo.computeInstanceId         = computeInstanceId;
                    dcgmMigAttrInfo.multiprocessorCount       = migAttr->multiprocessorCount;
                    dcgmMigAttrInfo.sharedCopyEngineCount     = migAttr->sharedCopyEngineCount;
                    dcgmMigAttrInfo.sharedDecoderCount        = migAttr->sharedDecoderCount;
                    dcgmMigAttrInfo.sharedEncoderCount        = migAttr->sharedEncoderCount;
                    dcgmMigAttrInfo.sharedJpegCount           = migAttr->sharedJpegCount;
                    dcgmMigAttrInfo.sharedOfaCount            = migAttr->sharedOfaCount;
                    dcgmMigAttrInfo.gpuInstanceSliceCount     = migAttr->gpuInstanceSliceCount;
                    dcgmMigAttrInfo.computeInstanceSliceCount = migAttr->computeInstanceSliceCount;
                    dcgmMigAttrInfo.memorySizeMB              = migAttr->memorySizeMB;
                }

                dcgmMigAttrs = std::make_unique<dcgmDeviceMigAttributes_t[]>(dcgmMigAttrsInfo.size() + 1);
                dcgmMigAttrs[0].migDevicesCount = dcgmMigAttrsInfo.size();

                for (unsigned int i = 0; i < dcgmMigAttrsInfo.size(); i++)
                {
                    dcgmMigAttrs[i + 1].migAttributesInfo.gpuInstanceId       = dcgmMigAttrsInfo[i].gpuInstanceId;
                    dcgmMigAttrs[i + 1].migAttributesInfo.computeInstanceId   = dcgmMigAttrsInfo[i].computeInstanceId;
                    dcgmMigAttrs[i + 1].migAttributesInfo.multiprocessorCount = dcgmMigAttrsInfo[i].multiprocessorCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.sharedCopyEngineCount
                        = dcgmMigAttrsInfo[i].sharedCopyEngineCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.sharedDecoderCount = dcgmMigAttrsInfo[i].sharedDecoderCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.sharedEncoderCount = dcgmMigAttrsInfo[i].sharedEncoderCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.sharedJpegCount    = dcgmMigAttrsInfo[i].sharedJpegCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.sharedOfaCount     = dcgmMigAttrsInfo[i].sharedOfaCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.gpuInstanceSliceCount
                        = dcgmMigAttrsInfo[i].gpuInstanceSliceCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.computeInstanceSliceCount
                        = dcgmMigAttrsInfo[i].computeInstanceSliceCount;
                    dcgmMigAttrs[i + 1].migAttributesInfo.memorySizeMB = dcgmMigAttrsInfo[i].memorySizeMB;
                }
                AppendEntityBlob(threadCtx,
                                 dcgmMigAttrs.get(),
                                 (dcgmMigAttrsInfo.size() + 1) * sizeof(dcgmDeviceMigAttributes_t),
                                 now,
                                 expireTime);
            }
            else
            {
                dcgmDeviceMigAttributes_t dummyMigAttrs {};
                dummyMigAttrs.migDevicesCount = 0;
                AppendEntityBlob(threadCtx, &dummyMigAttrs, (int)(sizeof(dcgmDeviceMigAttributes_t)), now, expireTime);
            }

            break;
        }

        case DCGM_FI_SYSTEM_GPU_SYNC_BOOST:
        {
            nvmlReturn = NVML_ERROR_NOT_SUPPORTED;
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            break;
        }

        case DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS:
        {
            unsigned int powerLimitInt;
            double powerLimitDbl;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetEnforcedPowerLimit(safeNvmlDevice, &powerLimitInt);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (NVML_SUCCESS != nvmlReturn)
            {
                AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            powerLimitDbl = powerLimitInt / 1000;
            AppendEntityDouble(threadCtx, powerLimitDbl, 0, now, expireTime);

            break;
        }
        case DCGM_FI_DEV_FABRIC_MANAGER_STATUS:
        case DCGM_FI_DEV_FABRIC_MANAGER_ERROR:
        case DCGM_FI_DEV_FABRIC_CLUSTER_UUID:
        case DCGM_FI_DEV_FABRIC_HEALTH_MASK:
        case DCGM_FI_DEV_FABRIC_HEALTH_SUMMARY:
            [[fallthrough]];
        case DCGM_FI_DEV_FABRIC_CLIQUE_ID:
        {
            ret = ReadFabricManagerStatusField(threadCtx, safeNvmlDevice, fieldMeta, now, expireTime);
            if (ret != DCGM_ST_OK)
            {
                return ret;
            }
            break;
        }

        case DCGM_FI_DEV_GPU_UTIL_SAMPLES:
        case DCGM_FI_DEV_MEM_COPY_UTIL_SAMPLES:
        case DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO:
        case DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO:
        {
            double const divisor = (fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO
                                    || fieldMeta->fieldId == DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO)
                                       ? 100.0
                                       : 1.0;
            unsigned int i;
            unsigned int sampleCount = 0;

            std::vector<nvmlProcessUtilizationSample_t> utilization;

            // First call with utilization == NULL to retrieve buffer size
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetProcessUtilization(
                                   safeNvmlDevice, nullptr, &sampleCount, previousQueryUsec);

            if (watchInfo)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn == NVML_ERROR_NOT_FOUND) /* verbose errors. Don't spam logs */
            {
                DCGM_LOG_DEBUG << "nvmlDeviceGetProcessUtilization returned " << (int)nvmlReturn << " for gpuId "
                               << gpuId << ". Expected: NVML_ERROR_INSUFFICIENT_SIZE";
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            else if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                DCGM_LOG_ERROR << "nvmlDeviceGetProcessUtilization returned " << (int)nvmlReturn << " for gpuId "
                               << gpuId << ". Expected: NVML_ERROR_INSUFFICIENT_SIZE";
                InsertNvmlErrorValue(threadCtx, fieldMeta->fieldType, nvmlReturn, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            DCGM_LOG_DEBUG << "nvmlDeviceGetProcessUtilization returned sampleCount = " << sampleCount;

            for (unsigned int loopCounter = 0; nvmlReturn == NVML_ERROR_INSUFFICIENT_SIZE && loopCounter < 100;
                 loopCounter++)
            {
                // Avoid allocating 0 samples, which would segfault
                sampleCount = sampleCount == 0 ? 100 : sampleCount;
                utilization.resize(sampleCount);

                DCGM_LOG_DEBUG << "Attempt #" << loopCounter << " to fetch process utilization";

                nvmlReturn = m_nvmlDriver->NvmlDeviceGetProcessUtilization(
                    safeNvmlDevice, &utilization[0], &sampleCount, previousQueryUsec);

                if (watchInfo)
                {
                    watchInfo->lastStatus = nvmlReturn;
                }

                if (nvmlReturn == NVML_SUCCESS)
                {
                    if (fieldMeta->fieldId == DCGM_FI_DEV_GPU_UTIL_SAMPLES
                        || fieldMeta->fieldId == DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO)
                    {
                        for (i = 0; i < sampleCount; i++)
                        {
                            AppendEntityDouble(
                                threadCtx, utilization[i].smUtil / divisor, utilization[i].pid, now, expireTime);
                        }
                    }
                    else if (fieldMeta->fieldId == DCGM_FI_DEV_MEM_COPY_UTIL_SAMPLES
                             || fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO)
                    {
                        for (i = 0; i < sampleCount; i++)
                        {
                            AppendEntityDouble(
                                threadCtx, utilization[i].memUtil / divisor, utilization[i].pid, now, expireTime);
                        }
                    }

                    else
                    {
                        DCGM_LOG_ERROR << "Control reached invalid branch";
                        return DCGM_ST_GENERIC_ERROR;
                    }
                }
                else if (nvmlReturn == NVML_ERROR_NOT_FOUND) /* verbose errors. Don't spam logs */
                {
                    DCGM_LOG_DEBUG << "nvmlDeviceGetProcessUtilization returned " << (int)nvmlReturn << " for gpuId "
                                   << gpuId;
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
                else if (nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
                {
                    DCGM_LOG_ERROR << "nvmlDeviceGetProcessUtilization returned " << (int)nvmlReturn << " for gpuId "
                                   << gpuId;
                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                }
                // else NVML_ERROR_INSUFFICIENT_SIZE
                // keep looping
            }

            break;
        }

        case DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS:
        {
            unsigned int i;
            unsigned int maxPidCount = 0;
            unsigned int pidCount    = 0;
            unsigned int *pids       = 0;
            nvmlAccountingStats_t accountingStats;

            /* Find out how many PIDs we can query */
            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetAccountingBufferSize(safeNvmlDevice, &maxPidCount);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
            {
                DCGM_LOG_DEBUG << "Accounting mode is not supported for gpuId " << gpuId;
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            else if (nvmlReturn != NVML_SUCCESS)
            {
                log_error("nvmlDeviceGetAccountingBufferSize returned {} for gpuId {}", (int)nvmlReturn, gpuId);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            /* Alloc space to hold the PID list */
            pids = (unsigned int *)malloc(sizeof(pids[0]) * maxPidCount);
            if (!pids)
            {
                log_error("Malloc failure");
                return DCGM_ST_MEMORY;
            }
            memset(pids, 0, sizeof(pids[0]) * maxPidCount);

            pidCount   = maxPidCount;
            nvmlReturn = m_nvmlDriver->NvmlDeviceGetAccountingPids(safeNvmlDevice, &pidCount, pids);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
            {
                DCGM_LOG_DEBUG << "Accounting mode is not supported for gpuId " << gpuId;
                free(pids);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            if (nvmlReturn != NVML_SUCCESS)
            {
                log_error("nvmlDeviceGetAccountingPids returned {} for gpuId {}", (int)nvmlReturn, gpuId);
                free(pids);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            log_debug("Read {} pids for gpuId {}", pidCount, gpuId);

            /* Walk over the PIDs */
            for (i = 0; i < pidCount; i++)
            {
                nvmlReturn = m_nvmlDriver->NvmlDeviceGetAccountingStats(safeNvmlDevice, pids[i], &accountingStats);
                if (watchInfo)
                    watchInfo->lastStatus = nvmlReturn;
                if (nvmlReturn != NVML_SUCCESS)
                {
                    log_warning("nvmlDeviceGetAccountingStats returned {} for gpuId {}, pid {}",
                                (int)nvmlReturn,
                                (int)gpuId,
                                pids[i]);
                    /* Keep going on more PIDs */
                    continue;
                }


                /* Append a stats record for the PID */
                AppendDeviceAccountingStats(threadCtx, pids[i], &accountingStats, now, expireTime);
            }

            free(pids);
            pids = 0;
            break;
        }

            /**
             * Start of memory error fields.
             */

        case DCGM_FI_DEV_ECC_SBE_VOL_L1:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_L1_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_L1:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_L1_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_VOL_L2:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_L2_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_L2:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_L2_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_VOL_DEV:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_DEVICE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_DEV:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_DEVICE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_VOL_REG:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_REGISTER_FILE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_REG:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_REGISTER_FILE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_VOL_TEX:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_TEX:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_L1:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_L1_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_L1:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_L1_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_L2:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_L2_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_L2:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_L2_CACHE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_DEV:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_DEVICE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_DEV:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_DEVICE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_REG:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_REGISTER_FILE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_REG:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_REGISTER_FILE,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_TEX:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_TEX:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_MEMORY,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_VOL_SHM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_SHM,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_SHM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_SHM,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_VOL_CBU:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_CBU,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_CBU:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_CBU,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_SHM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_SHM,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_SHM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_TEXTURE_SHM,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_CBU:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_CBU,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_CBU:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_CBU,
                                    expireTime);
            break;

            /**
             * Turing and later fields
             */

        case DCGM_FI_DEV_ECC_SBE_VOL_SRM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_SRAM,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_VOL_SRM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_VOLATILE_ECC,
                                    NVML_MEMORY_LOCATION_SRAM,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_SBE_AGG_SRM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_CORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_SRAM,
                                    expireTime);
            break;

        case DCGM_FI_DEV_ECC_DBE_AGG_SRM:
            ReadAndCacheErrorCounts(threadCtx,
                                    safeNvmlDevice,
                                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                    NVML_AGGREGATE_ECC,
                                    NVML_MEMORY_LOCATION_SRAM,
                                    expireTime);
            break;

            /**
             * End of memory error fields.
             */

        case DCGM_FI_DEV_SRAM_EXCEEDED:
        {
            nvmlEccSramErrorStatus_t status;

            status.version = nvmlEccSramErrorStatus_v1;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetSramEccErrorStatus(safeNvmlDevice, &status);

            if (watchInfo)
            {
                watchInfo->lastStatus = nvmlReturn;
            }

            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);

                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, (long long)status.bThresholdExceeded, 0, now, expireTime);

            break;
        }

        case DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL:
        {
            nvmlPageRetirementCause_t cause = NVML_PAGE_RETIREMENT_CAUSE_MULTIPLE_SINGLE_BIT_ECC_ERRORS;
            unsigned int pageCount          = 0; /* must be 0 to retrieve count */

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetRetiredPages(safeNvmlDevice, cause, &pageCount, NULL);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS && nvmlReturn != NVML_ERROR_INSUFFICIENT_SIZE)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            AppendEntityInt64(threadCtx, (long long)pageCount, 0, now, expireTime);

            break;
        }

        case DCGM_FI_DEV_BANK_REMAP_AVAIL_MAX:
        case DCGM_FI_DEV_BANK_REMAP_AVAIL_HIGH:
        case DCGM_FI_DEV_BANK_REMAP_AVAIL_PARTIAL:
        case DCGM_FI_DEV_BANK_REMAP_AVAIL_LOW:
        case DCGM_FI_DEV_BANK_REMAP_AVAIL_NONE:
        {
            nvmlRowRemapperHistogramValues_t hist = {};
            unsigned int value                    = 0;

            nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                             ? NVML_ERROR_INVALID_ARGUMENT
                             : m_nvmlDriver->NvmlDeviceGetRowRemapperHistogram(safeNvmlDevice, &hist);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            switch (fieldMeta->fieldId)
            {
                case DCGM_FI_DEV_BANK_REMAP_AVAIL_MAX:
                    value = hist.max;
                    break;
                case DCGM_FI_DEV_BANK_REMAP_AVAIL_HIGH:
                    value = hist.high;
                    break;
                case DCGM_FI_DEV_BANK_REMAP_AVAIL_PARTIAL:
                    value = hist.partial;
                    break;
                case DCGM_FI_DEV_BANK_REMAP_AVAIL_LOW:
                    value = hist.low;
                    break;
                case DCGM_FI_DEV_BANK_REMAP_AVAIL_NONE:
                    value = hist.none;
                    break;
            }
            AppendEntityInt64(threadCtx, (long long)value, 0, now, expireTime);

            break;
        }

        case DCGM_FI_DEV_PCIE_MAX_LINK_GEN:
        {
            unsigned int value = 0;
            nvmlReturn         = (safeNvmlDevice.nvmlDevice == nullptr)
                                     ? NVML_ERROR_INVALID_ARGUMENT
                                     : m_nvmlDriver->NvmlDeviceGetMaxPcieLinkGeneration(safeNvmlDevice, &value);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityInt64(threadCtx, (long long)value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_PCIE_MAX_LINK_WIDTH:
        {
            unsigned int value = 0;
            nvmlReturn         = (safeNvmlDevice.nvmlDevice == nullptr)
                                     ? NVML_ERROR_INVALID_ARGUMENT
                                     : m_nvmlDriver->NvmlDeviceGetMaxPcieLinkWidth(safeNvmlDevice, &value);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityInt64(threadCtx, (long long)value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_PCIE_LINK_GEN:
        {
            unsigned int value = 0;
            nvmlReturn         = (safeNvmlDevice.nvmlDevice == nullptr)
                                     ? NVML_ERROR_INVALID_ARGUMENT
                                     : m_nvmlDriver->NvmlDeviceGetCurrPcieLinkGeneration(safeNvmlDevice, &value);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityInt64(threadCtx, (long long)value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_PCIE_LINK_WIDTH:
        {
            unsigned int value = 0;
            nvmlReturn         = (safeNvmlDevice.nvmlDevice == nullptr)
                                     ? NVML_ERROR_INVALID_ARGUMENT
                                     : m_nvmlDriver->NvmlDeviceGetCurrPcieLinkWidth(safeNvmlDevice, &value);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityInt64(threadCtx, (long long)value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_GPU_PSTATE:
        {
            nvmlPstates_t value = NVML_PSTATE_UNKNOWN;
            nvmlReturn          = (safeNvmlDevice.nvmlDevice == nullptr)
                                      ? NVML_ERROR_INVALID_ARGUMENT
                                      : m_nvmlDriver->NvmlDeviceGetPerformanceState(safeNvmlDevice, &value);
            if (watchInfo)
                watchInfo->lastStatus = nvmlReturn;
            if (nvmlReturn != NVML_SUCCESS)
            {
                AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }
            AppendEntityInt64(threadCtx, (long long)value, 0, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_XID_ERROR:
        case DCGM_FI_DEV_NVLINK_ERROR:
            break; /* These are handled by the NVML event thread (m_eventThread) */

        case DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK:
        case DCGM_FI_DEV_BOARD_POWER_PROFILE_SUPPORTED_MASK:
        case DCGM_FI_DEV_BOARD_POWER_PROFILE_ENFORCED_MASK:
        {
            nvmlWorkloadPowerProfileCurrentProfiles_t profiles = {};
            unsigned int mask[DCGM_POWER_PROFILE_ARRAY_SIZE]   = {};

            profiles.version = nvmlWorkloadPowerProfileCurrentProfiles_v1;

            nvmlReturn
                = (safeNvmlDevice.nvmlDevice == nullptr)
                      ? NVML_ERROR_INVALID_ARGUMENT
                      : m_nvmlDriver->NvmlDeviceWorkloadPowerProfileGetCurrentProfiles(safeNvmlDevice, &profiles);

            if (nvmlReturn != NVML_SUCCESS)
            {
                log_debug("Failed to get current power profile mask for GPU {}. Error: {}. Setting mask to blank.",
                          safeNvmlDevice.nvmlDevice,
                          nvmlReturn);
                for (unsigned int i = 0; i < DCGM_POWER_PROFILE_ARRAY_SIZE; i++)
                {
                    mask[i] = DCGM_INT32_BLANK;
                }
                AppendEntityBlob(threadCtx, &mask, sizeof(mask), now, expireTime);
                return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
            }

            if (fieldMeta->fieldId == DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK)
            {
                memcpy(&mask, profiles.requestedProfilesMask.mask, sizeof(mask));
            }
            else if (fieldMeta->fieldId == DCGM_FI_DEV_BOARD_POWER_PROFILE_ENFORCED_MASK)
            {
                memcpy(&mask, profiles.enforcedProfilesMask.mask, sizeof(mask));
            }
            else
            {
                memcpy(&mask, profiles.perfProfilesMask.mask, sizeof(mask));
            }

            AppendEntityBlob(threadCtx, &mask, sizeof(mask), now, expireTime);

            break;
        }

        case DCGM_FI_SYSTEM_GPU_AFFINITY:
        {
            ret = CacheTopologyAffinity(threadCtx, now, expireTime);

            if (ret != DCGM_ST_OK)
                return ret;

            break;
        }
        case DCGM_FI_SYSTEM_NVLINK_TOPOLOGY:
        {
            ret = CacheTopologyNvLink(threadCtx, now, expireTime);

            if (ret != DCGM_ST_OK)
                return ret;

            break;
        }
        case DCGM_FI_SYSTEM_PCI_TOPOLOGY:
        {
            unsigned int elementArraySize = 0;
            unsigned int topologySize     = 0;
            unsigned int elementsFilled   = 0;
            // GPU Id, SafeNvmlHandle
            std::vector<std::pair<unsigned int, SafeNvmlHandle>> gpus;
            gpus.reserve(DCGM_MAX_NUM_DEVICES);
            {
                DcgmLockGuard dlg(m_mutex);
                for (auto &gpu : m_gpus | std::views::take(m_numGpus))
                {
                    if (gpu.status == DcgmEntityStatusOk)
                    {
                        gpus.push_back({ gpu.gpuId, gpu.safeNvmlHandle });
                    }
                }
            }

            if (gpus.size() < 2)
            {
                log_debug("Two devices not detected on this system");
                if (watchInfo)
                {
                    watchInfo->lastStatus = NVML_ERROR_NOT_SUPPORTED;
                }
                return (DCGM_ST_NOT_SUPPORTED);
            }
            // arithmetic series formula to calc number of combinations
            elementArraySize = (unsigned int)((float)(gpus.size() - 1.0) * (1.0 + ((float)gpus.size() - 2.0) / 2.0));

            // this is intended to minimize how much we're storing since we rarely will need all 120 entries in the
            // element array
            topologySize = sizeof(dcgmTopology_t) - (sizeof(dcgmTopologyElement_t) * DCGM_TOPOLOGY_MAX_ELEMENTS)
                           + elementArraySize * sizeof(dcgmTopologyElement_t);

            auto deleter = [](dcgmTopology_t *data) {
                free(static_cast<void *>(data));
            };
            std::unique_ptr<dcgmTopology_t, decltype(deleter)> topology_p((dcgmTopology_t *)calloc(1, topologySize),
                                                                          deleter);
            if (nullptr == topology_p)
            {
                DCGM_LOG_ERROR << "Out of memory";
                return DCGM_ST_MEMORY;
            }
            topology_p->version = dcgmTopology_version2;
            /* NVML topology isn't thread safe */
            DcgmLockGuard dlg = DcgmLockGuard(m_nvmlTopoMutex);
            for (unsigned int index1 = 0; index1 < gpus.size(); index1++)
            {
                auto const [gpu1Id, gpu1Handle] = gpus[index1];

                for (unsigned int index2 = index1 + 1; index2 < gpus.size(); index2++)
                {
                    auto const [gpu2Id, gpu2Handle] = gpus[index2];
                    nvmlGpuTopologyLevel_t path;

                    nvmlReturn = m_nvmlDriver->NvmlDeviceGetTopologyCommonAncestor(gpu1Handle, gpu2Handle, &path);
                    if (NVML_SUCCESS != nvmlReturn)
                    {
                        return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
                    }

                    topology_p->element[elementsFilled].dcgmGpuA = gpu1Id;
                    topology_p->element[elementsFilled].dcgmGpuB = gpu2Id;
                    switch (path)
                    {
                        case NVML_TOPOLOGY_INTERNAL:
                            topology_p->element[elementsFilled].path = DCGM_TOPOLOGY_BOARD;
                            break;
                        case NVML_TOPOLOGY_SINGLE:
                            topology_p->element[elementsFilled].path = DCGM_TOPOLOGY_SINGLE;
                            break;
                        case NVML_TOPOLOGY_MULTIPLE:
                            topology_p->element[elementsFilled].path = DCGM_TOPOLOGY_MULTIPLE;
                            break;
                        case NVML_TOPOLOGY_HOSTBRIDGE:
                            topology_p->element[elementsFilled].path = DCGM_TOPOLOGY_HOSTBRIDGE;
                            break;
                        case NVML_TOPOLOGY_CPU:
                            topology_p->element[elementsFilled].path = DCGM_TOPOLOGY_CPU;
                            break;
                        case NVML_TOPOLOGY_SYSTEM:
                            topology_p->element[elementsFilled].path = DCGM_TOPOLOGY_SYSTEM;
                            break;
                        default:
                            log_error("Received an invalid value as a path from the common ancestor call");
                            return DCGM_ST_GENERIC_ERROR;
                    }
                    elementsFilled++;
                }
            }
            dlg.Unlock();
            topology_p->numElements = elementsFilled;

            AppendEntityBlob(threadCtx, topology_p.get(), topologySize, now, expireTime);
            break;
        }

        case DCGM_FI_DEV_NVLINK_THROUGHPUT_TOTAL:
        case DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND:
            // std::numeric_limits<unsigned>::max() represents all NvLinks of the GPU and is passed verbatim to nvml
            ReadAndCacheNvLinkBandwidth(
                threadCtx, safeNvmlDevice, std::numeric_limits<unsigned>::max(), DcgmcmDirectionAll, expireTime);
            break;

        case DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_TOTAL:
        case DCGM_FI_DEV_NVLINK_TX_BYTES_PER_SECOND:
            // std::numeric_limits<unsigned>::max() represents all NvLinks of the GPU and is passed verbatim to nvml
            ReadAndCacheNvLinkBandwidth(
                threadCtx, safeNvmlDevice, std::numeric_limits<unsigned>::max(), DcgmcmDirectionTx, expireTime);
            break;

        case DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_TOTAL:
        case DCGM_FI_DEV_NVLINK_RX_BYTES_PER_SECOND:
            // std::numeric_limits<unsigned>::max() represents all NvLinks of the GPU and is passed verbatim to nvml
            ReadAndCacheNvLinkBandwidth(
                threadCtx, safeNvmlDevice, std::numeric_limits<unsigned>::max(), DcgmcmDirectionRx, expireTime);
            break;

        case DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO:
        case DCGM_FI_PROF_SM_UTIL_RATIO:
        case DCGM_FI_PROF_SM_OCCUPANCY_RATIO:
        case DCGM_FI_PROF_TENSOR_UTIL_RATIO:
        case DCGM_FI_PROF_DRAM_UTIL_RATIO:
        case DCGM_FI_PROF_FP64_UTIL_RATIO:
        case DCGM_FI_PROF_FP32_UTIL_RATIO:
        case DCGM_FI_PROF_FP16_UTIL_RATIO:
        case DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_IMMA_UTIL_RATIO:
        case DCGM_FI_PROF_HMMA_UTIL_RATIO:
        case DCGM_FI_PROF_DFMA_UTIL_RATIO:
        case DCGM_FI_PROF_INT_UTIL_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_0_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_1_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_2_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_3_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_4_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_5_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_6_RATIO:
        case DCGM_FI_PROF_NVDEC_UTIL_7_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_0_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_1_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_2_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_3_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_4_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_5_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_6_RATIO:
        case DCGM_FI_PROF_NVJPG_UTIL_7_RATIO:
        case DCGM_FI_PROF_NVOFA_UTIL_0_RATIO:
        case DCGM_FI_PROF_NVOFA_UTIL_1_RATIO:
        case DCGM_FI_PROF_C2C_TX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_C2C_TX_DATA_BYTES_PER_SECOND:
        case DCGM_FI_PROF_C2C_RX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_C2C_RX_DATA_BYTES_PER_SECOND:
        case DCGM_FI_PROF_HOSTMEM_CACHE_HIT:
        case DCGM_FI_PROF_HOSTMEM_CACHE_MISS:
        case DCGM_FI_PROF_PEERMEM_CACHE_HIT:
        case DCGM_FI_PROF_PEERMEM_CACHE_MISS:
        case DCGM_FI_PROF_HOSTMEM_CACHE_HIT_RATIO:
        case DCGM_FI_PROF_HOSTMEM_CACHE_MISS_RATIO:
        case DCGM_FI_PROF_PEERMEM_CACHE_HIT_RATIO:
        case DCGM_FI_PROF_PEERMEM_CACHE_MISS_RATIO:
        case DCGM_FI_PROF_SM_CYCLES_ELAPSED_TOTAL:
        case DCGM_FI_PROF_SM_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_MMA_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_DMMA_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_HMMA_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_IMMA_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_DFMA_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_PCIE_TX_BYTES_TOTAL:
        case DCGM_FI_PROF_PCIE_RX_BYTES_TOTAL:
        case DCGM_FI_PROF_INT_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_FP64_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_FP32_CYCLES_ACTIVE_TOTAL:
        case DCGM_FI_PROF_FP16_CYCLES_ACTIVE_TOTAL:
        {
            bool entityKeySupportsGpm = EntityKeySupportsGpm(watchInfo->watchKey);

            DcgmLockGuard dlg(m_mutex);

            /* Need to add new prof fields to this case */
            static_assert(DCGM_FI_PROF_FIELD_LAST_ID == DCGM_FI_PROF_FP16_CYCLES_ACTIVE_TOTAL);

            /* Set lastQueriedUsec unconditionally so we don't wake up instantly again */
            if (watchInfo == nullptr)
            {
                DCGM_LOG_ERROR << "WatchInfo is unexpectedly null";
                return DCGM_ST_GENERIC_ERROR;
            }

            watchInfo->lastQueriedUsec = now;

            if (!entityKeySupportsGpm)
            {
                /* Assume that DCP is updating this field. */
                break;
            }

            unsigned int localGIIndex        = 0;
            DcgmGpuInstance *pGpuInstance    = nullptr;
            SafeNvmlHandle nvmlDeviceToQuery = safeNvmlDevice;

            switch (watchInfo->watchKey.entityGroupId)
            {
                case DCGM_FE_GPU_I:
                {
                    if (!m_gpus[gpuId].migEnabled)
                    {
                        DCGM_LOG_ERROR << "A MIG related fields is requested for GPU without enabled MIG";
                        return DCGM_ST_NOT_SUPPORTED;
                    }
                    localGIIndex = entityId % m_gpus[gpuId].maxGpcs;
                    pGpuInstance = &m_gpus[gpuId].instances[localGIIndex];
                    break;
                }

                case DCGM_FE_GPU_CI:
                {
                    if (!m_gpus[gpuId].migEnabled)
                    {
                        DCGM_LOG_ERROR << "A MIG related fields is requested for GPU without enabled MIG";
                        return DCGM_ST_NOT_SUPPORTED;
                    }
                    nvmlDeviceToQuery = GetComputeInstanceNvmlDevice(
                        gpuId, static_cast<dcgm_field_entity_group_t>(entityGroupId), threadCtx.entityKey.entityId);
                    break;
                }
            }

            double value            = DCGM_FP64_BLANK;
            dcgmReturn_t dcgmReturn = m_gpmManager.GetLatestSample(
                *m_nvmlDriver, watchInfo->watchKey, nvmlDeviceToQuery, pGpuInstance, value, now);
            if (dcgmReturn != DCGM_ST_OK)
            {
                DCGM_LOG_ERROR << "Got unexpected return " << dcgmReturn << " from m_gpmManager.GetLatestSample";
            }

            if (fieldMeta->fieldType == DCGM_FT_DOUBLE)
            {
                AppendEntityDouble(threadCtx, value, 0.0, now, expireTime);
            }
            else if (fieldMeta->fieldType == DCGM_FT_INT64)
            {
                long long i64Value = DCGM_INT64_BLANK;

                /* Use exact-sentinel equality rather than DCGM_FP64_IS_BLANK (val >= 1.4e14):
                   cumulative GPM counters can legitimately exceed that threshold. DcgmGpmManager
                   stores exactly DCGM_FP64_BLANK both for NaN values and for the
                   unmodified-on-error case. */
                if (value != DCGM_FP64_BLANK)
                {
                    if (DCGM_FIELD_ID_IS_GPM_MIB_BANDWIDTH(fieldMeta->fieldId))
                    {
                        /* PCIe, NVLink, and C2C throughput fields are returned in MiB/s by NVML. */
                        i64Value = (long long)(value * 1024.0 * 1024.0);
                    }
                    else
                    {
                        i64Value = (long long)value;
                    }
                }

                AppendEntityInt64(threadCtx, i64Value, 0.0, now, expireTime);
            }
            else
            {
                DCGM_LOG_ERROR << "Unhandled field type " << fieldMeta->fieldType << " for fieldId "
                               << fieldMeta->fieldId;
            }
            break;
        }

        case DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID:
        case DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER:
        case DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER:
        case DCGM_FI_DEV_PLATFORM_TRAY_INDEX:
        case DCGM_FI_DEV_PLATFORM_HOST_ID:
        case DCGM_FI_DEV_PLATFORM_PEER_TYPE:
            [[fallthrough]];
        case DCGM_FI_DEV_PLATFORM_MODULE_ID:
        {
            ret = ReadPlatformInfoFields(threadCtx, safeNvmlDevice, fieldMeta, now, expireTime);
            if (ret != DCGM_ST_OK)
            {
                return ret;
            }
            break;
        }
        case DCGM_FI_DEV_NVLINK_SYMBOL_BER_RATIO:
        case DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RATIO:
            /*
             * These fields are not available in NVML.
             * We need to read the raw value and convert it to a float.
             */
            ret = ReadAndCacheNvLinkBer(threadCtx, safeNvmlDevice, fieldMeta->fieldId, expireTime, gpuId);
            if (ret != DCGM_ST_OK)
            {
                return ret;
            }
            break;

        default:
            log_warning("Unimplemented fieldId: {}", (int)fieldMeta->fieldId);
            return DCGM_ST_GENERIC_ERROR;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
void DcgmCacheManager::ReadAndCacheFBMemoryInfo(unsigned int gpuId,
                                                SafeNvmlHandle safeNvmlDevice,
                                                dcgmcm_update_thread_t &threadCtx,
                                                dcgmcm_watch_info_p watchInfo,
                                                timelib64_t expireTime,
                                                unsigned short fieldId)
{
    unsigned long long nvTotal    = 0;
    unsigned long long nvFree     = 0;
    unsigned long long nvUsed     = 0;
    unsigned long long nvReserved = 0;
    unsigned int total, free, used, reserved;
    double usedPercent;

    // Code above should prevent ever calling this method, but just in case
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return;
    }

    nvmlReturn_t nvmlReturn;

    timelib64_t now = timelib_usecSince1970();

    if (m_driverMajorVersion >= DRIVER_VERSION_510)
    {
        nvmlMemory_v2_t fbMemory;

        fbMemory.version = nvmlMemory_v2;

        switch (threadCtx.entityKey.entityGroupId)
        {
            case DCGM_FE_GPU:
            {
                nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                                 ? NVML_ERROR_INVALID_ARGUMENT
                                 : m_nvmlDriver->NvmlDeviceGetMemoryInfo_v2(safeNvmlDevice, &fbMemory);
                break;
            }
            case DCGM_FE_GPU_I: // Fall through
            case DCGM_FE_GPU_CI:
            {
                // Pass NVML the NVML device for the GPU instance
                SafeNvmlHandle instanceDevice;
                {
                    DcgmLockGuard dlg(m_mutex);
                    instanceDevice = GetComputeInstanceNvmlDevice(
                        gpuId,
                        static_cast<dcgm_field_entity_group_t>(threadCtx.entityKey.entityGroupId),
                        threadCtx.entityKey.entityId);
                }
                nvmlReturn = (instanceDevice.nvmlDevice == nullptr)
                                 ? NVML_ERROR_INVALID_ARGUMENT
                                 : m_nvmlDriver->NvmlDeviceGetMemoryInfo_v2(instanceDevice, &fbMemory);
                break;
            }
            default:
            {
                nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
                break;
            }
        }

        if (NVML_SUCCESS == nvmlReturn)
        {
            nvTotal    = fbMemory.total;
            nvFree     = fbMemory.free;
            nvUsed     = fbMemory.used;
            nvReserved = fbMemory.reserved;
        }
    }
    else
    {
        nvmlMemory_t fbMemory;

        switch (threadCtx.entityKey.entityGroupId)
        {
            case DCGM_FE_GPU:
            {
                nvmlReturn = (safeNvmlDevice.nvmlDevice == nullptr)
                                 ? NVML_ERROR_INVALID_ARGUMENT
                                 : m_nvmlDriver->NvmlDeviceGetMemoryInfo(safeNvmlDevice, &fbMemory);
                break;
            }
            case DCGM_FE_GPU_I: // Fall through
            case DCGM_FE_GPU_CI:
            {
                // Pass NVML the NVML device for the GPU instance
                SafeNvmlHandle instanceDevice;
                {
                    DcgmLockGuard dlg(m_mutex);
                    instanceDevice = GetComputeInstanceNvmlDevice(
                        gpuId,
                        static_cast<dcgm_field_entity_group_t>(threadCtx.entityKey.entityGroupId),
                        threadCtx.entityKey.entityId);
                }
                nvmlReturn = (instanceDevice.nvmlDevice == nullptr)
                                 ? NVML_ERROR_INVALID_ARGUMENT
                                 : m_nvmlDriver->NvmlDeviceGetMemoryInfo(instanceDevice, &fbMemory);
                break;
            }
            default:
            {
                nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
                break;
            }
        }

        if (NVML_SUCCESS == nvmlReturn)
        {
            nvTotal = fbMemory.total;
            nvFree  = fbMemory.free;
            nvUsed  = fbMemory.used;
        }
    }

    if (watchInfo)
        watchInfo->lastStatus = nvmlReturn;
    if (NVML_SUCCESS != nvmlReturn)
    {
        AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
        return;
    }

    if (fieldId == DCGM_FI_DEV_FB_TOTAL)
    {
        total = nvTotal / (1024 * 1024);
        AppendEntityInt64(threadCtx, total, 0, now, expireTime);
    }
    else if (fieldId == DCGM_FI_DEV_FB_CAPACITY_BYTES)
    {
        AppendEntityInt64(threadCtx, static_cast<long long>(nvTotal), 0, now, expireTime);
    }
    else if (fieldId == DCGM_FI_DEV_FB_USED)
    {
        used = nvUsed / (1024 * 1024);
        AppendEntityInt64(threadCtx, used, 0, now, expireTime);
    }
    else if (fieldId == DCGM_FI_DEV_FB_USED_BYTES)
    {
        AppendEntityInt64(threadCtx, static_cast<long long>(nvUsed), 0, now, expireTime);
    }
    else if (fieldId == DCGM_FI_DEV_FB_RESERVED || fieldId == DCGM_FI_DEV_FB_RESERVED_BYTES)
    {
        if (m_driverMajorVersion < DRIVER_VERSION_510)
        {
            AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(NVML_ERROR_NOT_SUPPORTED), 0, now, expireTime);
            return;
        }
        else if (fieldId == DCGM_FI_DEV_FB_RESERVED)
        {
            reserved = nvReserved / (1024 * 1024);
            AppendEntityInt64(threadCtx, reserved, 0, now, expireTime);
        }
        else
        {
            AppendEntityInt64(threadCtx, static_cast<long long>(nvReserved), 0, now, expireTime);
        }
    }
    else if (fieldId == DCGM_FI_DEV_FB_USED_RATIO)
    {
        if (nvTotal != 0 && nvReserved != nvTotal)
        {
            usedPercent = (double)(nvUsed) / (nvTotal - nvReserved);
            AppendEntityDouble(threadCtx, usedPercent, 0, now, expireTime);
        }
        else
        {
            AppendEntityDouble(threadCtx, NvmlErrorToDoubleValue(NVML_ERROR_NO_DATA), 0, now, expireTime);
        }
    }
    else if (fieldId == DCGM_FI_DEV_FB_FREE_BYTES)
    {
        AppendEntityInt64(threadCtx, static_cast<long long>(nvFree), 0, now, expireTime);
    }
    else
    {
        free = nvFree / (1024 * 1024);
        AppendEntityInt64(threadCtx, free, 0, now, expireTime);
    }
}


/*****************************************************************************/
void DcgmCacheManager::ReadAndCacheNvLinkBandwidth(dcgmcm_update_thread_t &threadCtx,
                                                   SafeNvmlHandle safeNvmlDevice,
                                                   unsigned int scopeId,
                                                   DcgmcmDirection_t direction,
                                                   timelib64_t expireTime)
{
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    if (!m_driverIsR450OrNewer)
    {
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_NOT_SUPPORTED;
        }
        DCGM_LOG_DEBUG << "NvLink bandwidth counters are only supported for r445 or newer drivers";
        return;
    }

    // Code above should prevent ever calling this method, but just in case
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return;
    }

    /* We may need to add together RX and TX. Request them both in one API call for DcgmcmDirectionAll, or just one. */
    nvmlFieldValue_t fv[2] = {};
    unsigned int fvCount   = 0;

    switch (direction)
    {
        case DcgmcmDirectionAll:
        case DcgmcmDirectionRx:
            fv[fvCount].fieldId   = NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX;
            fv[fvCount++].scopeId = scopeId;

            if (direction != DcgmcmDirectionAll)
            {
                break;
            }
            [[fallthrough]];

        case DcgmcmDirectionTx:
            fv[fvCount].fieldId   = NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX;
            fv[fvCount++].scopeId = scopeId;
            break;

        default:
            DCGM_LOG_ERROR << "Got bad direction " << (int)direction << " passed to nvmlDeviceGetFieldValues";
            return;
    }

    nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlDeviceGetFieldValues(safeNvmlDevice, fvCount, fv);
    if (nvmlReturn != NVML_SUCCESS)
    {
        DCGM_LOG_ERROR << "Got nvmlSt " << (int)nvmlReturn << " from nvmlDeviceGetFieldValues";
        if (watchInfo)
        {
            watchInfo->lastStatus = nvmlReturn;
        }
        return;
    }

    /* The field values themselves can return errors as well */

    bool fieldError = false;

    for (unsigned int fvIndex = 0; fvIndex < fvCount; fvIndex++)
    {
        auto rv = fv[fvIndex].nvmlReturn;

        if (rv != NVML_SUCCESS)
        {
            DCGM_LOG_ERROR << "Got nvmlSt " << rv << " for field " << fv[fvIndex].fieldId
                           << " from nvmlDeviceGetFieldValues";

            if (!fieldError && watchInfo)
            {
                watchInfo->lastStatus = rv;
                fieldError            = true;
            }
        }
    }

    if (fieldError)
    {
        return;
    }

    /* Yes. We're truncating but we can't practically hit 62 bits of counters */
    long long currentSum = (long long)fv[0].value.ullVal;
    timelib64_t fvTimestamp;

    if (fvCount > 1)
    {
        currentSum += (long long)fv[1].value.ullVal;
        fvTimestamp = std::max(fv[0].timestamp, fv[1].timestamp);
    }
    else
    {
        fvTimestamp = fv[0].timestamp;
    }

    /* Make sure we have a timestamp */
    if (fvTimestamp == 0)
    {
        fvTimestamp = timelib_usecSince1970();
    }

    /* We need a lock when we're accessing the cached values */
    DcgmLockGuard dlg = DcgmLockGuard(m_mutex);

    /* Get the previous value so we can calculate an average bandwidth */
    timeseries_entry_p prevValue = nullptr;
    timeseries_cursor_t cursor   = {};
    if (watchInfo != nullptr && watchInfo->timeSeries)
    {
        prevValue = timeseries_last(watchInfo->timeSeries, &cursor);
    }

    if (currentSum == 0 || (watchInfo != nullptr && !watchInfo->timeSeries))
    {
        /* Current value is zero or no previous value. Publish a zero current value with
           our current value as value2. We'll use it next time around to calculate a difference */
        AppendEntityInt64(threadCtx, 0, currentSum, fvTimestamp, expireTime);
        return;
    }

    if (prevValue == nullptr)
    {
        DCGM_LOG_ERROR << "No prev value to compare against";
        AppendEntityInt64(threadCtx, 0, currentSum, fvTimestamp, expireTime);
        return;
    }

    double timeDiffSec = (fvTimestamp - prevValue->usecSince1970) / 1000000.0;

    if (timeDiffSec == 0.0)
    {
        /* Don't divide by 0 */
        DCGM_LOG_ERROR << "Avoided division by zero in Nvlink bandwidth counters";
        AppendEntityInt64(threadCtx, 0, currentSum, fvTimestamp, expireTime);
        return;
    }

    double valueDbl = (double)(currentSum - prevValue->val2.i64);
    valueDbl /= timeDiffSec; /* Convert to KiB/sec */
    auto const value = DcgmNs::Cache::ScaleNvLinkThroughputKiBPerSec(valueDbl, threadCtx.entityKey.fieldId);

    AppendEntityInt64(threadCtx, value, currentSum, fvTimestamp, expireTime);
}

/*****************************************************************************/
void DcgmCacheManager::ReadAndCacheNvLinkData(dcgmcm_update_thread_t &threadCtx,
                                              nvmlNvLinkErrorCounter_t fieldId,
                                              SafeNvmlHandle safeNvmlDevice,
                                              unsigned int scopeId,
                                              timelib64_t expireTime)
{
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    timelib64_t now = timelib_usecSince1970();

    if (!m_driverIsR520OrNewer)
    {
        if (watchInfo)
        {
            watchInfo->lastStatus = NVML_ERROR_NOT_SUPPORTED;
        }
        DCGM_LOG_DEBUG << "NvLink bandwidth counters are only supported for r445 or newer drivers";

        DcgmLockGuard dlg = DcgmLockGuard(m_mutex);
        AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(NVML_ERROR_NOT_SUPPORTED), 0, now, expireTime);
        return;
    }

    // Code above should prevent ever calling this method, but just in case
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return;
    }

    unsigned long long value = 0;

    nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlDeviceGetNvLinkErrorCounter(safeNvmlDevice, scopeId, fieldId, &value);
    if (nvmlReturn != NVML_SUCCESS)
    {
        if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
        {
            log_debug("Got NVML_ERROR_NOT_SUPPORTED from nvmlDeviceGetNvLinkErrorCounter for field [{}] and scope [{}]",
                      fieldId,
                      scopeId);
        }
        else
        {
            DCGM_LOG_ERROR << "Got nvmlSt " << (int)nvmlReturn << " from nvmlDeviceGetNvLinkErrorCounter";
        }
        if (watchInfo)
        {
            watchInfo->lastStatus = nvmlReturn;
        }

        value = NvmlErrorToInt64Value(nvmlReturn);
    }

    /* We need a lock when we're accessing the cached values */
    DcgmLockGuard dlg = DcgmLockGuard(m_mutex);

    AppendEntityInt64(threadCtx, value, 0, now, expireTime);
}

/*****************************************************************************/
void DcgmCacheManager::ReadAndCacheErrorCounts(dcgmcm_update_thread_t &threadCtx,
                                               SafeNvmlHandle safeNvmlDevice,
                                               nvmlMemoryErrorType_t errorType,
                                               nvmlEccCounterType_t counterType,
                                               nvmlMemoryLocation_t locationType,
                                               timelib64_t expireTime)
{
    dcgmcm_watch_info_p watchInfo = threadCtx.watchInfo;

    // Code above should prevent ever calling this method, but just in case
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        return;
    }

    unsigned long long value = 0;

    nvmlReturn_t nvmlReturn
        = m_nvmlDriver->NvmlDeviceGetMemoryErrorCounter(safeNvmlDevice, errorType, counterType, locationType, &value);
    timelib64_t now = timelib_usecSince1970();

    if (nvmlReturn != NVML_SUCCESS)
    {
        if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED)
        {
            /* Don't spam warnings over and over if the hardware doesn't support these ECC counter types */
            DCGM_LOG_DEBUG << "Got NVML_ERROR_NOT_SUPPORTED from nvmlDeviceGetMemoryErrorCounter";
        }
        else
        {
            DCGM_LOG_ERROR << "Got nvmlSt " << (int)nvmlReturn << " from nvmlDeviceGetMemoryErrorCounter ";
        }

        if (watchInfo)
        {
            watchInfo->lastStatus = nvmlReturn;
        }

        AppendEntityInt64(threadCtx, NvmlErrorToInt64Value(nvmlReturn), 0, now, expireTime);
        return;
    }


    AppendEntityInt64(threadCtx, value, 0, now, expireTime);
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::ManageVgpuList(unsigned int gpuId, SafeVgpuInstance *vgpuInstanceIds)
{
    DcgmLockGuard dlg(m_mutex);
    dcgmcm_vgpu_info_p curr = NULL, temp = NULL, initialVgpuListState = NULL, finalVgpuListState = NULL;

    /* First element of the vgpuInstanceIds array must hold the count of vGPU instances running */
    unsigned int vgpuCount = vgpuInstanceIds[0].vgpuInstance;

    /* Stores the initial state of vgpuList for the current GPU */
    initialVgpuListState = m_gpus[gpuId].vgpuList;

    /* Checking if new vGPU instances have spawned up in this iteration.
       A vGPU instance is new if its instance ID is present in the refreshed
       list returned by NVML, but is absent from the current GPU's vgpuList. */
    for (unsigned int i = 0; i < vgpuCount; i++)
    {
        bool new_entry = 1;
        temp = curr = m_gpus[gpuId].vgpuList;

        while (curr)
        {
            if (vgpuInstanceIds[i + 1] == curr->vgpuId)
            {
                new_entry = 0;
                /* Marking the current vgpuList entry as "found", since it is present in
                   the refreshed vGPU ID list returned by NVML */
                curr->found = 1;
                break;
            }
            temp = curr;
            curr = curr->next;
        }

        /* Add the new vGPU Instance info to the vgpuList of the current GPU */
        if (new_entry)
        {
            dcgmcm_vgpu_info_p vgpuInfo = (dcgmcm_vgpu_info_p)malloc(sizeof(dcgmcm_vgpu_info_t));
            if (!vgpuInfo)
            {
                log_error("malloc of {} bytes failed for metadata of vGPU instance {}",
                          (int)(sizeof(dcgmcm_vgpu_info_t)),
                          vgpuInstanceIds[i + 1].vgpuInstance);
                continue;
            }

            vgpuInfo->vgpuId = vgpuInstanceIds[i + 1];
            vgpuInfo->found  = 1;
            vgpuInfo->next   = NULL;


            if (!m_gpus[gpuId].vgpuList)
                m_gpus[gpuId].vgpuList = vgpuInfo;
            else
            {
                vgpuInfo->next = temp->next;
                temp->next     = vgpuInfo;
            }

            WatchVgpuFields(vgpuInfo->vgpuId.vgpuInstance);
        }
    }

    temp = nullptr;
    curr = m_gpus[gpuId].vgpuList;

    /* Remove entries of inactive vGPU instances from the current GPU's list. */
    while (curr)
    {
        dcgmcm_vgpu_info_p toBeDeleted = NULL;
        /*Any vGPU metadata node in m_vgpus that is not marked as "found" in the previous loop is stale/inactive. */
        if (!curr->found)
        {
            toBeDeleted = curr;
            if (curr == m_gpus[gpuId].vgpuList)
            {
                m_gpus[gpuId].vgpuList = curr->next;
            }
            else if (temp != nullptr)
            {
                temp->next = curr->next;
            }
            curr = curr->next;

            UnwatchVgpuFields(toBeDeleted->vgpuId.vgpuInstance);
            log_debug("Removing vgpuId {} for gpuId {}", toBeDeleted->vgpuId.vgpuInstance, gpuId);
            free(toBeDeleted);
        }
        else
        {
            curr->found = 0;
            temp        = curr;
            curr        = curr->next;
        }
    }

    /* Stores the final state of vgpuList after any addition/removal of vGPU entries on the current GPU */
    finalVgpuListState = m_gpus[gpuId].vgpuList;

    DcgmWatcher watcher(DcgmWatcherTypeCacheManager);

    /* Watching frequently cached fields only when there are vGPU instances running on the GPU. */
    if ((!initialVgpuListState) && (finalVgpuListState))
    {
        bool wereFirstWatcher = false;
        AddFieldWatch(DCGM_FE_GPU,
                      gpuId,
                      DCGM_FI_DEV_VGPU_UTIL_INFO,
                      1000000,
                      600.0,
                      600,
                      watcher,
                      false,
                      false,
                      wereFirstWatcher);
        AddFieldWatch(DCGM_FE_GPU,
                      gpuId,
                      DCGM_FI_DEV_VGPU_PROCESS_UTIL_INFO,
                      1000000,
                      600.0,
                      600,
                      watcher,
                      false,
                      false,
                      wereFirstWatcher);
        AddFieldWatch(
            DCGM_FE_GPU, gpuId, DCGM_FI_DEV_ENC_STATS, 1000000, 600.0, 600, watcher, false, false, wereFirstWatcher);
        AddFieldWatch(
            DCGM_FE_GPU, gpuId, DCGM_FI_DEV_FBC_STATS, 1000000, 600.0, 600, watcher, false, false, wereFirstWatcher);
        AddFieldWatch(DCGM_FE_GPU,
                      gpuId,
                      DCGM_FI_DEV_FBC_SESSIONS_INFO,
                      1000000,
                      600.0,
                      600,
                      watcher,
                      false,
                      false,
                      wereFirstWatcher);
    }
    else if ((initialVgpuListState) && (!finalVgpuListState))
    {
        RemoveFieldWatch(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_VGPU_UTIL_INFO, 1, watcher);
        RemoveFieldWatch(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_VGPU_PROCESS_UTIL_INFO, 1, watcher);
        RemoveFieldWatch(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_ENC_STATS, 1, watcher);
        RemoveFieldWatch(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_FBC_STATS, 1, watcher);
        RemoveFieldWatch(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_FBC_SESSIONS_INFO, 1, watcher);
    }

    /* Verifying vpuList to match the input vGPU instance ids array, in case of mismatch return
     * DCGM_ST_GENERIC_ERROR */
    temp = m_gpus[gpuId].vgpuList;
    while (temp)
    {
        unsigned int i = 0;
        while (i < vgpuCount && temp->vgpuId != vgpuInstanceIds[i + 1])
        {
            i++;
        }
        if (i >= vgpuCount)
            return DCGM_ST_GENERIC_ERROR;
        temp = temp->next;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AppendDeviceAccountingStats(dcgmcm_update_thread_t &threadCtx,
                                                           unsigned int pid,
                                                           nvmlAccountingStats_t *nvmlAccountingStats,
                                                           timelib64_t timestamp,
                                                           timelib64_t oldestKeepTimestamp)
{
    // Again, we shouldn't enter here without NVML loaded due to other checks
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_error("Cannot get accounting stats without NVML loaded.");
        return DCGM_ST_NVML_NOT_LOADED;
    }

    auto stats = m_accountingManager.PrepareAccountingStats(pid, *nvmlAccountingStats, *m_mutex);
    if (!stats.has_value())
        return DCGM_ST_OK;

    AppendEntityBlob(threadCtx, &*stats, sizeof(*stats), timestamp, oldestKeepTimestamp);

    log_debug("Recording PID {}, gpu {}, mem {}, maxMemory {}, startTs {}, activeTime {}",
              stats->pid,
              stats->gpuUtilization,
              stats->memoryUtilization,
              stats->maxMemoryUsage,
              stats->startTimestamp,
              stats->activeTimeUsec);

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::AppendDeviceSupportedClocks(dcgmcm_update_thread_t &threadCtx,
                                                           SafeNvmlHandle nvmlDevice,
                                                           timelib64_t timestamp,
                                                           timelib64_t oldestKeepTimestamp)
{
    // Again, we shouldn't enter here without NVML loaded due to other checks
    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_error("Cannot get supported clocks without NVML loaded.");
        return DCGM_ST_NVML_NOT_LOADED;
    }

    unsigned int memClocksCount = 32; /* Up to one per P-state */
    std::vector<unsigned int> memClocks(memClocksCount, 0);
    unsigned int constexpr maxSmClocksCount = 512;
    unsigned int smClocksCount;
    unsigned int smClocks[maxSmClocksCount];
    dcgmDeviceSupportedClockSets_t supClocks;
    nvmlReturn_t nvmlReturn;
    dcgmcm_watch_info_t *watchInfo = threadCtx.watchInfo;

    memset(&supClocks, 0, sizeof(supClocks));
    supClocks.version = dcgmDeviceSupportedClockSets_version;

    nvmlReturn = m_nvmlDriver->NvmlDeviceGetSupportedMemoryClocks(nvmlDevice, &memClocksCount, memClocks.data());
    if (watchInfo)
        watchInfo->lastStatus = nvmlReturn;

    if (nvmlReturn != NVML_SUCCESS)
    {
        /* Zero out the memory clock count. We're still going to insert it */
        memClocksCount = 0;
    }

    for (unsigned int i = 0; i < memClocksCount; i++)
    {
        smClocksCount = maxSmClocksCount;
        nvmlReturn
            = m_nvmlDriver->NvmlDeviceGetSupportedGraphicsClocks(nvmlDevice, memClocks[i], &smClocksCount, smClocks);
        if (nvmlReturn != NVML_SUCCESS)
        {
            log_error("Unexpected return {} from nvmlDeviceGetSupportedGraphicsClocks", (int)nvmlReturn);
            continue;
        }

        for (unsigned int j = 0; j < smClocksCount; j++)
        {
            if (supClocks.count >= DCGM_MAX_CLOCKS)
            {
                log_info("Got more than DCGM_MAX_CLOCKS supported clocks.");
                break;
            }

            supClocks.clockSet[supClocks.count].version  = dcgmClockSet_version1;
            supClocks.clockSet[supClocks.count].memClock = memClocks[i];
            supClocks.clockSet[supClocks.count].smClock  = smClocks[j];
            supClocks.count++;
        }
    }

    /* Only store as much as is actually populated */
    int payloadSize
        = (sizeof(supClocks) - sizeof(supClocks.clockSet)) + (supClocks.count * sizeof(supClocks.clockSet[0]));

    AppendEntityBlob(threadCtx, &supClocks, payloadSize, timestamp, oldestKeepTimestamp);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetWorkloadPowerProfilesInfo(unsigned int gpuId,
                                                            dcgmWorkloadPowerProfileProfilesInfo_v1 *profilesInfo,
                                                            dcgmDeviceWorkloadPowerProfilesStatus_v1 *profilesStatus)
{
    dcgm_power_profile_helper_t gpuInfo;

    {
        std::unique_ptr<DcgmLockGuard> dlg = std::make_unique<DcgmLockGuard>(m_mutex);
        dcgmcm_gpu_info_p gpu;
        if (gpuId >= m_numGpus)
        {
            return DCGM_ST_BADPARAM;
        }

        gpu = &m_gpus[gpuId];

        if (gpu->status == DcgmEntityStatusFake)
        {
            dlg.reset(nullptr);
            log_debug("Skipping GetWorkloadPowerProfilesInfo for fake gpuId {}", gpuId);
            return DCGM_ST_OK;
        }
        else if (gpu->status == DcgmEntityStatusDetached)
        {
            dlg.reset(nullptr);
            log_debug("Skipping GetWorkloadPowerProfilesInfo for detached gpuId {}", gpuId);
            return DCGM_ST_GPU_IS_LOST;
        }

        gpuInfo.gpuId      = gpuId;
        gpuInfo.nvmlDevice = gpu->safeNvmlHandle;
    }

    dcgmReturn_t dcgmReturn = DcgmGetWorkloadPowerProfilesInfo(*m_nvmlDriver, &gpuInfo, profilesInfo);
    if (DCGM_ST_OK != dcgmReturn)
    {
        return dcgmReturn;
    }

    dcgmReturn = DcgmGetWorkloadPowerProfilesStatus(*m_nvmlDriver, &gpuInfo, profilesStatus);
    if (DCGM_ST_OK != dcgmReturn)
    {
        return dcgmReturn;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetGpuIds(int activeOnly, std::vector<unsigned int> &gpuIds)
{
    gpuIds.clear();
    dcgm_mutex_lock(m_mutex);

    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        if (!activeOnly || gpu.status == DcgmEntityStatusOk || gpu.status == DcgmEntityStatusFake)
        {
            gpuIds.push_back(gpu.gpuId);
            continue;
        }
        log_debug("Skipping gpu {} due to inactive status", gpu.gpuId);
    }

    dcgm_mutex_unlock(m_mutex);

    return DCGM_ST_OK;
}

/*****************************************************************************/
int DcgmCacheManager::GetGpuCount(int activeOnly)
{
    int count = 0;

    DcgmLockGuard dlg(m_mutex);

    if (!activeOnly)
    {
        return m_numGpus; /* Easy answer */
    }

    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        if (gpu.status == DcgmEntityStatusOk || gpu.status == DcgmEntityStatusFake)
        {
            count++;
        }
    }

    return count;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetAllEntitiesOfEntityGroup(int activeOnly,
                                                           dcgm_field_entity_group_t entityGroupId,
                                                           std::vector<dcgmGroupEntityPair_t> &entities)
{
    dcgmReturn_t retSt = DCGM_ST_OK;
    dcgmGroupEntityPair_t insertPair;

    entities.clear();
    insertPair.entityGroupId = entityGroupId;

    dcgm_mutex_lock(m_mutex);

    switch (entityGroupId)
    {
        case DCGM_FE_GPU:
            for (auto &gpu : m_gpus | std::views::take(m_numGpus))
            {
                if (!activeOnly || gpu.status == DcgmEntityStatusOk || gpu.status == DcgmEntityStatusFake)
                {
                    insertPair.entityId = gpu.gpuId;
                    entities.push_back(insertPair);
                }
            }
            break;

        case DCGM_FE_GPU_I:
            for (auto &gpu : m_gpus | std::views::take(m_numGpus))
            {
                if (gpu.status == DcgmEntityStatusDetached)
                    continue;

                if (!activeOnly || gpu.status == DcgmEntityStatusOk || gpu.status == DcgmEntityStatusFake)
                {
                    for (auto const &instance : gpu.instances)
                    {
                        insertPair.entityId = instance.GetInstanceId().id;
                        entities.push_back(insertPair);
                    }
                }
            }
            break;

        case DCGM_FE_GPU_CI:
            for (auto &gpu : m_gpus | std::views::take(m_numGpus))
            {
                if (gpu.status == DcgmEntityStatusDetached)
                    continue;

                if (!activeOnly || gpu.status == DcgmEntityStatusOk || gpu.status == DcgmEntityStatusFake)
                {
                    for (auto const &instance : gpu.instances)
                    {
                        for (unsigned int ciIndex = 0; ciIndex < instance.GetComputeInstanceCount(); ciIndex++)
                        {
                            dcgmcm_gpu_compute_instance_t ci {};
                            instance.GetComputeInstance(ciIndex, ci);
                            insertPair.entityId = ci.dcgmComputeInstanceId.id;
                            entities.push_back(insertPair);
                        }
                    }
                }
            }
            break;

        default:
        case DCGM_FE_VGPU:
        case DCGM_FE_NONE:
            log_debug("GetAllEntitiesOfEntityGroup entityGroupId {} not supported", entityGroupId);
            retSt = DCGM_ST_NOT_SUPPORTED;
            break;
    }

    dcgm_mutex_unlock(m_mutex);

    return retSt;
}

/*****************************************************************************/
DcgmEntityStatus_t DcgmCacheManager::GetEntityStatus(dcgm_field_entity_group_t entityGroupId, dcgm_field_eid_t entityId)
{
    DcgmEntityStatus_t entityStatus = DcgmEntityStatusUnknown;

    dcgm_mutex_lock(m_mutex);

    switch (entityGroupId)
    {
        case DCGM_FE_GPU:
            if (entityId >= m_numGpus)
                break; /* Not a valid GPU */

            entityStatus = m_gpus[entityId].status;
            break;

        case DCGM_FE_GPU_I:
        {
            auto gpuId = GetGpuIdForEntity(entityGroupId, entityId);
            if (gpuId)
            {
                entityStatus = m_gpus[*gpuId].status;
            }
            break;
        }

        case DCGM_FE_GPU_CI:
        {
            auto gpuId = GetGpuIdForEntity(entityGroupId, entityId);
            if (gpuId)
            {
                entityStatus = m_gpus[*gpuId].status;
            }
            break;
        }

        case DCGM_FE_VGPU:
        {
            auto gpuId = GetGpuIdForEntity(entityGroupId, entityId);
            if (gpuId)
            {
                entityStatus = m_gpus[*gpuId].status;
            }
            break;
        }

        case DCGM_FE_NONE:
        default:
            log_debug("GetEntityStatus entityGroupId {} not supported", entityGroupId);
            break;
    }

    dcgm_mutex_unlock(m_mutex);

    return entityStatus;
}

/*****************************************************************************/
int DcgmCacheManager::AreAllGpuIdsSameSku(std::vector<unsigned int> &gpuIds)
{
    unsigned int gpuId;
    std::vector<unsigned int>::iterator gpuIt;
    dcgmcm_gpu_info_p firstGpuInfo = 0;
    dcgmcm_gpu_info_p gpuInfo      = 0;

    if ((int)gpuIds.size() < 2)
    {
        log_debug("All GPUs in list of {} are the same", (int)gpuIds.size());
        return 1;
    }

    {
        std::unique_ptr<DcgmLockGuard> dlg = std::make_unique<DcgmLockGuard>(m_mutex);

        for (gpuIt = gpuIds.begin(); gpuIt != gpuIds.end(); gpuIt++)
        {
            gpuId = *gpuIt;

            if (gpuId >= m_numGpus)
            {
                dlg.reset(nullptr);
                log_error("Invalid gpuId {} passed to AreAllGpuIdsSameSku()", gpuId);
                return 0;
            }

            gpuInfo = &m_gpus[gpuId];
            /* Have we seen a GPU yet? If not, cache the first one we see. That will
             * be the baseline to compare against
             */
            if (!firstGpuInfo)
            {
                firstGpuInfo = gpuInfo;
                continue;
            }

            if (gpuInfo->pciInfo.pciDeviceId != firstGpuInfo->pciInfo.pciDeviceId
                || gpuInfo->pciInfo.pciSubSystemId != firstGpuInfo->pciInfo.pciSubSystemId)
            {
                dlg.reset(nullptr);
                log_debug("gpuId {} pciDeviceId {:X} or SSID {:X} does not match gpuId {} pciDeviceId {:X} SSID {:X}",
                          gpuInfo->gpuId,
                          gpuInfo->pciInfo.pciDeviceId,
                          gpuInfo->pciInfo.pciSubSystemId,
                          firstGpuInfo->gpuId,
                          firstGpuInfo->pciInfo.pciDeviceId,
                          firstGpuInfo->pciInfo.pciSubSystemId);
                return 0;
            }
        }
    }

    log_debug("All GPUs in list of {} are the same", (int)gpuIds.size());
    return 1;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::CheckValidGlobalField(unsigned short dcgmFieldId)
{
    dcgm_field_meta_p fieldMeta = DcgmFieldGetById(dcgmFieldId);

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta || fieldMeta->fieldId == DCGM_FI_SYSTEM_FIELD_UNKNOWN)
    {
        log_error("dcgmFieldId is invalid: {}", dcgmFieldId);
        return DCGM_ST_UNKNOWN_FIELD;
    }

    if (fieldMeta->scope != DCGM_FS_GLOBAL)
    {
        log_error("field {} does not have scope DCGM_FS_GLOBAL", dcgmFieldId);
        return DCGM_ST_BADPARAM;
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::CheckValidGpuField(unsigned int gpuId, unsigned short dcgmFieldId)
{
    dcgm_field_meta_p fieldMeta = DcgmFieldGetById(dcgmFieldId);

    fieldMeta = DcgmFieldGetById(dcgmFieldId);
    if (!fieldMeta || fieldMeta->fieldId == DCGM_FI_SYSTEM_FIELD_UNKNOWN)
    {
        log_error("dcgmFieldId does not exist: {}", dcgmFieldId);
        return DCGM_ST_UNKNOWN_FIELD;
    }

    if (fieldMeta->scope != DCGM_FS_DEVICE)
    {
        log_error("field {} does not have scope DCGM_FS_DEVICE", dcgmFieldId);
        return DCGM_ST_BADPARAM;
    }

    if (gpuId >= m_numGpus)
    {
        log_error("invalid gpuId: {}", gpuId);
        return DCGM_ST_BADPARAM;
    }

    return DCGM_ST_OK;
}

void DcgmCacheManager::GetRuntimeStats(dcgmcm_runtime_stats_p stats)
{
    if (!stats)
        return;

    m_runStats.lockCount = m_mutex->GetLockCount();

    *stats = m_runStats;
}

void DcgmCacheManager::GetValidFieldIds(std::vector<unsigned short> &validFieldIds, bool includeModulePublished)
{
    if (includeModulePublished)
    {
        validFieldIds = m_allValidFieldIds;
        return;
    }

    bool migEnabled = IsMigEnabledAnywhere();
    validFieldIds.clear();

    /* Filter the list for module-published field-IDs */
    for (unsigned int i = 0; i < m_allValidFieldIds.size(); i++)
    {
        if (IsModulePushedFieldId(m_allValidFieldIds[i]))
            continue;

        if (migEnabled && m_allValidFieldIds[i] == DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS)
        {
            continue;
        }

        validFieldIds.push_back(m_allValidFieldIds[i]);
    }
}

dcgmReturn_t DcgmCacheManager::GetEntityWatchInfoSnapshot(dcgm_field_entity_group_t entityGroupId,
                                                          dcgm_field_eid_t entityId,
                                                          unsigned int fieldId,
                                                          dcgmcm_watch_info_p watchInfo)
{
    dcgmReturn_t retSt = DCGM_ST_OK;
    dcgmcm_watch_info_p foundWatchInfo;

    if (!watchInfo)
        return DCGM_ST_BADPARAM;

    dcgm_mutex_lock(m_mutex);

    foundWatchInfo = GetEntityWatchInfo(entityGroupId, entityId, fieldId, 0);
    if (foundWatchInfo)
    {
        *watchInfo = *foundWatchInfo; /* Do a deep copy so any sub-objects get properly copied */
    }

    dcgm_mutex_unlock(m_mutex);

    if (!foundWatchInfo)
        return DCGM_ST_NOT_WATCHED;

    return retSt;
}
/*****************************************************************************/
void DcgmCacheManager::GetAllWatchObjects(std::vector<dcgmcm_watch_info_p> &watchers)
{
    DcgmLockGuard dlg(m_mutex);

    watchers.clear();
    watchers.reserve(m_entityWatchHashTable->size);

    for (void *hashIter = hashtable_iter(m_entityWatchHashTable); hashIter;
         hashIter       = hashtable_iter_next(m_entityWatchHashTable, hashIter))
    {
        watchers.push_back((dcgmcm_watch_info_p)hashtable_iter_value(hashIter));
    }
}

void DcgmCacheManager::OnConnectionRemove(dcgm_connection_id_t connectionId)
{
    auto task = Enqueue(
        DcgmNs::make_task("OnConnectionRemoveImpl", [this, connectionId] { OnConnectionRemoveImpl(connectionId); }));
    if (!task)
    {
        log_error("Failed to enqueue OnConnectionRemoveImpl for connectionId {}", connectionId);
        return;
    }
    task->get();
    return;
}

/*****************************************************************************/
void DcgmCacheManager::OnConnectionRemoveImpl(dcgm_connection_id_t connectionId)
{
    /* Since most users of DCGM have a single daemon / user, it's easy enough just
       to walk every watch in existence and see if the connectionId in question has
       any watches. If we ever have a lot of different remote clients at once, we can
       reevaluate doing this and possibly track watches for each user */

    DcgmWatcher dcgmWatcher(DcgmWatcherTypeClient, connectionId);

    {
        DcgmLockGuard dlg(m_mutex);
        for (auto &[groupId, watchedFields] : m_metaGroupWatchedFields)
        {
            for (auto it = watchedFields.begin(); it != watchedFields.end();)
            {
                if (it->watcher == dcgmWatcher)
                {
                    it = watchedFields.erase(it);
                }
                else
                {
                    it++;
                }
            }
        }
    }

    std::vector<dcgmcm_watch_info_p> watchers;
    GetAllWatchObjects(watchers);

    for (const auto &watchInfo : watchers)
    {
        const bool clearCache             = false;
        const dcgm_entity_key_t &watchKey = watchInfo->watchKey;
        RemoveFieldWatch(static_cast<dcgm_field_entity_group_t>(watchKey.entityGroupId),
                         watchKey.entityId,
                         watchKey.fieldId,
                         clearCache,
                         dcgmWatcher);
    }
}

/*****************************************************************************/

void DcgmCacheManager::WatchVgpuFields(nvmlVgpuInstance_t vgpuId)
{
    DcgmWatcher dcgmWatcher(DcgmWatcherTypeCacheManager);

    bool updateOnFirstWatch = false;
    bool wereFirstWatcher   = false;

    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_VM_ID,
                        3600000000,
                        3600.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_VM_NAME,
                        3600000000,
                        3600.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_TYPE,
                        3600000000,
                        3600.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_UUID,
                        3600000000,
                        3600.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_DRIVER_VERSION,
                        30000000,
                        30.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_MEMORY_USAGE,
                        1000000,
                        600.0,
                        600,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_PCI_ID,
                        30000000,
                        30.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_GPU_INSTANCE_ID,
                        3600000000,
                        3600.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_INSTANCE_LICENSE_STATUS,
                        1000000,
                        600.0,
                        600,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_FRAME_RATE_LIMIT,
                        900000000,
                        900.0,
                        1,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_ENC_STATS,
                        1000000,
                        600.0,
                        600,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_ENC_SESSIONS_INFO,
                        1000000,
                        600.0,
                        600,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_FBC_STATS,
                        1000000,
                        600.0,
                        600,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
    AddEntityFieldWatch(DCGM_FE_VGPU,
                        vgpuId,
                        DCGM_FI_DEV_VGPU_FBC_SESSIONS_INFO,
                        1000000,
                        600.0,
                        600,
                        dcgmWatcher,
                        false,
                        updateOnFirstWatch,
                        wereFirstWatcher);
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::UnwatchVgpuFields(nvmlVgpuInstance_t vgpuId)
{
    /* Remove the VGPU entity and its cached data */
    ClearEntity(DCGM_FE_VGPU, vgpuId, 1);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::PopulateCpuAffinity(dcgmAffinity_t &affinity)
{
    dcgmcm_sample_t sample = {};
    dcgmReturn_t ret       = GetLatestSample(DCGM_FE_GPU, 0, DCGM_FI_SYSTEM_GPU_AFFINITY, &sample, 0);

    if (ret != DCGM_ST_OK)
    {
        if (!m_nvmlLoaded.load(std::memory_order_acquire))
        {
            return DCGM_ST_NVML_NOT_LOADED;
        }
        // The information isn't saved
        ret = PopulateTopologyAffinity(*m_nvmlDriver, GetTopologyHelper(), affinity);
    }
    else
    {
        dcgmAffinity_t *tmp = (dcgmAffinity_t *)sample.val.blob;
        memcpy(&affinity, tmp, sizeof(affinity));
        free(tmp);
    }

    return ret;
}

/*****************************************************************************/
dcgmTopology_t *DcgmCacheManager::GetNvLinkTopologyInformation()
{
    unsigned int topologySize = 0;
    dcgmTopology_t *topPtr    = NULL;
    dcgmcm_sample_t sample;

    dcgmReturn_t ret = GetLatestSample(DCGM_FE_GPU, 0, DCGM_FI_SYSTEM_NVLINK_TOPOLOGY, &sample, 0);

    if (ret != DCGM_ST_OK)
    {
        if (!m_nvmlLoaded.load(std::memory_order_acquire))
        {
            return nullptr;
        }
        PopulateTopologyNvLink(*m_nvmlDriver, GetTopologyHelper(true), &topPtr, topologySize);
    }
    else
    {
        topPtr = (dcgmTopology_t *)sample.val.blob;
    }

    return topPtr;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::SelectGpusByTopology(std::vector<unsigned int> &gpuIds,
                                                    uint32_t numGpus,
                                                    uint64_t &outputGpus)
{
    auto task = Enqueue(DcgmNs::make_task("SelectGpusByTopology", [this, &gpuIds, numGpus, &outputGpus] {
        return SelectGpusByTopologyImpl(gpuIds, numGpus, outputGpus);
    }));
    if (!task)
    {
        return DCGM_ST_GENERIC_ERROR;
    }
    return task->get();
}

dcgmReturn_t DcgmCacheManager::SelectGpusByTopologyImpl(std::vector<unsigned int> &gpuIds,
                                                        uint32_t numGpus,
                                                        uint64_t &outputGpus)
{
    dcgmReturn_t ret = DCGM_ST_OK;

    // First, group them by cpu affinity
    dcgmAffinity_t affinity  = {};
    dcgmTopology_t *topology = nullptr;

    if (gpuIds.size() <= numGpus)
    {
        // We don't have enough healthy gpus to be picky, just set the bitmap
        ConvertVectorToBitmask(gpuIds, outputGpus, numGpus);

        // Set an error if there aren't enough GPUs to fulfill the request
        if (gpuIds.size() < numGpus)
        {
            DCGM_LOG_WARNING << "gpuIds.size() " << gpuIds.size() << " < " << numGpus;
            return DCGM_ST_INSUFFICIENT_SIZE;
        }
    }

    ret = PopulateCpuAffinity(affinity);

    if (ret != DCGM_ST_OK)
    {
        return DCGM_ST_GENERIC_ERROR;
    }

    topology = GetNvLinkTopologyInformation();

    return HelperSelectGpusByTopology(gpuIds, numGpus, outputGpus, affinity, topology);
}

template <typename NvLinkStatus>
dcgmReturn_t DcgmCacheManager::PopulateNvLinkLinkStatusImpl(NvLinkStatus &nvLinkStatus, unsigned int version)
{
    std::vector<unsigned int> toUpdateGpuIds;
    toUpdateGpuIds.reserve(DCGM_MAX_NUM_DEVICES);

    {
        DcgmLockGuard dlg(m_mutex);
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (gpu.status == DcgmEntityStatusDetached)
            {
                continue;
            }
            toUpdateGpuIds.push_back(gpu.gpuId);
        }
    }

    nvLinkStatus.version = version;
    for (auto const gpuId : toUpdateGpuIds)
    {
        /* Make sure the GPU NvLink states are up to date before we return them to users */
        UpdateNvLinkLinkState(gpuId);
    }

    {
        unsigned int numGpus = 0;
        DcgmLockGuard dlg(m_mutex);
        for (auto &gpu : m_gpus | std::views::take(m_numGpus))
        {
            if (gpu.status == DcgmEntityStatusDetached)
            {
                continue;
            }

            nvLinkStatus.gpus[numGpus].entityId = gpu.gpuId;
            constexpr size_t maxLinks
                = sizeof(nvLinkStatus.gpus[numGpus].linkState) / sizeof(nvLinkStatus.gpus[numGpus].linkState[0]);
            for (size_t j = 0; j < maxLinks; j++)
            {
                nvLinkStatus.gpus[numGpus].linkState[j] = gpu.nvLinkLinkState[j];
            }
            numGpus += 1;
        }
        nvLinkStatus.numGpus = numGpus;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::PopulateNvLinkLinkStatus(dcgmNvLinkStatus_v4 &nvLinkStatus)
{
    return PopulateNvLinkLinkStatusImpl(nvLinkStatus, dcgmNvLinkStatus_version4);
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::PopulateNvLinkLinkStatus(dcgmNvLinkStatus_v5 &nvLinkStatus)
{
    return PopulateNvLinkLinkStatusImpl(nvLinkStatus, dcgmNvLinkStatus_version5);
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::CreateMigEntity(const dcgmCreateMigEntity_v1 &cme)
{
    unsigned int profileType;
    unsigned int gpuId = 0;
    DcgmLockGuard dlg  = DcgmLockGuard(m_mutex);

    if (cme.flags & DCGM_MIG_RECONFIG_DELAY_PROCESSING)
    {
        m_delayedMigReconfigProcessingTimestamp = timelib_usecSince1970();
    }
    else
    {
        // Clear the timestamp
        m_delayedMigReconfigProcessingTimestamp = 0;
    }

    switch (cme.createOption)
    {
        case DcgmMigCreateGpuInstance:
        {
            nvmlGpuInstanceProfileInfo_t profileInfo;

            switch (cme.profile)
            {
                case DcgmMigProfileGpuInstanceSlice1:
                case DcgmMigProfileGpuInstanceSlice2:
                case DcgmMigProfileGpuInstanceSlice3:
                case DcgmMigProfileGpuInstanceSlice4:
                case DcgmMigProfileGpuInstanceSlice7:
                case DcgmMigProfileGpuInstanceSlice8:
                case DcgmMigProfileGpuInstanceSlice6:
                case DcgmMigProfileGpuInstanceSlice1Rev1:
                case DcgmMigProfileGpuInstanceSlice2Rev1:
                case DcgmMigProfileGpuInstanceSlice1Rev2:
                {
                    // NVML profiles start at 0 and count up, so these correspond to each other if we start at 0
                    profileType = cme.profile - DcgmMigProfileGpuInstanceSlice1;
                    gpuId       = cme.parentId;
                    if (gpuId >= m_numGpus)
                    {
                        DCGM_LOG_ERROR << "Cannot create GPU instance for unknown GPU " << gpuId;
                        return DCGM_ST_BADPARAM;
                    }

                    if (m_gpus[gpuId].status == DcgmEntityStatusDetached)
                    {
                        DCGM_LOG_ERROR << "Cannot create GPU instance for detached GPU " << gpuId;
                        return DCGM_ST_GPU_NOT_SUPPORTED;
                    }

                    nvmlReturn_t nvmlRet = m_nvmlDriver->NvmlDeviceGetGpuInstanceProfileInfo(
                        m_gpus[gpuId].safeNvmlHandle, profileType, &profileInfo);
                    if (nvmlRet == NVML_SUCCESS)
                    {
                        nvmlGpuInstance_t gpuInstance;
                        nvmlRet = m_nvmlDriver->NvmlDeviceCreateGpuInstance(
                            m_gpus[gpuId].safeNvmlHandle, profileInfo.id, &gpuInstance);
                        if (nvmlRet != NVML_SUCCESS)
                        {
                            DCGM_LOG_ERROR << "Couldn't create GPU instance: "
                                           << m_nvmlDriver->NvmlErrorString(nvmlRet);
                        }
                    }
                    else
                    {
                        DCGM_LOG_ERROR << "Couldn't get GPU profile info: " << m_nvmlDriver->NvmlErrorString(nvmlRet);
                    }

                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet);

                    break;
                }

                default:
                {
                    DCGM_LOG_ERROR << "Mig profile " << cme.profile << " does not match any GPU instance known to DCGM";
                    return DCGM_ST_BADPARAM;
                    break;
                }
            }
            break;
        }

        case DcgmMigCreateComputeInstance:
        {
            switch (cme.profile)
            {
                case DcgmMigProfileComputeInstanceSlice1:     // Fall through
                case DcgmMigProfileComputeInstanceSlice2:     // Fall through
                case DcgmMigProfileComputeInstanceSlice3:     // Fall through
                case DcgmMigProfileComputeInstanceSlice4:     // Fall through
                case DcgmMigProfileComputeInstanceSlice7:     // Fall through
                case DcgmMigProfileComputeInstanceSlice8:     // Fall through
                case DcgmMigProfileComputeInstanceSlice6:     // Fall through
                case DcgmMigProfileComputeInstanceSlice1Rev1: // Fall through
                {
                    // NVML profiles start at 0 and count up, so these correspond to each other if we start at 0
                    profileType = cme.profile - DcgmMigProfileComputeInstanceSlice1;
                    dcgmReturn_t ret
                        = m_migManager.GetGpuIdFromInstanceId(DcgmNs::Mig::GpuInstanceId { cme.parentId }, gpuId);

                    if (ret != DCGM_ST_OK)
                    {
                        DCGM_LOG_ERROR << "Cannot create compute instance for unknown GPU instance " << cme.parentId;
                        return DCGM_ST_BADPARAM;
                    }

                    if (gpuId >= m_numGpus)
                    {
                        DCGM_LOG_ERROR << "Cannot create compute instance as the specified parent GPU instance belongs "
                                       << "to an unknown GPU. GpuId: " << gpuId << ", NumOfGpus: " << m_numGpus
                                       << ", GpuInstanceId: " << cme.parentId;
                        return DCGM_ST_BADPARAM;
                    }

                    if (m_gpus[gpuId].status == DcgmEntityStatusDetached)
                    {
                        DCGM_LOG_ERROR << "Cannot create compute instance for detached GPU " << gpuId;
                        return DCGM_ST_GPU_NOT_SUPPORTED;
                    }

                    unsigned int localIndex = cme.parentId % m_gpus[gpuId].maxGpcs;
                    if (localIndex >= m_gpus[gpuId].instances.size())
                    {
                        DCGM_LOG_ERROR << "Cannot create compute instance as the computed NVML GPU instance index "
                                       << "exceeds known GPU instances on GPU. GpuId: " << gpuId
                                       << ", computed NVML index: " << localIndex
                                       << ", number of known GPU instances: " << m_gpus[gpuId].instances.size();
                        return DCGM_ST_BADPARAM;
                    }

                    auto instance = m_gpus[gpuId].instances[localIndex].GetInstanceHandle();

                    nvmlComputeInstanceProfileInfo_t ciProfileInfo {};
                    nvmlReturn_t nvmlRet = m_nvmlDriver->NvmlGpuInstanceGetComputeInstanceProfileInfo(
                        instance, profileType, NVML_COMPUTE_INSTANCE_ENGINE_PROFILE_SHARED, &ciProfileInfo);

                    if (nvmlRet == NVML_SUCCESS)
                    {
                        nvmlComputeInstance_t computeInstance {};
                        nvmlRet = m_nvmlDriver->NvmlGpuInstanceCreateComputeInstance(
                            instance, ciProfileInfo.id, &computeInstance);
                        if (nvmlRet != NVML_SUCCESS)
                        {
                            DCGM_LOG_ERROR << "Couldn't create compute instance: "
                                           << m_nvmlDriver->NvmlErrorString(nvmlRet);
                        }
                    }
                    else
                    {
                        DCGM_LOG_ERROR << "Couldn't get compute instance profile info: "
                                       << m_nvmlDriver->NvmlErrorString(nvmlRet);
                    }

                    return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet);

                    break;
                }

                default:
                    DCGM_LOG_ERROR << "Mig profile " << cme.profile
                                   << " does not match any compute instance known to DCGM";
                    return DCGM_ST_BADPARAM;
                    break;
            }
            break;
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::DeleteMigEntity(const dcgmDeleteMigEntity_v1 &dme)
{
    DcgmLockGuard dlg = DcgmLockGuard(m_mutex);
    dcgmReturn_t ret;
    if (dme.flags & DCGM_MIG_RECONFIG_DELAY_PROCESSING)
    {
        m_delayedMigReconfigProcessingTimestamp = timelib_usecSince1970();
    }
    else
    {
        // Clear the timestamp
        m_delayedMigReconfigProcessingTimestamp = 0;
    }

    // Get NVML id for the entity
    switch (dme.entityGroupId)
    {
        case DCGM_FE_GPU_I:
        {
            unsigned int gpuId {};
            ret = m_migManager.GetGpuIdFromInstanceId(DcgmNs::Mig::GpuInstanceId { dme.entityId }, gpuId);
            if (ret != DCGM_ST_OK || gpuId >= m_numGpus)
            {
                DCGM_LOG_ERROR << "Cannot delete unknown instance id " << dme.entityId;
                return ret;
            }

            if (m_gpus[gpuId].status == DcgmEntityStatusDetached)
            {
                log_error("Cannot delete GPU instance for detached GPU {}.", gpuId);
                return DCGM_ST_GPU_NOT_SUPPORTED;
            }

            unsigned int localIndex = dme.entityId % m_gpus[gpuId].maxGpcs;
            if (m_gpus[gpuId].instances.size() <= localIndex)
            {
                DCGM_LOG_ERROR << "Cannot delete unknown instance id " << dme.entityId;
                return DCGM_ST_BADPARAM;
            }

            nvmlReturn_t nvmlRet
                = m_nvmlDriver->NvmlGpuInstanceDestroy(m_gpus[gpuId].instances[localIndex].GetInstanceHandle());
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet);

            break; // NOT REACHED
        }

        case DCGM_FE_GPU_CI:
        {
            unsigned int gpuId;
            DcgmNs::Mig::GpuInstanceId instanceId {};

            ret = m_migManager.GetCIParentIds(DcgmNs::Mig::ComputeInstanceId { dme.entityId }, gpuId, instanceId);
            if (ret != DCGM_ST_OK || gpuId >= m_numGpus)
            {
                DCGM_LOG_ERROR << "Cannot delete unknown compute instance id " << dme.entityId;
                return ret;
            }

            if (m_gpus[gpuId].status == DcgmEntityStatusDetached)
            {
                log_error("Cannot delete GPU instance for detached GPU {}.", gpuId);
                return DCGM_ST_GPU_NOT_SUPPORTED;
            }

            unsigned int localInstanceIndex  = instanceId.id % m_gpus[gpuId].maxGpcs;
            dcgmcm_gpu_compute_instance_t ci = {};

            if (m_gpus[gpuId].instances.size() <= localInstanceIndex)
            {
                DCGM_LOG_ERROR << "Cannot delete unknown compute instance id " << dme.entityId;
                return DCGM_ST_BADPARAM;
            }

            ret = m_gpus[gpuId].instances[localInstanceIndex].GetComputeInstanceById(
                DcgmNs::Mig::ComputeInstanceId { dme.entityId }, ci);
            if (ret != DCGM_ST_OK)
            {
                DCGM_LOG_ERROR << "Cannot delete unknown compute instance id " << dme.entityId;
                return ret;
            }

            nvmlReturn_t nvmlRet = m_nvmlDriver->NvmlComputeInstanceDestroy(ci.computeInstance);
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlRet);

            break; // NOT REACHED
        }

        default:
            DCGM_LOG_ERROR << "Invalid entity group " << dme.entityGroupId << " when deleting a mig instance";
            return DCGM_ST_BADPARAM;
            break; // NOT REACHED
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::GetEntityNvLinkLinkStatus(dcgm_field_entity_group_t entityGroupId,
                                                         dcgm_field_eid_t entityId,
                                                         dcgmNvLinkLinkState_t *linkStates)
{
    if (entityGroupId != DCGM_FE_GPU || !linkStates)
    {
        log_error("Bad parameter");
        return DCGM_ST_BADPARAM;
    }

    if (entityId >= m_numGpus)
    {
        log_error("Invalid gpuId {}", entityId);
        return DCGM_ST_BADPARAM;
    }

    /* Make sure the GPU NvLink states are up to date before we return them to users */
    UpdateNvLinkLinkState(entityId);

    DcgmLockGuard dlg(m_mutex);
    memcpy(linkStates, m_gpus[entityId].nvLinkLinkState, sizeof(m_gpus[entityId].nvLinkLinkState));

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmCacheManager::UpdateNvLinkLinkState(unsigned int gpuId)
{
    dcgmcm_gpu_info_p gpu;
    unsigned int linkId;
    std::unique_ptr<DcgmLockGuard> dlg = std::make_unique<DcgmLockGuard>(m_mutex);

    if (gpuId >= m_numGpus)
    {
        return DCGM_ST_BADPARAM;
    }

    gpu = &m_gpus[gpuId];

    if (gpu->status == DcgmEntityStatusFake)
    {
        dlg->Unlock();
        log_debug("Skipping UpdateNvLinkLinkState for fake gpuId {}", gpuId);
        return DCGM_ST_OK;
    }

    bool migIsEnabledForGpu    = IsGpuMigEnabled(gpuId);
    bool migIsEnabledForAnyGpu = IsMigEnabledAnywhere();

    if (migIsEnabledForGpu)
    {
        for (linkId = 0; linkId < DCGM_NVLINK_MAX_LINKS_PER_GPU; linkId++)
        {
            /* If we know MIG is enabled or we're over the NVLink count, then we can save a driver call to NVML */
            gpu->nvLinkLinkState[linkId] = DcgmNvLinkLinkStateNotSupported;
            continue;
        }
    }
    else
    {
        if (gpu->status == DcgmEntityStatusDetached)
        {
            dlg->Unlock();
            log_debug("Skipping UpdateNvLinkLinkState for detached gpuId {}", gpuId);
            return DCGM_ST_GPU_IS_LOST;
        }
        dcgm_topology_helper_t gpuInfo {};
        gpuInfo.gpuId      = gpuId;
        gpuInfo.status     = gpu->status;
        gpuInfo.nvmlDevice = gpu->safeNvmlHandle;
        gpuInfo.numNvLinks = gpu->numNvLinks;
        dlg.reset(nullptr);
        UpdateNvLinkLinkStateFromNvml(*m_nvmlDriver, &gpuInfo, migIsEnabledForAnyGpu);

        dlg = std::make_unique<DcgmLockGuard>(m_mutex);
        memcpy(gpu->nvLinkLinkState, gpuInfo.nvLinkLinkState, sizeof(gpuInfo.nvLinkLinkState));
    }

    dlg->Unlock();
    log_debug("gpuId {} has migIsEnabledForGpu = {} migIsEnabledForAnyGpu {}",
              gpuId,
              migIsEnabledForGpu,
              migIsEnabledForAnyGpu);

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::GetMigGpuPopulation(unsigned int gpuId, size_t *capacityGpcs, size_t *usedGpcs) const
{
    std::unique_ptr<DcgmLockGuard> dlg = std::make_unique<DcgmLockGuard>(m_mutex);
    auto const &gpu                    = m_gpus[gpuId];
    if (!gpu.migEnabled)
    {
        dlg.reset(nullptr);
        DCGM_LOG_ERROR << "[Mig] GPU MIG utilization was requested for a non-MIG GPU. GpuId: " << gpuId;
        return DCGM_ST_NO_DATA;
    }
    *capacityGpcs = gpu.maxGpcs;
    *usedGpcs     = gpu.usedGpcs;
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::GetMigInstancePopulation(unsigned int gpuId,
                                                        DcgmNs::Mig::Nvml::GpuInstanceId const &instanceId,
                                                        size_t *capacityGpcs,
                                                        size_t *usedGpcs) const
{
    {
        DcgmLockGuard dlg(m_mutex);
        for (auto const &instance : m_gpus[gpuId].instances)
        {
            if (instance.GetNvmlInstanceId() == instanceId)
            {
                *capacityGpcs = instance.MaxGpcs();
                *usedGpcs     = instance.UsedGpcs();
                return DCGM_ST_OK;
            }
        }
    }

    DCGM_LOG_ERROR << "[Mig] Unable to provide Instance MIG utilization for GpuId " << gpuId << ", InstanceId "
                   << instanceId.id;
    return DCGM_ST_NO_DATA;
}

dcgmReturn_t DcgmCacheManager::GetMigComputeInstancePopulation(
    unsigned int gpuId,
    DcgmNs::Mig::Nvml::GpuInstanceId const &instanceId,
    DcgmNs::Mig::Nvml::ComputeInstanceId const &computeInstanceId,
    size_t *capacityGpcs,
    size_t *usedGpcs)
{
    {
        std::unique_ptr<DcgmLockGuard> dlg = std::make_unique<DcgmLockGuard>(m_mutex);
        for (auto const &instance : m_gpus[gpuId].instances)
        {
            if (instance.GetNvmlInstanceId() == instanceId)
            {
                dcgmcm_gpu_compute_instance_t ci {};
                if (!instance.GetComputeInstanceByNvmlId(computeInstanceId, ci))
                {
                    dlg.reset(nullptr);
                    DCGM_LOG_ERROR << "[Mig] Cannot find Compute instance with given NVML ID. GpuId: " << gpuId << ", "
                                   << instanceId << ", " << computeInstanceId;
                    return DCGM_ST_NO_DATA;
                }
                *capacityGpcs = ci.profile.sliceCount;
                *usedGpcs     = ci.profile.sliceCount;
                return DCGM_ST_OK;
            }
        }
    }

    DCGM_LOG_ERROR << "[Mig] Unable to provide Instance MIG utilization for Compute Instance. GpuId: " << gpuId << ", "
                   << instanceId << ", " << computeInstanceId;
    return DCGM_ST_NO_DATA;
}

dcgmReturn_t DcgmCacheManager::GetFullGpuMigProfileNames(unsigned int gpuId,
                                                         unsigned int fullGpuSliceCount,
                                                         dcgmMigProfileNameList_v1 &profiles)
{
    static_assert(DCGM_MIG_PROFILE_NAME_LENGTH == NVML_DEVICE_NAME_V2_BUFFER_SIZE);

    if (profiles.version != dcgmMigProfileNameList_version1)
    {
        return DCGM_ST_VER_MISMATCH;
    }
    profiles.count             = 0;
    profiles.fullGpuSliceCount = 0;
    std::memset(profiles.names, 0, sizeof(profiles.names));

    if (!m_nvmlLoaded.load(std::memory_order_acquire) || m_nvmlDriver == nullptr)
    {
        return DCGM_ST_NVML_NOT_LOADED;
    }
    if (m_skipDriverCalls.load(std::memory_order_acquire))
    {
        return DCGM_ST_NVML_DRIVER_TIMEOUT;
    }

    auto safeNvmlHandle = GetSafeNvmlHandle(gpuId);
    if (!safeNvmlHandle)
    {
        return safeNvmlHandle.error();
    }

    std::array<std::optional<nvmlGpuInstanceProfileInfo_t>, NVML_GPU_INSTANCE_PROFILE_COUNT> profileInfos {};
    unsigned int maxSliceCount = 0;
    for (unsigned int profileIndex = 0; profileIndex < NVML_GPU_INSTANCE_PROFILE_COUNT; ++profileIndex)
    {
        nvmlGpuInstanceProfileInfo_t profileInfo {};
        nvmlReturn_t const nvmlReturn
            = m_nvmlDriver->NvmlDeviceGetGpuInstanceProfileInfo(*safeNvmlHandle, profileIndex, &profileInfo);
        if (nvmlReturn == NVML_ERROR_NOT_SUPPORTED || nvmlReturn == NVML_ERROR_INVALID_ARGUMENT)
        {
            continue;
        }
        if (nvmlReturn != NVML_SUCCESS)
        {
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nvmlReturn);
        }
        profileInfos[profileIndex] = profileInfo;
        maxSliceCount              = std::max(maxSliceCount, profileInfo.sliceCount);
    }

    if (maxSliceCount == 0)
    {
        return DCGM_ST_NO_DATA;
    }
    if (fullGpuSliceCount != 0 && fullGpuSliceCount != maxSliceCount)
    {
        return DCGM_ST_BADPARAM;
    }
    profiles.fullGpuSliceCount = maxSliceCount;

    for (unsigned int profileIndex = 0; profileIndex < NVML_GPU_INSTANCE_PROFILE_COUNT; ++profileIndex)
    {
        auto const &profileInfo = profileInfos[profileIndex];
        if (!profileInfo || profileInfo->sliceCount != maxSliceCount)
        {
            continue;
        }
        if (profiles.count == DCGM_MAX_MIG_PROFILE_NAMES)
        {
            return DCGM_ST_INSUFFICIENT_SIZE;
        }

        nvmlGpuInstanceProfileInfo_v2_t namedProfile {};
        namedProfile.version = nvmlGpuInstanceProfileInfo_v2;
        nvmlReturn_t const nameReturn
            = m_nvmlDriver->NvmlDeviceGetGpuInstanceProfileInfoV(*safeNvmlHandle, profileIndex, &namedProfile);
        if (nameReturn != NVML_SUCCESS)
        {
            return DcgmNs::Utils::NvmlReturnToDcgmReturn(nameReturn);
        }
        char const *name    = namedProfile.name;
        char const *nameEnd = static_cast<char const *>(std::memchr(name, '\0', sizeof(namedProfile.name)));
        if (namedProfile.id != profileInfo->id || namedProfile.sliceCount != profileInfo->sliceCount
            || nameEnd == nullptr || nameEnd == name
            || !std::all_of(name, nameEnd, [](unsigned char c) { return c >= ' ' && c <= '~'; }))
        {
            return DCGM_ST_NO_DATA;
        }

        std::memcpy(profiles.names[profiles.count], namedProfile.name, sizeof(namedProfile.name));
        ++profiles.count;
    }

    return profiles.count == 0 ? DCGM_ST_NO_DATA : DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::PopulateMigHierarchy(dcgmMigHierarchy_v2 &migHierarchy)
{
    memset(&migHierarchy, 0, sizeof(migHierarchy));

    if (!m_nvmlLoaded.load(std::memory_order_acquire))
    {
        log_debug("Cannot get MIG hierarchy: NVML is not loaded");
        return DCGM_ST_NVML_NOT_LOADED;
    }

    DcgmLockGuard dlg = DcgmLockGuard(m_mutex);
    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        if (!gpu.migEnabled || gpu.status == DcgmEntityStatusDetached)
        {
            continue;
        }
        for (size_t instanceIndex = 0; instanceIndex < gpu.instances.size(); instanceIndex++)
        {
            DcgmGpuInstance const &instance = gpu.instances[instanceIndex];

            if (migHierarchy.count >= DCGM_MAX_HIERARCHY_INFO)
            {
                return DCGM_ST_INSUFFICIENT_SIZE;
            }

            {
                auto &curEntity                      = migHierarchy.entityList[migHierarchy.count];
                curEntity.entity.entityId            = instance.GetInstanceId().id;
                curEntity.entity.entityGroupId       = DCGM_FE_GPU_I;
                curEntity.parent.entityId            = gpu.gpuId;
                curEntity.parent.entityGroupId       = DCGM_FE_GPU;
                curEntity.info.nvmlGpuIndex          = gpu.safeNvmlHandle.nvmlIndex;
                curEntity.info.nvmlMigProfileId      = instance.GetProfileInfo().id;
                curEntity.info.nvmlProfileSlices     = instance.GetProfileInfo().sliceCount;
                curEntity.info.nvmlInstanceId        = instance.GetNvmlInstanceId().id;
                curEntity.info.nvmlComputeInstanceId = -1;
                SafeCopyTo<std::extent_v<decltype(curEntity.info.gpuUuid)>, std::extent_v<decltype(gpu.uuid)>>(
                    curEntity.info.gpuUuid, gpu.uuid);
            }

            ++migHierarchy.count;

            for (unsigned int ciIndex = 0; ciIndex < instance.GetComputeInstanceCount(); ciIndex++)
            {
                dcgmcm_gpu_compute_instance_t ci {};
                instance.GetComputeInstance(ciIndex, ci);

                if (migHierarchy.count >= DCGM_MAX_HIERARCHY_INFO)
                {
                    return DCGM_ST_INSUFFICIENT_SIZE;
                }

                auto &curEntity                      = migHierarchy.entityList[migHierarchy.count];
                curEntity.entity.entityId            = ci.dcgmComputeInstanceId.id;
                curEntity.entity.entityGroupId       = DCGM_FE_GPU_CI;
                curEntity.parent.entityId            = instance.GetInstanceId().id;
                curEntity.parent.entityGroupId       = DCGM_FE_GPU_I;
                curEntity.info.nvmlGpuIndex          = gpu.safeNvmlHandle.nvmlIndex;
                curEntity.info.nvmlMigProfileId      = ci.profile.id;
                curEntity.info.nvmlProfileSlices     = ci.profile.sliceCount;
                curEntity.info.nvmlInstanceId        = instance.GetNvmlInstanceId().id;
                curEntity.info.nvmlComputeInstanceId = ci.nvmlComputeInstanceId.id;
                SafeCopyTo<std::extent_v<decltype(curEntity.info.gpuUuid)>, std::extent_v<decltype(gpu.uuid)>>(
                    curEntity.info.gpuUuid, gpu.uuid);

                ++migHierarchy.count;
            }
        }
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmCacheManager::GetMigIndicesForEntity(dcgmGroupEntityPair_t const &entityPair,
                                                      unsigned int *gpuId,
                                                      DcgmNs::Mig::GpuInstanceId *instanceId,
                                                      DcgmNs::Mig::ComputeInstanceId *computeInstanceId) const
{
    std::vector<std::tuple<size_t, unsigned int, unsigned int>> failedRecords;
    failedRecords.reserve(DCGM_MAX_NUM_DEVICES * DCGM_MAX_COMPUTE_INSTANCES_PER_GPU);
    DcgmNs::Defer defer([&failedRecords]() {
        for (auto const &[index, gpuId, instanceId] : failedRecords)
        {
            log_error("Unable to get ComputeInstance {} for GpuId: {}, GpuInstance: {}", index, gpuId, instanceId);
        }
    });
    DcgmLockGuard dlg(m_mutex);

    for (auto const &gpu : m_gpus)
    {
        for (auto const &instance : gpu.instances)
        {
            if (entityPair.entityGroupId == DCGM_FE_GPU_I && instance.GetInstanceId().id == entityPair.entityId)
            {
                if (gpuId == nullptr || instanceId == nullptr)
                {
                    return DCGM_ST_BADPARAM;
                }
                *gpuId      = gpu.gpuId;
                *instanceId = DcgmNs::Mig::GpuInstanceId { instance.GetInstanceId().id };

                return DCGM_ST_OK;
            }
            else if (entityPair.entityGroupId == DCGM_FE_GPU_CI)
            {
                auto ciCount = instance.GetComputeInstanceCount();
                for (size_t i = 0; i < ciCount; ++i)
                {
                    dcgmcm_gpu_compute_instance_t ci {};
                    if (auto result = instance.GetComputeInstance(i, ci); result != DCGM_ST_OK)
                    {
                        failedRecords.push_back({ i, gpu.gpuId, instance.GetNvmlInstanceId().id });
                        continue;
                    }
                    else
                    {
                        if (ci.dcgmComputeInstanceId.id == entityPair.entityId)
                        {
                            if (gpuId == nullptr || instanceId == nullptr || computeInstanceId == nullptr)
                            {
                                return DCGM_ST_BADPARAM;
                            }
                            *gpuId             = gpu.gpuId;
                            *instanceId        = DcgmNs::Mig::GpuInstanceId { instance.GetInstanceId().id };
                            *computeInstanceId = DcgmNs::Mig::ComputeInstanceId { ci.dcgmComputeInstanceId.id };

                            return DCGM_ST_OK;
                        }
                    }
                }
            }
        }
    }

    return DCGM_ST_NO_DATA;
}

SafeNvmlHandle DcgmCacheManager::GetComputeInstanceNvmlDevice(unsigned int gpuId,
                                                              dcgm_field_entity_group_t entityGroupId,
                                                              unsigned int entityId)
{
    if (gpuId >= m_numGpus)
    {
        DCGM_LOG_ERROR << "Cannot retrieve NVML device for a compute instance on GPU " << gpuId
                       << " when there are only " << m_numGpus << " GPUs.";
        return SafeNvmlHandle { nullptr, 0, 0 };
    }

    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;

    if (entityGroupId == DCGM_FE_GPU_I)
    {
        // Allow any compute instance to be used
        gpuInstanceId     = entityId;
        computeInstanceId = DCGM_MAX_COMPUTE_INSTANCES;
    }
    else
    {
        DcgmNs::Mig::GpuInstanceId gpuIId {};
        dcgmReturn_t ret
            = m_migManager.GetInstanceIdFromComputeInstanceId(DcgmNs::Mig::ComputeInstanceId { entityId }, gpuIId);
        if (ret != DCGM_ST_OK)
        {
            DCGM_LOG_DEBUG << "Cannot find a GPU instance associated with DCGM compute instance id " << entityId;
            return SafeNvmlHandle { nullptr, 0, 0 };
        }
        gpuInstanceId     = gpuIId.id;
        computeInstanceId = entityId;
    }

    for (size_t i = 0; i < m_gpus[gpuId].instances.size(); i++)
    {
        if (m_gpus[gpuId].instances[i].GetInstanceId().id == gpuInstanceId)
        {
            return m_gpus[gpuId].instances[i].GetMigDeviceHandle(computeInstanceId);
        }
    }

    DCGM_LOG_DEBUG << "Cannot find an instance with id " << gpuInstanceId << " on GPU " << gpuId;
    return SafeNvmlHandle { nullptr, 0, 0 };
}

nvmlDevice_t DcgmCacheManager::GetNvmlDeviceFromEntityId(dcgm_field_eid_t entityId) const
{
    DcgmLockGuard dlg(m_mutex);
    if (entityId >= m_numGpus)
    {
        return (nvmlDevice_t)0;
    }
    return m_gpus[entityId].safeNvmlHandle.nvmlDevice;
}

std::vector<dcgmGroupEntityPair_t> DcgmCacheManager::FilterActiveEntities(
    std::vector<dcgmGroupEntityPair_t> const &entities) const
{
    std::vector<dcgmGroupEntityPair_t> activeEntities;
    activeEntities.reserve(entities.size());
    DcgmLockGuard guard(m_mutex);

    for (auto const &entity : entities)
    {
        if (entity.entityGroupId == DCGM_FE_GPU)
        {
            if (entity.entityId >= m_numGpus)
            {
                log_debug("Skipping entity {} because it is not a valid GPU ID", entity.entityId);
                continue;
            }
            if (m_gpus[entity.entityId].status == DcgmEntityStatusOk
                || m_gpus[entity.entityId].status == DcgmEntityStatusFake)
            {
                activeEntities.push_back(entity);
            }
        }
        else if (entity.entityGroupId == DCGM_FE_GPU_I)
        {
            unsigned int gpuId;
            if (auto ret = m_migManager.GetGpuIdFromInstanceId(DcgmNs::Mig::GpuInstanceId { entity.entityId }, gpuId);
                ret != DCGM_ST_OK)
            {
                log_debug("Skipping entity {} because it is not a valid GPU instance ID, ret {}", entity.entityId, ret);
                continue;
            }
            if (gpuId >= m_numGpus)
            {
                log_debug("Skipping entity {} because it is not a valid GPU ID", gpuId);
                continue;
            }
            if (m_gpus[gpuId].status == DcgmEntityStatusOk || m_gpus[gpuId].status == DcgmEntityStatusFake)
            {
                activeEntities.push_back(entity);
            }
        }
        else if (entity.entityGroupId == DCGM_FE_GPU_CI)
        {
            unsigned int gpuId;
            if (auto ret
                = m_migManager.GetGpuIdFromComputeInstanceId(DcgmNs::Mig::ComputeInstanceId { entity.entityId }, gpuId);
                ret != DCGM_ST_OK)
            {
                log_debug("Skipping entity {} because it is not a valid GPU compute instance ID, ret {}",
                          entity.entityId,
                          ret);
                continue;
            }
            if (gpuId >= m_numGpus)
            {
                log_debug("Skipping entity {} because it is not a valid GPU ID", gpuId);
                continue;
            }
            if (m_gpus[gpuId].status == DcgmEntityStatusOk || m_gpus[gpuId].status == DcgmEntityStatusFake)
            {
                activeEntities.push_back(entity);
            }
        }
        else
        {
            activeEntities.push_back(entity);
        }
    }
    return activeEntities;
}

#ifdef INJECTION_LIBRARY_AVAILABLE
dcgmReturn_t DcgmCacheManager::InjectNvmlGpu(dcgm_field_eid_t gpuId,
                                             const char *key,
                                             const injectNvmlVal_t *extraKeys,
                                             unsigned int extraKeyCount,
                                             const injectNvmlRet_t &injectNvmlRet)
{
    nvmlDevice_t nvmlDevice = GetNvmlDeviceFromEntityId(gpuId);
    return m_nvmlInjectionManager.InjectGpu(nvmlDevice, key, extraKeys, extraKeyCount, injectNvmlRet);
}

dcgmReturn_t DcgmCacheManager::InjectNvmlGpuForFollowingCalls(dcgm_field_eid_t gpuId,
                                                              const char *key,
                                                              const injectNvmlVal_t *extraKeys,
                                                              unsigned int extraKeyCount,
                                                              const injectNvmlRet_t *injectNvmlRets,
                                                              unsigned int retCount)
{
    nvmlDevice_t nvmlDevice = GetNvmlDeviceFromEntityId(gpuId);
    return m_nvmlInjectionManager.InjectGpuForFollowingCalls(
        nvmlDevice, key, extraKeys, extraKeyCount, injectNvmlRets, retCount);
}

dcgmReturn_t DcgmCacheManager::InjectedNvmlGpuReset(dcgm_field_eid_t gpuId)
{
    nvmlDevice_t nvmlDevice = GetNvmlDeviceFromEntityId(gpuId);
    return m_nvmlInjectionManager.InjectedGpuReset(nvmlDevice);
}

dcgmReturn_t DcgmCacheManager::GetNvmlInjectFuncCallCount(injectNvmlFuncCallCounts_t *funcCallCounts)
{
    return m_nvmlInjectionManager.GetFuncCallCount(funcCallCounts);
}

dcgmReturn_t DcgmCacheManager::RemoveNvmlInjectedGpu(char const *uuid)
{
    return m_nvmlInjectionManager.RemoveGpu(uuid);
}

dcgmReturn_t DcgmCacheManager::RestoreNvmlInjectedGpu(char const *uuid)
{
    return m_nvmlInjectionManager.RestoreGpu(uuid);
}

dcgmReturn_t DcgmCacheManager::ResetNvmlInjectFuncCallCount()
{
    return m_nvmlInjectionManager.ResetFuncCallCount();
}
#endif

dcgmReturn_t DcgmCacheManager::InjectNvmlFieldValue(dcgm_field_eid_t gpuId,
                                                    const dcgmFieldValue_v1 &value,
                                                    dcgm_field_meta_p fieldMeta)
{
    nvmlDevice_t nvmlDevice = GetNvmlDeviceFromEntityId(gpuId);
    return m_nvmlInjectionManager.InjectFieldValue(nvmlDevice, value, fieldMeta);
}

dcgmReturn_t DcgmCacheManager::GetCudaVersion(int &cudaVersion)
{
    nvmlReturn_t nvmlReturn = m_nvmlDriver->NvmlSystemGetCudaDriverVersion_v2(&cudaVersion);
    if (nvmlReturn != NVML_SUCCESS)
    {
        log_error("Failed to get CUDA driver version: {}", m_nvmlDriver->NvmlErrorString(nvmlReturn));
        return DCGM_ST_NVML_ERROR;
    }

    log_debug("CUDA driver version: {}", cudaVersion);
    return DCGM_ST_OK;
}

/*****************************************************************************/
/*****************************************************************************/
/* DcgmCacheManagerEventThread methods */
/*****************************************************************************/
/*****************************************************************************/
DcgmCacheManagerEventThread::DcgmCacheManagerEventThread(DcgmCacheManager *cacheManager)
    : DcgmThread("cache_mgr_event")
{
    m_cacheManager = cacheManager;
}

/*****************************************************************************/
DcgmCacheManagerEventThread::~DcgmCacheManagerEventThread(void)
{}

/*****************************************************************************/
void DcgmCacheManagerEventThread::run(void)
{
    log_info("DcgmCacheManagerEventThread started");

    pid_t const pid = getpid();

    if (m_monitor && !ShouldStop())
    {
        m_monitor->AddMonitoredTask(pid, m_tid);
    }

    while (!ShouldStop())
    {
        m_cacheManager->EventThreadMain(this);
    }

    if (m_monitor)
    {
        m_monitor->RemoveMonitoredTask(pid, m_tid);
    }

    log_info("DcgmCacheManagerEventThread ended");
}

void DcgmCacheManager::UnlockAndAppendEntityString(std::unique_ptr<DcgmLockGuard> guard,
                                                   dcgmcm_update_thread_t &threadCtx,
                                                   std::string const value /*intentional copy*/,
                                                   timelib64_t timestamp,
                                                   timelib64_t oldestKeepTimestamp)
{
    guard.reset(nullptr);
    AppendEntityString(threadCtx, value.c_str(), timestamp, oldestKeepTimestamp);
}

std::vector<dcgmcm_gpu_handle_t> DcgmCacheManager::GetActiveGpuHandles()
{
    std::vector<dcgmcm_gpu_handle_t> activeGpuHandles;
    activeGpuHandles.reserve(DCGM_MAX_NUM_DEVICES);
    DcgmLockGuard dlg(m_mutex);
    for (auto &gpu : m_gpus | std::views::take(m_numGpus))
    {
        if (gpu.status == DcgmEntityStatusOk)
        {
            activeGpuHandles.push_back({ gpu.gpuId, gpu.safeNvmlHandle });
        }
    }
    return activeGpuHandles;
}

DcgmResult<SafeNvmlHandle> DcgmCacheManager::GetSafeNvmlHandle(unsigned int gpuId)
{
    DcgmLockGuard lg(m_mutex);
    if (gpuId >= m_numGpus)
    {
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    if (m_gpus[gpuId].status == DcgmEntityStatusDetached)
    {
        return std::unexpected(DCGM_ST_GPU_IS_LOST);
    }
    return m_gpus[gpuId].safeNvmlHandle;
}
