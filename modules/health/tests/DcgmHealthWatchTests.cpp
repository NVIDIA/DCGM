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

#include <DcgmErrorThresholds.hpp>
#include <DcgmHealthResponse.h>
#include <DcgmHealthWatch.h>
#include <DcgmImexManager.h>
#include <DcgmStringHelpers.h>
#include <MockFileHandle.h>
#include <UniquePtrUtil.h>
#include <algorithm>
#include <array>
#include <catch2/catch_all.hpp>
#include <cstring>
#include <dcgm_core_communication.h>
#include <dcgm_core_structs.h>
#include <dcgm_structs.h>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

const char *EntityToString(dcgm_field_entity_group_t entityGroupId);

namespace ErrorThresholds = DcgmNs::ErrorThresholds;

/**
 * Mock cache context for simulating DcgmCacheManager responses
 */
struct MockGetLatestSampleContext
{
    std::unordered_map<unsigned short, dcgmReturn_t> fieldReturnCodes; //!< Configured return codes per field ID
    std::unordered_map<unsigned short, dcgmcm_sample_t> fieldSamples;  //!< Configured sample data per field ID
    std::string managedString;                                         //!< Managed string to ensure char* validity
    std::vector<unsigned int> gpuIds;                                  //!< GPU IDs to return from GetGpuIds
    bool hasNvLinks              = false;                              //!< Whether GPUs report having NVLinks
    unsigned int groupId         = 1;                                  //!< Group ID for GetGroupEntities mock
    DcgmEntityStatus_t gpuStatus = DcgmEntityStatusOk;                 //!< GPU status to return from GetGpuStatus
    //! Return codes for one entity's field, used before fieldReturnCodes
    std::map<std::pair<dcgm_field_eid_t, unsigned short>, dcgmReturn_t> entityFieldReturnCodes;

    /**
     * Configures a field to return specific data when queried via GetLatestSample.
     *
     * @param fieldId Field identifier to configure
     * @param retCode Return code for the field query (e.g., DCGM_ST_OK, DCGM_ST_NOT_WATCHED)
     * @param sample Sample data to return if retCode is DCGM_ST_OK
     */
    void SetFieldSample(unsigned short fieldId, dcgmReturn_t retCode, dcgmcm_sample_t sample = {})
    {
        fieldReturnCodes[fieldId] = retCode;
        if (retCode == DCGM_ST_OK)
        {
            fieldSamples[fieldId] = sample;
        }
    }

    /**
     * Configures one entity's field to return a specific code, overriding SetFieldSample for that entity.
     *
     * @param entityId Entity whose queries use this code
     * @param fieldId Field identifier to configure
     * @param retCode Return code for that entity's field query
     */
    void SetEntityFieldReturnCode(dcgm_field_eid_t entityId, unsigned short fieldId, dcgmReturn_t retCode)
    {
        entityFieldReturnCodes[{ entityId, fieldId }] = retCode;
    }

    /**
     * Adds a string to the managed strings vector.
     *
     * @param str String to add
     */
    void AddManagedString(std::string_view str)
    {
        managedString = std::string(str);
    }

    /**
     * Returns the managed string.
     *
     * @return View of the managed string
     */
    std::string_view ManagedString() const
    {
        return managedString;
    }

    /**
     * Configures the mock to report GPUs with or without NVLinks.
     *
     * @param numGpus Number of GPUs to simulate
     * @param withNvLinks If true, GPU 0 link 0 reports Up; otherwise all NotSupported
     */
    void SetupGpuNvLinks(unsigned int numGpus, bool withNvLinks)
    {
        gpuIds.clear();
        for (unsigned int i = 0; i < numGpus; i++)
        {
            gpuIds.push_back(i);
        }
        hasNvLinks = withNvLinks;
    }

    /**
     * Builds an entity list from the configured GPU IDs (for passing to MonitorGlobalHealthChecks).
     */
    std::vector<dcgmGroupEntityPair_t> GetEntities() const
    {
        std::vector<dcgmGroupEntityPair_t> entities;
        for (auto id : gpuIds)
        {
            entities.push_back({ DCGM_FE_GPU, id });
        }
        return entities;
    }
};

/**
 * Mock postfunc callback - returns configured response
 *
 * @param header Command header containing request details
 * @param poster Pointer to MockGetLatestSampleContext with configured responses
 * @return DCGM_ST_OK on success, DCGM_ST_BADPARAM if header is null
 */
static dcgmReturn_t MockCoreCallbackGetLatestSample(dcgm_module_command_header_t *header, void *poster)
{
    if (!header)
    {
        return DCGM_ST_BADPARAM;
    }

    auto *context = static_cast<MockGetLatestSampleContext *>(poster);

    // Handle GetLatestSample requests
    if (header->subCommand == DcgmCoreReqIdCMGetLatestSample)
    {
        auto *gls              = reinterpret_cast<dcgmCoreGetLatestSample_t *>(header);
        unsigned short fieldId = gls->request.fieldId;

        // Check if we have a configured response for this field
        if (context)
        {
            auto entityRetIt = context->entityFieldReturnCodes.find({ gls->request.entityId, fieldId });
            if (entityRetIt != context->entityFieldReturnCodes.end())
            {
                gls->response.ret = entityRetIt->second;
                return DCGM_ST_OK;
            }

            auto retIt = context->fieldReturnCodes.find(fieldId);
            if (retIt != context->fieldReturnCodes.end())
            {
                gls->response.ret = retIt->second;

                // If returning OK, populate the sample
                if (retIt->second == DCGM_ST_OK && gls->request.populateSamples)
                {
                    auto sampleIt = context->fieldSamples.find(fieldId);
                    if (sampleIt != context->fieldSamples.end())
                    {
                        gls->response.sample = sampleIt->second;
                    }
                }
                return DCGM_ST_OK;
            }
        }

        if (fieldId == DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY)
        {
            gls->response.ret = DCGM_ST_OK;
            if (gls->request.populateSamples)
            {
                gls->response.sample.val.i64 = (9 << 16) | 0;
            }
            return DCGM_ST_OK;
        }

        // Default: return NOT_WATCHED for unconfigured fields
        gls->response.ret = DCGM_ST_NOT_WATCHED;
        return DCGM_ST_OK;
    }

    // Handle GetGpuIds requests
    if (header->subCommand == DcgmCoreReqIdCMGetGpuIds)
    {
        auto *cgg = reinterpret_cast<dcgmCoreGetGpuList_t *>(header);
        if (context)
        {
            cgg->response.ret      = DCGM_ST_OK;
            cgg->response.gpuCount = context->gpuIds.size();
            for (size_t i = 0; i < context->gpuIds.size() && i < DCGM_MAX_NUM_DEVICES; i++)
            {
                cgg->response.gpuIds[i] = context->gpuIds[i];
            }
        }
        else
        {
            cgg->response.ret      = DCGM_ST_OK;
            cgg->response.gpuCount = 0;
        }
        return DCGM_ST_OK;
    }

    // Handle GetGpuStatus requests
    if (header->subCommand == DcgmCoreReqIdGetGpuStatus)
    {
        auto *ggs   = reinterpret_cast<dcgmCoreGetGpuStatus_t *>(header);
        ggs->status = context ? context->gpuStatus : DcgmEntityStatusOk;
        return DCGM_ST_OK;
    }

    // Handle GetEntityNvLinkLinkStatus requests
    if (header->subCommand == DcgmCoreReqIdCMGetEntityNvLinkLinkStatus)
    {
        auto *nls         = reinterpret_cast<dcgmCoreGetEntityNvLinkLinkStatus_t *>(header);
        nls->response.ret = DCGM_ST_OK;
        for (auto &ls : nls->response.linkStates)
        {
            ls = DcgmNvLinkLinkStateNotSupported;
        }
        if (context && context->hasNvLinks && nls->request.entityId == 0)
        {
            nls->response.linkStates[0] = DcgmNvLinkLinkStateUp;
        }
        return DCGM_ST_OK;
    }

    // Handle GetAllGpuInfo requests. Default to the explicit "unknown" architecture
    // sentinel so tests that configure compute capability can exercise that fallback.
    if (header->subCommand == DcgmCoreReqIdCMGetAllGpuInfo)
    {
        auto *qgi               = reinterpret_cast<dcgmCoreQueryGpuInfo_t *>(header);
        qgi->response.ret       = DCGM_ST_OK;
        qgi->response.infoCount = 0;

        if (context)
        {
            for (auto const gpuId : context->gpuIds)
            {
                if (qgi->response.infoCount >= DCGM_MAX_NUM_DEVICES)
                {
                    break;
                }

                qgi->response.info[qgi->response.infoCount]       = {};
                qgi->response.info[qgi->response.infoCount].gpuId = gpuId;
                qgi->response.info[qgi->response.infoCount].arch  = DCGM_CHIP_ARCH_UNKNOWN;
                qgi->response.infoCount++;
            }
        }

        if (qgi->response.infoCount == 0)
        {
            qgi->response.infoCount     = 1;
            qgi->response.info[0]       = {};
            qgi->response.info[0].gpuId = 0;
            qgi->response.info[0].arch  = DCGM_CHIP_ARCH_UNKNOWN;
        }

        return DCGM_ST_OK;
    }

    // Handle GetGroupEntities requests
    if (header->subCommand == DcgmCoreReqIdGMGetGroupEntities)
    {
        auto *gge         = reinterpret_cast<dcgmCoreGetGroupEntities_t *>(header);
        gge->response.ret = DCGM_ST_OK;
        if (context)
        {
            unsigned int count = 0;
            for (size_t i = 0; i < context->gpuIds.size() && i < DCGM_GROUP_MAX_ENTITIES_V2; i++)
            {
                gge->response.entityPairs[i].entityGroupId = DCGM_FE_GPU;
                gge->response.entityPairs[i].entityId      = context->gpuIds[i];
                count++;
            }
            gge->response.entityPairsCount = count;
        }
        else
        {
            gge->response.entityPairsCount = 0;
        }
        return DCGM_ST_OK;
    }

    // Handle GetSamples requests — return NO_DATA for unconfigured fields
    if (header->subCommand == DcgmCoreReqIdCMGetSamples)
    {
        auto *gs                = reinterpret_cast<dcgmCoreGetSamples_t *>(header);
        gs->response.ret        = DCGM_ST_NO_DATA;
        gs->response.numSamples = 0;
        return DCGM_ST_OK;
    }

    // Other requests: return OK
    return DCGM_ST_OK;
}

/**
 * Mock context for GetSamples responses.
 */
struct MockGetSamplesContext
{
    struct Key
    {
        unsigned short fieldId;
        dcgmOrder_t order;

        bool operator<(Key const &other) const
        {
            if (fieldId != other.fieldId)
            {
                return fieldId < other.fieldId;
            }
            return order < other.order;
        }
    };

    std::map<Key, dcgmReturn_t> returnCodes;     //!< Configured return codes per field+order
    std::map<Key, dcgmcm_sample_t> sampleValues; //!< Configured sample data per field+order

    /**
     * Configures one ordered GetSamples response.
     */
    void SetGetSamplesResult(unsigned short fieldId,
                             dcgmOrder_t order,
                             dcgmReturn_t retCode,
                             dcgmcm_sample_t sample = {})
    {
        Key key { fieldId, order };
        returnCodes[key] = retCode;
        if (retCode == DCGM_ST_OK)
        {
            sampleValues[key] = sample;
        }
    }

    /**
     * Convenience helper to configure ascending and descending GetSamples responses.
     */
    void SetGetSamplesResults(unsigned short fieldId,
                              dcgmReturn_t retCode,
                              dcgmcm_sample_t ascending  = {},
                              dcgmcm_sample_t descending = {})
    {
        SetGetSamplesResult(fieldId, DCGM_ORDER_ASCENDING, retCode, ascending);
        SetGetSamplesResult(fieldId, DCGM_ORDER_DESCENDING, retCode, descending);
    }
};

/**
 * Queue-based mock context for GetSamples. Enqueued responses are consumed in FIFO order per
 * (fieldId, order) key, allowing the same field+order to return different values on successive calls.
 */
struct MockGetSamplesQueueContext
{
    struct Key
    {
        unsigned short fieldId;
        dcgmOrder_t order;

        bool operator<(Key const &other) const
        {
            if (fieldId != other.fieldId)
            {
                return fieldId < other.fieldId;
            }
            return order < other.order;
        }
    };

    struct Response
    {
        dcgmReturn_t retCode;
        dcgmcm_sample_t sample;
    };

    std::map<Key, std::queue<Response>> queues;

    /**
     * Enqueues a GetSamples response for the given field and order.
     * Responses are returned in the order they were enqueued.
     */
    void Enqueue(unsigned short fieldId, dcgmOrder_t order, dcgmReturn_t retCode, dcgmcm_sample_t sample = {})
    {
        queues[Key { fieldId, order }].push(Response { retCode, sample });
    }
};

/**
 * Mock postfunc callback for queue-based GetSamples responses.
 */
static dcgmReturn_t MockCoreCallbackGetSamplesQueue(dcgm_module_command_header_t *header, void *poster)
{
    if (!header)
    {
        return DCGM_ST_BADPARAM;
    }

    if (header->subCommand != DcgmCoreReqIdCMGetSamples)
    {
        return DCGM_ST_OK;
    }

    auto *context = static_cast<MockGetSamplesQueueContext *>(poster);
    auto *gs      = reinterpret_cast<dcgmCoreGetSamples_t *>(header);

    if (!context)
    {
        gs->response.ret        = DCGM_ST_NOT_WATCHED;
        gs->response.numSamples = 0;
        return DCGM_ST_OK;
    }

    MockGetSamplesQueueContext::Key key { gs->request.fieldId, gs->request.order };
    auto queueIt = context->queues.find(key);
    if (queueIt == context->queues.end() || queueIt->second.empty())
    {
        gs->response.ret        = DCGM_ST_NOT_WATCHED;
        gs->response.numSamples = 0;
        return DCGM_ST_OK;
    }

    auto &resp       = queueIt->second.front();
    gs->response.ret = resp.retCode;
    if (resp.retCode == DCGM_ST_OK && gs->response.samples != nullptr && gs->request.maxSamples > 0)
    {
        gs->response.samples[0] = resp.sample;
        gs->response.numSamples = 1;
    }
    else
    {
        gs->response.numSamples = 0;
    }
    queueIt->second.pop();

    return DCGM_ST_OK;
}

/**
 * Mock postfunc callback for GetSamples.
 */
static dcgmReturn_t MockCoreCallbackGetSamples(dcgm_module_command_header_t *header, void *poster)
{
    if (!header)
    {
        return DCGM_ST_BADPARAM;
    }

    if (header->subCommand != DcgmCoreReqIdCMGetSamples)
    {
        return DCGM_ST_OK;
    }

    auto *context = static_cast<MockGetSamplesContext *>(poster);
    auto *gs      = reinterpret_cast<dcgmCoreGetSamples_t *>(header);

    if (!context)
    {
        gs->response.ret        = DCGM_ST_NOT_WATCHED;
        gs->response.numSamples = 0;
        return DCGM_ST_OK;
    }

    MockGetSamplesContext::Key key { gs->request.fieldId, gs->request.order };
    auto retIt = context->returnCodes.find(key);
    if (retIt == context->returnCodes.end())
    {
        gs->response.ret        = DCGM_ST_NOT_WATCHED;
        gs->response.numSamples = 0;
        return DCGM_ST_OK;
    }

    gs->response.ret = retIt->second;
    if (retIt->second != DCGM_ST_OK)
    {
        gs->response.numSamples = 0;
        return DCGM_ST_OK;
    }

    auto sampleIt = context->sampleValues.find(key);
    if (sampleIt != context->sampleValues.end() && gs->response.samples != nullptr && gs->request.maxSamples > 0)
    {
        gs->response.samples[0] = sampleIt->second;
        gs->response.numSamples = 1;
    }
    else
    {
        gs->response.numSamples = 0;
    }

    return DCGM_ST_OK;
}

struct DcgmHealthWatchCorePoster
{
    MockGetSamplesContext *mockGetSamples {};
    MockGetLatestSampleContext *mockLatestSample {};
    bool getAllGpuInfoEnabled = false;
    dcgmcm_gpu_info_cached_t singleGpuInfo {};
};

struct RecordedFieldWatch
{
    dcgm_field_entity_group_t entityGroupId {};
    dcgm_field_eid_t entityId {};
    unsigned short fieldId {};
    timelib64_t monitorFreqUsec {};
    double maxSampleAge {};
    dcgm_connection_id_t connectionId {};
};

struct RecordingWatchContext
{
    std::vector<RecordedFieldWatch> fieldWatches;
    std::vector<dcgmGroupEntityPair_t> groupEntities;
    //! Return codes for one entity group's field watches, used before addFieldWatchRet
    std::map<dcgm_field_entity_group_t, dcgmReturn_t> addFieldWatchRetByEntityGroup;
    dcgmReturn_t addFieldWatchRet     = DCGM_ST_OK;
    dcgmReturn_t getGroupEntitiesRet  = DCGM_ST_OK;
    dcgmReturn_t updateAllFieldsRet   = DCGM_ST_OK;
    unsigned int updateAllFieldsCalls = 0;
};

static bool ContainsRecordedWatch(RecordingWatchContext const &context,
                                  dcgm_field_entity_group_t entityGroupId,
                                  dcgm_field_eid_t entityId,
                                  unsigned short fieldId)
{
    for (auto const &watch : context.fieldWatches)
    {
        if (watch.entityGroupId == entityGroupId && watch.entityId == entityId && watch.fieldId == fieldId)
        {
            return true;
        }
    }

    return false;
}

static dcgmReturn_t RecordingWatchCoreCallback(dcgm_module_command_header_t *header, void *poster)
{
    if (!header || !poster)
    {
        return DCGM_ST_BADPARAM;
    }

    auto *context = static_cast<RecordingWatchContext *>(poster);

    switch (header->subCommand)
    {
        case DcgmCoreReqIdCMAddFieldWatch:
        {
            auto *afw = reinterpret_cast<dcgmCoreAddFieldWatch_v2 *>(header);
            context->fieldWatches.push_back(RecordedFieldWatch { afw->request.entityGroupId,
                                                                 afw->request.entityId,
                                                                 afw->request.fieldId,
                                                                 afw->request.monitorFreqUsec,
                                                                 afw->request.maxSampleAge,
                                                                 afw->request.connectionId });
            auto const retIt = context->addFieldWatchRetByEntityGroup.find(afw->request.entityGroupId);
            afw->ret
                = retIt != context->addFieldWatchRetByEntityGroup.end() ? retIt->second : context->addFieldWatchRet;
            return DCGM_ST_OK;
        }
        case DcgmCoreReqIdGMGetGroupEntities:
        {
            auto *gge                      = reinterpret_cast<dcgmCoreGetGroupEntities_t *>(header);
            gge->response.ret              = context->getGroupEntitiesRet;
            gge->response.entityPairsCount = 0;

            for (auto const &entity : context->groupEntities)
            {
                if (gge->response.entityPairsCount >= DCGM_GROUP_MAX_ENTITIES_V2)
                {
                    break;
                }

                gge->response.entityPairs[gge->response.entityPairsCount] = entity;
                gge->response.entityPairsCount++;
            }
            return DCGM_ST_OK;
        }
        case DcgmCoreReqIdCMUpdateAllFields:
        {
            auto *update = reinterpret_cast<dcgmCoreGetGpuCount_t *>(header);
            context->updateAllFieldsCalls++;
            update->response.ret = context->updateAllFieldsRet;
            return DCGM_ST_OK;
        }
        default:
            return DCGM_ST_OK;
    }
}

static dcgmReturn_t MockCoreCallbackSamplesLatestGpuInfo(dcgm_module_command_header_t *header, void *poster)
{
    if (!header)
    {
        return DCGM_ST_BADPARAM;
    }

    auto *ctx = static_cast<DcgmHealthWatchCorePoster *>(poster);
    if (!ctx)
    {
        return DCGM_ST_BADPARAM;
    }

    switch (header->subCommand)
    {
        case DcgmCoreReqIdCMGetSamples:
            return MockCoreCallbackGetSamples(header, ctx->mockGetSamples);
        case DcgmCoreReqIdCMGetLatestSample:
            return MockCoreCallbackGetLatestSample(header, ctx->mockLatestSample);
        case DcgmCoreReqIdCMGetAllGpuInfo:
        {
            auto *qgi = reinterpret_cast<dcgmCoreQueryGpuInfo_t *>(header);
            if (!ctx->getAllGpuInfoEnabled)
            {
                qgi->response.ret           = DCGM_ST_OK;
                qgi->response.infoCount     = 1;
                qgi->response.info[0]       = {};
                qgi->response.info[0].gpuId = 0;
                qgi->response.info[0].arch  = DCGM_CHIP_ARCH_UNKNOWN;
                return DCGM_ST_OK;
            }
            qgi->response.ret       = DCGM_ST_OK;
            qgi->response.infoCount = 1;
            qgi->response.info[0]   = ctx->singleGpuInfo;
            return DCGM_ST_OK;
        }
        default:
            return DCGM_ST_OK;
    }
}

struct CcUnavailableTestCase
{
    std::string_view name;
    dcgmReturn_t computeCapabilityRet;
};

static constexpr std::array ccUnavailableTestCases = {
    CcUnavailableTestCase { .name = "compute capability NOT_WATCHED", .computeCapabilityRet = DCGM_ST_NOT_WATCHED },
    CcUnavailableTestCase { .name = "compute capability NO_DATA", .computeCapabilityRet = DCGM_ST_NO_DATA },
};

// Test helper class that has friend access to DcgmHealthWatch
class DcgmHealthWatchTestHelper
{
public:
    static void InjectXidForTesting(DcgmHealthWatch &healthWatch, uint64_t xid, dcgm_field_eid_t gpuId)
    {
        DcgmLockGuard dlg(healthWatch.m_mutex);
        healthWatch.m_gpuXidHistory[xid].insert(gpuId);
    }

    static void ClearXidHistoryForTesting(DcgmHealthWatch &healthWatch)
    {
        DcgmLockGuard dlg(healthWatch.m_mutex);
        healthWatch.m_gpuXidHistory.clear();
    }

    static void MonitorDevastatingXids(DcgmHealthWatch &healthWatch,
                                       dcgm_field_entity_group_t entityGroupId,
                                       dcgm_field_eid_t entityId,
                                       DcgmHealthResponse &response)
    {
        healthWatch.MonitorDevastatingXids(entityGroupId, entityId, response);
    }

    static void MonitorSubsystemXids(DcgmHealthWatch &healthWatch,
                                     dcgm_field_entity_group_t entityGroupId,
                                     dcgm_field_eid_t entityId,
                                     dcgmHealthSystems_t system,
                                     DcgmHealthResponse &response)
    {
        healthWatch.MonitorSubsystemXids(entityGroupId, entityId, system, response);
    }

    static void OnFieldValuesUpdate(DcgmHealthWatch &healthWatch, DcgmFvBuffer *fvBuffer)
    {
        healthWatch.OnFieldValuesUpdate(fvBuffer);
    }

    static dcgmReturn_t MonitorGlobalHealthChecks(DcgmHealthWatch &healthWatch,
                                                  dcgmHealthSystems_t healthSystemsMask,
                                                  DcgmHealthResponse &response)
    {
        return healthWatch.MonitorGlobalHealthChecks(healthSystemsMask, response);
    }

    static bool SystemHasNvLinks(DcgmHealthWatch &healthWatch, std::vector<dcgmGroupEntityPair_t> const &entities)
    {
        return healthWatch.SystemHasNvLinks(entities);
    }

    static void SetGroupWatchState(DcgmHealthWatch &healthWatch, unsigned int groupId, dcgmHealthSystems_t systems)
    {
        DcgmLockGuard dlg(healthWatch.m_mutex);
        healthWatch.mGroupWatchState[groupId] = HealthWatchState { systems, 0, 30000000, 600.0 };
    }

    static dcgmReturn_t MonitorWatches(DcgmHealthWatch &healthWatch, unsigned int groupId, DcgmHealthResponse &response)
    {
        return healthWatch.MonitorWatches(groupId, 0, 0, response);
    }

    static dcgmReturn_t MonitorConnectX(DcgmHealthWatch &healthWatch,
                                        dcgm_field_entity_group_t entityGroupId,
                                        dcgm_field_eid_t entityId,
                                        DcgmHealthResponse &response)
    {
        return healthWatch.MonitorConnectX(entityGroupId, entityId, response);
    }

    static dcgmReturn_t MonitorNVLinkErrorFields(DcgmHealthWatch &healthWatch,
                                                 dcgm_field_entity_group_t entityGroupId,
                                                 dcgm_field_eid_t entityId,
                                                 DcgmHealthResponse &response)
    {
        return healthWatch.MonitorNVLinkErrorFields(entityGroupId, entityId, response);
    }

    static dcgmReturn_t MonitorFabricFields(DcgmHealthWatch &healthWatch,
                                            dcgm_field_entity_group_t entityGroupId,
                                            dcgm_field_eid_t entityId,
                                            DcgmHealthResponse &response)
    {
        return healthWatch.MonitorFabricFields(entityGroupId, entityId, 0, 0, response);
    }

    static dcgmReturn_t MonitorNVLink4Fields(DcgmHealthWatch &healthWatch,
                                             dcgm_field_entity_group_t entityGroupId,
                                             dcgm_field_eid_t entityId,
                                             long long startTime,
                                             long long endTime,
                                             DcgmHealthResponse &response)
    {
        return healthWatch.MonitorNVLink4Fields(entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t MonitorNVLink5Fields(DcgmHealthWatch &healthWatch,
                                             dcgm_field_entity_group_t entityGroupId,
                                             dcgm_field_eid_t entityId,
                                             long long startTime,
                                             long long endTime,
                                             DcgmHealthResponse &response)
    {
        return healthWatch.MonitorNVLink5Fields(entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t MonitorMemVolatileDbes(DcgmHealthWatch &healthWatch,
                                               dcgm_field_entity_group_t entityGroupId,
                                               dcgm_field_eid_t entityId,
                                               long long startTime,
                                               long long endTime,
                                               DcgmHealthResponse &response)
    {
        return healthWatch.MonitorMemVolatileDbes(entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t MonitorMemRetiredPending(DcgmHealthWatch &healthWatch,
                                                 dcgm_field_entity_group_t entityGroupId,
                                                 dcgm_field_eid_t entityId,
                                                 long long startTime,
                                                 long long endTime,
                                                 DcgmHealthResponse &response)
    {
        return healthWatch.MonitorMemRetiredPending(entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t MonitorMemRowRemapFailures(DcgmHealthWatch &healthWatch,
                                                   dcgm_field_entity_group_t entityGroupId,
                                                   dcgm_field_eid_t entityId,
                                                   long long startTime,
                                                   long long endTime,
                                                   DcgmHealthResponse &response)
    {
        return healthWatch.MonitorMemRowRemapFailures(entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t MonitorMemRowRemapUncorrectable(DcgmHealthWatch &healthWatch,
                                                        dcgm_field_entity_group_t entityGroupId,
                                                        dcgm_field_eid_t entityId,
                                                        DcgmHealthResponse &response)
    {
        return healthWatch.MonitorMemRowRemapUncorrectable(entityGroupId, entityId, response);
    }

    static int GetComputeCapabilityAmpere()
    {
        return DcgmHealthWatch::computeCapabilityAmpere;
    }

    static dcgmReturn_t MonitorMemUnrepairableFlag(DcgmHealthWatch &healthWatch,
                                                   dcgm_field_entity_group_t entityGroupId,
                                                   dcgm_field_eid_t entityId,
                                                   DcgmHealthResponse &response)
    {
        return healthWatch.MonitorMemUnrepairableFlag(entityGroupId, entityId, response);
    }

    static dcgmReturn_t MonitorMem(DcgmHealthWatch &healthWatch,
                                   dcgm_field_entity_group_t entityGroupId,
                                   dcgm_field_eid_t entityId,
                                   long long startTime,
                                   long long endTime,
                                   DcgmHealthResponse &response)
    {
        return healthWatch.MonitorMem(entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t MonitorGpuRecoveryAction(DcgmHealthWatch &healthWatch,
                                                 dcgm_field_entity_group_t entityGroupId,
                                                 dcgm_field_eid_t entityId,
                                                 DcgmHealthResponse &response)
    {
        return healthWatch.MonitorGpuRecoveryAction(entityGroupId, entityId, response);
    }

    static dcgmReturn_t MonitorMemSbeDbeRetiredPages(DcgmHealthWatch &healthWatch,
                                                     dcgm_field_entity_group_t entityGroupId,
                                                     dcgm_field_eid_t entityId,
                                                     long long startTime,
                                                     long long endTime,
                                                     DcgmHealthResponse &response)
    {
        return healthWatch.MonitorMemSbeDbeRetiredPages(entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t MonitorNvSwitchErrorCounts(DcgmHealthWatch &healthWatch,
                                                   bool fatal,
                                                   dcgm_field_entity_group_t entityGroupId,
                                                   dcgm_field_eid_t entityId,
                                                   long long startTime,
                                                   long long endTime,
                                                   DcgmHealthResponse &response)
    {
        return healthWatch.MonitorNvSwitchErrorCounts(fatal, entityGroupId, entityId, startTime, endTime, response);
    }

    static dcgmReturn_t GetExpectedPcieReplayRate(DcgmHealthWatch &hw,
                                                  dcgm_field_entity_group_t eg,
                                                  dcgm_field_eid_t eid,
                                                  int &rate)
    {
        return hw.GetExpectedPcieReplayRate(eg, eid, rate);
    }

    static dcgmReturn_t MonitorPcie(DcgmHealthWatch &hw,
                                    dcgm_field_entity_group_t eg,
                                    dcgm_field_eid_t eid,
                                    long long s,
                                    long long e,
                                    DcgmHealthResponse &r)
    {
        return hw.MonitorPcie(eg, eid, s, e, r);
    }

    static dcgmReturn_t MonitorThermal(DcgmHealthWatch &hw,
                                       dcgm_field_entity_group_t eg,
                                       dcgm_field_eid_t eid,
                                       long long s,
                                       long long e,
                                       DcgmHealthResponse &r)
    {
        return hw.MonitorThermal(eg, eid, s, e, r);
    }

    static dcgmReturn_t MonitorPower(DcgmHealthWatch &hw,
                                     dcgm_field_entity_group_t eg,
                                     dcgm_field_eid_t eid,
                                     long long s,
                                     long long e,
                                     DcgmHealthResponse &r)
    {
        return hw.MonitorPower(eg, eid, s, e, r);
    }

    static dcgmReturn_t MonitorCpuThermal(DcgmHealthWatch &hw,
                                          dcgm_field_entity_group_t eg,
                                          dcgm_field_eid_t eid,
                                          long long s,
                                          long long e,
                                          DcgmHealthResponse &r)
    {
        return hw.MonitorCpuThermal(eg, eid, s, e, r);
    }

    static dcgmReturn_t MonitorCpuPower(DcgmHealthWatch &hw,
                                        dcgm_field_entity_group_t eg,
                                        dcgm_field_eid_t eid,
                                        DcgmHealthResponse &r)
    {
        return hw.MonitorCpuPower(eg, eid, 0, 0, r);
    }

    static dcgmReturn_t MonitorInforom(DcgmHealthWatch &hw,
                                       dcgm_field_entity_group_t eg,
                                       dcgm_field_eid_t eid,
                                       DcgmHealthResponse &r)
    {
        return hw.MonitorInforom(eg, eid, 0, 0, r);
    }

    static bool IsGpuMigEnabled(DcgmHealthWatch &hw, dcgm_field_eid_t gpuId)
    {
        return hw.IsGpuMigEnabled(gpuId);
    }

    static dcgmReturn_t MonitorNVLinkStatus(DcgmHealthWatch &hw,
                                            dcgm_field_entity_group_t eg,
                                            dcgm_field_eid_t eid,
                                            DcgmHealthResponse &r)
    {
        return hw.MonitorNVLinkStatus(eg, eid, r);
    }

    static dcgmReturn_t MonitorNVLink(DcgmHealthWatch &hw,
                                      dcgm_field_entity_group_t eg,
                                      dcgm_field_eid_t eid,
                                      long long s,
                                      long long e,
                                      DcgmHealthResponse &r)
    {
        return hw.MonitorNVLink(eg, eid, s, e, r);
    }

    static dcgmReturn_t SetCpuThermal(DcgmHealthWatch &hw,
                                      dcgm_field_entity_group_t eg,
                                      dcgm_field_eid_t eid,
                                      bool enable,
                                      DcgmWatcher watcher,
                                      long long updateInterval,
                                      double maxKeepAge)
    {
        return hw.SetCpuThermal(eg, eid, enable, watcher, updateInterval, maxKeepAge);
    }

    static dcgmReturn_t SetCpuPower(DcgmHealthWatch &hw,
                                    dcgm_field_entity_group_t eg,
                                    dcgm_field_eid_t eid,
                                    bool enable,
                                    DcgmWatcher watcher,
                                    long long updateInterval,
                                    double maxKeepAge)
    {
        return hw.SetCpuPower(eg, eid, enable, watcher, updateInterval, maxKeepAge);
    }

    static dcgmReturn_t SetConnectX(DcgmHealthWatch &hw,
                                    dcgm_field_entity_group_t eg,
                                    dcgm_field_eid_t eid,
                                    bool enable,
                                    DcgmWatcher watcher,
                                    long long updateInterval,
                                    double maxKeepAge)
    {
        return hw.SetConnectX(eg, eid, enable, watcher, updateInterval, maxKeepAge);
    }

    static dcgmReturn_t SetNvSwitchWatches(DcgmHealthWatch &hw,
                                           std::vector<unsigned int> &groupSwitchIds,
                                           dcgmHealthSystems_t systems,
                                           DcgmWatcher watcher,
                                           long long updateInterval,
                                           double maxKeepAge)
    {
        return hw.SetNvSwitchWatches(groupSwitchIds, systems, watcher, updateInterval, maxKeepAge);
    }

    static std::string MemFieldToString(DcgmHealthWatch &hw, unsigned short fieldId)
    {
        return hw.MemFieldToString(fieldId);
    }
};

/**
 * Thresholds the DCGM error-threshold YAML file declares.
 *
 * @return Every threshold the file declares.
 */
std::vector<DcgmNs::ErrorThresholds::Threshold> const &GetThresholds()
{
    static std::vector<DcgmNs::ErrorThresholds::Threshold> thresholds;

    if (thresholds.empty())
    {
        auto const filePath
            = std::string(DEFAULT_THRESHOLDS_YAML_DIR) + "/" + std::string(DcgmNs::ErrorThresholds::c_defaultFileName);

        DcgmNs::ErrorThresholds::Loader loader;
        if (loader.Load(filePath) != DCGM_ST_OK)
        {
            FAIL("Failed to load the DCGM error-threshold YAML file " << filePath);
        }
        thresholds = loader.GetAllThresholds();
    }

    return thresholds;
}

/**
 * Value the DCGM error-threshold YAML file declares for a threshold.
 *
 * @param[in] name   Name of the threshold.
 *
 * @return The threshold's value.
 */
double GetThresholdValue(std::string_view name)
{
    auto const &thresholds = GetThresholds();

    auto const it = std::ranges::find(thresholds, name, &DcgmNs::ErrorThresholds::Threshold::name);
    if (it == thresholds.end())
    {
        FAIL("The DCGM error-threshold YAML file declares no " << name << " threshold");
        return 0.0;
    }

    return it->value;
}

// Test fixture class for common setup
class DcgmHealthWatchFixture
{
public:
    MockGetLatestSampleContext mockLatestSample;
    dcgmCoreCallbacks_t callbacks;
    DcgmHealthWatch healthWatch;
    DcgmHealthResponse response;
    dcgmHealthResponse_v5 healthResponse              = {};
    const dcgm_field_eid_t testGpuId                  = 0;
    const dcgm_field_entity_group_t testEntityGroupId = DCGM_FE_GPU;

    DcgmHealthWatchFixture()
        : callbacks(createCallbacks())
        , healthWatch(callbacks, GetThresholds())
    {
        // Clear any previous state and reset response
        DcgmHealthWatchTestHelper::ClearXidHistoryForTesting(healthWatch);
        response = DcgmHealthResponse();
    }

private:
    dcgmCoreCallbacks_t createCallbacks()
    {
        dcgmCoreCallbacks_t cb = {};
        cb.version             = dcgmCoreCallbacks_version;
        cb.postfunc            = MockCoreCallbackGetLatestSample;
        cb.poster              = &mockLatestSample; // Pass context for mock to use
        cb.loggerfunc          = [](void const *) { /* do nothing */ };
        return cb;
    }
};

class DcgmHealthWatchRecordingFixture
{
public:
    RecordingWatchContext recordingContext;
    dcgmCoreCallbacks_t callbacks;
    DcgmHealthWatch healthWatch;

    DcgmHealthWatchRecordingFixture()
        : callbacks(createCallbacks())
        , healthWatch(callbacks, GetThresholds())
    {}

private:
    dcgmCoreCallbacks_t createCallbacks()
    {
        dcgmCoreCallbacks_t cb = {};
        cb.version             = dcgmCoreCallbacks_version;
        cb.postfunc            = RecordingWatchCoreCallback;
        cb.poster              = &recordingContext;
        cb.loggerfunc          = [](void const *) { /* do nothing */ };
        return cb;
    }
};

class DcgmHealthWatchGetSamplesFixture
{
public:
    MockGetSamplesContext mockGetSamples;
    MockGetLatestSampleContext mockLatestSample;
    DcgmHealthWatchCorePoster corePoster;
    dcgmCoreCallbacks_t callbacks;
    DcgmHealthWatch healthWatch;
    DcgmHealthResponse response;
    dcgmHealthResponse_v5 healthResponse              = {};
    const dcgm_field_eid_t testGpuId                  = 0;
    const dcgm_field_entity_group_t testEntityGroupId = DCGM_FE_GPU;

    DcgmHealthWatchGetSamplesFixture()
        : callbacks(createCallbacks())
        , healthWatch(callbacks, GetThresholds())
    {
        DcgmHealthWatchTestHelper::ClearXidHistoryForTesting(healthWatch);
        response = DcgmHealthResponse();
    }

private:
    dcgmCoreCallbacks_t createCallbacks()
    {
        corePoster.mockGetSamples       = &mockGetSamples;
        corePoster.mockLatestSample     = &mockLatestSample;
        corePoster.getAllGpuInfoEnabled = false;
        dcgmCoreCallbacks_t cb          = {};
        cb.version                      = dcgmCoreCallbacks_version;
        cb.postfunc                     = MockCoreCallbackSamplesLatestGpuInfo;
        cb.poster                       = &corePoster;
        cb.loggerfunc                   = [](void const *) { /* do nothing */ };
        return cb;
    }
};

/**
 * Combined mock context for tests that need both GetSamples and GetEntityNvLinkLinkStatus responses.
 */
struct MockNvSwitchContext
{
    MockGetSamplesContext getSamples;
    dcgmNvLinkLinkState_t linkStates[DCGM_NVLINK_MAX_LINKS_PER_NVSWITCH] = {};
    dcgmReturn_t linkStatusRet                                           = DCGM_ST_OK;
};

/**
 * Mock postfunc callback that handles both GetSamples and GetEntityNvLinkLinkStatus.
 */
static dcgmReturn_t MockCoreCallbackNvSwitch(dcgm_module_command_header_t *header, void *poster)
{
    if (!header)
    {
        return DCGM_ST_BADPARAM;
    }

    auto *context = static_cast<MockNvSwitchContext *>(poster);

    if (header->subCommand == DcgmCoreReqIdCMGetSamples)
    {
        return MockCoreCallbackGetSamples(header, context ? &context->getSamples : nullptr);
    }

    if (header->subCommand == DcgmCoreReqIdCMGetEntityNvLinkLinkStatus)
    {
        auto *nls         = reinterpret_cast<dcgmCoreGetEntityNvLinkLinkStatus_t *>(header);
        nls->response.ret = context ? context->linkStatusRet : DCGM_ST_OK;
        if (context && context->linkStatusRet == DCGM_ST_OK)
        {
            memcpy(nls->response.linkStates, context->linkStates, sizeof(nls->response.linkStates));
        }
        return DCGM_ST_OK;
    }

    return DCGM_ST_OK;
}

class DcgmHealthWatchNvSwitchFixture
{
public:
    MockNvSwitchContext mockNvSwitch;
    dcgmCoreCallbacks_t callbacks;
    DcgmHealthWatch healthWatch;
    DcgmHealthResponse response;
    dcgmHealthResponse_v5 healthResponse              = {};
    const dcgm_field_eid_t testSwitchId               = 0;
    const dcgm_field_entity_group_t testEntityGroupId = DCGM_FE_SWITCH;

    DcgmHealthWatchNvSwitchFixture()
        : callbacks(createCallbacks())
        , healthWatch(callbacks, GetThresholds())
    {
        DcgmHealthWatchTestHelper::ClearXidHistoryForTesting(healthWatch);
        response = DcgmHealthResponse();
    }

private:
    dcgmCoreCallbacks_t createCallbacks()
    {
        dcgmCoreCallbacks_t cb = {};
        cb.version             = dcgmCoreCallbacks_version;
        cb.postfunc            = MockCoreCallbackNvSwitch;
        cb.poster              = &mockNvSwitch;
        cb.loggerfunc          = [](void const *) { /* do nothing */ };
        return cb;
    }
};

class DcgmHealthWatchMemRetiredPagesFixture
{
public:
    MockGetSamplesQueueContext mockGetSamples;
    dcgmCoreCallbacks_t callbacks;
    DcgmHealthWatch healthWatch;
    DcgmHealthResponse response;
    dcgmHealthResponse_v5 healthResponse              = {};
    const dcgm_field_eid_t testGpuId                  = 0;
    const dcgm_field_entity_group_t testEntityGroupId = DCGM_FE_GPU;

    DcgmHealthWatchMemRetiredPagesFixture()
        : callbacks(createCallbacks())
        , healthWatch(callbacks, GetThresholds())
    {
        DcgmHealthWatchTestHelper::ClearXidHistoryForTesting(healthWatch);
        response = DcgmHealthResponse();
    }

    /**
     * Enqueues DBE (descending) then SBE (descending) responses with the given page counts.
     * A blank value (DCGM_INT64_BLANK) can be passed to simulate a blank sample.
     */
    void SetDbeAndSbe(int64_t dbePages, int64_t sbePages)
    {
        dcgmcm_sample_t dbeSample = {};
        dbeSample.val.i64         = dbePages;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeSample);

        dcgmcm_sample_t sbeSample = {};
        sbeSample.val.i64         = sbePages;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sbeSample);
    }

private:
    dcgmCoreCallbacks_t createCallbacks()
    {
        dcgmCoreCallbacks_t cb = {};
        cb.version             = dcgmCoreCallbacks_version;
        cb.postfunc            = MockCoreCallbackGetSamplesQueue;
        cb.poster              = &mockGetSamples;
        cb.loggerfunc          = [](void const *) { /* do nothing */ };
        return cb;
    }
};

/**
 * Combined mock context for GPU NVLink status tests. Handles both
 * GetEntityNvLinkLinkStatus (for MonitorNVLinkStatus) and GetLatestSample
 * (for IsGpuMigEnabled).
 */
struct MockGpuNvLinkContext
{
    MockGetLatestSampleContext latestSample;
    dcgmNvLinkLinkState_t linkStates[DCGM_NVLINK_MAX_LINKS_PER_GPU] = {};
    dcgmReturn_t linkStatusRet                                      = DCGM_ST_OK;
};

static dcgmReturn_t MockCoreCallbackGpuNvLink(dcgm_module_command_header_t *header, void *poster)
{
    if (!header)
        return DCGM_ST_BADPARAM;

    auto *ctx = static_cast<MockGpuNvLinkContext *>(poster);

    if (header->subCommand == DcgmCoreReqIdCMGetEntityNvLinkLinkStatus)
    {
        auto *nls         = reinterpret_cast<dcgmCoreGetEntityNvLinkLinkStatus_t *>(header);
        nls->response.ret = ctx ? ctx->linkStatusRet : DCGM_ST_OK;
        if (ctx && ctx->linkStatusRet == DCGM_ST_OK)
        {
            for (int i = 0; i < DCGM_NVLINK_MAX_LINKS_PER_GPU; ++i)
                nls->response.linkStates[i] = ctx->linkStates[i];
        }
        return DCGM_ST_OK;
    }

    if (header->subCommand == DcgmCoreReqIdCMGetLatestSample)
        return MockCoreCallbackGetLatestSample(header, ctx ? &ctx->latestSample : nullptr);

    return DCGM_ST_OK;
}

class DcgmHealthWatchGpuNvLinkFixture
{
public:
    MockGpuNvLinkContext mockCtx;
    dcgmCoreCallbacks_t callbacks;
    DcgmHealthWatch healthWatch;
    DcgmHealthResponse response;
    dcgmHealthResponse_v5 healthResponse              = {};
    const dcgm_field_eid_t testGpuId                  = 0;
    const dcgm_field_entity_group_t testEntityGroupId = DCGM_FE_GPU;

    DcgmHealthWatchGpuNvLinkFixture()
        : callbacks(createCallbacks())
        , healthWatch(callbacks, GetThresholds())
    {
        DcgmHealthWatchTestHelper::ClearXidHistoryForTesting(healthWatch);
        response = DcgmHealthResponse();
    }

private:
    dcgmCoreCallbacks_t createCallbacks()
    {
        dcgmCoreCallbacks_t cb = {};
        cb.version             = dcgmCoreCallbacks_version;
        cb.postfunc            = MockCoreCallbackGpuNvLink;
        cb.poster              = &mockCtx;
        cb.loggerfunc          = [](void const *) { /* do nothing */ };
        return cb;
    }
};

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorDevastatingXids")
{
    SECTION("Incidents use the mapped health system")
    {
        struct Row
        {
            uint64_t xid;
            dcgmHealthSystems_t system;
        };

        auto const row = GENERATE(Row { 48, DCGM_HEALTH_WATCH_MEM },
                                  Row { 74, DCGM_HEALTH_WATCH_NVLINK },
                                  Row { 79, DCGM_HEALTH_WATCH_ALL },
                                  Row { 94, DCGM_HEALTH_WATCH_MEM },
                                  Row { 95, DCGM_HEALTH_WATCH_MEM },
                                  Row { 119, DCGM_HEALTH_WATCH_ALL },
                                  Row { 120, DCGM_HEALTH_WATCH_ALL },
                                  Row { 140, DCGM_HEALTH_WATCH_MEM });
        CAPTURE(row.xid);

        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, row.xid, testGpuId);
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);

        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].system == row.system);
    }

    SECTION("No devastating XIDs detected")
    {
        // Don't inject any XIDs
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);

        // Verify no incidents were added
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("Multiple devastating XIDs detected")
    {
        // Inject multiple devastating XIDs for the test GPU
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 48, testGpuId);  // Double Bit ECC Error
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, testGpuId);  // Uncontained Error
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 140, testGpuId); // ECC unrecovered error

        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);

        // Verify incidents were added
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 3);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL);

        // All incidents should be failures for the same GPU.
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            REQUIRE(healthResponse.incidents[i].system == DCGM_HEALTH_WATCH_MEM);
            REQUIRE(healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_FAIL);
            REQUIRE(healthResponse.incidents[i].entityInfo.entityGroupId == testEntityGroupId);
            REQUIRE(healthResponse.incidents[i].entityInfo.entityId == testGpuId);
        }
    }

    SECTION("Non Devastating XIDs - not detected in response")
    {
        // Inject multiple devastating XIDs for the test GPU
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 31, testGpuId);

        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);

        // Verify incidents were added
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::Complete XID Flow Test")
{
    SECTION("Complete flow: Devastating XID processing and monitoring")
    {
        // Set up health monitoring for the group
        dcgmHealthSystems_t systems = DCGM_HEALTH_WATCH_ALL;
        dcgmReturn_t ret            = healthWatch.SetWatches(1, systems, 0, 1000000, 3600.0);
        REQUIRE(ret == DCGM_ST_OK);

        // Create a field value buffer with XID data
        DcgmFvBuffer fvBuffer;
        fvBuffer.AddInt64Value(DCGM_FE_GPU,
                               testGpuId,
                               DCGM_FI_DEV_XID_ERROR,
                               48,
                               timelib_usecSince1970(),
                               DCGM_ST_OK); // Double Bit ECC Error - devastating XID

        // Process the field value update and monitor
        DcgmHealthWatchTestHelper::OnFieldValuesUpdate(healthWatch, &fvBuffer);
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);

        // Verify the response
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityGroupId == testEntityGroupId);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityId == testGpuId);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_XID_ERROR);
    }

    SECTION("Complete flow: Subsystem XID processing and monitoring")
    {
        struct Row
        {
            char const *name;
            dcgmHealthSystems_t system;
            int64_t xid;
            char const *msgSubstring; //!< Must appear somewhere in the incident message
        };

        auto r = GENERATE(Row { "MEM XID 31", DCGM_HEALTH_WATCH_MEM, 31, "31" },
                          Row { "PCIe XID 42", DCGM_HEALTH_WATCH_PCIE, 42, "PCIe Replay Error" },
                          Row { "Thermal XID 62", DCGM_HEALTH_WATCH_THERMAL, 62, "Thermal Violation" },
                          Row { "NVLink XID 67", DCGM_HEALTH_WATCH_NVLINK, 67, "NVLink Error" });

        CAPTURE(r.name);

        DcgmHealthWatchTestHelper::ClearXidHistoryForTesting(healthWatch);
        response = DcgmHealthResponse();

        dcgmReturn_t ret = healthWatch.SetWatches(1, r.system, 0, 1000000, 3600.0);
        REQUIRE(ret == DCGM_ST_OK);

        DcgmFvBuffer fvBuffer;
        fvBuffer.AddInt64Value(
            DCGM_FE_GPU, testGpuId, DCGM_FI_DEV_XID_ERROR, r.xid, timelib_usecSince1970(), DCGM_ST_OK);

        DcgmHealthWatchTestHelper::OnFieldValuesUpdate(healthWatch, &fvBuffer);
        DcgmHealthWatchTestHelper::MonitorSubsystemXids(healthWatch, testEntityGroupId, testGpuId, r.system, response);

        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == r.system);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityGroupId == testEntityGroupId);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityId == testGpuId);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_XID_ERROR);

        std::string_view msg = healthResponse.incidents[0].error.msg;
        REQUIRE(msg.find(r.msgSubstring) != std::string_view::npos);
        REQUIRE(msg.find("triggered by XID") != std::string_view::npos);
    }

    SECTION("Complete flow: Multiple XIDs processing")
    {
        // Set up health monitoring for all systems
        dcgmHealthSystems_t systems
            = static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_ALL | DCGM_HEALTH_WATCH_MEM | DCGM_HEALTH_WATCH_PCIE);
        dcgmReturn_t ret = healthWatch.SetWatches(1, systems, 0, 1000000, 3600.0);
        REQUIRE(ret == DCGM_ST_OK);

        // Create field value buffer with multiple XIDs
        DcgmFvBuffer fvBuffer;

        // Add devastating XID
        fvBuffer.AddInt64Value(DCGM_FE_GPU,
                               testGpuId,
                               DCGM_FI_DEV_XID_ERROR,
                               48,
                               timelib_usecSince1970(),
                               DCGM_ST_OK); // Double Bit ECC Error

        // Add memory subsystem XID
        fvBuffer.AddInt64Value(DCGM_FE_GPU,
                               testGpuId,
                               DCGM_FI_DEV_XID_ERROR,
                               31,
                               timelib_usecSince1970() + 1000,
                               DCGM_ST_OK); // MMU Error

        // Add PCIe subsystem XID
        fvBuffer.AddInt64Value(DCGM_FE_GPU,
                               testGpuId,
                               DCGM_FI_DEV_XID_ERROR,
                               38,
                               timelib_usecSince1970() + 2000,
                               DCGM_ST_OK); // PCIe Bus Error

        // Process all field value updates and monitor
        DcgmHealthWatchTestHelper::OnFieldValuesUpdate(healthWatch, &fvBuffer);
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);

        // Monitor subsystem XIDs
        DcgmHealthWatchTestHelper::MonitorSubsystemXids(
            healthWatch, testEntityGroupId, testGpuId, DCGM_HEALTH_WATCH_MEM, response);
        DcgmHealthWatchTestHelper::MonitorSubsystemXids(
            healthWatch, testEntityGroupId, testGpuId, DCGM_HEALTH_WATCH_PCIE, response);

        // Verify the response
        response.PopulateHealthResponse(healthResponse);

        // Should have 3 incidents: 1 devastating + 2 subsystem
        REQUIRE(healthResponse.incidentCount == 3);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL); // FAIL overrides WARN

        // Verify all incidents are for the same GPU
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            REQUIRE(healthResponse.incidents[i].entityInfo.entityGroupId == testEntityGroupId);
            REQUIRE(healthResponse.incidents[i].entityInfo.entityId == testGpuId);
        }
    }

    SECTION("Complete flow: Unknown XID ignored")
    {
        // Set up health monitoring
        dcgmHealthSystems_t systems = DCGM_HEALTH_WATCH_ALL;
        dcgmReturn_t ret            = healthWatch.SetWatches(1, systems, 0, 1000000, 3600.0);
        REQUIRE(ret == DCGM_ST_OK);

        // Create field value buffer with unknown XID
        DcgmFvBuffer fvBuffer;
        fvBuffer.AddInt64Value(
            DCGM_FE_GPU, testGpuId, DCGM_FI_DEV_XID_ERROR, 999, timelib_usecSince1970(), DCGM_ST_OK); // Unknown XID

        // Process the field value update and monitor
        DcgmHealthWatchTestHelper::OnFieldValuesUpdate(healthWatch, &fvBuffer);
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);

        // Verify no incidents were added
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }
}

/**
 * XID 64 (row remapping failure) must produce DCGM_HEALTH_RESULT_FAIL, not WARN.
 * NVIDIA's XID catalog and GPU Debug Guidelines both mandate immediate GPU reset or host reboot
 * for this event, so both the XID path and the field (DCGM_FI_DEV_ROW_REMAP_FAILED) path must agree.
 */
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::XID 64 Row Remap Failure is FAIL not WARN")
{
    SECTION("XID 64 via subsystem XID path produces FAIL")
    {
        dcgmReturn_t ret = healthWatch.SetWatches(1, DCGM_HEALTH_WATCH_MEM, 0, 1000000, 3600.0);
        REQUIRE(ret == DCGM_ST_OK);

        DcgmFvBuffer fvBuffer;
        fvBuffer.AddInt64Value(DCGM_FE_GPU, testGpuId, DCGM_FI_DEV_XID_ERROR, 64, timelib_usecSince1970(), DCGM_ST_OK);

        DcgmHealthWatchTestHelper::OnFieldValuesUpdate(healthWatch, &fvBuffer);
        DcgmHealthWatchTestHelper::MonitorSubsystemXids(
            healthWatch, testEntityGroupId, testGpuId, DCGM_HEALTH_WATCH_MEM, response);

        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_ROW_REMAP_FAILURE);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityGroupId == testEntityGroupId);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityId == testGpuId);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::ClearXidHistory")
{
    const dcgm_field_eid_t otherGpuId = testGpuId + 1;

    SECTION("Clearing a devastating XID removes the FAIL")
    {
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, testGpuId); // Uncontained Error

        healthWatch.ClearXidHistory(testGpuId);

        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("Clearing a subsystem XID removes the WARN")
    {
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 31, testGpuId); // MMU Error, MEM subsystem

        healthWatch.ClearXidHistory(testGpuId);

        DcgmHealthWatchTestHelper::MonitorSubsystemXids(
            healthWatch, testEntityGroupId, testGpuId, DCGM_HEALTH_WATCH_MEM, response);
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("Clearing one GPU's history does not affect another GPU's history")
    {
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, testGpuId);  // Uncontained Error
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, otherGpuId); // Uncontained Error

        healthWatch.ClearXidHistory(testGpuId);

        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, otherGpuId, response);
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityId == otherGpuId);
    }

    SECTION("Clearing several GPUs at once clears each of them, and only them")
    {
        const dcgm_field_eid_t thirdGpuId = testGpuId + 2;
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, testGpuId);  // Uncontained Error
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 31, testGpuId);  // MMU Error, MEM subsystem
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, otherGpuId); // Uncontained Error
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, thirdGpuId); // Uncontained Error

        std::array<dcgm_field_eid_t, 2> const toClear { testGpuId, otherGpuId };
        healthWatch.ClearXidHistory(toClear);

        for (auto const gpuId : { testGpuId, otherGpuId, thirdGpuId })
        {
            DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, gpuId, response);
        }
        DcgmHealthWatchTestHelper::MonitorSubsystemXids(
            healthWatch, testEntityGroupId, testGpuId, DCGM_HEALTH_WATCH_MEM, response);
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityId == thirdGpuId);
    }

    SECTION("Unknown and repeated GPU ids are ignored, and the known ones are still cleared")
    {
        const dcgm_field_eid_t unknownGpuId = std::numeric_limits<dcgm_field_eid_t>::max();
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, testGpuId);  // Uncontained Error
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, otherGpuId); // Uncontained Error

        std::array<dcgm_field_eid_t, 4> const toClear { unknownGpuId, testGpuId, unknownGpuId, testGpuId };
        healthWatch.ClearXidHistory(toClear);

        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, otherGpuId, response);
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityId == otherGpuId);
    }

    SECTION("Clearing no GPUs is a no-op")
    {
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, testGpuId); // Uncontained Error

        healthWatch.ClearXidHistory(std::span<dcgm_field_eid_t const>());

        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
    }

    SECTION("Clearing a GPU with no recorded history is a no-op")
    {
        DcgmHealthWatchTestHelper::InjectXidForTesting(healthWatch, 95, otherGpuId); // Uncontained Error

        healthWatch.ClearXidHistory(testGpuId);

        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, testGpuId, response);
        DcgmHealthWatchTestHelper::MonitorDevastatingXids(healthWatch, testEntityGroupId, otherGpuId, response);
        response.PopulateHealthResponse(healthResponse);

        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].entityInfo.entityId == otherGpuId);
    }
}

/**
 * Tests that XID 93 (corrupt InfoROM) is only raised on Volta GPUs.
 */
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::XID 93 InfoROM Volta-only filter")
{
    struct TestCase
    {
        char const *name;
        dcgmChipArchitecture_t arch;
        bool shouldReport;
    };

    constexpr std::array testCases {
        TestCase { "Volta: XID 93 must be reported", DCGM_CHIP_ARCH_VOLTA, true },
        TestCase { "Turing: XID 93 must be ignored", DCGM_CHIP_ARCH_TURING, false },
        TestCase { "Ampere: XID 93 must be ignored", DCGM_CHIP_ARCH_AMPERE, false },
        TestCase { "Hopper: XID 93 must be ignored", DCGM_CHIP_ARCH_HOPPER, false },
        TestCase { "Blackwell: XID 93 must be ignored", DCGM_CHIP_ARCH_BLACKWELL, false },
    };

    auto const &tc = GENERATE_REF(from_range(testCases));
    CAPTURE(tc.name);

    corePoster.getAllGpuInfoEnabled = true;
    corePoster.singleGpuInfo        = {};
    corePoster.singleGpuInfo.gpuId  = testGpuId;
    corePoster.singleGpuInfo.arch   = tc.arch;

    dcgmReturn_t ret = healthWatch.SetWatches(1, DCGM_HEALTH_WATCH_INFOROM, 0, 1000000, 3600.0);
    REQUIRE(ret == DCGM_ST_OK);

    DcgmHealthWatchTestHelper::ClearXidHistoryForTesting(healthWatch);
    response = DcgmHealthResponse();

    DcgmFvBuffer fvBuffer;
    fvBuffer.AddInt64Value(DCGM_FE_GPU, testGpuId, DCGM_FI_DEV_XID_ERROR, 93, timelib_usecSince1970(), DCGM_ST_OK);
    DcgmHealthWatchTestHelper::OnFieldValuesUpdate(healthWatch, &fvBuffer);

    DcgmHealthWatchTestHelper::MonitorSubsystemXids(
        healthWatch, testEntityGroupId, testGpuId, DCGM_HEALTH_WATCH_INFOROM, response);

    response.PopulateHealthResponse(healthResponse);

    if (tc.shouldReport)
    {
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_INFOROM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_CORRUPT_INFOROM);
    }
    else
    {
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }
}

/**
 * Tests for MonitorGlobalHealthChecks
 *
 * Verifies that global health checks are correctly dispatched based on the health systems mask.
 * Since MonitorGlobalHealthChecks trusts the mask it receives (filtering is done by the caller),
 * these tests verify mask-based dispatch only.
 */
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorGlobalHealthChecks dispatch")
{
    struct TestCase
    {
        char const *name;
        dcgmHealthSystems_t mask;
    };

    auto test = GENERATE(TestCase { "IMEX watch disabled - skips MonitorImex", DCGM_HEALTH_WATCH_MEM },
                         TestCase { "IMEX watch enabled, no cache data - returns OK", DCGM_HEALTH_WATCH_IMEX },
                         TestCase { "No watches enabled - no checks performed", static_cast<dcgmHealthSystems_t>(0) });

    DYNAMIC_SECTION(test.name)
    {
        CAPTURE(test.mask);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorGlobalHealthChecks(healthWatch, test.mask, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }
}

/**
 * Tests for SystemHasNvLinks
 *
 * Verifies that SystemHasNvLinks checks only the GPUs in the provided entity list.
 */
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::SystemHasNvLinks scoped to entities")
{
    struct TestCase
    {
        char const *name;
        unsigned int numGpus;
        bool withNvLinks;
        std::vector<dcgmGroupEntityPair_t> entityOverride;
        bool useOverride;
        bool expected;
    };

    auto test = GENERATE(TestCase { "Returns true when group GPU has NVLinks", 1, true, {}, false, true },
                         TestCase { "Returns false when group GPUs have no NVLinks", 4, false, {}, false, false },
                         TestCase { "Returns false for empty entity list", 0, false, {}, true, false },
                         TestCase { "Ignores non-GPU entities", 1, true, { { DCGM_FE_SWITCH, 0 } }, true, false });

    DYNAMIC_SECTION(test.name)
    {
        if (test.numGpus > 0)
        {
            mockLatestSample.SetupGpuNvLinks(test.numGpus, test.withNvLinks);
        }

        auto entities = test.useOverride ? test.entityOverride : mockLatestSample.GetEntities();
        REQUIRE(DcgmHealthWatchTestHelper::SystemHasNvLinks(healthWatch, entities) == test.expected);
    }
}

namespace DcgmNs::ImexTests
{
/**
 * Configures IMEX domain status field.
 *
 * @param ctx MockGetLatestSampleContext to configure
 * @param status Domain status string (e.g., "UP", "DOWN", "DEGRADED", "NOT_INSTALLED")
 */
void SetImexDomainStatus(MockGetLatestSampleContext &ctx, char const *status)
{
    ctx.AddManagedString(status);

    dcgmcm_sample_t sample = {};
    sample.timestamp       = timelib_usecSince1970();
    sample.val.str         = const_cast<char *>(ctx.ManagedString().data());

    ctx.SetFieldSample(DCGM_FI_IMEX_DOMAIN_STATUS, DCGM_ST_OK, sample);
}

/**
 * Configures IMEX daemon status field.
 *
 * @param ctx MockGetLatestSampleContext to configure
 * @param status Daemon status value (DcgmImexDaemonStatus enum or integral type for invalid values)
 */
template <typename T>
    requires std::same_as<T, DcgmImexDaemonStatus> || std::integral<T>
void SetImexDaemonStatus(MockGetLatestSampleContext &ctx, T status)
{
    dcgmcm_sample_t sample = {};
    sample.timestamp       = timelib_usecSince1970();
    sample.val.i64         = static_cast<int64_t>(status);
    ctx.SetFieldSample(DCGM_FI_IMEX_DAEMON_STATUS, DCGM_ST_OK, sample);
}

/**
 * Helper to run MonitorGlobalHealthChecks and validate common response patterns.
 *
 * @param healthWatch Health watch instance
 * @param response Response object to populate
 * @param expectedRet Expected return code from MonitorGlobalHealthChecks
 * @param expectedIncidents Expected number of incidents (only checked if expectedRet == DCGM_ST_OK)
 * @param expectedHealth Expected overall health result (only checked if expectedRet == DCGM_ST_OK)
 * @param expectedErrorCode Expected error code for first incident (only checked if expectedIncidents > 0)
 */
void ValidateImexResponse(DcgmHealthWatch &healthWatch,
                          DcgmHealthResponse &response,
                          dcgmReturn_t expectedRet,
                          unsigned int expectedIncidents          = 0,
                          dcgmHealthWatchResults_t expectedHealth = DCGM_HEALTH_RESULT_PASS,
                          dcgmError_t expectedErrorCode           = DCGM_FR_OK)
{
    dcgmReturn_t ret
        = DcgmHealthWatchTestHelper::MonitorGlobalHealthChecks(healthWatch, DCGM_HEALTH_WATCH_IMEX, response);

    REQUIRE(ret == expectedRet);

    if (expectedRet == DCGM_ST_OK)
    {
        dcgmHealthResponse_v5 healthResponse = {};
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == expectedIncidents);
        REQUIRE(healthResponse.overallHealth == expectedHealth);

        if (expectedIncidents > 0 && expectedErrorCode != DCGM_FR_OK)
        {
            REQUIRE(healthResponse.incidents[0].error.code == expectedErrorCode);
        }
    }
}

/**
 * Test case structure for IMEX health checks
 */
struct ImexTest
{
    char const *name;
    char const *domain                    = "UP";
    int64_t daemon                        = static_cast<int64_t>(DcgmImexDaemonStatus::READY);
    std::optional<dcgmReturn_t> domainErr = std::nullopt;
    std::optional<dcgmReturn_t> daemonErr = std::nullopt;
    bool expectFail                       = false;
    dcgmReturn_t expectRet                = DCGM_ST_OK;
};

/**
 * Factory function for PASS test cases.
 */
auto Pass(char const *name, char const *domain, int64_t daemon) -> ImexTest
{
    return { name, domain, daemon };
}

/**
 * Factory function for FAIL test cases (expects DCGM_FR_IMEX_UNHEALTHY).
 */
auto Fail(char const *name, char const *domain, int64_t daemon) -> ImexTest
{
    return { name, domain, daemon, std::nullopt, std::nullopt, true };
}
} //namespace DcgmNs::ImexTests

/**
 * Tests for MonitorImex logic.
 */
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorImex")
{
    using namespace DcgmNs::ImexTests;

    // All IMEX tests require NVLinks to be present so MonitorImex is not skipped
    mockLatestSample.SetupGpuNvLinks(1, true);

    SECTION("Domain unhealthy and daemon returns error")
    {
        SetImexDomainStatus(mockLatestSample, "DOWN");
        mockLatestSample.SetFieldSample(DCGM_FI_IMEX_DAEMON_STATUS, DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGlobalHealthChecks(healthWatch, DCGM_HEALTH_WATCH_IMEX, response);

        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
        // Need to verify incident was recorded despite error return
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
    }

    auto test
        = GENERATE(Pass("Healthy IMEX state", "UP", static_cast<int64_t>(DcgmImexDaemonStatus::READY)),
                   Fail("Domain DOWN", "DOWN", static_cast<int64_t>(DcgmImexDaemonStatus::READY)),
                   Fail("Domain DEGRADED", "DEGRADED", static_cast<int64_t>(DcgmImexDaemonStatus::READY)),
                   Fail("Daemon INITIALIZING", "UP", static_cast<int64_t>(DcgmImexDaemonStatus::INITIALIZING)),
                   Pass("NOT_INSTALLED", "NOT_INSTALLED", static_cast<int64_t>(DcgmImexDaemonStatus::NOT_INSTALLED)),
                   Pass("UNAVAILABLE", "UNAVAILABLE", static_cast<int64_t>(DcgmImexDaemonStatus::UNAVAILABLE)),
                   Pass("NOT_CONFIGURED", "NOT_CONFIGURED", static_cast<int64_t>(DcgmImexDaemonStatus::NOT_CONFIGURED)),
                   Fail("Invalid domain status", "INVALID_GARBAGE", static_cast<int64_t>(DcgmImexDaemonStatus::READY)),
                   Fail("Invalid daemon status", "UP", 999),
                   Pass("Blank domain status", DCGM_STR_BLANK, static_cast<int64_t>(DcgmImexDaemonStatus::READY)),
                   Pass("Blank daemon status", "UP", DCGM_INT64_BLANK),
                   ImexTest { .name      = "Error retrieving domain",
                              .daemon    = static_cast<int64_t>(DcgmImexDaemonStatus::READY),
                              .domainErr = DCGM_ST_GENERIC_ERROR,
                              .expectRet = DCGM_ST_GENERIC_ERROR },
                   ImexTest { .name      = "Error retrieving daemon",
                              .domain    = "UP",
                              .daemonErr = DCGM_ST_GENERIC_ERROR,
                              .expectRet = DCGM_ST_GENERIC_ERROR },
                   ImexTest { .name      = "NO_DATA for domain",
                              .daemon    = static_cast<int64_t>(DcgmImexDaemonStatus::READY),
                              .domainErr = DCGM_ST_NO_DATA },
                   ImexTest { .name = "NO_DATA for daemon", .domain = "UP", .daemonErr = DCGM_ST_NO_DATA });

    DYNAMIC_SECTION(test.name)
    {
        if (test.domainErr)
        {
            mockLatestSample.SetFieldSample(DCGM_FI_IMEX_DOMAIN_STATUS, *test.domainErr);
        }
        else
        {
            SetImexDomainStatus(mockLatestSample, test.domain);
        }

        if (test.daemonErr)
        {
            mockLatestSample.SetFieldSample(DCGM_FI_IMEX_DAEMON_STATUS, *test.daemonErr);
        }
        else
        {
            SetImexDaemonStatus(mockLatestSample, test.daemon);
        }

        if (test.expectRet != DCGM_ST_OK)
        {
            ValidateImexResponse(healthWatch, response, test.expectRet);
        }
        else if (test.expectFail)
        {
            ValidateImexResponse(healthWatch, response, DCGM_ST_OK, 1, DCGM_HEALTH_RESULT_FAIL, DCGM_FR_IMEX_UNHEALTHY);
        }
        else
        {
            ValidateImexResponse(healthWatch, response, DCGM_ST_OK, 0, DCGM_HEALTH_RESULT_PASS);
        }
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorImex skipped without NVLinks")
{
    // Simulate a system with GPUs but no NVLinks (like RTX PRO 6000 with PHB topology)
    mockLatestSample.SetupGpuNvLinks(4, false);

    // Configure IMEX to report COMMAND_ERROR (the customer's actual scenario)
    DcgmNs::ImexTests::SetImexDomainStatus(mockLatestSample, "UNAVAILABLE");
    DcgmNs::ImexTests::SetImexDaemonStatus(mockLatestSample, DcgmImexDaemonStatus::COMMAND_ERROR);

    // Register IMEX watch for this group and call MonitorWatches directly.
    // MonitorWatches should detect no NVLinks and strip the IMEX bit.
    unsigned int groupId = mockLatestSample.groupId;
    DcgmHealthWatchTestHelper::SetGroupWatchState(healthWatch, groupId, DCGM_HEALTH_WATCH_IMEX);

    dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorWatches(healthWatch, groupId, response);

    REQUIRE(ret == DCGM_ST_OK);
    dcgmHealthResponse_v5 healthResponse = {};
    response.PopulateHealthResponse(healthResponse);
    REQUIRE(healthResponse.incidentCount == 0);
    REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorImex independent of NVLink")
{
    mockLatestSample.SetupGpuNvLinks(1, true);

    DcgmNs::ImexTests::SetImexDomainStatus(mockLatestSample, "DOWN");
    DcgmNs::ImexTests::SetImexDaemonStatus(mockLatestSample, DcgmImexDaemonStatus::COMMAND_ERROR);

    unsigned int groupId = mockLatestSample.groupId;

    SECTION("NVLINK enabled without IMEX - IMEX check skipped")
    {
        DcgmHealthWatchTestHelper::SetGroupWatchState(healthWatch, groupId, DCGM_HEALTH_WATCH_NVLINK);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorWatches(healthWatch, groupId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("IMEX enabled without NVLINK - IMEX check runs")
    {
        DcgmHealthWatchTestHelper::SetGroupWatchState(healthWatch, groupId, DCGM_HEALTH_WATCH_IMEX);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorWatches(healthWatch, groupId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 2);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_IMEX);
        REQUIRE(healthResponse.incidents[1].system == DCGM_HEALTH_WATCH_IMEX);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorConnectX")
{
    const dcgm_field_eid_t testConnectXId               = 0;
    const dcgm_field_entity_group_t testConnectXGroupId = DCGM_FE_CONNECTX;

    SECTION("Healthy ConnectX - all checks pass")
    {
        dcgmcm_sample_t sample = {};

        sample.val.i64 = DcgmEntityStatusOk;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_HEALTH, DCGM_ST_OK, sample);

        sample.val.i64 = 0;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS, DCGM_ST_OK, sample);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK, DCGM_ST_OK, sample);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorConnectX(healthWatch, testConnectXGroupId, testConnectXId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Health status not healthy (lost) - warning")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = DcgmEntityStatusLost;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_HEALTH, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorConnectX(healthWatch, testConnectXGroupId, testConnectXId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_CONNECTX);
    }

    SECTION("Uncorrectable fatal errors - failure")
    {
        dcgmcm_sample_t sample = {};

        sample.val.i64 = 0x1000;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS, DCGM_ST_OK, sample);

        sample.val.i64 = 0;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = 0x1000;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorConnectX(healthWatch, testConnectXGroupId, testConnectXId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_CONNECTX);
    }

    SECTION("Uncorrectable non-fatal errors - warning")
    {
        dcgmcm_sample_t sample = {};

        sample.val.i64 = 0x1000;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS, DCGM_ST_OK, sample);

        sample.val.i64 = 0;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = 0;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorConnectX(healthWatch, testConnectXGroupId, testConnectXId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_CONNECTX);
    }

    SECTION("Uncorrectable errors masked - no incidents")
    {
        dcgmcm_sample_t sample = {};

        sample.val.i64 = 0x100000;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS, DCGM_ST_OK, sample);

        sample.val.i64 = 0x180000;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = 0x463010;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorConnectX(healthWatch, testConnectXGroupId, testConnectXId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Multiple unmasked errors - fatal and non-fatal")
    {
        dcgmcm_sample_t sample = {};

        sample.val.i64 = 0x19998;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS, DCGM_ST_OK, sample);

        sample.val.i64 = 0;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = 0x1010;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorConnectX(healthWatch, testConnectXGroupId, testConnectXId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 2);

        bool foundFatal = false;
        bool foundWarn  = false;
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            REQUIRE(healthResponse.incidents[i].system == DCGM_HEALTH_WATCH_CONNECTX);
            if (healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_FAIL)
                foundFatal = true;
            if (healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_WARN)
                foundWarn = true;
        }
        REQUIRE(foundFatal);
        REQUIRE(foundWarn);
    }

    SECTION("Fields not watched - no incidents")
    {
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_HEALTH, DCGM_ST_NOT_WATCHED);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS, DCGM_ST_NOT_WATCHED);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorConnectX(healthWatch, testConnectXGroupId, testConnectXId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorNVLinkErrorFields")
{
    const dcgm_field_eid_t testGpuId                  = 0;
    const dcgm_field_entity_group_t testEntityGroupId = DCGM_FE_GPU;

    SECTION("No NVLink errors - healthy (old fields, pre-Blackwell)")
    {
        dcgmcm_sample_t sample = {};

        // Set compute capability to SM 9.0 (Hopper, pre-Blackwell)
        sample.val.i64 = (9 << 16) | 0; // Major 9, Minor 0
        mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, DCGM_ST_OK, sample);

        // All old error counts are zero
        sample.val.i64 = 0;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL, DCGM_ST_OK, sample);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_TOTAL, DCGM_ST_OK, sample);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_REPLAY_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("No NVLink errors - healthy (new fields, Blackwell+)")
    {
        dcgmcm_sample_t sample = {};

        // Set compute capability to SM 10.0 (Blackwell)
        sample.val.i64 = (10 << 16) | 0;
        mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, DCGM_ST_OK, sample);

        // All new recovery event counts are zero
        sample.val.i64 = 0;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL, DCGM_ST_OK, sample);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_EVENT_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("NVLink DL CRC errors detected - failure")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 5; // CRC errors
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
    }

    SECTION("NVLink DL Recovery errors detected - failure")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 3; // Recovery errors
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
    }

    SECTION("NVLink DL Replay errors detected - failure")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 7; // Replay errors
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_REPLAY_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
    }

    SECTION("Multiple NVLink error types - multiple failures")
    {
        dcgmcm_sample_t sample = {};

        // CRC errors
        sample.val.i64 = 2;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL, DCGM_ST_OK, sample);

        // Recovery errors
        sample.val.i64 = 4;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_TOTAL, DCGM_ST_OK, sample);

        // Replay errors
        sample.val.i64 = 6;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_REPLAY_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 3);
    }

    SECTION("Link recovery successful events - ignored")
    {
        dcgmcm_sample_t sample = {};

        // Inject Blackwell+ compute capability (CC 10.0)
        sample.val.i64 = (10 << 16) | 0;
        mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, DCGM_ST_OK, sample);

        sample.val.i64 = 5; // Some successful recovery events
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_SUCCESSFUL_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Link recovery failed events - failure")
    {
        dcgmcm_sample_t sample = {};

        // Inject Blackwell+ compute capability (CC 10.0)
        sample.val.i64 = (10 << 16) | 0;
        mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, DCGM_ST_OK, sample);

        sample.val.i64 = 2; // Failed recovery events indicate serious issues
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
    }

    SECTION("Successful and failed recovery fields - only failed reported")
    {
        dcgmcm_sample_t sample = {};

        // Inject Blackwell+ compute capability (CC 10.0)
        sample.val.i64 = (10 << 16) | 0;
        mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, DCGM_ST_OK, sample);

        // Successful recovery events
        sample.val.i64 = 3;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_SUCCESSFUL_TOTAL, DCGM_ST_OK, sample);

        // Failed recovery events
        sample.val.i64 = 1;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
    }

    SECTION("Pre-Blackwell GPU only checks old fields")
    {
        dcgmcm_sample_t sample = {};

        // Inject pre-Blackwell compute capability (CC 9.0)
        sample.val.i64 = (9 << 16) | 0; // Major 9, Minor 0
        mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, DCGM_ST_OK, sample);

        // Set both old and new fields with errors
        sample.val.i64 = 1;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL, DCGM_ST_OK, sample);

        sample.val.i64 = 2;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        // Only old field (DL_CRC) should be checked, new field ignored
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
    }

    SECTION("Fields not watched - no incidents")
    {
        // All fields return NOT_WATCHED (default behavior)
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL, DCGM_ST_NOT_WATCHED);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    for (auto const &testCase : ccUnavailableTestCases)
    {
        SECTION(std::string(testCase.name) + " with unknown arch - pre-Blackwell path, no abort")
        {
            // GetAllGpuInfo mock returns DCGM_CHIP_ARCH_UNKNOWN for GPU 0.
            mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, testCase.computeCapabilityRet);

            dcgmcm_sample_t sample = {};
            sample.val.i64         = 0;
            mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL, DCGM_ST_OK, sample);
            mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_TOTAL, DCGM_ST_OK, sample);
            mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_REPLAY_TOTAL, DCGM_ST_OK, sample);

            sample.val.i64 = 2;
            mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL, DCGM_ST_OK, sample);

            dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(
                healthWatch, testEntityGroupId, testGpuId, response);

            REQUIRE(ret == DCGM_ST_OK);
            response.PopulateHealthResponse(healthResponse);
            REQUIRE(healthResponse.incidentCount == 0);
        }

        SECTION(std::string(testCase.name) + " with unknown arch - pre-Blackwell CRC errors still fail")
        {
            mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, testCase.computeCapabilityRet);

            dcgmcm_sample_t sample = {};
            sample.val.i64         = 3;
            mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL, DCGM_ST_OK, sample);

            sample.val.i64 = 5;
            mockLatestSample.SetFieldSample(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL, DCGM_ST_OK, sample);

            dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLinkErrorFields(
                healthWatch, testEntityGroupId, testGpuId, response);

            REQUIRE(ret == DCGM_ST_OK);
            response.PopulateHealthResponse(healthResponse);
            REQUIRE(healthResponse.incidentCount == 1);
            REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
            REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        }
    }
}

/**
 * Tests for MonitorFabricFields.
 *
 * Fabric health mask bit layout (NVML_GPU_FABRIC_HEALTH_MASK_* in dcgm_nvml.h):
 *   bits[1:0]  = DEGRADED_BW             (NOT_SUPPORTED=0, TRUE=1, FALSE=2)
 *   bits[3:2]  = ROUTE_RECOVERY          (NOT_SUPPORTED=0, TRUE=1, FALSE=2)
 *   bits[5:4]  = ROUTE_UNHEALTHY         (NOT_SUPPORTED=0, TRUE=1, FALSE=2)
 *   bits[7:6]  = ACCESS_TIMEOUT_RECOVERY (NOT_SUPPORTED=0, TRUE=1, FALSE=2)
 *   bits[11:8] = INCORRECT_CONFIGURATION (NOT_SUPPORTED=0, NONE=1, errors=2-7)
 *
 * Healthy mask (all non-error): 0x1AA
 *   DEGRADED_BW=FALSE(2)<<0=2, ROUTE_RECOVERY=FALSE(2)<<2=8,
 *   ROUTE_UNHEALTHY=FALSE(2)<<4=32, ACCESS_TIMEOUT_RECOVERY=FALSE(2)<<6=128,
 *   INCORRECT_CONFIGURATION=NONE(1)<<8=256  →  total=426=0x1AA
 */
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorFabricFields")
{
    SECTION("No data available - no incidents")
    {
        // Default mock returns NOT_WATCHED for all fields → CollectLatestInt64Sample returns nullopt
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("All fabric fields healthy - no incidents")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x1AA; // all non-error bits
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = static_cast<int64_t>(DcgmFMStatusSuccess);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_MANAGER_STATUS, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("Route unhealthy - failure")
    {
        // Replace ROUTE_UNHEALTHY=FALSE(2)<<4=32 with TRUE(1)<<4=16 → 0x1AA - 32 + 16 = 0x19A
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x19A;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_VIOLATION);
        std::string_view msg = healthResponse.incidents[0].error.msg;
        REQUIRE(msg.find("Fabric Health: Route Unhealthy") != std::string_view::npos);
    }

    SECTION("Degraded bandwidth - failure")
    {
        // Replace DEGRADED_BW=FALSE(2)<<0=2 with TRUE(1)<<0=1 → 0x1AA - 2 + 1 = 0x1A9
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x1A9;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_VIOLATION);
        std::string_view msg = healthResponse.incidents[0].error.msg;
        REQUIRE(msg.find("Fabric Health: Bandwidth Degraded") != std::string_view::npos);
    }

    SECTION("Route recovery in progress - failure")
    {
        // Replace ROUTE_RECOVERY=FALSE(2)<<2=8 with TRUE(1)<<2=4 → 0x1AA - 8 + 4 = 0x1A6
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x1A6;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_VIOLATION);
        std::string_view msg = healthResponse.incidents[0].error.msg;
        REQUIRE(msg.find("Fabric Health: Route Recovery") != std::string_view::npos);
    }

    SECTION("Access timeout recovery in progress - failure")
    {
        // Replace ACCESS_TIMEOUT_RECOVERY=FALSE(2)<<6=128 with TRUE(1)<<6=64 → 0x1AA - 128 + 64 = 0x16A
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x16A;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_VIOLATION);
        std::string_view msg = healthResponse.incidents[0].error.msg;
        REQUIRE(msg.find("Fabric Health: Access Timeout Recovery") != std::string_view::npos);
    }

    SECTION("Incorrect configuration set - failure")
    {
        // Replace INCORRECT_CONFIGURATION=NONE(1)<<8=256 with INCORRECT_SYSGUID(2)<<8=512 → 0x1AA - 256 + 512 = 0x2AA
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x2AA;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_VIOLATION);
        std::string_view msg = healthResponse.incidents[0].error.msg;
        REQUIRE(msg.find("Fabric Health: Incorrect Configuration") != std::string_view::npos);
    }

    SECTION("Incorrect configuration = NOT_SUPPORTED - no incident")
    {
        // INCORRECT_CONFIGURATION=NOT_SUPPORTED(0)<<8=0; 0x1AA - 256 + 0 = 0x0AA
        // Condition: !TEST(_NOT_SUPPORTED) && !TEST(_NONE) → TEST(_NOT_SUPPORTED) is true → whole expr false → no
        // incident
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x0AA;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("All five fabric health faults active - five failures")
    {
        // All fault bits: DEGRADED_BW_TRUE(1) | ROUTE_RECOVERY_TRUE(4) | ROUTE_UNHEALTHY_TRUE(16)
        //               | ACCESS_TIMEOUT_RECOVERY_TRUE(64) | INCORRECT_CONFIGURATION_SYSGUID(512) = 0x255
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x255;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = static_cast<int64_t>(DcgmFMStatusSuccess);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_MANAGER_STATUS, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 5);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL);

        std::string allMsgs;
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            REQUIRE(healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_FAIL);
            REQUIRE(healthResponse.incidents[i].system == DCGM_HEALTH_WATCH_NVLINK);
            REQUIRE(healthResponse.incidents[i].error.code == DCGM_FR_FIELD_VIOLATION);
            allMsgs += healthResponse.incidents[i].error.msg;
            allMsgs += '\n';
        }
        REQUIRE(allMsgs.find("Fabric Health: Bandwidth Degraded") != std::string::npos);
        REQUIRE(allMsgs.find("Fabric Health: Route Recovery") != std::string::npos);
        REQUIRE(allMsgs.find("Fabric Health: Route Unhealthy") != std::string::npos);
        REQUIRE(allMsgs.find("Fabric Health: Access Timeout Recovery") != std::string::npos);
        REQUIRE(allMsgs.find("Fabric Health: Incorrect Configuration") != std::string::npos);
    }

    SECTION("Fabric health mask fetch error - propagates error without checking FM status")
    {
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("FM Status: NotSupported - no incident")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x1AA;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = static_cast<int64_t>(DcgmFMStatusNotSupported);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_MANAGER_STATUS, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    struct FmStatusCase
    {
        char const *name;
        dcgmFabricManagerStatus_t status;
        dcgmHealthWatchResults_t expectedHealth;
    };

    auto fmTest = GENERATE(FmStatusCase { "InProgress", DcgmFMStatusInProgress, DCGM_HEALTH_RESULT_WARN },
                           FmStatusCase { "NotStarted", DcgmFMStatusNotStarted, DCGM_HEALTH_RESULT_FAIL },
                           FmStatusCase { "Failure", DcgmFMStatusFailure, DCGM_HEALTH_RESULT_FAIL },
                           FmStatusCase { "Unrecognized", DcgmFMStatusUnrecognized, DCGM_HEALTH_RESULT_FAIL },
                           FmStatusCase { "NvmlTooOld", DcgmFMStatusNvmlTooOld, DCGM_HEALTH_RESULT_FAIL });

    DYNAMIC_SECTION("FM Status: " << fmTest.name << " - incident reported")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x1AA;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = static_cast<int64_t>(fmTest.status);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_MANAGER_STATUS, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == fmTest.expectedHealth);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FABRIC_PROBE_STATE);
    }

    SECTION("FM Status: unknown value - default case reports failure")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x1AA;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        sample.val.i64 = static_cast<int64_t>(DcgmFMStatusCount) + 1; // Beyond last known status
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_MANAGER_STATUS, DCGM_ST_OK, sample);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FABRIC_PROBE_STATE);
    }

    SECTION("FM Status fetch error - propagates error")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0x1AA;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_OK, sample);

        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_MANAGER_STATUS, DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorFabricFields(healthWatch, testEntityGroupId, testGpuId, response);

        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }
}

/**
 * Tests for MonitorNVLink4Fields.
 *
 * The function monitors four NVLink error counters over a time window [startTime, endTime]:
 *   - DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL  (CRC — warn/fail by rate)
 *   - DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL   (CRC — warn/fail by rate)
 *   - DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL     (always FAIL if >= 1)
 *   - DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL   (always FAIL if >= 1)
 *
 * Error is only counted when delta (|start - end|) >=
 * the max_nvlink4_error YAML threshold (1). CRC fields additionally use
 * per-second rate vs the max_nvlink_crc_error_rate YAML threshold (100/s):
 *   - rate >= 100/s  → FAIL  (DCGM_FR_NVLINK_CRC_ERROR_THRESHOLD)
 *   - delta >= 1 but rate < 100/s → WARN (DCGM_FR_NVLINK_ERROR_THRESHOLD)
 * Replay / Recovery fields: delta >= 1 → FAIL (DCGM_FR_NVLINK_ERROR_CRITICAL).
 *
 * Uses DcgmHealthWatchGetSamplesFixture (GetSamples mock).
 * startTime / endTime are passed explicitly to pin the time window and avoid
 * relying on timelib_usecSince1970() in the production code.
 */
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorNVLink4Fields")
{
    // Fixed 60-second window: endTime - startTime = 60 000 000 µs
    long long const startTime = 1000000000LL;
    long long const endTime   = startTime + 60000000LL;

    std::array constexpr nvlink4Fields = { DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL,
                                           DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL,
                                           DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
                                           DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL };

    // Marks all four fields as having no data so the production loop skips them.
    // Call this before setField() to avoid NOT_WATCHED falling through the descending check.
    auto setNoDataForAllFields = [&]() {
        for (auto const fieldId : nvlink4Fields)
        {
            mockGetSamples.SetGetSamplesResult(fieldId, DCGM_ORDER_ASCENDING, DCGM_ST_NO_DATA);
            mockGetSamples.SetGetSamplesResult(fieldId, DCGM_ORDER_DESCENDING, DCGM_ST_NO_DATA);
        }
    };

    auto setField = [&](unsigned short fieldId, int64_t startVal, int64_t endVal) {
        dcgmcm_sample_t s = {};
        s.val.i64         = startVal;
        mockGetSamples.SetGetSamplesResult(fieldId, DCGM_ORDER_ASCENDING, DCGM_ST_OK, s);
        s.val.i64 = endVal;
        mockGetSamples.SetGetSamplesResult(fieldId, DCGM_ORDER_DESCENDING, DCGM_ST_OK, s);
    };

    SECTION("No data for any field - no incidents")
    {
        setNoDataForAllFields();

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("All fields zero - no incidents")
    {
        setNoDataForAllFields();
        setField(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL, 0, 0);
        setField(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL, 0, 0);
        setField(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, 0, 0);
        setField(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL, 0, 0);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Replay errors >= 1 - failure")
    {
        setNoDataForAllFields();
        // delta = the max_nvlink4_error YAML threshold → FAIL
        setField(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_ERROR_CRITICAL);
        std::string_view msg = healthResponse.incidents[0].error.msg;
        REQUIRE(msg.find("NvLink errors") != std::string_view::npos);
    }

    SECTION("Recovery errors >= 1 - failure")
    {
        setNoDataForAllFields();
        // delta = the max_nvlink4_error YAML threshold → FAIL
        setField(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_ERROR_CRITICAL);
    }

    SECTION("CRC flit errors below rate threshold - warning")
    {
        setNoDataForAllFields();
        // delta = the max_nvlink4_error YAML threshold, rate = delta/60s <<
        // the max_nvlink_crc_error_rate YAML threshold → WARN
        setField(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_ERROR_THRESHOLD);
    }

    SECTION("CRC flit errors above rate threshold - failure")
    {
        setNoDataForAllFields();
        // delta / windowSec > the max_nvlink_crc_error_rate YAML threshold → FAIL
        double const windowSec = (endTime - startTime) / 1000000.0;
        int64_t const aboveRateDelta
            = static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLinkCrcErrorRate) * windowSec) + 1;
        setField(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL, 0, aboveRateDelta);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_CRC_ERROR_THRESHOLD);
    }

    SECTION("CRC data errors below rate threshold - warning")
    {
        setNoDataForAllFields();
        // delta = the max_nvlink4_error YAML threshold, rate <<
        // the max_nvlink_crc_error_rate YAML threshold → WARN
        setField(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_ERROR_THRESHOLD);
    }

    SECTION("CRC data errors above rate threshold - failure")
    {
        setNoDataForAllFields();
        // delta / windowSec > the max_nvlink_crc_error_rate YAML threshold → FAIL
        double const windowSec = (endTime - startTime) / 1000000.0;
        int64_t const aboveRateDelta
            = static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLinkCrcErrorRate) * windowSec) + 1;
        setField(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL, 0, aboveRateDelta);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_CRC_ERROR_THRESHOLD);
    }

    SECTION("Delta computed correctly when start > end (counter wrap)")
    {
        setNoDataForAllFields();
        // start > end → delta = start - end =
        // the max_nvlink4_error YAML threshold → replay FAIL
        setField(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)),
                 0);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_ERROR_CRITICAL);
    }

    SECTION("Ascending GetSamples returns fatal error - propagated immediately")
    {
        setNoDataForAllFields();
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("Descending GetSamples returns fatal error - propagated immediately")
    {
        setNoDataForAllFields();
        dcgmcm_sample_t s = {};
        s.val.i64         = 1;
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_OK, s);
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("Ascending returns NOT_WATCHED - field skipped, no incident")
    {
        setNoDataForAllFields();
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_NOT_WATCHED);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Ascending returns NO_DATA - field skipped, no incident")
    {
        setNoDataForAllFields();
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_NO_DATA);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Descending returns NO_DATA - field skipped, no incident")
    {
        setNoDataForAllFields();
        dcgmcm_sample_t s = {};
        s.val.i64         = 5;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_OK, s);
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_NO_DATA);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Ascending value is blank - field skipped, no incident")
    {
        setNoDataForAllFields();
        dcgmcm_sample_t s = {};
        s.val.i64         = DCGM_INT64_BLANK;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_OK, s);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Ascending value is NOT_SUPPORTED - field skipped, no incident")
    {
        setNoDataForAllFields();
        dcgmcm_sample_t s = {};
        s.val.i64         = DCGM_INT64_NOT_SUPPORTED;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_OK, s);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Descending value is blank - field skipped, no incident")
    {
        setNoDataForAllFields();
        dcgmcm_sample_t s = {};
        s.val.i64         = static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error));
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_OK, s);
        s.val.i64 = DCGM_INT64_BLANK;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, s);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Blank startTime (0) - replaced with now - 60s, errors still detected")
    {
        setNoDataForAllFields();
        setField(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));

        // startTime=0 triggers: startTime = now - oneMinuteInUsec inside the function
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, 0, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_ERROR_CRITICAL);
    }

    SECTION("Blank endTime (0) for CRC field - uses now as end time for rate calculation")
    {
        setNoDataForAllFields();
        // Anchor startTime 60s before now. The function will compute timeDiffInSec = (now - startTime) / 1e6.
        // Use 2x the threshold delta to tolerate timing variance up to one additional minute.
        long long const blankEndStartTime = static_cast<long long>(timelib_usecSince1970()) - 60000000LL;
        double const approxWindowSec      = 60.0;
        int64_t const aboveRateDelta
            = static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLinkCrcErrorRate) * approxWindowSec * 2)
              + 1;
        setField(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL, 0, aboveRateDelta);

        // endTime=0 triggers: timeDiffInSec = (now - startTime) / 1e6
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, blankEndStartTime, 0, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_CRC_ERROR_THRESHOLD);
    }

    SECTION("Multiple fields with errors - one incident per field")
    {
        setNoDataForAllFields();
        // CRC flit: delta = the max_nvlink4_error YAML threshold, 60s window
        // → below rate threshold → WARN
        setField(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));
        // Replay: delta = the max_nvlink4_error YAML threshold → FAIL
        setField(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));
        // Recovery: delta = the max_nvlink4_error YAML threshold → FAIL
        setField(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL,
                 0,
                 static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxNvLink4Error)));

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNVLink4Fields(
            healthWatch, testEntityGroupId, testGpuId, startTime, endTime, response);

        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 3);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL);

        bool foundWarn = false, foundFail = false;
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            REQUIRE(healthResponse.incidents[i].system == DCGM_HEALTH_WATCH_NVLINK);
            if (healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_WARN)
                foundWarn = true;
            if (healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_FAIL)
                foundFail = true;
        }
        REQUIRE(foundWarn);
        REQUIRE(foundFail);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch: negative test for DCGM_FR_FAULTY_MEMORY")
{
    // Set unrepairable memory flag to non-zero, triggering the faulty memory error path
    dcgmcm_sample_t sample = {};
    sample.val.i64         = 1;
    mockLatestSample.SetFieldSample(DCGM_FI_DEV_MEMORY_UNREPAIRABLE, DCGM_ST_OK, sample);

    dcgmReturn_t ret
        = DcgmHealthWatchTestHelper::MonitorMemUnrepairableFlag(healthWatch, testEntityGroupId, testGpuId, response);
    REQUIRE(ret == DCGM_ST_OK);

    auto pHealthResponse = MakeUniqueZero<dcgmHealthResponse_v5>();
    response.PopulateHealthResponse(*pHealthResponse);
    REQUIRE(pHealthResponse->incidentCount == 1);
    REQUIRE(pHealthResponse->overallHealth == DCGM_HEALTH_RESULT_FAIL);
    REQUIRE(pHealthResponse->incidents[0].system == DCGM_HEALTH_WATCH_MEM);
    REQUIRE(pHealthResponse->incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
    REQUIRE(pHealthResponse->incidents[0].entityInfo.entityGroupId == testEntityGroupId);
    REQUIRE(pHealthResponse->incidents[0].entityInfo.entityId == testGpuId);
    REQUIRE(pHealthResponse->incidents[0].error.code == DCGM_FR_FAULTY_MEMORY);
}

TEST_CASE_METHOD(DcgmHealthWatchNvSwitchFixture, "DcgmHealthWatch::MonitorNvSwitchErrorCounts")
{
    long long const startTime = 0LL;
    long long const endTime   = 0LL;

    SECTION("Non-fatal: no errors returns PASS")
    {
        // Field returns OK but sample value is 0 → no incident
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_NON_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, false, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("Non-fatal: sample > 0 reports WARN incident")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 5;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_NON_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, false, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVSWITCH_NONFATAL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVSWITCH_NON_FATAL_ERROR);
    }

    SECTION("Fatal: no errors and all links up returns PASS")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);
        // All link states default to DcgmNvLinkLinkStateNotSupported (0), not Down

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("Fatal: sample > 0 reports FAIL incident")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 3;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVSWITCH_FATAL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVSWITCH_FATAL_ERROR);
    }

    SECTION("GetSamples failure is skipped via continue")
    {
        // GetSamples returns error → loop continues, no incident added
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_NO_DATA);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Blank sample value is skipped")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = DCGM_INT64_BLANK;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Fatal: GetEntityNvLinkLinkStatus failure returns error")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);
        mockNvSwitch.linkStatusRet = DCGM_ST_GENERIC_ERROR;

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("Fatal: one link down reports NVLINK_DOWN FAIL incident")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);
        mockNvSwitch.linkStates[7] = DcgmNvLinkLinkStateDown;

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVSWITCH_FATAL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_DOWN);
    }

    SECTION("Fatal: multiple links down reports multiple NVLINK_DOWN incidents")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);
        mockNvSwitch.linkStates[0]  = DcgmNvLinkLinkStateDown;
        mockNvSwitch.linkStates[10] = DcgmNvLinkLinkStateDown;
        mockNvSwitch.linkStates[20] = DcgmNvLinkLinkStateDown;

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, startTime, endTime, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 3);
        for (unsigned int i = 0; i < 3; i++)
        {
            REQUIRE(healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_FAIL);
            REQUIRE(healthResponse.incidents[i].system == DCGM_HEALTH_WATCH_NVSWITCH_FATAL);
            REQUIRE(healthResponse.incidents[i].error.code == DCGM_FR_NVLINK_DOWN);
        }
    }

    SECTION("Non-fatal does not call GetEntityNvLinkLinkStatus")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_NON_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);
        // Set link status to fail — if called, function would return error
        mockNvSwitch.linkStatusRet = DCGM_ST_GENERIC_ERROR;
        // Set a link down — if called, function would add an incident
        mockNvSwitch.linkStates[0] = DcgmNvLinkLinkStateDown;

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, false, testEntityGroupId, testSwitchId, startTime, endTime, response);
        // Non-fatal path skips GetEntityNvLinkLinkStatus entirely
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Blank startTime is filled in from current time")
    {
        // startTime=0 is blank; function computes now - 60s. Provide a sample with OK count.
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 2;
        mockNvSwitch.getSamples.SetGetSamplesResult(
            DCGM_FI_DEV_SXID_FATAL_ERROR, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorNvSwitchErrorCounts(
            healthWatch, true, testEntityGroupId, testSwitchId, 0LL, 0LL, response);
        REQUIRE(ret == DCGM_ST_OK);

        // Incident should be reported — the blank startTime fill-in did not prevent the call
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount >= 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVSWITCH_FATAL);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchMemRetiredPagesFixture, "DcgmHealthWatch::MonitorMemSbeDbeRetiredPages")
{
    SECTION("Zero pages: PASS")
    {
        SetDbeAndSbe(0, 0);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("SBE + DBE combined below limit: PASS")
    {
        // 30 + 30 = 60 < the max_retired_pages YAML threshold (63)
        SetDbeAndSbe(30, 30);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("SBE + DBE combined equals limit: FAIL with DCGM_FR_RETIRED_PAGES_LIMIT")
    {
        // 30 + 33 = 63 == the max_retired_pages YAML threshold
        SetDbeAndSbe(33, 30);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_RETIRED_PAGES_LIMIT);
    }

    SECTION("SBE + DBE combined exceeds limit: FAIL with DCGM_FR_RETIRED_PAGES_LIMIT")
    {
        // 40 + 30 = 70 > the max_retired_pages YAML threshold (63)
        SetDbeAndSbe(40, 30);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_RETIRED_PAGES_LIMIT);
    }

    SECTION("Blank DBE sample treated as zero in total")
    {
        // Blank DBE: only SBE contributes, total = 5 < 63
        dcgmcm_sample_t dbeSample = {};
        dbeSample.val.i64         = DCGM_INT64_BLANK;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeSample);
        dcgmcm_sample_t sbeSample = {};
        sbeSample.val.i64         = 5;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sbeSample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Blank SBE sample treated as zero in total")
    {
        // Blank SBE: only DBE contributes, total = 5 < 63
        dcgmcm_sample_t dbeSample = {};
        dbeSample.val.i64         = 5;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeSample);
        dcgmcm_sample_t sbeSample = {};
        sbeSample.val.i64         = DCGM_INT64_BLANK;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sbeSample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("DBE GetSamples fatal error returns error")
    {
        // Hard error on DBE query → function returns the error immediately
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("SBE GetSamples fatal error returns error")
    {
        // DBE query succeeds, SBE query fails with hard error
        dcgmcm_sample_t dbeSample = {};
        dbeSample.val.i64         = 0;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeSample);
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("DBE above soft limit, rate > 1 per week: FAIL with DCGM_FR_RETIRED_PAGES_DBE_LIMIT")
    {
        // DBE = 20 > the max_dbe_retired_pages_soft_limit YAML threshold (15),
        // total = 20 < 63 Week-ago DBE = 5, delta = 20 - 5 = 15 > 1 → FAIL
        dcgmcm_sample_t dbeCurrent = {};
        dbeCurrent.val.i64         = 20;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeCurrent);

        dcgmcm_sample_t sbeSample = {};
        sbeSample.val.i64         = 0;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sbeSample);

        dcgmcm_sample_t dbeWeekAgo = {};
        dbeWeekAgo.val.i64         = 5;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeWeekAgo);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_RETIRED_PAGES_DBE_LIMIT);
    }

    SECTION("DBE above soft limit, rate exactly 1 per week: PASS")
    {
        // delta = 20 - 19 = 1, not > 1, so no incident
        dcgmcm_sample_t dbeCurrent = {};
        dbeCurrent.val.i64         = 20;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeCurrent);

        dcgmcm_sample_t sbeSample = {};
        sbeSample.val.i64         = 0;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sbeSample);

        dcgmcm_sample_t dbeWeekAgo = {};
        dbeWeekAgo.val.i64         = 19;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeWeekAgo);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("DBE above soft limit, week-ago sample is blank: PASS (no incident)")
    {
        // Blank week-ago → function returns early with no incident
        dcgmcm_sample_t dbeCurrent = {};
        dbeCurrent.val.i64         = 20;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeCurrent);

        dcgmcm_sample_t sbeSample = {};
        sbeSample.val.i64         = 0;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sbeSample);

        dcgmcm_sample_t dbeWeekAgo = {};
        dbeWeekAgo.val.i64         = DCGM_INT64_BLANK;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, dbeWeekAgo);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("DBE at or below soft limit: week-ago query is not made")
    {
        // DBE = 15 == the max_dbe_retired_pages_soft_limit YAML threshold, not
        // > 15, so no week-ago check
        SetDbeAndSbe(15, 0);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("NO_DATA on DBE query: treated as zero, continues")
    {
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_NO_DATA);
        dcgmcm_sample_t sbeSample = {};
        sbeSample.val.i64         = 0;
        mockGetSamples.Enqueue(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sbeSample);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemSbeDbeRetiredPages(
            healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorGpuRecoveryAction")
{
    auto setAction = [&](dcgmReturn_t retCode, std::optional<int64_t> actionValue = std::nullopt) {
        dcgmcm_sample_t sample = {};
        if (actionValue)
        {
            sample.val.i64 = *actionValue;
        }
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_GPU_RECOVERY_ACTION, retCode, sample);
    };

    SECTION("NO_DATA returns OK with no incident")
    {
        setAction(DCGM_ST_NO_DATA);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("NOT_WATCHED returns OK with no incident")
    {
        setAction(DCGM_ST_NOT_WATCHED);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Hard error from GetLatestSample is propagated")
    {
        setAction(DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("Blank sample returns OK with no incident")
    {
        setAction(DCGM_ST_OK, DCGM_INT64_BLANK);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Out-of-range action value returns OK with no incident")
    {
        setAction(DCGM_ST_OK, 99);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("NONE: no incident")
    {
        setAction(DCGM_ST_OK, NVML_GPU_RECOVERY_ACTION_NONE);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("GPU_RESET: FAIL incident on DRIVER system")
    {
        setAction(DCGM_ST_OK, NVML_GPU_RECOVERY_ACTION_GPU_RESET);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_DRIVER);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_GPU_RECOVERY_RESET);
    }

    SECTION("NODE_REBOOT: FAIL incident on DRIVER system")
    {
        setAction(DCGM_ST_OK, NVML_GPU_RECOVERY_ACTION_NODE_REBOOT);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_DRIVER);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_GPU_RECOVERY_REBOOT);
    }

    SECTION("DRAIN_P2P: WARN incident on DRIVER system")
    {
        setAction(DCGM_ST_OK, NVML_GPU_RECOVERY_ACTION_DRAIN_P2P);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_DRIVER);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_GPU_RECOVERY_DRAIN_P2P);
    }

    SECTION("DRAIN_AND_RESET: WARN incident on DRIVER system")
    {
        setAction(DCGM_ST_OK, NVML_GPU_RECOVERY_ACTION_DRAIN_AND_RESET);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_DRIVER);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_GPU_RECOVERY_DRAIN_RESET);
    }

    SECTION("RECOVER_IMEX_DOMAIN: FAIL incident on DRIVER system")
    {
        setAction(DCGM_ST_OK, NVML_GPU_RECOVERY_ACTION_RECOVER_IMEX_DOMAIN);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorGpuRecoveryAction(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_DRIVER);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_GPU_RECOVERY_IMEX_DOMAIN);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorMem GetSamples sub-functions")
{
    using InvokeFn = dcgmReturn_t (*)(
        DcgmHealthWatch &, dcgm_field_entity_group_t, dcgm_field_eid_t, long long, long long, DcgmHealthResponse &);

    struct Params
    {
        const char *name;
        unsigned short fieldId;
        InvokeFn invoke;
        dcgmError_t errorCode;
        dcgmHealthWatchResults_t expectedHealth;
    };

    auto params = GENERATE(Params { "MonitorMemVolatileDbes",
                                    DCGM_FI_DEV_ECC_DBE_VOL_TOTAL,
                                    DcgmHealthWatchTestHelper::MonitorMemVolatileDbes,
                                    DCGM_FR_VOLATILE_DBE_DETECTED,
                                    DCGM_HEALTH_RESULT_FAIL },
                           Params { "MonitorMemRetiredPending",
                                    DCGM_FI_DEV_PAGE_RETIRED_PENDING,
                                    DcgmHealthWatchTestHelper::MonitorMemRetiredPending,
                                    DCGM_FR_PENDING_PAGE_RETIREMENTS,
                                    DCGM_HEALTH_RESULT_WARN },
                           Params { "MonitorMemRowRemapFailures",
                                    DCGM_FI_DEV_ROW_REMAP_FAILED,
                                    DcgmHealthWatchTestHelper::MonitorMemRowRemapFailures,
                                    DCGM_FR_ROW_REMAP_FAILURE,
                                    DCGM_HEALTH_RESULT_FAIL });

    auto setField = [&](dcgmReturn_t retCode, int64_t value = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = value;
        mockGetSamples.SetGetSamplesResult(params.fieldId, DCGM_ORDER_DESCENDING, retCode, s);
    };

    DYNAMIC_SECTION(params.name << ": NOT_WATCHED returns OK with no incident")
    {
        setField(DCGM_ST_NOT_WATCHED);

        dcgmReturn_t ret = params.invoke(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    DYNAMIC_SECTION(params.name << ": hard error is propagated")
    {
        setField(DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret = params.invoke(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    DYNAMIC_SECTION(params.name << ": blank sample returns OK with no incident")
    {
        setField(DCGM_ST_OK, DCGM_INT64_BLANK);

        dcgmReturn_t ret = params.invoke(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    DYNAMIC_SECTION(params.name << ": zero value returns OK with no incident")
    {
        setField(DCGM_ST_OK, 0);

        dcgmReturn_t ret = params.invoke(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    DYNAMIC_SECTION(params.name << ": non-zero value reports incident")
    {
        setField(DCGM_ST_OK, 1);

        dcgmReturn_t ret = params.invoke(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == params.expectedHealth);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].error.code == params.errorCode);
        if (params.errorCode == DCGM_FR_ROW_REMAP_FAILURE)
        {
            std::string const expectedMessage
                = "GPU " + std::to_string(testGpuId) + " had uncorrectable memory errors and row remapping failed.";
            CHECK(std::string_view(healthResponse.incidents[0].error.msg).find(expectedMessage)
                  != std::string_view::npos);
        }
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorMemRowRemapUncorrectable")
{
    auto setComputeCapability = [&](int majorVersion) {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = (majorVersion << 16) | 0;
        mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, DCGM_ST_OK, sample);
    };

    auto setField = [&](dcgmReturn_t retCode, std::optional<int64_t> value = std::nullopt) {
        dcgmcm_sample_t sample = {};
        if (value)
        {
            sample.val.i64 = *value;
        }
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_ROW_REMAP_UNCORRECTABLE_TOTAL, retCode, sample);
    };

    // Set mock architecture to Ampere by default so the function runs
    setComputeCapability(DcgmHealthWatchTestHelper::GetComputeCapabilityAmpere());

    SECTION("NO_DATA returns OK with no incident")
    {
        setField(DCGM_ST_NO_DATA);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemRowRemapUncorrectable(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("NOT_WATCHED returns OK with no incident")
    {
        setField(DCGM_ST_NOT_WATCHED);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemRowRemapUncorrectable(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Hard error is propagated")
    {
        setField(DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemRowRemapUncorrectable(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("Blank sample returns OK with no incident")
    {
        setField(DCGM_ST_OK, DCGM_INT64_BLANK);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemRowRemapUncorrectable(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Pre-Ampere architecture returns OK with no incident")
    {
        setComputeCapability(DcgmHealthWatchTestHelper::GetComputeCapabilityAmpere() - 1);
        setField(DCGM_ST_OK, static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxRowRemapUncorrectable)) + 1);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemRowRemapUncorrectable(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Under threshold returns OK with no incident")
    {
        setField(DCGM_ST_OK, static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxRowRemapUncorrectable)) - 1);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemRowRemapUncorrectable(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("At or above threshold reports WARN")
    {
        setField(DCGM_ST_OK, static_cast<int64_t>(GetThresholdValue(ErrorThresholds::c_maxRowRemapUncorrectable)));

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemRowRemapUncorrectable(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_UNCORRECTABLE_ROW_REMAP_LIMIT);
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorMemUnrepairableFlag")
{
    auto setField = [&](dcgmReturn_t retCode, std::optional<int64_t> value = std::nullopt) {
        dcgmcm_sample_t s = {};
        if (value)
        {
            s.val.i64 = *value;
        }
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_MEMORY_UNREPAIRABLE, retCode, s);
    };

    SECTION("NO_DATA returns OK with no incident")
    {
        setField(DCGM_ST_NO_DATA);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemUnrepairableFlag(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("NOT_WATCHED returns OK with no incident")
    {
        setField(DCGM_ST_NOT_WATCHED);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemUnrepairableFlag(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Hard error is propagated")
    {
        setField(DCGM_ST_GENERIC_ERROR);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemUnrepairableFlag(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("Blank sample returns OK with no incident")
    {
        setField(DCGM_ST_OK, DCGM_INT64_BLANK);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemUnrepairableFlag(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Zero flag returns OK with no incident")
    {
        setField(DCGM_ST_OK, 0);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemUnrepairableFlag(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Non-zero flag reports FAIL")
    {
        setField(DCGM_ST_OK, 1);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorMemUnrepairableFlag(
            healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FAULTY_MEMORY);
    }
}

// ---------------------------------------------------------------------------
// MonitorMem (orchestrator)
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorMem")
{
    // With no mock data configured, all GetSamples calls return NOT_WATCHED (sample=0),
    // and GetLatestSample for UnrepairableFlag returns OK with sample=0 — no incidents.

    SECTION("All sub-functions clean returns OK with no incidents")
    {
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorMem(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
        REQUIRE(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
    }

    SECTION("Volatile DBE error triggers FAIL incident")
    {
        dcgmcm_sample_t s = {};
        s.val.i64         = 2;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, s);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorMem(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);

        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_MEM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_VOLATILE_DBE_DETECTED);
    }

    SECTION("Sub-function hard error is propagated while other sub-functions still run")
    {
        // DBE volatile returns hard error — MonitorMem accumulates it but continues
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_GENERIC_ERROR);
        // Retired pending also has an incident — proves sub-functions after the error still run
        dcgmcm_sample_t s = {};
        s.val.i64         = 1;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_PAGE_RETIRED_PENDING, DCGM_ORDER_DESCENDING, DCGM_ST_OK, s);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorMem(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);

        response.PopulateHealthResponse(healthResponse);
        // The pending retirement incident from the later sub-function was still recorded
        REQUIRE(healthResponse.incidentCount >= 1);
        bool foundPending = false;
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            if (healthResponse.incidents[i].error.code == DCGM_FR_PENDING_PAGE_RETIREMENTS)
            {
                foundPending = true;
            }
        }
        REQUIRE(foundPending);
    }
}

// ---------------------------------------------------------------------------
// GetExpectedPcieReplayRate
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::GetExpectedPcieReplayRate")
{
    auto setGen = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_PCIE_LINK_GEN, ret, s);
    };
    auto setWidth = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_PCIE_LINK_WIDTH, ret, s);
    };

    SECTION("LINK_GEN returns NO_DATA")
    {
        setGen(DCGM_ST_NO_DATA);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_NO_DATA);
    }

    SECTION("LINK_GEN returns NOT_WATCHED")
    {
        setGen(DCGM_ST_NOT_WATCHED);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_NOT_WATCHED);
    }

    SECTION("LINK_GEN value is blank")
    {
        setGen(DCGM_ST_OK, DCGM_INT64_BLANK);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_NO_DATA);
    }

    SECTION("LINK_WIDTH returns NO_DATA")
    {
        setGen(DCGM_ST_OK, 4);
        setWidth(DCGM_ST_NO_DATA);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_NO_DATA);
    }

    SECTION("LINK_WIDTH value is blank")
    {
        setGen(DCGM_ST_OK, 4);
        setWidth(DCGM_ST_OK, DCGM_INT64_BLANK);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_NO_DATA);
    }

    SECTION("Gen1 4 lanes — rate == 1")
    {
        setGen(DCGM_ST_OK, 1);
        setWidth(DCGM_ST_OK, 4);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_OK);
        REQUIRE(rate == 1); // ceil(0.15 * 4) = 1
    }

    SECTION("Gen4 16 lanes — rate == 16")
    {
        setGen(DCGM_ST_OK, 4);
        setWidth(DCGM_ST_OK, 16);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_OK);
        REQUIRE(rate == 16); // ceil(0.96 * 16) = 16
    }

    SECTION("Gen5 16 lanes — rate == 31")
    {
        setGen(DCGM_ST_OK, 5);
        setWidth(DCGM_ST_OK, 16);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_OK);
        REQUIRE(rate == 31); // ceil(1.92 * 16) = 31
    }

    SECTION("Gen exceeds max — capped to gen6 rate")
    {
        setGen(DCGM_ST_OK, 99);
        setWidth(DCGM_ST_OK, 16);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_OK);
        REQUIRE(rate == 62); // ceil(3.84 * 16) = 62
    }

    SECTION("Hard error from GetLatestSample is propagated")
    {
        setGen(DCGM_ST_GENERIC_ERROR);
        int rate = 0;
        REQUIRE(DcgmHealthWatchTestHelper::GetExpectedPcieReplayRate(healthWatch, testEntityGroupId, testGpuId, rate)
                == DCGM_ST_GENERIC_ERROR);
    }
}

// ---------------------------------------------------------------------------
// MonitorPcie
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorPcie")
{
    constexpr long long kStart = 1000000LL;
    constexpr long long kEnd   = 2000000LL;

    auto setAsc = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_PCIE_REPLAY_TOTAL, DCGM_ORDER_ASCENDING, ret, s);
    };
    auto setDesc = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_PCIE_REPLAY_TOTAL, DCGM_ORDER_DESCENDING, ret, s);
    };
    auto setPcieGenWidth = [&](int64_t gen, int64_t width) {
        dcgmcm_sample_t g = {}, w = {};
        g.val.i64 = gen;
        w.val.i64 = width;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_PCIE_LINK_GEN, DCGM_ST_OK, g);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_PCIE_LINK_WIDTH, DCGM_ST_OK, w);
    };

    SECTION("Ascending GetSamples returns NO_DATA — OK, no incidents")
    {
        setAsc(DCGM_ST_NO_DATA);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Ascending GetSamples returns NOT_WATCHED — OK, no incidents")
    {
        setAsc(DCGM_ST_NOT_WATCHED);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Ascending value is blank — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, DCGM_INT64_BLANK);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Descending GetSamples returns NO_DATA after valid ascending — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, 100);
        setDesc(DCGM_ST_NO_DATA);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Descending value is blank — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, 100);
        setDesc(DCGM_ST_OK, DCGM_INT64_BLANK);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("GetExpectedPcieReplayRate returns NO_DATA — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, 0);
        setDesc(DCGM_ST_OK, 100);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_PCIE_LINK_GEN, DCGM_ST_NO_DATA);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Replay rate within expected limit — no incidents")
    {
        setAsc(DCGM_ST_OK, 0);
        setDesc(DCGM_ST_OK, 1); // delta = 1
        setPcieGenWidth(4, 16); // expected = ceil(0.96 * 16) = 16; 1 <= 16
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Replay rate exceeds expected — WARN with DCGM_FR_PCI_REPLAY_RATE")
    {
        setAsc(DCGM_ST_OK, 0);
        setDesc(DCGM_ST_OK, 20); // delta = 20
        setPcieGenWidth(4, 16);  // expected = 16; 20 > 16 → WARN
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_PCIE);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_PCI_REPLAY_RATE);
    }

    SECTION("Counter wrap (start > end) — delta still triggers WARN")
    {
        setAsc(DCGM_ST_OK, 20);
        setDesc(DCGM_ST_OK, 0); // delta = |0 - 20| = 20
        setPcieGenWidth(4, 16); // expected = 16; 20 > 16 → WARN
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_PCI_REPLAY_RATE);
    }

    SECTION("Ascending GetSamples returns hard error — propagated")
    {
        setAsc(DCGM_ST_GENERIC_ERROR);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPcie(healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }
}

// ---------------------------------------------------------------------------
// MonitorThermal
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorThermal")
{
    constexpr long long kStart = 1000000LL;
    constexpr long long kEnd   = 2000000LL;

    auto setAsc = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_THERMAL_VIOLATION, DCGM_ORDER_ASCENDING, ret, s);
    };
    auto setLatest = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_THERMAL_VIOLATION, ret, s);
    };

    SECTION("GetSamples returns NO_DATA — OK, no incidents")
    {
        setAsc(DCGM_ST_NO_DATA);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("GetSamples returns NOT_WATCHED — OK, no incidents")
    {
        setAsc(DCGM_ST_NOT_WATCHED);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Ascending value is blank — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, DCGM_INT64_BLANK);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("GetLatestSample returns NO_DATA — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, 100);
        setLatest(DCGM_ST_NO_DATA);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("GetLatestSample returns NOT_WATCHED — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, 100);
        setLatest(DCGM_ST_NOT_WATCHED);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("GetLatestSample value is blank — OK, no incidents")
    {
        setAsc(DCGM_ST_OK, 100);
        setLatest(DCGM_ST_OK, DCGM_INT64_BLANK);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Zero violation time (start == end) — no incidents")
    {
        setAsc(DCGM_ST_OK, 500);
        setLatest(DCGM_ST_OK, 500);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Positive violation time (end > start) — WARN with DCGM_FR_CLOCKS_EVENT_THERMAL")
    {
        setAsc(DCGM_ST_OK, 100);
        setLatest(DCGM_ST_OK, 200);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_THERMAL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_CLOCKS_EVENT_THERMAL);
    }

    SECTION("Counter wrap (start > end) — WARN")
    {
        setAsc(DCGM_ST_OK, 200);
        setLatest(DCGM_ST_OK, 100);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_CLOCKS_EVENT_THERMAL);
    }

    SECTION("GetSamples hard error is propagated")
    {
        setAsc(DCGM_ST_GENERIC_ERROR);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }
}

// ---------------------------------------------------------------------------
// MonitorPower
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorPower")
{
    constexpr long long kStart = 1000000LL;
    constexpr long long kEnd   = 2000000LL;

    auto setAsc = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_POWER_VIOLATION, DCGM_ORDER_ASCENDING, ret, s);
    };
    auto setDesc = [&](dcgmReturn_t ret, int64_t val = 0) {
        dcgmcm_sample_t s = {};
        s.val.i64         = val;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_POWER_VIOLATION, DCGM_ORDER_DESCENDING, ret, s);
    };

    SECTION("GPU entity with blank board power — WARN with DCGM_FR_POWER_UNREADABLE")
    {
        dcgmcm_sample_t board = {};
        board.val.d           = DCGM_FP64_BLANK;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_BOARD_POWER_WATTS, DCGM_ST_OK, board);
        setAsc(DCGM_ST_NO_DATA);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_POWER_UNREADABLE);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_POWER);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
    }

    SECTION("GPU entity with NOT_SUPPORTED board power — no POWER_UNREADABLE warning")
    {
        dcgmcm_sample_t board = {};
        board.val.d           = DCGM_FP64_NOT_SUPPORTED;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_BOARD_POWER_WATTS, DCGM_ST_OK, board);
        setAsc(DCGM_ST_NO_DATA);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Non-GPU entity skips board power check — no POWER_UNREADABLE warning")
    {
        dcgmcm_sample_t board = {};
        board.val.d           = DCGM_FP64_BLANK;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_BOARD_POWER_WATTS, DCGM_ST_OK, board);
        setAsc(DCGM_ST_NO_DATA);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorPower(healthWatch, DCGM_FE_SWITCH, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("POWER_VIOLATION ascending NO_DATA — OK, no incidents")
    {
        setAsc(DCGM_ST_NO_DATA);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("POWER_VIOLATION ascending NOT_WATCHED — OK, no incidents")
    {
        setAsc(DCGM_ST_NOT_WATCHED);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Ascending value is blank — no incidents")
    {
        setAsc(DCGM_ST_OK, DCGM_INT64_BLANK);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Descending NO_DATA after valid ascending — no incidents")
    {
        setAsc(DCGM_ST_OK, 100);
        setDesc(DCGM_ST_NO_DATA);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Zero violation time (start == end) — no incidents")
    {
        setAsc(DCGM_ST_OK, 500);
        setDesc(DCGM_ST_OK, 500);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Positive violation time — WARN with DCGM_FR_CLOCKS_EVENT_POWER")
    {
        setAsc(DCGM_ST_OK, 100);
        setDesc(DCGM_ST_OK, 300);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_POWER);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_CLOCKS_EVENT_POWER);
    }

    SECTION("Both board power unreadable and violation — two incidents")
    {
        dcgmcm_sample_t board = {};
        board.val.d           = DCGM_FP64_BLANK;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_BOARD_POWER_WATTS, DCGM_ST_OK, board);
        setAsc(DCGM_ST_OK, 100);
        setDesc(DCGM_ST_OK, 300);

        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 2);
    }

    SECTION("Ascending GetSamples hard error is propagated")
    {
        setAsc(DCGM_ST_GENERIC_ERROR);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorPower(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }
}

// ---------------------------------------------------------------------------
// MonitorCpuThermal
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorCpuThermal")
{
    constexpr long long kStart = 1000000LL;
    constexpr long long kEnd   = 2000000LL;

    auto makeSample = [](double d) {
        dcgmcm_sample_t s = {};
        s.val.d           = d;
        return s;
    };

    // Configure ascending GetSamples for all three CPU temp fields.
    auto setAllGetSamples = [&](double startTemp, double startWarn, double startCrit) {
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_CPU_TEMP_CELSIUS, DCGM_ORDER_ASCENDING, DCGM_ST_OK, makeSample(startTemp));
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_CPU_TEMP_WARNING_CELSIUS, DCGM_ORDER_ASCENDING, DCGM_ST_OK, makeSample(startWarn));
        mockGetSamples.SetGetSamplesResult(
            DCGM_FI_DEV_CPU_TEMP_CRITICAL_CELSIUS, DCGM_ORDER_ASCENDING, DCGM_ST_OK, makeSample(startCrit));
    };

    // Configure GetLatestSample for all three CPU temp fields.
    auto setAllLatestSamples = [&](double endTemp, double warnThresh, double critThresh) {
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_TEMP_CELSIUS, DCGM_ST_OK, makeSample(endTemp));
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_TEMP_WARNING_CELSIUS, DCGM_ST_OK, makeSample(warnThresh));
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_TEMP_CRITICAL_CELSIUS, DCGM_ST_OK, makeSample(critThresh));
    };

    SECTION("First GetSamples field returns NO_DATA — OK, no incidents")
    {
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_CPU_TEMP_CELSIUS, DCGM_ORDER_ASCENDING, DCGM_ST_NO_DATA);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("First ascending field value is blank — OK, no incidents")
    {
        dcgmcm_sample_t blankSample = {};
        blankSample.val.i64         = DCGM_INT64_BLANK;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_CPU_TEMP_CELSIUS, DCGM_ORDER_ASCENDING, DCGM_ST_OK, blankSample);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("First GetLatestSample field returns NO_DATA — OK, no incidents")
    {
        setAllGetSamples(70.0, 85.0, 95.0);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_TEMP_CELSIUS, DCGM_ST_NO_DATA);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Normal temperatures — no incidents")
    {
        setAllGetSamples(70.0, 85.0, 95.0);
        setAllLatestSamples(75.0, 85.0, 95.0);
        // avg=(70+75)/2=72.5 < 85 → no WARN; end=75 < 95 → no FAIL
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Average temp >= warning threshold — WARN with DCGM_FR_FIELD_THRESHOLD_DBL")
    {
        setAllGetSamples(85.0, 85.0, 95.0);
        setAllLatestSamples(87.0, 85.0, 95.0);
        // avg=(85+87)/2=86 >= 85 → WARN; end=87 < 95 → no FAIL
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_THERMAL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_THRESHOLD_DBL);
    }

    SECTION("End temp >= critical threshold — WARN and FAIL incidents")
    {
        setAllGetSamples(90.0, 85.0, 95.0);
        setAllLatestSamples(95.0, 85.0, 95.0);
        // avg=(90+95)/2=92.5 >= 85 → WARN; end=95 >= 95 → FAIL
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 2);
        bool foundWarn = false, foundFail = false;
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            if (healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_WARN)
                foundWarn = true;
            if (healthResponse.incidents[i].health == DCGM_HEALTH_RESULT_FAIL)
                foundFail = true;
        }
        REQUIRE(foundWarn);
        REQUIRE(foundFail);
    }

    SECTION("End temp >= critical but average below warning — only FAIL incident")
    {
        setAllGetSamples(50.0, 85.0, 95.0);
        setAllLatestSamples(95.0, 85.0, 95.0);
        // avg=(50+95)/2=72.5 < 85 → no WARN; end=95 >= 95 → FAIL
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_THRESHOLD_DBL);
    }

    SECTION("GetSamples hard error is propagated")
    {
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_CPU_TEMP_CELSIUS, DCGM_ORDER_ASCENDING, DCGM_ST_GENERIC_ERROR);
        dcgmReturn_t ret = DcgmHealthWatchTestHelper::MonitorCpuThermal(
            healthWatch, testEntityGroupId, testGpuId, kStart, kEnd, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }
}

// ---------------------------------------------------------------------------
// MonitorInforom
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorInforom")
{
    auto setField = [&](dcgmReturn_t ret, std::optional<int64_t> val = std::nullopt) {
        dcgmcm_sample_t s = {};
        if (val.has_value())
            s.val.i64 = *val;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_INFOROM_VALID, ret, s);
    };

    SECTION("Field not watched — OK, no incidents")
    {
        // Default mock returns NOT_WATCHED; CollectLatestInt64Sample maps to nullopt.
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorInforom(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Field returns NO_DATA — OK, no incidents")
    {
        setField(DCGM_ST_NO_DATA);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorInforom(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Field returns blank value — OK, no incidents")
    {
        setField(DCGM_ST_OK, DCGM_INT64_BLANK);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorInforom(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Field returns NOT_SUPPORTED — OK, no incidents")
    {
        setField(DCGM_ST_OK, DCGM_INT64_NOT_SUPPORTED);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorInforom(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Valid inforom (value == 1) — no incidents")
    {
        setField(DCGM_ST_OK, 1);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorInforom(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Corrupt inforom (value == 0) — WARN with DCGM_FR_CORRUPT_INFOROM")
    {
        setField(DCGM_ST_OK, 0);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorInforom(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_WARN);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_INFOROM);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_CORRUPT_INFOROM);
    }

    SECTION("GetLatestSample hard error is propagated")
    {
        setField(DCGM_ST_GENERIC_ERROR);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorInforom(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }
}

// ---------------------------------------------------------------------------
// MonitorCpuPower
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch::MonitorCpuPower")
{
    auto setPower = [&](dcgmReturn_t ret, double val = 0.0) {
        dcgmcm_sample_t s = {};
        s.val.d           = val;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_POWER_WATTS, ret, s);
    };
    auto setLimit = [&](dcgmReturn_t ret, double val = 0.0) {
        dcgmcm_sample_t s = {};
        s.val.d           = val;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_POWER_LIMIT_WATTS, ret, s);
    };

    SECTION("CPU_POWER_UTIL_CURRENT returns NO_DATA — OK, no incidents")
    {
        setPower(DCGM_ST_NO_DATA);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("CPU_POWER_UTIL_CURRENT value is blank — OK, no incidents")
    {
        dcgmcm_sample_t s = {};
        s.val.i64         = DCGM_INT64_BLANK;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_POWER_WATTS, DCGM_ST_OK, s);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("CPU_POWER_LIMIT returns NO_DATA — OK, no incidents")
    {
        setPower(DCGM_ST_OK, 100.0);
        setLimit(DCGM_ST_NO_DATA);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("CPU_POWER_LIMIT value is blank — OK, no incidents")
    {
        setPower(DCGM_ST_OK, 100.0);
        dcgmcm_sample_t s = {};
        s.val.i64         = DCGM_INT64_BLANK;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_CPU_POWER_LIMIT_WATTS, DCGM_ST_OK, s);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Power below limit — no incidents")
    {
        setPower(DCGM_ST_OK, 100.0);
        setLimit(DCGM_ST_OK, 200.0);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Power exactly at limit — FAIL with DCGM_FR_FIELD_THRESHOLD_DBL")
    {
        setPower(DCGM_ST_OK, 200.0);
        setLimit(DCGM_ST_OK, 200.0);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_POWER);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_FIELD_THRESHOLD_DBL);
    }

    SECTION("Power exceeds limit — FAIL")
    {
        setPower(DCGM_ST_OK, 250.0);
        setLimit(DCGM_ST_OK, 200.0);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
    }

    SECTION("GetLatestSample hard error is propagated")
    {
        setPower(DCGM_ST_GENERIC_ERROR);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorCpuPower(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }
}

// ---------------------------------------------------------------------------
// MonitorNVLinkStatus
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchGpuNvLinkFixture, "DcgmHealthWatch::MonitorNVLinkStatus")
{
    SECTION("Non-GPU entity group — returns OK, no incidents")
    {
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, DCGM_FE_SWITCH, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("GetEntityNvLinkLinkStatus returns error — propagated")
    {
        mockCtx.linkStatusRet = DCGM_ST_GENERIC_ERROR;
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    SECTION("All links NotSupported (default) — no incidents")
    {
        // linkStates is zero-initialized to DcgmNvLinkLinkStateNotSupported
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("All links Disabled — no incidents")
    {
        for (int i = 0; i < DCGM_NVLINK_MAX_LINKS_PER_GPU; ++i)
            mockCtx.linkStates[i] = DcgmNvLinkLinkStateDisabled;
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("One link Down, MIG disabled — FAIL with DCGM_FR_NVLINK_DOWN")
    {
        mockCtx.linkStates[3] = DcgmNvLinkLinkStateDown;
        dcgmcm_sample_t s     = {};
        s.val.i64             = 0; // MIG disabled
        mockCtx.latestSample.SetFieldSample(DCGM_FI_DEV_MIG_MODE, DCGM_ST_OK, s);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 1);
        REQUIRE(healthResponse.incidents[0].health == DCGM_HEALTH_RESULT_FAIL);
        REQUIRE(healthResponse.incidents[0].system == DCGM_HEALTH_WATCH_NVLINK);
        REQUIRE(healthResponse.incidents[0].error.code == DCGM_FR_NVLINK_DOWN);
    }

    SECTION("One link Down, MIG enabled — treated as disabled, no incidents")
    {
        mockCtx.linkStates[3] = DcgmNvLinkLinkStateDown;
        dcgmcm_sample_t s     = {};
        s.val.i64             = 1; // MIG enabled
        mockCtx.latestSample.SetFieldSample(DCGM_FI_DEV_MIG_MODE, DCGM_ST_OK, s);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Multiple links Down, MIG disabled — one FAIL per down link")
    {
        mockCtx.linkStates[0] = DcgmNvLinkLinkStateDown;
        mockCtx.linkStates[5] = DcgmNvLinkLinkStateDown;
        mockCtx.linkStates[9] = DcgmNvLinkLinkStateDown;
        dcgmcm_sample_t s     = {};
        s.val.i64             = 0; // MIG disabled
        mockCtx.latestSample.SetFieldSample(DCGM_FI_DEV_MIG_MODE, DCGM_ST_OK, s);

        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 3);
        for (unsigned int i = 0; i < healthResponse.incidentCount; i++)
        {
            REQUIRE(healthResponse.incidents[i].error.code == DCGM_FR_NVLINK_DOWN);
        }
    }

    SECTION("Link Up — no incidents")
    {
        mockCtx.linkStates[0] = DcgmNvLinkLinkStateUp;
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLinkStatus(healthWatch, testEntityGroupId, testGpuId, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }
}

// ---------------------------------------------------------------------------
// MonitorNVLink (orchestrator)
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(DcgmHealthWatchGetSamplesFixture, "DcgmHealthWatch::MonitorNVLink")
{
    // MockCoreCallbackSamplesLatestGpuInfo returns DCGM_ST_OK for unknown subcommands
    // (including GetEntityNvLinkLinkStatus), so all link states are zero = NotSupported.
    // All field data unconfigured → NOT_WATCHED/NO_DATA → no incidents.

    SECTION("All sub-methods clean — no incidents")
    {
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLink(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_OK);
        response.PopulateHealthResponse(healthResponse);
        REQUIRE(healthResponse.incidentCount == 0);
    }

    SECTION("Sub-method error is propagated — MonitorFabricFields returns error last")
    {
        // Trigger an error in MonitorFabricFields (4th of 5 sub-methods). MonitorNVLinkErrorFields
        // (5th) returns OK for unconfigured fields, so GENERIC_ERROR is the final return value.
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_FABRIC_HEALTH_MASK, DCGM_ST_GENERIC_ERROR);
        dcgmReturn_t ret
            = DcgmHealthWatchTestHelper::MonitorNVLink(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);
        REQUIRE(ret == DCGM_ST_GENERIC_ERROR);
    }

    for (auto const &testCase : ccUnavailableTestCases)
    {
        SECTION(std::string(testCase.name) + " with unknown arch - NVLink health does not abort")
        {
            // GetAllGpuInfo mock returns DCGM_CHIP_ARCH_UNKNOWN; skip unwatched NVLink5 fields cleanly.
            corePoster.getAllGpuInfoEnabled = false;
            mockLatestSample.SetFieldSample(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY, testCase.computeCapabilityRet);

            dcgmReturn_t ret
                = DcgmHealthWatchTestHelper::MonitorNVLink(healthWatch, testEntityGroupId, testGpuId, 0, 0, response);

            REQUIRE(ret == DCGM_ST_OK);
            response.PopulateHealthResponse(healthResponse);
            REQUIRE(healthResponse.incidentCount == 0);
        }
    }
}

TEST_CASE("DcgmHealthWatch string helpers")
{
    SECTION("GIVEN health systems WHEN names are requested THEN known values are mapped")
    {
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_PCIE) == "PCIe");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_NVLINK) == "NVLink");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_PMU) == "PMU");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_MCU) == "MCU");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_MEM) == "Memory");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_SM) == "SM");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_INFOROM) == "Inforom");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_THERMAL) == "Thermal");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_POWER) == "Power");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_DRIVER) == "Driver");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_NVSWITCH_NONFATAL)
              == "NVSwitch non-fatal errors");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_NVSWITCH_FATAL) == "NVSwitch fatal errors");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_CONNECTX) == "ConnectX");
        CHECK(DcgmHealthWatch::GetHealthSystemAsString(DCGM_HEALTH_WATCH_ALL) == "Unknown");
    }

    SECTION("GIVEN health results WHEN names are requested THEN known values are mapped")
    {
        CHECK(DcgmHealthWatch::GetHealthResultAsString(DCGM_HEALTH_RESULT_PASS) == "PASS");
        CHECK(DcgmHealthWatch::GetHealthResultAsString(DCGM_HEALTH_RESULT_WARN) == "WARNING");
        CHECK(DcgmHealthWatch::GetHealthResultAsString(DCGM_HEALTH_RESULT_FAIL) == "FAILURE");
        CHECK(DcgmHealthWatch::GetHealthResultAsString(static_cast<dcgmHealthWatchResults_t>(0xFFFFFFFF)) == "UNKNOWN");
    }

    SECTION("GIVEN entity groups WHEN names are requested THEN known values are mapped")
    {
        CHECK(std::string(EntityToString(DCGM_FE_GPU)) == "GPU");
        CHECK(std::string(EntityToString(DCGM_FE_VGPU)) == "VGPU");
        CHECK(std::string(EntityToString(DCGM_FE_SWITCH)) == "NvSwitch");
        CHECK(std::string(EntityToString(DCGM_FE_GPU_I)) == "GPU Instance");
        CHECK(std::string(EntityToString(DCGM_FE_GPU_CI)) == "Compute Instance");
        CHECK(std::string(EntityToString(DCGM_FE_LINK)) == "Link");
        CHECK(std::string(EntityToString(DCGM_FE_NONE)) == "Unknown");
    }
}

SCENARIO_METHOD(DcgmHealthWatchFixture,
                "DcgmHealthWatch: public watch-table operations expose configured state",
                "[health]")
{
    GIVEN("a group with no configured health watches")
    {
        dcgmHealthSystems_t systems = DCGM_HEALTH_WATCH_ALL;

        WHEN("the public watch query is made")
        {
            auto const ret = healthWatch.GetWatches(1, &systems);

            THEN("the query succeeds and reports an empty watch mask")
            {
                CHECK(ret == DCGM_ST_OK);
                CHECK(systems == static_cast<dcgmHealthSystems_t>(0));
            }
        }
    }

    GIVEN("a group with watch state installed through the existing test helper seam")
    {
        DcgmHealthWatchTestHelper::SetGroupWatchState(
            healthWatch, 1, static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_PCIE | DCGM_HEALTH_WATCH_MEM));
        dcgmHealthSystems_t systems = static_cast<dcgmHealthSystems_t>(0);

        WHEN("the group is queried and then removed through the public API")
        {
            auto const beforeRemove = healthWatch.GetWatches(1, &systems);
            healthWatch.OnGroupRemove(1);
            dcgmHealthSystems_t afterSystems = DCGM_HEALTH_WATCH_ALL;
            auto const afterRemove           = healthWatch.GetWatches(1, &afterSystems);

            THEN("the configured mask is visible before removal and cleared after removal")
            {
                CHECK(beforeRemove == DCGM_ST_OK);
                CHECK(systems == static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_PCIE | DCGM_HEALTH_WATCH_MEM));
                CHECK(afterRemove == DCGM_ST_OK);
                CHECK(afterSystems == static_cast<dcgmHealthSystems_t>(0));
            }
        }
    }

    GIVEN("the all-GPU group has no stored watch state")
    {
        WHEN("AttachGpus refreshes watches")
        {
            auto const ret = healthWatch.AttachGpus();

            THEN("the no-op refresh succeeds")
            {
                CHECK(ret == DCGM_ST_OK);
            }
        }
    }
}


SCENARIO_METHOD(DcgmHealthWatchGetSamplesFixture,
                "DcgmHealthWatch: public GPU monitoring aggregates subsystem outcomes",
                "[health]")
{
    GIVEN("mocked PCIe replay samples above threshold and a volatile DBE memory sample")
    {
        dcgmcm_sample_t sample = {};
        sample.val.i64         = 0;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_PCIE_REPLAY_TOTAL, DCGM_ORDER_ASCENDING, DCGM_ST_OK, sample);
        sample.val.i64 = 100;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_PCIE_REPLAY_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);

        sample.val.i64 = 4;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_PCIE_LINK_GEN, DCGM_ST_OK, sample);
        sample.val.i64 = 16;
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_PCIE_LINK_WIDTH, DCGM_ST_OK, sample);

        sample.val.i64 = 1;
        mockGetSamples.SetGetSamplesResult(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL, DCGM_ORDER_DESCENDING, DCGM_ST_OK, sample);

        WHEN("the public per-GPU monitor runs both watched subsystems")
        {
            auto const ret = healthWatch.MonitorWatchesForGpu(
                testGpuId,
                1,
                2,
                static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_PCIE | DCGM_HEALTH_WATCH_MEM),
                response);
            response.PopulateHealthResponse(healthResponse);

            THEN("successful collection reports both incidents and FAIL wins overall aggregation")
            {
                REQUIRE(ret == DCGM_ST_OK);
                REQUIRE(healthResponse.incidentCount == 2);
                CHECK(healthResponse.overallHealth == DCGM_HEALTH_RESULT_FAIL);

                bool sawPcieWarn = false;
                bool sawMemFail  = false;
                for (unsigned int i = 0; i < healthResponse.incidentCount; ++i)
                {
                    auto const &incident = healthResponse.incidents[i];
                    CHECK(incident.entityInfo.entityGroupId == DCGM_FE_GPU);
                    CHECK(incident.entityInfo.entityId == testGpuId);
                    sawPcieWarn
                        = sawPcieWarn
                          || (incident.system == DCGM_HEALTH_WATCH_PCIE && incident.health == DCGM_HEALTH_RESULT_WARN);
                    sawMemFail
                        = sawMemFail
                          || (incident.system == DCGM_HEALTH_WATCH_MEM && incident.health == DCGM_HEALTH_RESULT_FAIL);
                }
                CHECK(sawPcieWarn);
                CHECK(sawMemFail);
            }
        }
    }
}

TEST_CASE("DcgmHealthWatch reports only implemented health systems", "[health]")
{
    auto constexpr expected = static_cast<dcgmHealthSystems_t>(
        DCGM_HEALTH_WATCH_PCIE | DCGM_HEALTH_WATCH_NVLINK | DCGM_HEALTH_WATCH_MEM | DCGM_HEALTH_WATCH_INFOROM
        | DCGM_HEALTH_WATCH_THERMAL | DCGM_HEALTH_WATCH_POWER | DCGM_HEALTH_WATCH_DRIVER
        | DCGM_HEALTH_WATCH_NVSWITCH_NONFATAL | DCGM_HEALTH_WATCH_NVSWITCH_FATAL | DCGM_HEALTH_WATCH_CONNECTX
        | DCGM_HEALTH_WATCH_IMEX);

    auto constexpr supported = DcgmHealthWatch::GetSupportedSystems();

    CHECK(supported == expected);
    CHECK((supported & DCGM_HEALTH_WATCH_IMEX) != 0);
    CHECK((supported & DCGM_HEALTH_WATCH_PMU) == 0);
    CHECK((supported & DCGM_HEALTH_WATCH_MCU) == 0);
    CHECK((supported & DCGM_HEALTH_WATCH_SM) == 0);
    CHECK((supported & static_cast<dcgmHealthSystems_t>(0x4000)) == 0);
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture,
                "DcgmHealthWatch strict set accepts supported systems and ALL",
                "[health]")
{
    GIVEN("a recording health watch with an empty group")
    {
        SECTION("a supported mask is stored unchanged")
        {
            auto constexpr requested
                = static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_POWER | DCGM_HEALTH_WATCH_IMEX);
            auto const setResult           = healthWatch.SetWatchesStrict(20, requested, 9, 1000, 60.0);
            dcgmHealthSystems_t configured = static_cast<dcgmHealthSystems_t>(0);
            auto const getResult           = healthWatch.GetWatches(20, &configured);

            REQUIRE(setResult == DCGM_ST_OK);
            REQUIRE(getResult == DCGM_ST_OK);
            CHECK(configured == requested);
        }

        SECTION("ALL is stored as the supported mask")
        {
            auto const setResult           = healthWatch.SetWatchesStrict(21, DCGM_HEALTH_WATCH_ALL, 9, 1000, 60.0);
            dcgmHealthSystems_t configured = static_cast<dcgmHealthSystems_t>(0);
            auto const getResult           = healthWatch.GetWatches(21, &configured);

            REQUIRE(setResult == DCGM_ST_OK);
            REQUIRE(getResult == DCGM_ST_OK);
            CHECK(configured == DcgmHealthWatch::GetSupportedSystems());
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture,
                "DcgmHealthWatch strict set rejects unsupported bits without changing state",
                "[health]")
{
    GIVEN("a group with a supported watch already configured")
    {
        REQUIRE(healthWatch.SetWatchesStrict(22, DCGM_HEALTH_WATCH_POWER, 9, 1000, 60.0) == DCGM_ST_OK);
        auto const updatesBeforeReject = recordingContext.updateAllFieldsCalls;

        auto checkRejectedMask = [this, updatesBeforeReject](dcgmHealthSystems_t requested) {
            auto const setResult           = healthWatch.SetWatchesStrict(22, requested, 9, 1000, 60.0);
            dcgmHealthSystems_t configured = static_cast<dcgmHealthSystems_t>(0);
            auto const getResult           = healthWatch.GetWatches(22, &configured);

            CHECK(setResult == DCGM_ST_NOT_SUPPORTED);
            REQUIRE(getResult == DCGM_ST_OK);
            CHECK(configured == DCGM_HEALTH_WATCH_POWER);
            CHECK(recordingContext.updateAllFieldsCalls == updatesBeforeReject);
        };

        SECTION("an unknown-only mask is rejected")
        {
            checkRejectedMask(static_cast<dcgmHealthSystems_t>(0x4000));
        }

        SECTION("a mixed known and unknown mask is rejected")
        {
            checkRejectedMask(static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_POWER | 0x4000));
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture, "DcgmHealthWatch legacy set keeps the caller's raw mask", "[health]")
{
    GIVEN("a recording health watch with an empty group")
    {
        auto const checkLegacyMask = [this](dcgmHealthSystems_t requested) {
            auto const setResult           = healthWatch.SetWatches(23, requested, 9, 1000, 60.0);
            dcgmHealthSystems_t configured = static_cast<dcgmHealthSystems_t>(0);
            auto const getResult           = healthWatch.GetWatches(23, &configured);

            REQUIRE(setResult == DCGM_ST_OK);
            REQUIRE(getResult == DCGM_ST_OK);
            CHECK(configured == requested);
        };

        SECTION("an unknown-only mask is accepted and stored")
        {
            checkLegacyMask(static_cast<dcgmHealthSystems_t>(0x4000));
        }

        SECTION("a mixed known and unknown mask is accepted and stored")
        {
            checkLegacyMask(static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_POWER | 0x4000));
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchFixture,
                "DcgmHealthWatch: public watch state follows SetWatches and GetWatches",
                "[health]")
{
    GIVEN("a mock group containing one GPU and a PCIe plus memory watch mask")
    {
        mockLatestSample.SetupGpuNvLinks(1, false);
        auto const expectedSystems = static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_PCIE | DCGM_HEALTH_WATCH_MEM);
        dcgmHealthSystems_t queriedSystems = static_cast<dcgmHealthSystems_t>(0);

        WHEN("the watches are set through the public API and then queried")
        {
            auto const setRet = healthWatch.SetWatches(1, expectedSystems, 7, 1000000, 60.0);
            auto const getRet = healthWatch.GetWatches(1, &queriedSystems);

            THEN("the configured mask is returned without requiring hardware or NVML access")
            {
                CHECK(setRet == DCGM_ST_OK);
                CHECK(getRet == DCGM_ST_OK);
                CHECK(queriedSystems == expectedSystems);
            }
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchFixture,
                "DcgmHealthWatch: public per-GPU monitoring rejects invalid GPU inputs",
                "[health]")
{
    GIVEN("a health watch with mocked core callbacks")
    {
        WHEN("the GPU id is outside the public DCGM range")
        {
            auto const ret
                = healthWatch.MonitorWatchesForGpu(DCGM_MAX_NUM_DEVICES, 0, 0, DCGM_HEALTH_WATCH_MEM, response);
            response.PopulateHealthResponse(healthResponse);

            THEN("the call returns BADPARAM and leaves the response healthy")
            {
                CHECK(ret == DCGM_ST_BADPARAM);
                CHECK(healthResponse.incidentCount == 0);
                CHECK(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
            }
        }
    }

    GIVEN("a mocked detached GPU")
    {
        mockLatestSample.gpuStatus = DcgmEntityStatusDetached;

        WHEN("the public per-GPU monitor is invoked")
        {
            auto const ret = healthWatch.MonitorWatchesForGpu(testGpuId, 0, 0, DCGM_HEALTH_WATCH_MEM, response);
            response.PopulateHealthResponse(healthResponse);

            THEN("the lost-GPU status is returned without fabricating health incidents")
            {
                CHECK(ret == DCGM_ST_GPU_IS_LOST);
                CHECK(healthResponse.incidentCount == 0);
                CHECK(healthResponse.overallHealth == DCGM_HEALTH_RESULT_PASS);
            }
        }
    }
}


SCENARIO_METHOD(DcgmHealthWatchRecordingFixture,
                "DcgmHealthWatch: helper watch setters register expected fields",
                "[health]")
{
    GIVEN("a recording core callback and a health watcher")
    {
        DcgmWatcher watcher(DcgmWatcherTypeHealthWatch, 42);

        WHEN("CPU thermal watches are enabled below the minimum sample interval")
        {
            auto const ret
                = DcgmHealthWatchTestHelper::SetCpuThermal(healthWatch, DCGM_FE_CPU, 3, true, watcher, 1, 123.0);

            THEN("the CPU temperature fields are watched at the health-watch minimum interval")
            {
                CHECK(ret == DCGM_ST_OK);
                REQUIRE(recordingContext.fieldWatches.size() == 3);
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CPU, 3, DCGM_FI_DEV_CPU_TEMP_CELSIUS));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CPU, 3, DCGM_FI_DEV_CPU_TEMP_WARNING_CELSIUS));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CPU, 3, DCGM_FI_DEV_CPU_TEMP_CRITICAL_CELSIUS));
                CHECK(recordingContext.fieldWatches[0].monitorFreqUsec == 30000000LL);
                CHECK(recordingContext.fieldWatches[0].maxSampleAge == 123.0);
                CHECK(recordingContext.fieldWatches[0].connectionId == 42);
            }
        }

        WHEN("CPU power watches are enabled")
        {
            auto const ret
                = DcgmHealthWatchTestHelper::SetCpuPower(healthWatch, DCGM_FE_CPU, 4, true, watcher, 30000000LL, 456.0);

            THEN("the CPU power and limit fields are watched")
            {
                CHECK(ret == DCGM_ST_OK);
                REQUIRE(recordingContext.fieldWatches.size() == 2);
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CPU, 4, DCGM_FI_DEV_CPU_POWER_WATTS));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CPU, 4, DCGM_FI_DEV_CPU_POWER_LIMIT_WATTS));
            }
        }

        WHEN("ConnectX watches are enabled")
        {
            auto const ret = DcgmHealthWatchTestHelper::SetConnectX(
                healthWatch, DCGM_FE_CONNECTX, 7, true, watcher, 5000000LL, 60.0);

            THEN("the ConnectX health and uncorrectable error fields are watched")
            {
                CHECK(ret == DCGM_ST_OK);
                REQUIRE(recordingContext.fieldWatches.size() == 3);
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CONNECTX, 7, DCGM_FI_DEV_CONNECTX_HEALTH));
                CHECK(ContainsRecordedWatch(
                    recordingContext, DCGM_FE_CONNECTX, 7, DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS));
                CHECK(ContainsRecordedWatch(
                    recordingContext, DCGM_FE_CONNECTX, 7, DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY));
                CHECK(recordingContext.fieldWatches[0].monitorFreqUsec == 5000000LL);
            }
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture,
                "DcgmHealthWatch: helper watch setters handle disabled and failing collaborators",
                "[health]")
{
    GIVEN("a recording core callback and disabled helper invocations")
    {
        DcgmWatcher watcher(DcgmWatcherTypeHealthWatch, 19);

        WHEN("CPU and ConnectX helpers are asked to disable watches")
        {
            auto const thermalRet
                = DcgmHealthWatchTestHelper::SetCpuThermal(healthWatch, DCGM_FE_CPU, 1, false, watcher, 1, 1.0);
            auto const powerRet
                = DcgmHealthWatchTestHelper::SetCpuPower(healthWatch, DCGM_FE_CPU, 1, false, watcher, 1, 1.0);
            auto const connectXRet
                = DcgmHealthWatchTestHelper::SetConnectX(healthWatch, DCGM_FE_CONNECTX, 1, false, watcher, 1, 1.0);

            THEN("they succeed without adding field watches")
            {
                CHECK(thermalRet == DCGM_ST_OK);
                CHECK(powerRet == DCGM_ST_OK);
                CHECK(connectXRet == DCGM_ST_OK);
                CHECK(recordingContext.fieldWatches.empty());
            }
        }
    }

    GIVEN("a recording core callback that rejects field watches")
    {
        recordingContext.addFieldWatchRet = DCGM_ST_GENERIC_ERROR;
        DcgmWatcher watcher(DcgmWatcherTypeHealthWatch, 20);

        WHEN("CPU thermal helper tries to add its first field watch")
        {
            auto const ret
                = DcgmHealthWatchTestHelper::SetCpuThermal(healthWatch, DCGM_FE_CPU, 2, true, watcher, 1, 1.0);

            THEN("the collaborator error is returned and no later CPU thermal fields are attempted")
            {
                CHECK(ret == DCGM_ST_GENERIC_ERROR);
                REQUIRE(recordingContext.fieldWatches.size() == 1);
                CHECK(recordingContext.fieldWatches[0].fieldId == DCGM_FI_DEV_CPU_TEMP_CELSIUS);
            }
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture,
                "DcgmHealthWatch: NvSwitch watch helper records fatal and nonfatal fields",
                "[health]")
{
    GIVEN("two switch IDs and both NvSwitch health systems enabled")
    {
        DcgmWatcher watcher(DcgmWatcherTypeHealthWatch, 77);
        std::vector<unsigned int> switchIds { 5, 6 };
        auto const systems
            = static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_NVSWITCH_NONFATAL | DCGM_HEALTH_WATCH_NVSWITCH_FATAL);

        WHEN("the NvSwitch watches are set through the helper seam")
        {
            auto const ret = DcgmHealthWatchTestHelper::SetNvSwitchWatches(
                healthWatch, switchIds, systems, watcher, 9000000LL, 90.0);

            THEN("each switch receives both SXID watch fields")
            {
                CHECK(ret == DCGM_ST_OK);
                REQUIRE(recordingContext.fieldWatches.size() == 4);
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_SWITCH, 5, DCGM_FI_DEV_SXID_NON_FATAL_ERROR));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_SWITCH, 5, DCGM_FI_DEV_SXID_FATAL_ERROR));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_SWITCH, 6, DCGM_FI_DEV_SXID_NON_FATAL_ERROR));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_SWITCH, 6, DCGM_FI_DEV_SXID_FATAL_ERROR));
            }
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture, "DcgmHealthWatch: memory field labels are stable", "[health]")
{
    GIVEN("a health watch with recording callbacks")
    {
        WHEN("known and unknown memory fields are formatted")
        {
            auto const sbeLabel
                = DcgmHealthWatchTestHelper::MemFieldToString(healthWatch, DCGM_FI_DEV_ECC_SBE_VOL_TOTAL);
            auto const dbeLabel
                = DcgmHealthWatchTestHelper::MemFieldToString(healthWatch, DCGM_FI_DEV_ECC_DBE_VOL_TOTAL);
            auto const unknownLabel = DcgmHealthWatchTestHelper::MemFieldToString(healthWatch, 0);

            THEN("the public diagnostic strings distinguish SBE, DBE, and unknown fields")
            {
                CHECK(sbeLabel == "Volatile SBEs");
                CHECK(dbeLabel == "Volatile DBEs");
                CHECK(unknownLabel == "Error");
            }
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture,
                "DcgmHealthWatch: SetWatches routes safe non-GPU entity combinations",
                "[health]")
{
    GIVEN("a recording group containing CPU, ConnectX, NvSwitch, and ignored link entities")
    {
        recordingContext.groupEntities
            = { { DCGM_FE_CPU, 2 }, { DCGM_FE_CONNECTX, 3 }, { DCGM_FE_SWITCH, 4 }, { DCGM_FE_LINK, 5 } };
        auto const systems = static_cast<dcgmHealthSystems_t>(
            DCGM_HEALTH_WATCH_THERMAL | DCGM_HEALTH_WATCH_POWER | DCGM_HEALTH_WATCH_CONNECTX
            | DCGM_HEALTH_WATCH_NVSWITCH_NONFATAL | DCGM_HEALTH_WATCH_NVSWITCH_FATAL);
        dcgmHealthSystems_t queriedSystems = static_cast<dcgmHealthSystems_t>(0);

        WHEN("SetWatches is invoked through the public API")
        {
            auto const setRet = healthWatch.SetWatches(12, systems, 88, 1, 600.0);
            auto const getRet = healthWatch.GetWatches(12, &queriedSystems);

            THEN("the safe entity-specific fields are recorded and the configured watch mask is queryable")
            {
                CHECK(setRet == DCGM_ST_OK);
                CHECK(getRet == DCGM_ST_OK);
                CHECK(queriedSystems == systems);
                CHECK(recordingContext.updateAllFieldsCalls == 1);
                REQUIRE(recordingContext.fieldWatches.size() == 10);
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CPU, 2, DCGM_FI_DEV_CPU_TEMP_CELSIUS));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CPU, 2, DCGM_FI_DEV_CPU_POWER_LIMIT_WATTS));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_CONNECTX, 3, DCGM_FI_DEV_CONNECTX_HEALTH));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_SWITCH, 4, DCGM_FI_DEV_SXID_NON_FATAL_ERROR));
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_SWITCH, 4, DCGM_FI_DEV_SXID_FATAL_ERROR));
                CHECK(!ContainsRecordedWatch(recordingContext, DCGM_FE_LINK, 5, DCGM_FI_DEV_SXID_FATAL_ERROR));
            }
        }
    }

    GIVEN("a recording group lookup that fails")
    {
        recordingContext.getGroupEntitiesRet = DCGM_ST_BADPARAM;

        WHEN("SetWatches cannot resolve the group entities")
        {
            auto const ret = healthWatch.SetWatches(13, DCGM_HEALTH_WATCH_POWER, 0, 1, 1.0);

            THEN("the lookup failure is returned without recording field watches or updating fields")
            {
                CHECK(ret == DCGM_ST_BADPARAM);
                CHECK(recordingContext.fieldWatches.empty());
                CHECK(recordingContext.updateAllFieldsCalls == 0);
            }
        }
    }
}

SCENARIO("DcgmHealthWatch: every threshold fits the core transport")
{
    auto const &thresholds = GetThresholds();

    GIVEN("the thresholds the DCGM error-threshold YAML file declares")
    {
        THEN("the response the core proxy carries can hold all of them")
        {
            CHECK(thresholds.size() <= DCGM_CORE_MAX_THRESHOLDS);

            for (auto const &threshold : thresholds)
            {
                CAPTURE(threshold.name);
                CHECK(threshold.fieldIds.size() <= DCGM_CORE_THRESHOLD_MAX_FIELD_IDS);
                CHECK(threshold.name.size() < DCGM_CORE_THRESHOLD_NAME_LEN);
            }
        }
    }
}

SCENARIO_METHOD(DcgmHealthWatchFixture,
                "DcgmHealthWatch: construction tolerates unknown thresholds and requires known ones")
{
    auto thresholds = GetThresholds();

    GIVEN("thresholds that also declare an entry the health watches never read")
    {
        DcgmNs::ErrorThresholds::Threshold extra {};
        extra.name  = "a_threshold_only_nvvs_reads";
        extra.value = 7.0;
        thresholds.push_back(extra);

        WHEN("a health watch is constructed with them")
        {
            THEN("the entry is tolerated and construction succeeds")
            {
                CHECK_NOTHROW(DcgmHealthWatch(callbacks, thresholds));
            }
        }
    }

    GIVEN("thresholds missing an entry the health watches require")
    {
        std::erase_if(thresholds,
                      [](auto const &threshold) { return threshold.name == ErrorThresholds::c_maxRetiredPages; });

        WHEN("a health watch is constructed with them")
        {
            THEN("construction fails")
            {
                CHECK_THROWS_AS(DcgmHealthWatch(callbacks, thresholds), std::runtime_error);
            }
        }
    }
}

TEST_CASE_METHOD(DcgmHealthWatchFixture, "DcgmHealthWatch: a health check returns the first error it hits", "[health]")
{
    struct TestCase
    {
        std::string_view name;
        unsigned int numGpus;
        dcgmHealthSystems_t systems;
        // Read result for the IMEX domain status field (global check)
        dcgmReturn_t imexRet;
        // Read result for the InfoROM valid field, on every GPU
        dcgmReturn_t inforomRet;
        // Read result for the InfoROM valid field on GPU 0 only; DCGM_ST_OK means not set
        dcgmReturn_t gpu0InforomRet;
        // Read result for the GPU recovery action field, on every GPU
        dcgmReturn_t driverRet;
        dcgmReturn_t expected;
    };

    // Global checks such as IMEX run before the per-entity checks, which run in bit order (INFOROM before DRIVER).
    // A field read that returns DCGM_ST_NO_DATA gives the check no sample, so the check passes.
    constexpr auto imexAndDriver = static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_IMEX | DCGM_HEALTH_WATCH_DRIVER);
    constexpr auto inforomAndDriver
        = static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_INFOROM | DCGM_HEALTH_WATCH_DRIVER);
    auto const test = GENERATE_COPY(TestCase { "the IMEX check fails before the driver check passes",
                                               1,
                                               imexAndDriver,
                                               DCGM_ST_GENERIC_ERROR,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_OK,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_GENERIC_ERROR },
                                    TestCase { "the inforom check fails before the driver check passes",
                                               1,
                                               inforomAndDriver,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_GENERIC_ERROR,
                                               DCGM_ST_OK,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_GENERIC_ERROR },
                                    TestCase { "the inforom and driver checks both fail",
                                               1,
                                               inforomAndDriver,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_GENERIC_ERROR,
                                               DCGM_ST_OK,
                                               DCGM_ST_NVML_ERROR,
                                               DCGM_ST_GENERIC_ERROR },
                                    TestCase { "only the last check fails",
                                               1,
                                               inforomAndDriver,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_OK,
                                               DCGM_ST_NVML_ERROR,
                                               DCGM_ST_NVML_ERROR },
                                    TestCase { "every check passes",
                                               1,
                                               inforomAndDriver,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_OK,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_OK },
                                    TestCase { "the first GPU fails the inforom check that the second GPU passes",
                                               2,
                                               DCGM_HEALTH_WATCH_INFOROM,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_GENERIC_ERROR,
                                               DCGM_ST_NO_DATA,
                                               DCGM_ST_GENERIC_ERROR });

    DYNAMIC_SECTION(test.name)
    {
        mockLatestSample.SetupGpuNvLinks(test.numGpus, true);
        mockLatestSample.SetFieldSample(DCGM_FI_IMEX_DOMAIN_STATUS, test.imexRet);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_INFOROM_VALID, test.inforomRet);
        mockLatestSample.SetFieldSample(DCGM_FI_DEV_GPU_RECOVERY_ACTION, test.driverRet);
        if (test.gpu0InforomRet != DCGM_ST_OK)
        {
            mockLatestSample.SetEntityFieldReturnCode(0, DCGM_FI_DEV_INFOROM_VALID, test.gpu0InforomRet);
        }

        unsigned int const groupId = mockLatestSample.groupId;
        DcgmHealthWatchTestHelper::SetGroupWatchState(healthWatch, groupId, test.systems);

        // The first error is returned, or DCGM_ST_OK when every check passes
        CHECK(DcgmHealthWatchTestHelper::MonitorWatches(healthWatch, groupId, response) == test.expected);
    }
}

SCENARIO_METHOD(DcgmHealthWatchRecordingFixture,
                "DcgmHealthWatch: setting watches on a group with switches keeps a global watch error",
                "[health]")
{
    GIVEN("a group with a switch, where adding a field watch fails")
    {
        recordingContext.groupEntities    = { { DCGM_FE_SWITCH, 0 } };
        recordingContext.addFieldWatchRet = DCGM_ST_GENERIC_ERROR;

        WHEN("IMEX health is set, so the global IMEX watches fail and no switch watch is needed")
        {
            auto const ret = healthWatch.SetWatches(14, DCGM_HEALTH_WATCH_IMEX, 0, 1000000, 60.0);

            THEN("the global watch error is returned")
            {
                CHECK(ret == DCGM_ST_GENERIC_ERROR);
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_NONE, 0, DCGM_FI_IMEX_DOMAIN_STATUS));
            }
        }
    }

    GIVEN("a group with a switch, where the global and the switch field watches fail differently")
    {
        recordingContext.groupEntities                                 = { { DCGM_FE_SWITCH, 0 } };
        recordingContext.addFieldWatchRetByEntityGroup[DCGM_FE_NONE]   = DCGM_ST_GENERIC_ERROR;
        recordingContext.addFieldWatchRetByEntityGroup[DCGM_FE_SWITCH] = DCGM_ST_BADPARAM;

        WHEN("IMEX and NvSwitch fatal health are set")
        {
            auto const systems
                = static_cast<dcgmHealthSystems_t>(DCGM_HEALTH_WATCH_IMEX | DCGM_HEALTH_WATCH_NVSWITCH_FATAL);
            auto const ret = healthWatch.SetWatches(14, systems, 0, 1000000, 60.0);

            THEN("the global watch error, which came first, is returned")
            {
                CHECK(ret == DCGM_ST_GENERIC_ERROR);
                CHECK(ContainsRecordedWatch(recordingContext, DCGM_FE_SWITCH, 0, DCGM_FI_DEV_SXID_FATAL_ERROR));
            }
        }
    }

    GIVEN("a group with a switch, where the global field watches and the field update fail differently")
    {
        recordingContext.groupEntities                               = { { DCGM_FE_SWITCH, 0 } };
        recordingContext.addFieldWatchRetByEntityGroup[DCGM_FE_NONE] = DCGM_ST_GENERIC_ERROR;
        recordingContext.updateAllFieldsRet                          = DCGM_ST_TIMEOUT;

        WHEN("IMEX health is set")
        {
            auto const ret = healthWatch.SetWatches(14, DCGM_HEALTH_WATCH_IMEX, 0, 1000000, 60.0);

            THEN("the global watch error, which came first, is returned")
            {
                CHECK(ret == DCGM_ST_GENERIC_ERROR);
                CHECK(recordingContext.updateAllFieldsCalls == 1);
            }
        }
    }
}
