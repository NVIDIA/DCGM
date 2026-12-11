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

#include <DcgmCoreCommunication.h>
#include <DcgmGroupManager.h>
#include <DcgmProtocol.h>
#include <Defer.hpp>
#include <ScopedDcgmFields.hpp>
#include <dcgm_fields.h>

#include <array>
#include <cstddef>
#include <cstring>

namespace
{
struct CoreCommunicationFixture
{
    DcgmCacheManager cacheManager;
    HostEngineHandler hostEngine;
    DcgmGroupManager groupManager;
    DcgmCoreCommunication communication;

    CoreCommunicationFixture()
        : groupManager(&cacheManager, hostEngine, false)
    {
        communication.Init(&cacheManager, &groupManager);
    }
};

template <typename T>
void InitCoreHeader(T &msg, unsigned int subCommand, unsigned int version)
{
    msg.header.length     = sizeof(T);
    msg.header.moduleId   = DcgmModuleIdCore;
    msg.header.subCommand = subCommand;
    msg.header.version    = version;
}
} // namespace

TEST_CASE("DcgmCoreCommunication validates request preconditions")
{
    DcgmCoreCommunication communication;

    GIVEN("a null request")
    {
        WHEN("it is posted to core")
        {
            auto postResult    = PostRequestToCore(nullptr, &communication);
            auto processResult = communication.ProcessRequestInCore(nullptr);

            THEN("bad parameter is returned")
            {
                CHECK(postResult == DCGM_ST_BADPARAM);
                CHECK(processResult == DCGM_ST_BADPARAM);
            }
        }
    }

    GIVEN("a null poster")
    {
        dcgm_module_command_header_t header {};

        WHEN("a request is posted through the callback")
        {
            auto result = PostRequestToCore(&header, nullptr);

            THEN("bad parameter is returned")
            {
                CHECK(result == DCGM_ST_BADPARAM);
            }
        }
    }

    GIVEN("an uninitialized communicator")
    {
        dcgm_module_command_header_t header {};
        header.subCommand = DcgmCoreReqIdCMGetGpuIds;

        WHEN("a request is processed")
        {
            auto result = communication.ProcessRequestInCore(&header);

            THEN("uninitialized is returned")
            {
                CHECK(result == DCGM_ST_UNINITIALIZED);
            }
        }
    }

    GIVEN("an initialized communicator")
    {
        CoreCommunicationFixture fixture;

        dcgm_module_command_header_t header {};
        header.subCommand = 0xFFFFFFFF;

        WHEN("an unknown request is processed")
        {
            auto result = fixture.communication.ProcessRequestInCore(&header);

            THEN("the request is ignored")
            {
                CHECK(result == DCGM_ST_OK);
            }
        }
    }
}

TEST_CASE("DcgmCoreCommunication rejects known requests with version mismatches")
{
    CoreCommunicationFixture fixture;

    constexpr std::array subcommands {
        DcgmCoreReqIdCMGetGpuIds,
        DcgmCoreReqIdGetGpuStatus,
        DcgmCoreReqIdCMAreAllGpuIdsSameSku,
        DcgmCoreReqIdCMGetGpuCount,
        DcgmCoreReqIdCMAddFieldWatch,
        DcgmCoreReqIdCMGetInt64SummaryData,
        DcgmCoreReqIdCMGetLatestSample,
        DcgmCoreReqIdCMGetEntityNvLinkLinkStatus,
        DcgmCoreReqIdCMGetSamples,
        DcgmCoreReqIdCMGpuIdToNvmlIndex,
        DcgmCoreReqIdCMGetMultipleLatestLiveSamples,
        DcgmCoreReqIdCMRemoveFieldWatch,
        DcgmCoreReqIdCMGetAllGpuInfo,
        DcgmCoreReqIdCMAppendSamples,
        DcgmCoreReqIdCMSetValue,
        DcgmCoreReqIdCMNvmlIndexToGpuId,
        DcgmCoreReqIdCMUpdateAllFields,
        DcgmCoreReqIdGMVerifyAndUpdateGroupId,
        DcgmCoreReqIdGMGetGroupEntities,
        DcgmCoreReqIdGMAreAllTheSameSku,
        DcgmCoreReqIdGMGetGroupGpuIds,
        DcgmCoreReqIdLoggingGetSeverity,
        DcgmCoreReqIdSendModuleCommand,
        DcgmCoreReqIdSendRawMessage,
        DcgmCoreReqIdFGMPopulateFieldGroups,
        DcgmCoreReqIdNotifyRequestOfCompletion,
        DcgmCoreReqIdFGMGetFieldGroupFields,
        DcgmCoreReqIdGetMigInstanceEntityId,
        DcgmCoreReqIdGetMigUtilization,
        DcgmCoreReqMigIndicesForEntity,
        DcgmCoreReqGetServiceAccount,
        DcgmCoreReqPopulateMigHierarchy,
        DcgmCoreReqIdResourceReserve,
        DcgmCoreReqIdResourceFree,
        DcgmCoreReqIdChildProcessSpawn,
        DcgmCoreReqIdChildProcessStop,
        DcgmCoreReqIdChildProcessGetStatus,
        DcgmCoreReqIdChildProcessWait,
        DcgmCoreReqIdChildProcessDestroy,
        DcgmCoreReqIdChildProcessGetStdErrHandle,
        DcgmCoreReqIdChildProcessGetStdOutHandle,
        DcgmCoreReqIdChildProcessGetDataChannelHandle,
        DcgmCoreReqIdGetDriverVersion,
        DcgmCoreReqIdChildProcessManagerReset,
        DcgmCoreReqIdGetCudaVersion,
        DcgmCoreReqIdGetErrorThresholds,
        DcgmCoreReqIdGetErrorThresholdsChecksum,
    };

    for (auto subcommand : subcommands)
    {
        CAPTURE(subcommand);

        alignas(std::max_align_t) std::array<std::byte, DCGM_PROTO_MAX_MESSAGE_SIZE> buffer {};
        auto *header       = reinterpret_cast<dcgm_module_command_header_t *>(buffer.data());
        header->length     = DCGM_PROTO_MAX_MESSAGE_SIZE;
        header->moduleId   = DcgmModuleIdCore;
        header->subCommand = subcommand;
        header->version    = 0xDEADBEEF;

        CHECK(fixture.communication.ProcessRequestInCore(header) != DCGM_ST_OK);
    }
}

SCENARIO("DcgmCoreCommunication reports logger severity through core requests")
{
    CoreCommunicationFixture fixture;

    GIVEN("a severity request for an unknown logger category")
    {
        dcgmCoreGetSeverity_t request {};
        InitCoreHeader(request, DcgmCoreReqIdLoggingGetSeverity, dcgmCoreGetSeverity_version);
        request.request  = static_cast<loggerCategory_t>(0x7FFF);
        request.response = DcgmLoggingSeverityFatal;

        WHEN("the request is processed")
        {
            auto const result = fixture.communication.ProcessRequestInCore(&request.header);

            THEN("the response is explicitly marked unspecified")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(request.response == DcgmLoggingSeverityUnspecified);
            }
        }
    }
}

TEST_CASE("DcgmCoreCommunication processes fake GPU cache-manager requests")
{
    ScopedDcgmFields fields;

    DcgmCacheManager cacheManager;
    unsigned int const gpuId = cacheManager.AddFakeGpu();
    HostEngineHandler hostEngine;
    DcgmGroupManager groupManager(&cacheManager, hostEngine, false);

    DcgmCoreCommunication communication;
    communication.Init(&cacheManager, &groupManager);

    GIVEN("a fake GPU")
    {
        dcgmCoreGetGpuCount_t count {};
        InitCoreHeader(count, DcgmCoreReqIdCMGetGpuCount, dcgmCoreGetGpuCount_version);
        count.request.flag = 1;

        dcgmCoreGetGpuList_t list {};
        InitCoreHeader(list, DcgmCoreReqIdCMGetGpuIds, dcgmCoreGetGpuList_version);
        list.request.flag = 1;

        WHEN("count and list requests are processed")
        {
            auto countResult = communication.ProcessRequestInCore(&count.header);
            auto listResult  = communication.ProcessRequestInCore(&list.header);

            THEN("the fake GPU is reported")
            {
                REQUIRE(countResult == DCGM_ST_OK);
                CHECK(count.response.uintAnswer == 1);
                REQUIRE(listResult == DCGM_ST_OK);
                CHECK(list.response.ret == DCGM_ST_OK);
                REQUIRE(list.response.gpuCount == 1);
                CHECK(list.response.gpuIds[0] == gpuId);
            }
        }
    }

    GIVEN("a fake GPU")
    {
        dcgmCoreGetGpuStatus_t status {};
        InitCoreHeader(status, DcgmCoreReqIdGetGpuStatus, dcgmCoreGetGpuStatus_version);
        status.gpuId = gpuId;

        dcgmCoreQueryGpuInfo_t info {};
        InitCoreHeader(info, DcgmCoreReqIdCMGetAllGpuInfo, dcgmCoreQueryGpuInfo_version);

        WHEN("status and info requests are processed")
        {
            auto statusResult = communication.ProcessRequestInCore(&status.header);
            auto infoResult   = communication.ProcessRequestInCore(&info.header);

            THEN("cache state is returned")
            {
                REQUIRE(statusResult == DCGM_ST_OK);
                CHECK(status.status == DcgmEntityStatusFake);
                REQUIRE(infoResult == DCGM_ST_OK);
                CHECK(info.response.ret == DCGM_ST_OK);
                REQUIRE(info.response.infoCount == 1);
                CHECK(info.response.info[0].gpuId == gpuId);
                CHECK(info.response.info[0].status == DcgmEntityStatusFake);
            }
        }
    }

    GIVEN("a fake GPU")
    {
        dcgmCoreBasicQuery_t gpuToNvml {};
        InitCoreHeader(gpuToNvml, DcgmCoreReqIdCMGpuIdToNvmlIndex, dcgmCoreBasicQuery_version);
        gpuToNvml.request.entityId = gpuId;

        dcgmCoreBasicQuery_t nvmlToGpu {};
        InitCoreHeader(nvmlToGpu, DcgmCoreReqIdCMNvmlIndexToGpuId, dcgmCoreBasicQuery_version);
        nvmlToGpu.request.entityId = gpuId;

        dcgmCoreBasicQuery_t invalidGpuToNvml {};
        InitCoreHeader(invalidGpuToNvml, DcgmCoreReqIdCMGpuIdToNvmlIndex, dcgmCoreBasicQuery_version);
        invalidGpuToNvml.request.entityId = DCGM_MAX_NUM_DEVICES;

        dcgmCoreBasicQuery_t invalidNvmlToGpu {};
        InitCoreHeader(invalidNvmlToGpu, DcgmCoreReqIdCMNvmlIndexToGpuId, dcgmCoreBasicQuery_version);
        invalidNvmlToGpu.request.entityId = DCGM_MAX_NUM_DEVICES;

        WHEN("id and NVML index mappings are processed")
        {
            auto gpuToNvmlResult        = communication.ProcessRequestInCore(&gpuToNvml.header);
            auto nvmlToGpuResult        = communication.ProcessRequestInCore(&nvmlToGpu.header);
            auto invalidGpuToNvmlResult = communication.ProcessRequestInCore(&invalidGpuToNvml.header);
            auto invalidNvmlToGpuResult = communication.ProcessRequestInCore(&invalidNvmlToGpu.header);

            THEN("both valid directions resolve and invalid ids are rejected")
            {
                REQUIRE(gpuToNvmlResult == DCGM_ST_OK);
                CHECK(gpuToNvml.response.uintAnswer == gpuId);
                REQUIRE(nvmlToGpuResult == DCGM_ST_OK);
                CHECK(nvmlToGpu.response.uintAnswer == gpuId);
                CHECK(invalidGpuToNvmlResult == DCGM_ST_BADPARAM);
                CHECK(invalidNvmlToGpuResult == DCGM_ST_BADPARAM);
            }
        }
    }

    GIVEN("fake GPU ids")
    {
        dcgmCoreQueryGpuList_t sameSku {};
        InitCoreHeader(sameSku, DcgmCoreReqIdCMAreAllGpuIdsSameSku, dcgmCoreQueryGpuList_version);
        sameSku.request.gpuCount  = 1;
        sameSku.request.gpuIds[0] = gpuId;

        WHEN("SKU comparison is requested")
        {
            auto result = communication.ProcessRequestInCore(&sameSku.header);

            THEN("the result is true")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(sameSku.response.uintAnswer == 1);
            }
        }
    }
}


SCENARIO("DcgmCoreCommunication forwards cache watch, sample, summary, and bad input requests")
{
    ScopedDcgmFields fields;

    CoreCommunicationFixture fixture;

    GIVEN("a global string field watch with an injected sample")
    {
        dcgmCoreAddFieldWatch_v2 watch {};
        InitCoreHeader(watch, DcgmCoreReqIdCMAddFieldWatch, dcgmCoreAddFieldWatch_version2);
        watch.request.entityGroupId       = DCGM_FE_NONE;
        watch.request.entityId            = 0;
        watch.request.fieldId             = DCGM_FI_SYSTEM_DRIVER_VERSION;
        watch.request.monitorFreqUsec     = 1000;
        watch.request.maxSampleAge        = 60.0;
        watch.request.maxKeepSamples      = 4;
        watch.request.watcherType         = DcgmWatcherTypeClient;
        watch.request.connectionId        = 333;
        watch.request.subscribeForUpdates = false;
        watch.request.updateOnFirstWatch  = false;

        REQUIRE(fixture.communication.ProcessRequestInCore(&watch.header) == DCGM_ST_OK);
        REQUIRE(watch.ret == DCGM_ST_OK);
        REQUIRE(watch.response.wereFirstWatcher);

        char injectedString[] = "driver-core-test";
        dcgmcm_sample_t injected {};
        injected.timestamp    = timelib_usecSince1970() + 1000000;
        injected.val.str      = injectedString;
        injected.val2.ptrSize = std::strlen(injected.val.str) + 1;
        REQUIRE(fixture.cacheManager.InjectSamples(DCGM_FE_NONE, 0, DCGM_FI_SYSTEM_DRIVER_VERSION, &injected, 1)
                == DCGM_ST_OK);

        WHEN("the latest sample is requested with both response formats")
        {
            dcgmCoreGetLatestSample_t latest {};
            InitCoreHeader(latest, DcgmCoreReqIdCMGetLatestSample, dcgmCoreGetLatestSample_version);
            latest.request.entityGroupId    = DCGM_FE_NONE;
            latest.request.entityId         = 0;
            latest.request.fieldId          = DCGM_FI_SYSTEM_DRIVER_VERSION;
            latest.request.populateSamples  = true;
            latest.request.populateFvBuffer = true;

            auto const result = fixture.communication.ProcessRequestInCore(&latest.header);
            DcgmNs::Defer freeLatest(
                [&] { fixture.cacheManager.FreeSamples(&latest.response.sample, 1, DCGM_FI_SYSTEM_DRIVER_VERSION); });

            THEN("the core response contains the latest sample in both response formats")
            {
                REQUIRE(result == DCGM_ST_OK);
                REQUIRE(latest.response.ret == DCGM_ST_OK);
                REQUIRE(latest.response.sample.val.str != nullptr);
                CHECK(std::strcmp(latest.response.sample.val.str, "driver-core-test") == 0);
                CHECK(latest.response.sample.timestamp == injected.timestamp);
                CHECK(latest.response.bufferSize > 0);
            }
        }

        WHEN("the global field watch is removed through core communication")
        {
            dcgmCoreRemoveFieldWatch_t remove {};
            InitCoreHeader(remove, DcgmCoreReqIdCMRemoveFieldWatch, dcgmCoreRemoveFieldWatch_version);
            remove.request.entityGroupId = DCGM_FE_NONE;
            remove.request.entityId      = 0;
            remove.request.fieldId       = DCGM_FI_SYSTEM_DRIVER_VERSION;
            remove.request.clearCache    = true;
            remove.request.watcherType   = DcgmWatcherTypeClient;
            remove.request.connectionId  = 333;

            auto const result = fixture.communication.ProcessRequestInCore(&remove.header);

            THEN("the cache watch is removed")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(remove.ret == DCGM_ST_OK);

                dcgmCacheManagerFieldInfo_v4_t fieldInfo {};
                fieldInfo.version = dcgmCacheManagerFieldInfo_version4;
                fieldInfo.fieldId = DCGM_FI_SYSTEM_DRIVER_VERSION;
                REQUIRE(fixture.cacheManager.GetCacheManagerFieldInfo(&fieldInfo) == DCGM_ST_OK);
                CHECK((fieldInfo.flags & DCGM_CMI_F_WATCHED) == 0);
                CHECK(fieldInfo.numWatchers == 0);
            }
        }
    }

    GIVEN("fake GPU integer samples in the cache")
    {
        unsigned int const gpuId = fixture.cacheManager.AddFakeGpu();
        timelib64_t const t0     = timelib_usecSince1970() + 1000000;
        dcgmcm_sample_t samples[3] {};
        samples[0].timestamp = t0;
        samples[0].val.i64   = 10;
        samples[1].timestamp = t0 + 10;
        samples[1].val.i64   = 20;
        samples[2].timestamp = t0 + 20;
        samples[2].val.i64   = 40;
        REQUIRE(fixture.cacheManager.InjectSamples(DCGM_FE_GPU, gpuId, DCGM_FI_DEV_ECC_MODE, samples, 3) == DCGM_ST_OK);

        WHEN("a bounded descending sample range is requested through core communication")
        {
            dcgmcm_sample_t returned[2] {};
            dcgmCoreGetSamples_t request {};
            InitCoreHeader(request, DcgmCoreReqIdCMGetSamples, dcgmCoreGetSamples_version);
            request.request.entityGroupId = DCGM_FE_GPU;
            request.request.entityId      = gpuId;
            request.request.fieldId       = DCGM_FI_DEV_ECC_MODE;
            request.request.startTime     = t0;
            request.request.endTime       = t0 + 20;
            request.request.maxSamples    = 2;
            request.request.order         = DCGM_ORDER_DESCENDING;
            request.response.samples      = returned;

            auto const result = fixture.communication.ProcessRequestInCore(&request.header);

            THEN("the module response contains the requested samples in descending order")
            {
                REQUIRE(result == DCGM_ST_OK);
                REQUIRE(request.response.ret == DCGM_ST_OK);
                REQUIRE(request.response.numSamples == 2);
                CHECK(returned[0].val.i64 == 40);
                CHECK(returned[1].val.i64 == 20);
            }
        }

        WHEN("integer summary data is requested through core communication")
        {
            dcgmCoreGetInt64SummaryData_t summary {};
            InitCoreHeader(summary, DcgmCoreReqIdCMGetInt64SummaryData, dcgmCoreGetInt64SummaryData_version);
            summary.request.entityGroupId = DCGM_FE_GPU;
            summary.request.entityId      = gpuId;
            summary.request.fieldId       = DCGM_FI_DEV_ECC_MODE;
            summary.request.summaryCount  = 3;
            summary.request.summaries[0]  = DcgmcmSummaryTypeMinimum;
            summary.request.summaries[1]  = DcgmcmSummaryTypeMaximum;
            summary.request.summaries[2]  = DcgmcmSummaryTypeCount;
            summary.request.startTime     = t0;
            summary.request.endTime       = t0 + 20;

            auto const result = fixture.communication.ProcessRequestInCore(&summary.header);

            THEN("the module response contains the requested summaries")
            {
                REQUIRE(result == DCGM_ST_OK);
                REQUIRE(summary.response.ret == DCGM_ST_OK);
                CHECK(summary.response.summaryValues[0] == 10);
                CHECK(summary.response.summaryValues[1] == 40);
                CHECK(summary.response.summaryValues[2] == 3);
            }
        }
    }
}
