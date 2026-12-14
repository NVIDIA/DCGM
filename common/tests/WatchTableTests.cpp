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
#include <DcgmWatchTable.h>
#include <ScopedDcgmFields.hpp>
#include <dcgm_fields.h>
#include <dcgm_structs.h>

#include <catch2/catch_all.hpp>
#include <string>


TEST_CASE("WatchTable: adding a few watches")
{
    DcgmWatchTable wt;
    REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                          0,
                          DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                          DcgmWatcher(DcgmWatcherTypeCacheManager),
                          10000,
                          1000000,
                          false)
            == true);
    REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 10000);
    REQUIRE(wt.GetMaxAgeUsec(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 1000000);
    REQUIRE(wt.GetIsSubscribed(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == false);
    REQUIRE(wt.AddWatcher(
                DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS, DcgmWatcher(DcgmWatcherTypeClient), 1000, 1000000, true)
            == false);
    REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 1000);
    REQUIRE(wt.GetMaxAgeUsec(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 1000000);
    REQUIRE(wt.GetIsSubscribed(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == true);

    wt.ClearWatches();
    REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                          0,
                          DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                          DcgmWatcher(DcgmWatcherTypeCacheManager),
                          10000,
                          1000000,
                          false)
            == true);
    REQUIRE(wt.ClearEntityWatches(DCGM_FE_GPU, 0) == DCGM_ST_OK);
    REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                          0,
                          DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                          DcgmWatcher(DcgmWatcherTypeCacheManager),
                          1000,
                          1000000,
                          false)
            == true);
    REQUIRE(wt.AddWatcher(DCGM_FE_SWITCH,
                          0,
                          DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                          DcgmWatcher(DcgmWatcherTypeCacheManager),
                          10000,
                          1000000,
                          false)
            == true);
    REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 1000);
    REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_SWITCH, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 10000);
    REQUIRE(wt.ClearEntityWatches(DCGM_FE_GPU, 0) == DCGM_ST_OK);
    REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_GPU, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 0);
    REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_SWITCH, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 10000);
    REQUIRE(wt.ClearEntityWatches(DCGM_FE_SWITCH, 0) == DCGM_ST_OK);
    REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_SWITCH, 0, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 0);
}

TEST_CASE("WatchTable: RemoveConnectionWatches")
{
    DcgmWatchTable wt;
    std::unordered_map<int, std::vector<unsigned short>> postWatchInfo;

    for (unsigned int i = 0; i < 4; i++)
    {
        REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                              i,
                              DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                              DcgmWatcher(DcgmWatcherTypeClient, 1),
                              10000,
                              1000000,
                              false)
                == true);
        REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                              i,
                              DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                              DcgmWatcher(DcgmWatcherTypeClient, 2),
                              5000,
                              1000000,
                              false)
                == false);
        REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                              i,
                              DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                              DcgmWatcher(DcgmWatcherTypeClient, 3),
                              1000,
                              1000000,
                              false)
                == false);

        REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_GPU, i, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 1000);
    }

    REQUIRE(wt.RemoveConnectionWatches(3, nullptr) == DCGM_ST_OK);
    for (unsigned int i = 0; i < 4; i++)
    {
        REQUIRE(wt.GetUpdateIntervalUsec(DCGM_FE_GPU, i, DCGM_FI_DEV_GPU_TEMP_CELSIUS) == 5000);
    }

    // Make sure postWatchInfo isn't populated while it is still watched
    REQUIRE(wt.RemoveConnectionWatches(2, &postWatchInfo) == DCGM_ST_OK);
    REQUIRE(postWatchInfo.size() == 0);
    REQUIRE(wt.RemoveConnectionWatches(1, &postWatchInfo) == DCGM_ST_OK);
    REQUIRE(postWatchInfo.size() == 4);
    for (size_t i = 0; i < postWatchInfo.size(); i++)
    {
        REQUIRE(postWatchInfo[i].size() == 1);
        REQUIRE(postWatchInfo[i][0] == DCGM_FI_DEV_GPU_TEMP_CELSIUS);
    }
}

TEST_CASE("WatchTable: GetFieldsToUpdate")
{
    DcgmWatchTable wt;
    ScopedDcgmFields fields;
    for (unsigned int i = 0; i < 4; i++)
    {
        REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                              i,
                              DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                              DcgmWatcher(DcgmWatcherTypeCacheManager, 1),
                              10,
                              1000000,
                              false)
                == true);
        REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                              i,
                              DCGM_FI_DEV_MEMORY_TEMP_CELSIUS,
                              DcgmWatcher(DcgmWatcherTypeCacheManager, 1),
                              1000000,
                              1000000,
                              false)
                == true);
        REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                              i,
                              DCGM_FI_DEV_SXID_NON_FATAL_ERROR,
                              DcgmWatcher(DcgmWatcherTypeCacheManager, 1),
                              100,
                              1000000,
                              false)
                == true);
        REQUIRE(wt.AddWatcher(DCGM_FE_GPU,
                              i,
                              DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO,
                              DcgmWatcher(DcgmWatcherTypeCacheManager, 1),
                              1,
                              1000000,
                              false)
                == true);
    }

    timelib64_t minUpdateInterval = 0;
    timelib64_t maxUpdateInterval = 0;
    wt.GetMinAndMaxUpdateInterval(minUpdateInterval, maxUpdateInterval);
    REQUIRE(minUpdateInterval == 1);
    REQUIRE(maxUpdateInterval == 1000000);

    std::vector<dcgm_field_update_info_t> toUpdate;
    timelib64_t now                = timelib_usecSince1970();
    timelib64_t earliestNextUpdate = 0;

    // Make sure we only get the NvSwitch fields
    REQUIRE(wt.GetFieldsToUpdate(DcgmModuleIdNvSwitch, now, toUpdate, earliestNextUpdate) == DCGM_ST_OK);
    REQUIRE(toUpdate.size() == 4);
    for (size_t i = 0; i < toUpdate.size(); i++)
    {
        CHECK(toUpdate[i].fieldMeta->fieldId == DCGM_FI_DEV_SXID_NON_FATAL_ERROR);
    }
    CHECK(earliestNextUpdate == now + 100);

    // Now make sure we get the profiling ones
    toUpdate.clear();
    earliestNextUpdate = 0;
    REQUIRE(wt.GetFieldsToUpdate(DcgmModuleIdProfiling, now, toUpdate, earliestNextUpdate) == DCGM_ST_OK);
    REQUIRE(toUpdate.size() == 4);
    for (size_t i = 0; i < toUpdate.size(); i++)
    {
        CHECK(toUpdate[i].fieldMeta->fieldId == DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO);
    }
    CHECK(earliestNextUpdate == now + 1);

    // Now make sure we get the core ones
    toUpdate.clear();
    earliestNextUpdate = 0;
    REQUIRE(wt.GetFieldsToUpdate(DcgmModuleIdCore, now, toUpdate, earliestNextUpdate) == DCGM_ST_OK);
    REQUIRE(toUpdate.size() == 8);
    unsigned int gpuTempCount  = 0;
    unsigned int memTempCount  = 0;
    unsigned int grActiveCount = 0;
    for (size_t i = 0; i < toUpdate.size(); i++)
    {
        if (toUpdate[i].fieldMeta->fieldId == DCGM_FI_DEV_GPU_TEMP_CELSIUS)
        {
            gpuTempCount++;
        }
        else if (toUpdate[i].fieldMeta->fieldId == DCGM_FI_DEV_MEMORY_TEMP_CELSIUS)
        {
            memTempCount++;
        }
        else if (toUpdate[i].fieldMeta->fieldId == DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO)
        {
            grActiveCount++;
        }
    }
    CHECK(gpuTempCount == 4);
    CHECK(memTempCount == 4);
    CHECK(grActiveCount
          == 0); /* This is expected because the section before this already updated the profiling fields */
    CHECK(earliestNextUpdate == now + 1); /* Expects, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, which updates every usec */
}

TEST_CASE("WatchTable: Removing watches recalculates updateInterval")
{
    DcgmWatchTable wt;
    ScopedDcgmFields fields;

    const unsigned int gpuId      = 0;
    const unsigned int maxAgeUsec = 1000000;
    std::unordered_map<timelib64_t, DcgmWatcher> watchers;

    for (timelib64_t updateIntervalUsec = 1; updateIntervalUsec <= 4; updateIntervalUsec++)
    {
        watchers[updateIntervalUsec] = DcgmWatcher(DcgmWatcherTypeCacheManager, updateIntervalUsec);
        wt.AddWatcher(DCGM_FE_GPU,
                      gpuId,
                      updateIntervalUsec,
                      watchers[updateIntervalUsec],
                      updateIntervalUsec,
                      maxAgeUsec,
                      false);
    }

    timelib64_t minUpdateInterval = 0;
    timelib64_t maxUpdateInterval = 0;

    wt.GetMinAndMaxUpdateInterval(minUpdateInterval, maxUpdateInterval);
    CHECK(minUpdateInterval == 1);
    CHECK(maxUpdateInterval == 4);

    // Remove the updateIntervalUsec = 1 watcher
    wt.RemoveWatcher(DCGM_FE_GPU, gpuId, 1, watchers[1], nullptr);
    wt.GetMinAndMaxUpdateInterval(minUpdateInterval, maxUpdateInterval);
    CHECK(minUpdateInterval == 2);
    CHECK(maxUpdateInterval == 4);

    // Remove the updateIntervalUsec = 4 watcher
    wt.RemoveWatcher(DCGM_FE_GPU, gpuId, 4, watchers[4], nullptr);
    wt.GetMinAndMaxUpdateInterval(minUpdateInterval, maxUpdateInterval);
    CHECK(minUpdateInterval == 2);
    CHECK(maxUpdateInterval == 3);
}

SCENARIO("WatchTable: ConnectX bandwidth follows legacy speed watch routing")
{
    auto const fieldId = GENERATE(DCGM_FI_DEV_CONNECTX_ACTIVE_PCIE_LINK_SPEED,
                                  DCGM_FI_DEV_CONNECTX_EXPECT_PCIE_LINK_SPEED,
                                  DCGM_FI_DEV_CONNECTX_ACTIVE_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND,
                                  DCGM_FI_DEV_CONNECTX_EXPECT_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND);
    CAPTURE(fieldId);
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(fieldId, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(fieldId, DcgmModuleIdNvSwitch));
}

TEST_CASE("WatchTable: NvSwitch module owns fields outside the historical ID block")
{
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS, DcgmModuleIdNvSwitch));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_VOLTAGE_MVOLT, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_VOLTAGE_MVOLT, DcgmModuleIdNvSwitch));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_IDDQ_AMPS, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_IDDQ_AMPS, DcgmModuleIdNvSwitch));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_IDDQ_REV_AMPS, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_IDDQ_REV_AMPS, DcgmModuleIdNvSwitch));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_IDDQ_DVDD_AMPS, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_IDDQ_DVDD_AMPS, DcgmModuleIdNvSwitch));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL, DcgmModuleIdNvSwitch));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL, DcgmModuleIdCore));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL, DcgmModuleIdNvSwitch));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVLINK_RX_BYTES_PER_SECOND, DcgmModuleIdCore));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVLINK_RX_BYTES_PER_SECOND, DcgmModuleIdNvSwitch));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_GPU_TEMP_CELSIUS, DcgmModuleIdCore));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_GPU_TEMP_CELSIUS, DcgmModuleIdNvSwitch));
}

TEST_CASE("WatchTable: profiling module owns ratio fields outside the historical ID block")
{
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_PROF_HOSTMEM_CACHE_HIT_RATIO, DcgmModuleIdProfiling));
}

SCENARIO("WatchTable: Sysmon owns the Hertz CPU clock field")
{
    ScopedDcgmFields fields;
    auto const *meta = DcgmFieldGetById(DCGM_FI_DEV_CPU_CLOCK_HERTZ);
    REQUIRE(meta != nullptr);
    CHECK(meta->fieldType == DCGM_FT_INT64);
    CHECK(meta->entityLevel == DCGM_FE_CPU_CORE);
    CHECK(std::string(meta->tag) == "cpu_clock_hertz");

    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_CPU_CLOCK_CURRENT, DcgmModuleIdSysmon));
    CHECK_FALSE(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_CPU_CLOCK_HERTZ, DcgmModuleIdSysmon));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_CPU_CLOCK_HERTZ, DcgmModuleIdNvSwitch));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_CPU_CLOCK_HERTZ, DcgmModuleIdProfiling));
    CHECK(DcgmWatchTable::IsFieldIgnored(DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL, DcgmModuleIdSysmon));
}
