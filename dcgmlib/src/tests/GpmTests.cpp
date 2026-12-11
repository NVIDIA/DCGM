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

#include <catch2/catch_test_macros.hpp>

#include <DcgmGpmManager.hpp>
#include <ScopedDcgmFields.hpp>
#include <TimeLib.hpp>
#include <dcgm_fields.h>

#include <chrono>

namespace
{
using namespace std::chrono_literals;
using DcgmNs::Timelib::ToLegacyTimestamp;

timelib64_t const kOneSecondUsec               = ToLegacyTimestamp(1s);
timelib64_t const kShortIntervalUsec           = ToLegacyTimestamp(100ms);
timelib64_t const kLongIntervalUsec            = ToLegacyTimestamp(5s);
timelib64_t const kWatchMaxAgeUsec             = ToLegacyTimestamp(60s);
timelib64_t const kWatchMaxAgeMixedUsec        = ToLegacyTimestamp(180s);
timelib64_t const kRawHorizonShortIntervalUsec = GetDerivedMaxSampleAge(kShortIntervalUsec);
timelib64_t const kRawHorizonLongIntervalUsec  = GetDerivedMaxSampleAge(kLongIntervalUsec);
timelib64_t const kLateSampleTimestampUsec     = ToLegacyTimestamp(10s + 100ms);

// These timestamps place samples immediately before and after the prune
// boundary; the 1 usec offset is a bounds check, not the jitter value.
timelib64_t const kJitterBoundaryUsec       = kRawHorizonLongIntervalUsec - ToLegacyTimestamp(1us);
timelib64_t const kBeyondJitterBoundaryUsec = kRawHorizonLongIntervalUsec + ToLegacyTimestamp(1us);

int const kMaxKeepSamples                         = 600;
dcgm_connection_id_t const kUntrackedConnectionId = 999;
unsigned short const kUnknownTestFieldId          = DCGM_FI_SYSTEM_FIELD_MAX_IDS + 1024;

/**
 * Build a GPU-scoped entity key for manager-level GPM tests.
 */
dcgm_entity_key_t MakeGpmKey(dcgm_field_eid_t entityId, unsigned short fieldId)
{
    return dcgm_entity_key_t { .entityId = entityId, .fieldId = fieldId, .entityGroupId = DCGM_FE_GPU };
}

/**
 * Describes a watch configuration applied to a test entity.
 */
struct WatchSpec
{
    unsigned short fieldId;
    DcgmWatcher watcher;
    timelib64_t updateIntervalUsec;
    timelib64_t maxAgeUsec;
    int maxKeepSamples;
};

/**
 * Test adapter that exposes protected GPM entity sample state.
 */
class TestDcgmGpmManagerEntity : public DcgmGpmManagerEntity
{
public:
    using DcgmGpmManagerEntity::DcgmGpmManagerEntity;
    using DcgmGpmManagerEntity::m_derivedMaxSampleAge;
    using DcgmGpmManagerEntity::m_freedGpmSamples;
    using DcgmGpmManagerEntity::m_gpmSamples;
    using DcgmGpmManagerEntity::m_maxUpdateInterval;
    using DcgmGpmManagerEntity::m_minUpdateInterval;
    using DcgmGpmManagerEntity::m_watchMaxSampleAge;
    using DcgmGpmManagerEntity::m_watchTable;
    using DcgmGpmManagerEntity::MaybeFetchNewSample;
    using DcgmGpmManagerEntity::PruneOldSamples;
    using DcgmGpmManagerEntity::reuseOrAllocateSample;
};

/**
 * Create a GPU-scoped GPM entity for test scenarios.
 */
TestDcgmGpmManagerEntity MakeEntity()
{
    return TestDcgmGpmManagerEntity(dcgmGroupEntityPair_t { DCGM_FE_GPU, 0 });
}

/**
 * Add a single watch described by @p watch to @p gpmEntity.
 */
void AddWatch(TestDcgmGpmManagerEntity &gpmEntity, WatchSpec const &watch)
{
    gpmEntity.AddWatcher(
        watch.fieldId, watch.watcher, watch.updateIntervalUsec, watch.maxAgeUsec, watch.maxKeepSamples);
}

/**
 * Add each watch in @p watches to @p gpmEntity.
 */
void AddWatches(TestDcgmGpmManagerEntity &gpmEntity, std::vector<WatchSpec> const &watches)
{
    for (auto const &watch : watches)
    {
        AddWatch(gpmEntity, watch);
    }
}

/**
 * Verify the watch-table min/max age range cached by @p gpmEntity.
 */
void CheckMaxAges(TestDcgmGpmManagerEntity &gpmEntity, timelib64_t expectedMinAge, timelib64_t expectedMaxAge)
{
    timelib64_t minAge = 0;
    timelib64_t maxAge = 0;

    gpmEntity.m_watchTable.GetMaxAgeUsecAllWatches(minAge, maxAge);

    CHECK(minAge == expectedMinAge);
    CHECK(maxAge == expectedMaxAge);
    CHECK(gpmEntity.m_watchMaxSampleAge == expectedMaxAge);
}

/**
 * Insert a synthetic sample at @p timestamp into @p gpmEntity.
 */
void AddSampleAt(TestDcgmGpmManagerEntity &gpmEntity, timelib64_t timestamp)
{
    gpmEntity.m_gpmSamples.emplace(timestamp, gpmEntity.reuseOrAllocateSample());
}

/**
 * Insert synthetic samples for each timestamp in @p timestamps.
 */
void AddSamplesAt(TestDcgmGpmManagerEntity &gpmEntity, std::vector<timelib64_t> const &timestamps)
{
    for (auto timestamp : timestamps)
    {
        AddSampleAt(gpmEntity, timestamp);
    }
}
} // namespace

// Adding watches should update the derived watch-age range while raw retention
// continues to follow the interval-based value.
TEST_CASE("GPM watch and raw sample ages track watcher configuration")
{
    auto gpmEntity = MakeEntity();
    DcgmWatcher watcher;
    timelib64_t const rawMaxSampleAgeUsec = GetDerivedMaxSampleAge(kOneSecondUsec);

    struct Step
    {
        WatchSpec watch;
        timelib64_t expectedMinAge;
        timelib64_t expectedMaxAge;
    };

    std::vector<Step> const steps = {
        { WatchSpec { DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kOneSecondUsec, kOneSecondUsec * 2, 0 },
          kOneSecondUsec * 2,
          kOneSecondUsec * 2 },
        { WatchSpec { DCGM_FI_PROF_SM_UTIL_RATIO, watcher, kOneSecondUsec, kOneSecondUsec * 2, 3 },
          kOneSecondUsec * 2,
          kOneSecondUsec * 3 * 3 },
        { WatchSpec { DCGM_FI_PROF_SM_OCCUPANCY_RATIO, watcher, kOneSecondUsec, kOneSecondUsec * 1000, 4 },
          kOneSecondUsec * 2,
          kOneSecondUsec * 1000 },
    };

    // Avoid SECTION here to maintain a sequential set of steps
    for (auto const &step : steps)
    {
        CAPTURE(step.watch.fieldId);
        AddWatch(gpmEntity, step.watch);
        CheckMaxAges(gpmEntity, step.expectedMinAge, step.expectedMaxAge);
        CHECK(gpmEntity.m_derivedMaxSampleAge == rawMaxSampleAgeUsec);
    }
}

namespace
{
/**
 * Captures the expected retention state for a watch configuration scenario.
 */
struct RetentionScenario
{
    char const *name;
    std::vector<WatchSpec> watches;
    timelib64_t expectedMinUpdateInterval;
    timelib64_t expectedMaxUpdateInterval;
    timelib64_t expectedWatchMaxSampleAge;
    timelib64_t expectedRawMaxSampleAge;
};

/**
 * Verify the retention state derived from a retention scenario.
 */
void CheckRetentionState(TestDcgmGpmManagerEntity const &gpmEntity, RetentionScenario const &scenario)
{
    CHECK(gpmEntity.m_minUpdateInterval == scenario.expectedMinUpdateInterval);
    CHECK(gpmEntity.m_maxUpdateInterval == scenario.expectedMaxUpdateInterval);
    CHECK(gpmEntity.m_watchMaxSampleAge == scenario.expectedWatchMaxSampleAge);
    CHECK(gpmEntity.m_derivedMaxSampleAge == scenario.expectedRawMaxSampleAge);
}
} //namespace

TEST_CASE("GPM raw retention horizon tracks active update intervals")
{
    DcgmWatcher watcher;

    std::vector<RetentionScenario> const scenarios = {
        { "single watch keeps enough history for its update interval",
          { WatchSpec { DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kLongIntervalUsec, kOneSecondUsec, 0 } },
          kLongIntervalUsec,
          kLongIntervalUsec,
          kOneSecondUsec,
          kRawHorizonLongIntervalUsec },
        { "raw retention prefers interval history over watch keep samples",
          { WatchSpec {
              DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kShortIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples } },
          kShortIntervalUsec,
          kShortIntervalUsec,
          kWatchMaxAgeUsec,
          kRawHorizonShortIntervalUsec },
        { "raw retention follows the longest active update interval",
          {
              WatchSpec {
                  DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kShortIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples },
              WatchSpec { DCGM_FI_PROF_SM_UTIL_RATIO, watcher, kLongIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples },
          },
          kShortIntervalUsec,
          kLongIntervalUsec,
          kWatchMaxAgeMixedUsec,
          kRawHorizonLongIntervalUsec },
    };

    for (auto const &scenario : scenarios)
    {
        DYNAMIC_SECTION(scenario.name)
        {
            auto gpmEntity = MakeEntity();
            AddWatches(gpmEntity, scenario.watches);
            CheckRetentionState(gpmEntity, scenario);
        }
    }
}

namespace
{
/**
 * Report whether @p gpmEntity retains a baseline sample for @p updateInterval.
 */
bool HasBaselineSample(TestDcgmGpmManagerEntity const &gpmEntity,
                       timelib64_t latestTimestamp,
                       timelib64_t updateInterval)
{
    auto baselineSampleIt = gpmEntity.m_gpmSamples.upper_bound(latestTimestamp - updateInterval);
    return baselineSampleIt != gpmEntity.m_gpmSamples.begin();
}
} //namespace

TEST_CASE("GPM raw retention preserves a usable baseline sample within its horizon")
{
    DcgmWatcher watcher;
    auto gpmEntity = MakeEntity();

    SECTION("late sample on a single interval keeps a baseline")
    {
        AddWatch(
            gpmEntity,
            WatchSpec {
                DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kLongIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples });
        AddSamplesAt(gpmEntity, { 0, kLateSampleTimestampUsec });

        gpmEntity.PruneOldSamples(kLateSampleTimestampUsec);

        CHECK(HasBaselineSample(gpmEntity, kLateSampleTimestampUsec, kLongIntervalUsec));
    }

    SECTION("mixed watch set keeps a baseline for each active interval")
    {
        AddWatches(
            gpmEntity,
            {
                WatchSpec {
                    DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kShortIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples },
                WatchSpec { DCGM_FI_PROF_SM_UTIL_RATIO, watcher, kLongIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples },
            });
        AddSamplesAt(gpmEntity, { 0, kLongIntervalUsec, kLateSampleTimestampUsec });

        gpmEntity.PruneOldSamples(kLateSampleTimestampUsec);

        CHECK(HasBaselineSample(gpmEntity, kLateSampleTimestampUsec, kShortIntervalUsec));
        CHECK(HasBaselineSample(gpmEntity, kLateSampleTimestampUsec, kLongIntervalUsec));
    }

    SECTION("baseline is retained at the jitter boundary")
    {
        AddWatch(
            gpmEntity,
            WatchSpec {
                DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kLongIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples });
        AddSamplesAt(gpmEntity, { 0, kJitterBoundaryUsec });

        gpmEntity.PruneOldSamples(kJitterBoundaryUsec);

        CHECK(HasBaselineSample(gpmEntity, kJitterBoundaryUsec, kLongIntervalUsec));
    }

    SECTION("baseline is pruned just beyond the jitter boundary")
    {
        AddWatch(
            gpmEntity,
            WatchSpec {
                DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kLongIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples });
        AddSamplesAt(gpmEntity, { 0, kBeyondJitterBoundaryUsec });

        gpmEntity.PruneOldSamples(kBeyondJitterBoundaryUsec);

        CHECK_FALSE(HasBaselineSample(gpmEntity, kBeyondJitterBoundaryUsec, kLongIntervalUsec));
    }
}

TEST_CASE("GPM raw retention recomputes when the longest watch is removed")
{
    auto gpmEntity = MakeEntity();
    DcgmWatcher shortWatcher(DcgmWatcherTypeClient, 1);
    DcgmWatcher longWatcher(DcgmWatcherTypeClient, 2);

    AddWatch(
        gpmEntity,
        WatchSpec {
            DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, shortWatcher, kShortIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples });
    AddWatch(
        gpmEntity,
        WatchSpec { DCGM_FI_PROF_SM_UTIL_RATIO, longWatcher, kLongIntervalUsec, kWatchMaxAgeUsec, kMaxKeepSamples });

    CHECK(gpmEntity.m_minUpdateInterval == kShortIntervalUsec);
    CHECK(gpmEntity.m_maxUpdateInterval == kLongIntervalUsec);
    CHECK(gpmEntity.m_watchMaxSampleAge > 0);
    CHECK(gpmEntity.m_derivedMaxSampleAge > 0);

    gpmEntity.RemoveWatcher(DCGM_FI_PROF_SM_UTIL_RATIO, longWatcher);

    CHECK(gpmEntity.m_minUpdateInterval == kShortIntervalUsec);
    CHECK(gpmEntity.m_maxUpdateInterval == kShortIntervalUsec);
    CHECK(gpmEntity.m_watchMaxSampleAge > 0);
    CHECK(gpmEntity.m_derivedMaxSampleAge > 0);

    gpmEntity.RemoveConnectionWatches(shortWatcher.connectionId);

    CHECK(gpmEntity.m_minUpdateInterval == 0);
    CHECK(gpmEntity.m_maxUpdateInterval == 0);
    CHECK(gpmEntity.m_watchMaxSampleAge == 0);
    CHECK(gpmEntity.m_derivedMaxSampleAge == 0);
}


SCENARIO("GPM derived max sample age handles boundary update intervals")
{
    WHEN("the update interval is zero")
    {
        auto const derivedAge = GetDerivedMaxSampleAge(0);

        THEN("no retention horizon is required")
        {
            CHECK(derivedAge == 0);
        }
    }

    WHEN("the update interval is smaller than the jitter slack")
    {
        auto const derivedAge = GetDerivedMaxSampleAge(kShortIntervalUsec);

        THEN("the interval itself is used as the slack")
        {
            CHECK(derivedAge == kShortIntervalUsec * 3);
        }
    }

    WHEN("the update interval exceeds the jitter slack")
    {
        auto const longInterval = ToLegacyTimestamp(5s);
        auto const derivedAge   = GetDerivedMaxSampleAge(longInterval);

        THEN("the fixed jitter slack caps the retention extension")
        {
            CHECK(derivedAge == (longInterval * 2) + ToLegacyTimestamp(1s));
        }
    }
}

SCENARIO("GPM manager reports public watcher state through sample requests")
{
    ScopedDcgmFields fields;

    GIVEN("a GPM manager and a watched GPU field")
    {
        DcgmGpmManager manager;
        NvmlTaskRunner nvmlDriver;
        DcgmWatcher watcher(DcgmWatcherTypeClient, 77);
        dcgm_entity_key_t key = MakeGpmKey(0, DCGM_FI_DEV_GPU_TEMP_CELSIUS);

        REQUIRE(manager.AddWatcher(key, watcher, kOneSecondUsec, kWatchMaxAgeUsec, 0) == DCGM_ST_OK);

        WHEN("the watcher is removed")
        {
            auto const removeResult = manager.RemoveWatcher(key, watcher);

            THEN("the removal succeeds through the public manager API")
            {
                CHECK(removeResult == DCGM_ST_OK);
            }
        }

        WHEN("the whole entity is removed before removing the watcher")
        {
            manager.RemoveEntity(dcgmGroupEntityPair_t { DCGM_FE_GPU, 0 });
            auto const removeResult = manager.RemoveWatcher(key, watcher);
            double value            = 1.0;
            auto const sampleResult = manager.GetLatestSample(nvmlDriver, key, SafeNvmlHandle {}, nullptr, value, 1);

            THEN("the manager reports that no watchable entity remains")
            {
                CHECK(removeResult == DCGM_ST_NOT_WATCHED);
                CHECK(sampleResult == DCGM_ST_NOT_WATCHED);
                CHECK(value == 1.0);
            }
        }
    }

    GIVEN("a GPM manager without the requested entity")
    {
        DcgmGpmManager manager;
        NvmlTaskRunner nvmlDriver;
        dcgm_entity_key_t key = MakeGpmKey(9, DCGM_FI_DEV_GPU_TEMP_CELSIUS);
        double value          = 2.0;

        WHEN("a sample is requested")
        {
            auto const result = manager.GetLatestSample(nvmlDriver, key, SafeNvmlHandle {}, nullptr, value, 1);

            THEN("the request is rejected before any NVML access")
            {
                CHECK(result == DCGM_ST_NOT_WATCHED);
                CHECK(value == 2.0);
            }
        }
    }
}

SCENARIO("GPM entity rejects unsupported sample requests before NVML access")
{
    ScopedDcgmFields fields;

    GIVEN("a watched GPU entity")
    {
        auto gpmEntity = MakeEntity();
        NvmlTaskRunner nvmlDriver;
        DcgmWatcher watcher(DcgmWatcherTypeClient, 88);
        double value = 5.0;
        AddWatch(gpmEntity,
                 WatchSpec { DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kOneSecondUsec, kWatchMaxAgeUsec, 0 });

        WHEN("the field id is unknown")
        {
            auto const result
                = gpmEntity.GetLatestSample(nvmlDriver, SafeNvmlHandle {}, nullptr, value, kUnknownTestFieldId, 1);

            THEN("the request reports an unknown field")
            {
                CHECK(result == DCGM_ST_UNKNOWN_FIELD);
                CHECK(value == DCGM_FP64_BLANK);
            }
        }
    }

    GIVEN("a watched non-GPU entity")
    {
        DcgmGpmManagerEntity gpmEntity(dcgmGroupEntityPair_t { DCGM_FE_CPU, 0 });
        NvmlTaskRunner nvmlDriver;
        DcgmWatcher watcher(DcgmWatcherTypeClient, 89);
        double value = 6.0;
        gpmEntity.AddWatcher(DCGM_FI_DEV_GPU_TEMP_CELSIUS, watcher, kOneSecondUsec, kWatchMaxAgeUsec, 0);

        WHEN("a sample is requested")
        {
            auto const result = gpmEntity.GetLatestSample(
                nvmlDriver, SafeNvmlHandle {}, nullptr, value, DCGM_FI_DEV_GPU_TEMP_CELSIUS, 1);

            THEN("the entity level is rejected without calling NVML")
            {
                CHECK(result == DCGM_ST_NO_DATA);
                CHECK(value == DCGM_FP64_BLANK);
            }
        }
    }
}


SCENARIO("GPM connection cleanup recomputes entity retention and preserves other connections")
{
    ScopedDcgmFields dcgmFields;

    DcgmWatcher connectionA(DcgmWatcherTypeClient, 101);
    DcgmWatcher connectionB(DcgmWatcherTypeClient, 202);

    GIVEN("one GPM entity watched by two client connections")
    {
        auto gpmEntity = MakeEntity();
        AddWatch(gpmEntity,
                 WatchSpec { DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, connectionA, kShortIntervalUsec, kWatchMaxAgeUsec, 4 });
        AddWatch(gpmEntity,
                 WatchSpec { DCGM_FI_PROF_SM_UTIL_RATIO, connectionB, kLongIntervalUsec, kWatchMaxAgeMixedUsec, 2 });
        REQUIRE(gpmEntity.m_minUpdateInterval == kShortIntervalUsec);
        REQUIRE(gpmEntity.m_maxUpdateInterval == kLongIntervalUsec);
        REQUIRE(gpmEntity.m_watchMaxSampleAge == kWatchMaxAgeMixedUsec);

        WHEN("the first connection is removed")
        {
            auto const removeResult = gpmEntity.RemoveConnectionWatches(connectionA.connectionId);

            THEN("the remaining connection controls retention state")
            {
                CHECK(removeResult == DCGM_ST_OK);
                CHECK(gpmEntity.m_minUpdateInterval == kLongIntervalUsec);
                CHECK(gpmEntity.m_maxUpdateInterval == kLongIntervalUsec);
                CHECK(gpmEntity.m_watchMaxSampleAge == kWatchMaxAgeMixedUsec);
                CHECK(gpmEntity.m_derivedMaxSampleAge == kRawHorizonLongIntervalUsec);
                CheckMaxAges(gpmEntity, kWatchMaxAgeMixedUsec, kWatchMaxAgeMixedUsec);
            }
        }

        WHEN("an untracked connection is removed")
        {
            auto const removeResult = gpmEntity.RemoveConnectionWatches(kUntrackedConnectionId);

            THEN("watch-derived state is unchanged")
            {
                CHECK(removeResult == DCGM_ST_OK);
                CHECK(gpmEntity.m_minUpdateInterval == kShortIntervalUsec);
                CHECK(gpmEntity.m_maxUpdateInterval == kLongIntervalUsec);
                CHECK(gpmEntity.m_watchMaxSampleAge == kWatchMaxAgeMixedUsec);
                CHECK(gpmEntity.m_derivedMaxSampleAge == kRawHorizonLongIntervalUsec);
            }
        }
    }

    GIVEN("a manager with two entities and connection-owned watches")
    {
        DcgmGpmManager manager;
        auto const gpu0Temp = MakeGpmKey(0, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO);
        auto const gpu0Sm   = MakeGpmKey(0, DCGM_FI_PROF_SM_UTIL_RATIO);
        auto const gpu1Temp = MakeGpmKey(1, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO);

        REQUIRE(manager.AddWatcher(gpu0Temp, connectionA, kShortIntervalUsec, kWatchMaxAgeUsec, 3) == DCGM_ST_OK);
        REQUIRE(manager.AddWatcher(gpu0Sm, connectionB, kLongIntervalUsec, kWatchMaxAgeMixedUsec, 2) == DCGM_ST_OK);
        REQUIRE(manager.AddWatcher(gpu1Temp, connectionA, kShortIntervalUsec, kWatchMaxAgeUsec, 1) == DCGM_ST_OK);
        WHEN("connection A's watches are removed through the manager")
        {
            manager.RemoveConnectionWatches(connectionA.connectionId);

            THEN("connection A watches are gone and connection B's watch remains active")
            {
                NvmlTaskRunner nvmlDriver;
                double value = 0.0;

                // Connection B's gpu0Sm watch remains active, so sampling reaches the null-handle check.
                CHECK(manager.GetLatestSample(nvmlDriver, gpu0Sm, SafeNvmlHandle {}, nullptr, value, 0)
                      == DCGM_ST_NO_DATA);

                // Connection-A fields retain a blank watch-table interval after removal,
                // so they report NO_DATA (not NOT_WATCHED) with a null NVML handle.
                CHECK(manager.GetLatestSample(nvmlDriver, gpu0Temp, SafeNvmlHandle {}, nullptr, value, 0)
                      == DCGM_ST_NO_DATA);
                CHECK(manager.GetLatestSample(nvmlDriver, gpu1Temp, SafeNvmlHandle {}, nullptr, value, 0)
                      == DCGM_ST_NO_DATA);

                // A never-watched field on a managed entity still reports NOT_WATCHED.
                CHECK(manager.GetLatestSample(
                          nvmlDriver, MakeGpmKey(1, DCGM_FI_PROF_SM_UTIL_RATIO), SafeNvmlHandle {}, nullptr, value, 0)
                      == DCGM_ST_NOT_WATCHED);

                // Clearing connection B removes the last active watch on gpu0Sm.
                manager.RemoveConnectionWatches(connectionB.connectionId);
                CHECK(manager.GetLatestSample(nvmlDriver,
                                              MakeGpmKey(99, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO),
                                              SafeNvmlHandle {},
                                              nullptr,
                                              value,
                                              0)
                      == DCGM_ST_NOT_WATCHED);
            }
        }

        WHEN("one entity is removed after watches were installed")
        {
            manager.RemoveEntity(dcgmGroupEntityPair_t { DCGM_FE_GPU, 0 });

            THEN("the erased entity reports not watched while the other entity remains tracked")
            {
                CHECK(manager.RemoveWatcher(gpu0Temp, connectionA) == DCGM_ST_NOT_WATCHED);
                CHECK(manager.RemoveWatcher(gpu1Temp, connectionA) == DCGM_ST_OK);
            }
        }
    }
}


SCENARIO("GPM watcher updates recompute retention without changing unrelated manager entities")
{
    DcgmWatcher connectionA(DcgmWatcherTypeClient, 601);
    DcgmWatcher connectionB(DcgmWatcherTypeClient, 602);

    GIVEN("one entity with an existing field watcher")
    {
        auto gpmEntity = MakeEntity();
        AddWatch(gpmEntity,
                 WatchSpec { DCGM_FI_PROF_SM_UTIL_RATIO, connectionA, kShortIntervalUsec, kWatchMaxAgeUsec, 1 });
        REQUIRE(gpmEntity.m_minUpdateInterval == kShortIntervalUsec);
        REQUIRE(gpmEntity.m_maxUpdateInterval == kShortIntervalUsec);

        WHEN("the same watcher is updated with a longer interval and retention")
        {
            AddWatch(
                gpmEntity,
                WatchSpec { DCGM_FI_PROF_SM_UTIL_RATIO, connectionA, kLongIntervalUsec, kWatchMaxAgeMixedUsec, 5 });

            THEN("the watch table keeps one logical watcher and preserves the original interval contract")
            {
                CHECK(gpmEntity.m_minUpdateInterval == kShortIntervalUsec);
                CHECK(gpmEntity.m_maxUpdateInterval == kShortIntervalUsec);
                CHECK(gpmEntity.m_watchMaxSampleAge == kWatchMaxAgeMixedUsec);
                CHECK(gpmEntity.m_derivedMaxSampleAge == kRawHorizonShortIntervalUsec);
                CheckMaxAges(gpmEntity, kWatchMaxAgeMixedUsec, kWatchMaxAgeMixedUsec);
            }
        }

        WHEN("a second field is added and only the first watcher is removed")
        {
            AddWatch(gpmEntity,
                     WatchSpec {
                         DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, connectionB, kLongIntervalUsec, kWatchMaxAgeMixedUsec, 2 });
            gpmEntity.RemoveWatcher(DCGM_FI_PROF_SM_UTIL_RATIO, connectionA);

            THEN("the remaining field drives the entity update interval and max age")
            {
                CHECK(gpmEntity.m_minUpdateInterval == kLongIntervalUsec);
                CHECK(gpmEntity.m_maxUpdateInterval == kLongIntervalUsec);
                CHECK(gpmEntity.m_watchMaxSampleAge == kWatchMaxAgeMixedUsec);
                CHECK(gpmEntity.m_derivedMaxSampleAge == kRawHorizonLongIntervalUsec);
            }
        }
    }

    GIVEN("a manager with watches on two GPU entities")
    {
        DcgmGpmManager manager;
        auto const gpu0Sm = MakeGpmKey(0, DCGM_FI_PROF_SM_UTIL_RATIO);
        auto const gpu0Gr = MakeGpmKey(0, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO);
        auto const gpu1Sm = MakeGpmKey(1, DCGM_FI_PROF_SM_UTIL_RATIO);

        REQUIRE(manager.AddWatcher(gpu0Sm, connectionA, kShortIntervalUsec, kWatchMaxAgeUsec, 1) == DCGM_ST_OK);
        REQUIRE(manager.AddWatcher(gpu0Gr, connectionB, kLongIntervalUsec, kWatchMaxAgeMixedUsec, 2) == DCGM_ST_OK);
        REQUIRE(manager.AddWatcher(gpu1Sm, connectionA, kShortIntervalUsec, kWatchMaxAgeUsec, 3) == DCGM_ST_OK);

        WHEN("the same watcher is removed repeatedly")
        {
            auto const firstRemove  = manager.RemoveWatcher(gpu0Sm, connectionA);
            auto const secondRemove = manager.RemoveWatcher(gpu0Sm, connectionA);

            THEN("removal is idempotent for an existing entity and other entity watches remain removable")
            {
                CHECK(firstRemove == DCGM_ST_OK);
                CHECK(secondRemove == DCGM_ST_OK);
                CHECK(manager.RemoveWatcher(gpu0Gr, connectionB) == DCGM_ST_OK);
                CHECK(manager.RemoveWatcher(gpu1Sm, connectionA) == DCGM_ST_OK);
            }
        }
    }
}


SCENARIO("GPM sample cache helpers reuse retained samples and avoid NVML on fresh cached data")
{
    ScopedDcgmFields dcgmFields;
    NvmlTaskRunner nvmlDriver;

    GIVEN("a GPM entity with an active long-interval watch and cached samples")
    {
        auto gpmEntity = MakeEntity();
        DcgmWatcher watcher(DcgmWatcherTypeClient, 777);
        AddWatch(gpmEntity,
                 WatchSpec { DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, watcher, kLongIntervalUsec, kWatchMaxAgeUsec, 0 });
        AddSamplesAt(gpmEntity, { kOneSecondUsec, kOneSecondUsec + kShortIntervalUsec });
        REQUIRE(gpmEntity.m_gpmSamples.size() == 2);

        WHEN("a fresh sample is requested before the update interval elapses")
        {
            dcgmSampleMap::iterator latestSampleIt;
            auto const ret = gpmEntity.MaybeFetchNewSample(nvmlDriver,
                                                           SafeNvmlHandle {},
                                                           nullptr,
                                                           kOneSecondUsec + (kShortIntervalUsec * 2),
                                                           kLongIntervalUsec,
                                                           latestSampleIt);

            THEN("the cached sample is returned and no new NVML sample is inserted")
            {
                REQUIRE(ret == DCGM_ST_OK);
                CHECK(gpmEntity.m_gpmSamples.size() == 2);
                CHECK(latestSampleIt->first == kOneSecondUsec + kShortIntervalUsec);
                CHECK(gpmEntity.m_freedGpmSamples.empty());
            }
        }

        WHEN("old samples are pruned and a replacement sample is requested")
        {
            auto const newestPrunedSampleHandle = std::prev(gpmEntity.m_gpmSamples.end())->second.m_sample;
            gpmEntity.PruneOldSamples(kOneSecondUsec + kShortIntervalUsec + kRawHorizonLongIntervalUsec);
            REQUIRE(gpmEntity.m_gpmSamples.empty());
            REQUIRE(gpmEntity.m_freedGpmSamples.size() == 2);

            auto reusedSample = gpmEntity.reuseOrAllocateSample();

            THEN("the freed sample pool supplies the next sample object")
            {
                CHECK(gpmEntity.m_freedGpmSamples.size() == 1);
                CHECK(reusedSample.m_sample == newestPrunedSampleHandle);
            }
        }
    }

    GIVEN("a GPU-CI GPM entity watched for a GPU-level-only field")
    {
        DcgmGpmManagerEntity gpmEntity(dcgmGroupEntityPair_t { DCGM_FE_GPU_CI, 42 });
        DcgmWatcher watcher(DcgmWatcherTypeClient, 778);
        double value = 9.0;

        // The entity/field mismatch is intentional: GPU-CI entities must reject fields scoped only to GPUs.
        gpmEntity.AddWatcher(DCGM_FI_DEV_GPU_TEMP_CELSIUS, watcher, kOneSecondUsec, kWatchMaxAgeUsec, 0);

        WHEN("a GPU scoped field is sampled for the compute instance")
        {
            auto const ret = gpmEntity.GetLatestSample(
                nvmlDriver, SafeNvmlHandle {}, nullptr, value, DCGM_FI_DEV_GPU_TEMP_CELSIUS, 1);

            THEN("field validation rejects it before NVML access and blanks the output")
            {
                CHECK(ret == DCGM_ST_NO_DATA);
                CHECK(value == DCGM_FP64_BLANK);
            }
        }
    }
}
