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

#include <DcgmCMUtils.h>
#include <dcgm_fields_internal.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

TEST_CASE("NvmlErrorToValue: FUNCTION_NOT_FOUND maps to NOT_SUPPORTED sentinels")
{
    REQUIRE(std::string_view { NvmlErrorToStringValue(NVML_ERROR_FUNCTION_NOT_FOUND) } == DCGM_STR_NOT_SUPPORTED);
    REQUIRE(NvmlErrorToInt64Value(NVML_ERROR_FUNCTION_NOT_FOUND) == DCGM_INT64_NOT_SUPPORTED);
    REQUIRE(NvmlErrorToInt32Value(NVML_ERROR_FUNCTION_NOT_FOUND) == DCGM_INT32_NOT_SUPPORTED);
    REQUIRE(NvmlErrorToDoubleValue(NVML_ERROR_FUNCTION_NOT_FOUND) == DCGM_FP64_NOT_SUPPORTED);
}

SCENARIO("DcgmCMUtils: validates profiling field watch frequency for field groups")
{
    GIVEN("a field group watch interval below the profiling minimum")
    {
        timelib64_t const tooFastInterval = DCGM_PROF_FIELD_MIN_WATCH_INTERVAL_USECS - 1;

        WHEN("the requested fields do not include profiling fields")
        {
            std::vector<unsigned short> const fieldIds { DCGM_FI_DEV_SM_CLOCK, DCGM_FI_DEV_MEM_CLOCK };

            THEN("the frequency is accepted")
            {
                CHECK(DcgmValidateProfFieldWatchFrequency(fieldIds, tooFastInterval) == DCGM_ST_OK);
            }
        }

        WHEN("the requested fields include a profiling field from the main profiling range")
        {
            std::vector<unsigned short> const fieldIds { DCGM_FI_DEV_SM_CLOCK, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO };

            THEN("the frequency is rejected")
            {
                CHECK(DcgmValidateProfFieldWatchFrequency(fieldIds, tooFastInterval) == DCGM_ST_WATCH_FREQUENCY);
            }
        }

        WHEN("the requested fields contain transitional per-link profiling fields")
        {
            std::vector<unsigned short> const fieldIds { DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID,
                                                         DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID };

            THEN("the frequency is accepted")
            {
                CHECK(DcgmValidateProfFieldWatchFrequency(fieldIds, tooFastInterval) == DCGM_ST_OK);
            }
        }

        WHEN("the requested field list is empty")
        {
            std::vector<unsigned short> const fieldIds;

            THEN("the frequency is accepted")
            {
                CHECK(DcgmValidateProfFieldWatchFrequency(fieldIds, tooFastInterval) == DCGM_ST_OK);
            }
        }
    }

    GIVEN("a field group watch interval at the profiling minimum")
    {
        std::vector<unsigned short> const fieldIds { DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO };

        THEN("the frequency is accepted")
        {
            CHECK(DcgmValidateProfFieldWatchFrequency(fieldIds, DCGM_PROF_FIELD_MIN_WATCH_INTERVAL_USECS)
                  == DCGM_ST_OK);
        }
    }

    GIVEN("a non-positive field group watch interval")
    {
        std::vector<unsigned short> const fieldIds { DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO };

        THEN("the profiling frequency check does not reject the interval")
        {
            CHECK(DcgmValidateProfFieldWatchFrequency(fieldIds, 0) == DCGM_ST_OK);
            CHECK(DcgmValidateProfFieldWatchFrequency(fieldIds, -1) == DCGM_ST_OK);
        }
    }
}

SCENARIO("DcgmCMUtils: validates profiling field watch frequency for one entity field")
{
    dcgm_field_entity_group_t constexpr entityGroupId = DCGM_FE_GPU;
    dcgm_field_eid_t constexpr entityId               = 7;

    GIVEN("an entity field watch interval below the profiling minimum")
    {
        timelib64_t const tooFastInterval = DCGM_PROF_FIELD_MIN_WATCH_INTERVAL_USECS - 1;

        WHEN("the requested field is not a profiling field")
        {
            THEN("the frequency is accepted")
            {
                CHECK(
                    DcgmValidateProfFieldWatchFrequency(entityGroupId, entityId, DCGM_FI_DEV_SM_CLOCK, tooFastInterval)
                    == DCGM_ST_OK);
            }
        }

        WHEN("the requested field is a profiling field from the main profiling range")
        {
            THEN("the frequency is rejected")
            {
                CHECK(DcgmValidateProfFieldWatchFrequency(
                          entityGroupId, entityId, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, tooFastInterval)
                      == DCGM_ST_WATCH_FREQUENCY);
            }
        }

        WHEN("the requested field is a transitional per-link profiling field")
        {
            THEN("the frequency is accepted")
            {
                CHECK(DcgmValidateProfFieldWatchFrequency(
                          entityGroupId, entityId, DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID, tooFastInterval)
                      == DCGM_ST_OK);
                CHECK(DcgmValidateProfFieldWatchFrequency(
                          entityGroupId, entityId, DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID, tooFastInterval)
                      == DCGM_ST_OK);
            }
        }
    }

    GIVEN("an entity field watch interval at the profiling minimum")
    {
        THEN("the frequency is accepted")
        {
            CHECK(DcgmValidateProfFieldWatchFrequency(entityGroupId,
                                                      entityId,
                                                      DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO,
                                                      DCGM_PROF_FIELD_MIN_WATCH_INTERVAL_USECS)
                  == DCGM_ST_OK);
        }
    }

    GIVEN("a non-positive entity field watch interval")
    {
        THEN("the profiling frequency check does not reject the interval")
        {
            CHECK(DcgmValidateProfFieldWatchFrequency(entityGroupId, entityId, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, 0)
                  == DCGM_ST_OK);
            CHECK(DcgmValidateProfFieldWatchFrequency(entityGroupId, entityId, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, -1)
                  == DCGM_ST_OK);
        }
    }
}

struct VgpuLicenseStatusFromGridFeaturesTestFixture
{
    static nvmlGridLicensableFeatures_t MakeFeatures(
        int isGridLicenseSupported,
        std::initializer_list<std::pair<nvmlGridLicenseFeatureCode_t, unsigned int>> features)
    {
        nvmlGridLicensableFeatures_t licFeat {};
        licFeat.isGridLicenseSupported  = isGridLicenseSupported;
        licFeat.licensableFeaturesCount = static_cast<unsigned int>(features.size());

        unsigned int i = 0;
        for (auto const &[code, state] : features)
        {
            if (i >= NVML_GRID_LICENSE_FEATURE_MAX_COUNT)
            {
                break;
            }
            licFeat.gridLicensableFeatures[i].featureCode  = code;
            licFeat.gridLicensableFeatures[i].featureState = state;
            ++i;
        }

        return licFeat;
    }

    static nvmlGridLicensableFeatures_t MakeLicensedVgpu(int isGridLicenseSupported,
                                                         unsigned int vgpuIndex,
                                                         unsigned int featureState)
    {
        auto licFeat = MakeFeatures(isGridLicenseSupported,
                                    { { NVML_GRID_LICENSE_FEATURE_CODE_NVIDIA_RTX, 0 },
                                      { NVML_GRID_LICENSE_FEATURE_CODE_NVIDIA_RTX, 0 },
                                      { NVML_GRID_LICENSE_FEATURE_CODE_NVIDIA_RTX, 0 } });
        licFeat.gridLicensableFeatures[vgpuIndex].featureCode  = NVML_GRID_LICENSE_FEATURE_CODE_VGPU;
        licFeat.gridLicensableFeatures[vgpuIndex].featureState = featureState;
        return licFeat;
    }
};

SCENARIO_METHOD(VgpuLicenseStatusFromGridFeaturesTestFixture, "DcgmCMUtils: maps GRID features to vGPU license status")
{
    STATIC_REQUIRE(noexcept(VgpuLicenseStatusFromGridFeatures(std::declval<nvmlGridLicensableFeatures_t const &>())));

    GIVEN("the Virtual GPU feature is not licensed")
    {
        auto const licFeat = GENERATE_COPY((MakeFeatures(0, { { NVML_GRID_LICENSE_FEATURE_CODE_VGPU, 1 } })),
                                           (MakeFeatures(1, {})),
                                           (MakeFeatures(1,
                                                         { { NVML_GRID_LICENSE_FEATURE_CODE_NVIDIA_RTX, 1 },
                                                           { NVML_GRID_LICENSE_FEATURE_CODE_GAMING, 0 },
                                                           { NVML_GRID_LICENSE_FEATURE_CODE_COMPUTE, 0 } })),
                                           (MakeFeatures(1, { { NVML_GRID_LICENSE_FEATURE_CODE_VGPU, 0 } })));
        CAPTURE(licFeat.isGridLicenseSupported, licFeat.licensableFeaturesCount);

        WHEN("the features are mapped")
        {
            THEN("the vGPU license status is unlicensed")
            {
                CHECK(VgpuLicenseStatusFromGridFeatures(licFeat) == 0);
            }
        }
    }

    GIVEN("the Virtual GPU feature is licensed")
    {
        int const isGridLicenseSupported = GENERATE(1, 2, -1);
        unsigned int const featureState  = GENERATE(1u, 2u, std::numeric_limits<unsigned int>::max());
        auto const vgpuIndex             = GENERATE(0u, 1u, 2u);
        CAPTURE(isGridLicenseSupported, featureState, vgpuIndex);
        auto const licFeat = MakeLicensedVgpu(isGridLicenseSupported, vgpuIndex, featureState);

        WHEN("the features are mapped")
        {
            THEN("the vGPU license status is licensed")
            {
                CHECK(VgpuLicenseStatusFromGridFeatures(licFeat) == 1);
            }
        }
    }

    GIVEN("the reported feature count exceeds the NVML array")
    {
        bool const vgpuLicensedInPrefix = GENERATE(false, true);
        CAPTURE(vgpuLicensedInPrefix);
        auto licFeat = vgpuLicensedInPrefix ? MakeFeatures(1, { { NVML_GRID_LICENSE_FEATURE_CODE_VGPU, 1 } })
                                            : MakeFeatures(1, { { NVML_GRID_LICENSE_FEATURE_CODE_NVIDIA_RTX, 1 } });
        licFeat.licensableFeaturesCount = NVML_GRID_LICENSE_FEATURE_MAX_COUNT + 1;

        WHEN("the features are mapped")
        {
            THEN("only in-range Virtual GPU rows affect the status")
            {
                CHECK(VgpuLicenseStatusFromGridFeatures(licFeat) == (vgpuLicensedInPrefix ? 1 : 0));
            }
        }
    }
}
