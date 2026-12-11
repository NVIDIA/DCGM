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
#include "DcgmStructConversions.hpp"

#include <DcgmUtilities.h>
#include <nvcmvalue.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>

namespace DcgmNs
{
void PopulateLegacyAttributes(dcgmDeviceAttributes_v4 const &attributes, dcgmDeviceAttributes_v3 &legacy)
{
    legacy.clockSets       = attributes.clockSets;
    legacy.thermalSettings = attributes.thermalSettings;
    legacy.powerLimits     = attributes.powerLimits;
    legacy.identifiers     = attributes.identifiers;
    legacy.settings        = attributes.settings;
    auto toMiB             = [](long long bytes) {
        return static_cast<unsigned int>(
            nvcmvalue_int64_to_int32(DCGM_INT64_IS_BLANK(bytes) ? bytes : bytes / (1024 * 1024)));
    };
    legacy.memoryUsage.version   = dcgmDeviceMemoryUsage_version1;
    legacy.memoryUsage.bar1Total = toMiB(attributes.memoryUsage.bar1Total);
    legacy.memoryUsage.fbTotal   = toMiB(attributes.memoryUsage.fbTotal);
    legacy.memoryUsage.fbUsed    = toMiB(attributes.memoryUsage.fbUsed);
    legacy.memoryUsage.fbFree    = toMiB(attributes.memoryUsage.fbFree);
}

dcgmReturn_t PopulateLegacyPidInfo(dcgmPidInfo_v3 const &info, dcgmPidInfo_v2 &legacy)
{
    if (info.numGpus < 0 || static_cast<size_t>(info.numGpus) > std::size(legacy.gpus))
    {
        log_error("Cannot convert PID {} statistics: GPU count {} exceeds range [0, {}]",
                  info.pid,
                  info.numGpus,
                  std::size(legacy.gpus));
        return DCGM_ST_BADPARAM;
    }

    auto convert = [](dcgmPidSingleInfo_v2 const &record, dcgmPidSingleInfo_v1 &old) {
        auto scaled = [](double value, double scale) {
            return DCGM_FP64_IS_BLANK(value) ? value : value * scale;
        };
        auto toInt64 = [&](double value, double scale) {
            if (DCGM_FP64_IS_BLANK(value))
            {
                return nvcmvalue_double_to_int64(value);
            }
            value = std::round(value * scale);
            if (!std::isfinite(value) || value >= static_cast<double>(DCGM_INT64_BLANK)
                || value < static_cast<double>(std::numeric_limits<long long>::min()))
            {
                log_error("PID statistic scaled by {} is outside the legacy int64 range: {}", scale, value);
                return static_cast<long long>(DCGM_INT64_BLANK);
            }
            return static_cast<long long>(value);
        };
        auto toPercent = [](dcgmStatSummaryFp64_t const &value) {
            auto convertRatio = [](double ratio) {
                return nvcmvalue_int64_to_int32(Utils::ConvertRatioToPercent(ratio));
            };
            return dcgmStatSummaryInt32_t { convertRatio(value.minValue),
                                            convertRatio(value.maxValue),
                                            convertRatio(value.average) };
        };
        auto toMHz = [](dcgmStatSummaryInt64_t const &value) {
            auto convertClock = [](int64_t hz) {
                return nvcmvalue_int64_to_int32(Utils::ConvertHzToMHz(hz));
            };
            return dcgmStatSummaryInt32_t { convertClock(value.minValue),
                                            convertClock(value.maxValue),
                                            convertClock(value.average) };
        };
        auto toKilobytes = [](dcgmStatSummaryInt64_t const &value) {
            auto convertRate = [](long long bytes) {
                return DCGM_INT64_IS_BLANK(bytes) ? bytes : bytes / 1000;
            };
            return dcgmStatSummaryInt64_t { convertRate(value.minValue),
                                            convertRate(value.maxValue),
                                            convertRate(value.average) };
        };
        old.gpuId                = record.gpuId;
        old.energyConsumed       = toInt64(record.energyConsumed, 1000.0);
        old.pcieRxBandwidth      = toKilobytes(record.pcieRxBandwidth);
        old.pcieTxBandwidth      = toKilobytes(record.pcieTxBandwidth);
        old.pcieReplays          = record.pcieReplays;
        old.startTime            = toInt64(record.startTime, 1000000.0);
        old.endTime              = toInt64(record.endTime, 1000000.0);
        old.processUtilization   = { record.processUtilization.pid,
                                     scaled(record.processUtilization.smUtil, 100.0),
                                     scaled(record.processUtilization.memUtil, 100.0) };
        old.smUtilization        = toPercent(record.smUtilization);
        old.memoryUtilization    = toPercent(record.memoryUtilization);
        old.eccSingleBit         = record.eccSingleBit;
        old.eccDoubleBit         = record.eccDoubleBit;
        old.memoryClock          = toMHz(record.memoryClock);
        old.smClock              = toMHz(record.smClock);
        old.numXidCriticalErrors = record.numXidCriticalErrors;
        std::transform(std::begin(record.xidCriticalErrorsTs),
                       std::end(record.xidCriticalErrorsTs),
                       std::begin(old.xidCriticalErrorsTs),
                       [&](double value) { return toInt64(value, 1000000.0); });
        old.numOtherComputePids = record.numOtherComputePids;
        std::copy(
            std::begin(record.otherComputePids), std::end(record.otherComputePids), std::begin(old.otherComputePids));
        old.numOtherGraphicsPids = record.numOtherGraphicsPids;
        std::copy(std::begin(record.otherGraphicsPids),
                  std::end(record.otherGraphicsPids),
                  std::begin(old.otherGraphicsPids));
        old.maxGpuMemoryUsed         = record.maxGpuMemoryUsed;
        old.powerViolationTime       = toInt64(record.powerViolationTime, 1000000000.0);
        old.thermalViolationTime     = toInt64(record.thermalViolationTime, 1000000000.0);
        old.reliabilityViolationTime = toInt64(record.reliabilityViolationTime, 1000000000.0);
        old.boardLimitViolationTime  = toInt64(record.boardLimitViolationTime, 1000000000.0);
        old.lowUtilizationTime       = toInt64(record.lowUtilizationTime, 1000000000.0);
        old.syncBoostTime            = toInt64(record.syncBoostTime, 1000000000.0);
        old.overallHealth            = record.overallHealth;
        old.incidentCount            = record.incidentCount;
        for (size_t i = 0; i < std::size(record.systems); ++i)
        {
            old.systems[i].system = record.systems[i].system;
            old.systems[i].health = record.systems[i].health;
        }
    };
    legacy.version = dcgmPidInfo_version2;
    legacy.pid     = info.pid;
    legacy.unused  = info.unused;
    legacy.numGpus = info.numGpus;
    convert(info.summary, legacy.summary);
    for (int i = 0; i < info.numGpus; ++i)
    {
        convert(info.gpus[i], legacy.gpus[i]);
    }
    return DCGM_ST_OK;
}
} // namespace DcgmNs
