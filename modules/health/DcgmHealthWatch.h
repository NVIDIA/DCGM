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
#ifndef _DCGM_HEALTH_WATCH_H
#define _DCGM_HEALTH_WATCH_H

#include "DcgmCoreProxy.h"
#include "DcgmError.h"
#include "DcgmHealthResponse.h"
#include "dcgm_core_communication.h"
#include "dcgm_test_apis.h"
#include <DcgmLogging.h>
#include <array>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_set>
#include <vector>

/** Maps XID numbers to health subsystems, severity, and optional architecture constraints. */
struct XidHealthInfo
{
    dcgmHealthWatchResults_t severity; //!< WARN or FAIL level
    dcgmHealthSystems_t healthSystem;  //!< Which subsystem this belongs to
    std::string errorMessage;          //!< Human-readable error message
    dcgmError_t errorCode;             //!< Specific error code from dcgmError_enum, defaults to DCGM_FR_XID_ERROR

    /**
     * When set, this XID is only raised for GPUs whose chip architecture exactly matches
     * this value. Leave as std::nullopt to apply to all architectures.
     */
    std::optional<dcgmChipArchitecture_t> requiredArch = std::nullopt;
};

struct HealthWatchState
{
    dcgmHealthSystems_t systems;
    dcgm_connection_id_t connectionId;
    long long updateInterval;
    double maxKeepAge;
};

/* This class is implements the background health check methods
 * within the hostengine
 * It is intended to set watches, monitor them on demand, and
 * inform a user of any specific problems for watches that have
 * been requested.
 */
class DcgmHealthWatch
{
public:
    DcgmHealthWatch(dcgmCoreCallbacks_t &pDcc, std::vector<DcgmNs::ErrorThresholds::Threshold> thresholds);
    ~DcgmHealthWatch();

    /** Returns the health systems implemented by this module.
     *
     * @return Supported health-system bitmask.
     */
    [[nodiscard]] static constexpr dcgmHealthSystems_t GetSupportedSystems()
    {
        return static_cast<dcgmHealthSystems_t>(
            DCGM_HEALTH_WATCH_PCIE | DCGM_HEALTH_WATCH_NVLINK | DCGM_HEALTH_WATCH_MEM | DCGM_HEALTH_WATCH_INFOROM
            | DCGM_HEALTH_WATCH_THERMAL | DCGM_HEALTH_WATCH_POWER | DCGM_HEALTH_WATCH_DRIVER
            | DCGM_HEALTH_WATCH_NVSWITCH_NONFATAL | DCGM_HEALTH_WATCH_NVSWITCH_FATAL | DCGM_HEALTH_WATCH_CONNECTX
            | DCGM_HEALTH_WATCH_IMEX);
    }

    /** Sets health watches after rejecting unsupported system bits.
     *
     * @param[in] groupId Group to configure.
     * @param[in] systems Health systems to enable.
     * @param[in] connectionId Connection that owns the watches.
     * @param[in] updateInterval Watch update interval in microseconds.
     * @param[in] maxKeepAge Maximum sample age in seconds.
     * @return DCGM_ST_OK if the watches were set.
     * @return DCGM_ST_NOT_SUPPORTED if systems contains an unsupported bit.
     * @return Any error returned while setting the watches.
     */
    dcgmReturn_t SetWatchesStrict(unsigned int groupId,
                                  dcgmHealthSystems_t systems,
                                  dcgm_connection_id_t connectionId,
                                  long long updateInterval,
                                  double maxKeepAge);

    /*
     * This method is used to set the watches based on which bits are enabled in the
     * systems variable
     */
    dcgmReturn_t SetWatches(unsigned int groupId,
                            dcgmHealthSystems_t systems,
                            dcgm_connection_id_t connectionId,
                            long long updateInterval,
                            double maxKeepAge);

    /*
     * This method is used to get the watches
     */
    dcgmReturn_t GetWatches(unsigned int groupId, dcgmHealthSystems_t *systems);

    /*
     * This method is used to check an individual gpu's health watches
     */
    dcgmReturn_t MonitorWatchesForGpu(unsigned int gpuId,
                                      long long startTime,
                                      long long endTime,
                                      dcgmHealthSystems_t healthResponse,
                                      DcgmHealthResponse &response);

    /*
     * This method is used to trigger a monitoring of the configured watches for a group
     */
    dcgmReturn_t MonitorWatches(unsigned int groupId,
                                long long startTime,
                                long long endTime,
                                DcgmHealthResponse &response);

    /*
     Notify this module that a group was removed from the group manager
     */
    void OnGroupRemove(unsigned int groupId);

    /** Clears recorded XID history for a GPU so it no longer triggers devastating or
     *  subsystem XID health incidents caused by past field-value injections.
     *
     * @param[in] gpuId GPU whose XID history should be cleared.
     */
    void ClearXidHistory(dcgm_field_eid_t gpuId);

    /** Clears recorded XID history for all of the GPUs atomically: a concurrent health check sees the history
     *  of all of them, or of none.
     *
     * @param[in] gpuIds GPUs whose XID history should be cleared.
     */
    void ClearXidHistory(std::span<dcgm_field_eid_t const> gpuIds);

    /*
    Notify this module that a watched field value updated
    */
    void OnFieldValuesUpdate(DcgmFvBuffer *fvBuffer);

    /*
    Process a buffered fv for an XID. Called by OnFieldValuesUpdate()
    */
    void ProcessXidFv(dcgmBufferedFv_t *fv);


    /*
    Handle the attach GPUs message
    */
    dcgmReturn_t AttachGpus();

    /*
     * @param system - the system whose name we seek.
     *
     * @return - the string name of the specified system
     */
    static std::string GetHealthSystemAsString(dcgmHealthSystems_t system);

    /*
     * @param result - the result whose name we seek.
     *
     * @return - the string name of the specified health watch result
     */
    static std::string GetHealthResultAsString(dcgmHealthWatchResults_t result);

    /**
     * Names of the thresholds the health watches read from the DCGM error-threshold YAML file.
     *
     * Construction fails when any of them is absent.
     */
    static constexpr std::array c_requiredThresholds { DcgmNs::ErrorThresholds::c_volatileDbe,
                                                       DcgmNs::ErrorThresholds::c_pendingPageRetirements,
                                                       DcgmNs::ErrorThresholds::c_maxRetiredPages,
                                                       DcgmNs::ErrorThresholds::c_maxDbeRetiredPagesSoftLimit,
                                                       DcgmNs::ErrorThresholds::c_maxDbeRetiredPagesPerWeek,
                                                       DcgmNs::ErrorThresholds::c_rowRemapFailure,
                                                       DcgmNs::ErrorThresholds::c_maxRowRemapUncorrectable,
                                                       DcgmNs::ErrorThresholds::c_faultyMemory,
                                                       DcgmNs::ErrorThresholds::c_inforomValid,
                                                       DcgmNs::ErrorThresholds::c_thermalViolation,
                                                       DcgmNs::ErrorThresholds::c_powerViolation,
                                                       DcgmNs::ErrorThresholds::c_maxNvLink4Error,
                                                       DcgmNs::ErrorThresholds::c_maxNvLinkCrcErrorRate,
                                                       DcgmNs::ErrorThresholds::c_maxNvLink5Error,
                                                       DcgmNs::ErrorThresholds::c_nvSwitchFatalError,
                                                       DcgmNs::ErrorThresholds::c_nvSwitchNonFatalError,
                                                       DcgmNs::ErrorThresholds::c_nvLinkBlackwellError,
                                                       DcgmNs::ErrorThresholds::c_nvLinkPreBlackwellError };

private:
    DcgmCoreProxy mpCoreProxy;
    /* Map of groupId -> dcgmHealthSystems_t of the watched health systems of a given groupId */
    typedef std::map<unsigned int, HealthWatchState> groupWatchTable_t;
    groupWatchTable_t mGroupWatchState;

    DcgmMutex *m_mutex;

    /* Prepopulated lists of fields used by various internal methods */
    std::vector<unsigned int> m_nvSwitchNonFatalFieldIds; /* NvSwitch non-fatal errors */
    std::vector<unsigned int> m_nvSwitchFatalFieldIds;    /* NvSwitch fatal errors */

    // miscellaneous helper methods
    std::string MemFieldToString(unsigned short fieldId);

    // Get GPU architecture (compute capability major version)
    DcgmResult<int> GetCudaComputeCapabilityMajorVersion(dcgm_field_eid_t entityId);

    /**
     * Resolve the parent GPU ID for GPU, GPU instance, and compute instance entities.
     *
     * @param[in] entityGroupId Entity group of the health target.
     * @param[in] entityId Entity ID of the health target.
     * @return Parent GPU ID on success, or an error if the entity cannot be resolved.
     */
    DcgmResult<dcgm_field_eid_t> GetParentGpuIdForEntity(dcgm_field_entity_group_t entityGroupId,
                                                         dcgm_field_eid_t entityId);

    /**
     * Determine if GPU is Blackwell or newer, using chip arch from GetAllGpuInfo
     * when available; otherwise CUDA compute capability.
     *
     * @param[in] gpuId The GPU ID
     * @return true if the GPU is Blackwell or newer, false if it is known older,
     *         or an error if architecture could not be determined.
     */
    DcgmResult<bool> IsGpuBlackwellOrNewer(dcgm_field_eid_t gpuId);

    /* Build internal lists of fieldIds to be used by other methods */
    void BuildFieldLists(void);

    void SetResponse(dcgm_field_entity_group_t entityGroupId,
                     dcgm_field_eid_t entityId,
                     dcgmHealthWatchResults_t status,
                     dcgmHealthSystems_t system,
                     DcgmError &d,
                     DcgmHealthResponse &response);

    // methods to handle setting watches
    dcgmReturn_t SetPcie(dcgm_field_entity_group_t entityGroupId,
                         unsigned int entityId,
                         bool enable,
                         DcgmWatcher watcher,
                         long long updateInterval,
                         double maxKeepAge);
    dcgmReturn_t SetMem(dcgm_field_entity_group_t entityGroupId,
                        unsigned int entityId,
                        bool enable,
                        DcgmWatcher watcher,
                        long long updateInterval,
                        double maxKeepAge);
    dcgmReturn_t SetInforom(dcgm_field_entity_group_t entityGroupId,
                            unsigned int entityId,
                            bool enable,
                            DcgmWatcher watcher,
                            long long updateInterval,
                            double maxKeepAge);
    dcgmReturn_t SetThermal(dcgm_field_entity_group_t entityGroupId,
                            unsigned int entityId,
                            bool enable,
                            DcgmWatcher watcher,
                            long long updateInterval,
                            double maxKeepAge);
    dcgmReturn_t SetPower(dcgm_field_entity_group_t entityGroupId,
                          unsigned int entityId,
                          bool enable,
                          DcgmWatcher watcher,
                          long long updateInterval,
                          double maxKeepAge);
    dcgmReturn_t SetCpuThermal(dcgm_field_entity_group_t entityGroupId,
                               unsigned int entityId,
                               bool enable,
                               DcgmWatcher watcher,
                               long long updateInterval,
                               double maxKeepAge);
    dcgmReturn_t SetCpuPower(dcgm_field_entity_group_t entityGroupId,
                             unsigned int entityId,
                             bool enable,
                             DcgmWatcher watcher,
                             long long updateInterval,
                             double maxKeepAge);
    dcgmReturn_t SetNVLink(dcgm_field_entity_group_t entityGroupId,
                           unsigned int entityId,
                           bool enable,
                           DcgmWatcher watcher,
                           long long updateInterval,
                           double maxKeepAge);
    dcgmReturn_t SetGlobalChecks(dcgmHealthSystems_t systems,
                                 DcgmWatcher watcher,
                                 long long updateInterval,
                                 double maxKeepAge);
    dcgmReturn_t SetNvSwitchWatches(std::vector<unsigned int> &groupSwitchIds,
                                    dcgmHealthSystems_t systems,
                                    DcgmWatcher watcher,
                                    long long updateInterval,
                                    double maxKeepAge);
    dcgmReturn_t SetConnectX(dcgm_field_entity_group_t entityGroupId,
                             unsigned int entityId,
                             bool enable,
                             DcgmWatcher watcher,
                             long long updateInterval,
                             double maxKeepAge);

    /*************************************************************************/
    /*
     * Monitor global (system-wide) health checks that are not entity-specific
     *
     * These checks apply to the entire system rather than individual GPUs,
     * switches, or other entities. Examples include IMEX fabric status.
     *
     * @param healthSystemsMask - Bitmask of which health systems are enabled
     * @param response          - Response object to populate with any incidents
     *
     * @return DCGM_ST_OK on success, error code otherwise
     */
    dcgmReturn_t MonitorGlobalHealthChecks(dcgmHealthSystems_t healthSystemsMask, DcgmHealthResponse &response);

    dcgmReturn_t MonitorPcie(dcgm_field_entity_group_t entityGroupId,
                             dcgm_field_eid_t entityId,
                             long long startTime,
                             long long endTime,
                             DcgmHealthResponse &response);
    dcgmReturn_t MonitorMem(dcgm_field_entity_group_t entityGroupId,
                            dcgm_field_eid_t entityId,
                            long long startTime,
                            long long endTime,
                            DcgmHealthResponse &response);
    dcgmReturn_t MonitorInforom(dcgm_field_entity_group_t entityGroupId,
                                dcgm_field_eid_t entityId,
                                long long startTime,
                                long long endTime,
                                DcgmHealthResponse &response);
    dcgmReturn_t MonitorThermal(dcgm_field_entity_group_t entityGroupId,
                                dcgm_field_eid_t entityId,
                                long long startTime,
                                long long endTime,
                                DcgmHealthResponse &response);
    dcgmReturn_t MonitorPower(dcgm_field_entity_group_t entityGroupId,
                              dcgm_field_eid_t entityId,
                              long long startTime,
                              long long endTime,
                              DcgmHealthResponse &response);
    dcgmReturn_t MonitorCpuThermal(dcgm_field_entity_group_t entityGroupId,
                                   dcgm_field_eid_t entityId,
                                   long long startTime,
                                   long long endTime,
                                   DcgmHealthResponse &response);
    dcgmReturn_t MonitorCpuPower(dcgm_field_entity_group_t entityGroupId,
                                 dcgm_field_eid_t entityId,
                                 long long startTime,
                                 long long endTime,
                                 DcgmHealthResponse &response);
    /**
     * Monitor Fabric fields and report possible health issues.
     *
     * @param entityGroupId The entity group ID
     * @param entityId The entity ID
     * @param startTime The start time (currently ignored)
     * @param endTime The end time (currently ignored)
     * @param response The health response
     * @return The return value
     */
    dcgmReturn_t MonitorFabricFields(dcgm_field_entity_group_t entityGroupId,
                                     dcgm_field_eid_t entityId,
                                     long long startTime,
                                     long long endTime,
                                     DcgmHealthResponse &response);
    dcgmReturn_t MonitorNVLink(dcgm_field_entity_group_t entityGroupId,
                               dcgm_field_eid_t entityId,
                               long long startTime,
                               long long endTime,
                               DcgmHealthResponse &response);
    dcgmReturn_t MonitorNVLink4Fields(dcgm_field_entity_group_t entityGroupId,
                                      dcgm_field_eid_t entityId,
                                      long long startTime,
                                      long long endTime,
                                      DcgmHealthResponse &response);
    dcgmReturn_t MonitorNVLink5Fields(dcgm_field_entity_group_t entityGroupId,
                                      dcgm_field_eid_t entityId,
                                      long long startTime,
                                      long long endTime,
                                      DcgmHealthResponse &response);

    /**
     * Check if MIG is enabled for a given GPU
     *
     * @param[in] gpuId
     * @return true if MIG is enabled, false otherwise
     */

    bool IsGpuMigEnabled(dcgm_field_eid_t gpuId);

    // Monitor the status (up / down) of the NVLink links
    dcgmReturn_t MonitorNVLinkStatus(dcgm_field_entity_group_t entityGroupId,
                                     dcgm_field_eid_t entityId,
                                     DcgmHealthResponse &response);
    dcgmReturn_t MonitorNVLinkErrorFields(dcgm_field_entity_group_t entityGroupId,
                                          dcgm_field_eid_t entityId,
                                          DcgmHealthResponse &response);
    dcgmReturn_t MonitorNvSwitchErrorCounts(bool fatal,
                                            dcgm_field_entity_group_t entityGroupId,
                                            dcgm_field_eid_t entityId,
                                            long long startTime,
                                            long long endTime,
                                            DcgmHealthResponse &response);

    // Monitor ConnectX device health
    dcgmReturn_t MonitorConnectX(dcgm_field_entity_group_t entityGroupId,
                                 dcgm_field_eid_t entityId,
                                 DcgmHealthResponse &response);

    /* Helpers called by MonitorMem() */
    dcgmReturn_t MonitorMemVolatileDbes(dcgm_field_entity_group_t entityGroupId,
                                        dcgm_field_eid_t entityId,
                                        long long startTime,
                                        long long endTime,
                                        DcgmHealthResponse &response);
    dcgmReturn_t MonitorMemRetiredPending(dcgm_field_entity_group_t entityGroupId,
                                          dcgm_field_eid_t entityId,
                                          long long startTime,
                                          long long endTime,
                                          DcgmHealthResponse &response);
    dcgmReturn_t MonitorMemSbeDbeRetiredPages(dcgm_field_entity_group_t entityGroupId,
                                              dcgm_field_eid_t entityId,
                                              long long startTime,
                                              long long endTime,
                                              DcgmHealthResponse &response);
    dcgmReturn_t MonitorMemRowRemapFailures(dcgm_field_entity_group_t entityGroupId,
                                            dcgm_field_eid_t entityId,
                                            long long startTime,
                                            long long endTime,
                                            DcgmHealthResponse &response);
    dcgmReturn_t MonitorMemRowRemapUncorrectable(dcgm_field_entity_group_t entityGroupId,
                                                 dcgm_field_eid_t entityId,
                                                 DcgmHealthResponse &response);

    dcgmReturn_t MonitorMemUnrepairableFlag(dcgm_field_entity_group_t entityGroupId,
                                            dcgm_field_eid_t entityId,
                                            DcgmHealthResponse &response);

    dcgmReturn_t MonitorImex(dcgm_field_entity_group_t entityGroupId,
                             dcgm_field_eid_t entityId,
                             DcgmHealthResponse &response);

    dcgmReturn_t SetDriver(dcgm_field_entity_group_t entityGroupId,
                           dcgm_field_eid_t entityId,
                           bool enableWatch,
                           DcgmWatcher const &watcher,
                           long long updateInterval,
                           double maxKeepAge);

    dcgmReturn_t MonitorGpuRecoveryAction(dcgm_field_entity_group_t entityGroupId,
                                          dcgm_field_eid_t entityId,
                                          DcgmHealthResponse &response);

    bool FitsGpuHardwareCheck(dcgm_field_entity_group_t entityGroupId);

    /**
     * Check if any GPU in the given entity list has at least one active or down NVLink.
     * Used to skip IMEX health checks on systems without NVLinks.
     */
    bool SystemHasNvLinks(std::vector<dcgmGroupEntityPair_t> const &entities);

    /* Helpers called by MonitorPcie() */
    dcgmReturn_t GetExpectedPcieReplayRate(dcgm_field_entity_group_t entityGroupId,
                                           dcgm_field_eid_t entityId,
                                           int &expectedPcieReplayRate);

    void BuildXidMappings();
    void MonitorSubsystemXids(dcgm_field_entity_group_t entityGroupId,
                              dcgm_field_eid_t entityId,
                              dcgmHealthSystems_t system,
                              DcgmHealthResponse &response);

    void MonitorDevastatingXids(dcgm_field_entity_group_t entityGroupId,
                                dcgm_field_eid_t entityId,
                                DcgmHealthResponse &response);

    /**
     * Keeps the thresholds the health watches require and verifies every one is present.
     *
     * @param[in] thresholds   Thresholds loaded from the DCGM error-threshold YAML file.
     *
     * @throws std::runtime_error when a required threshold is missing.
     */
    void BuildThresholds(std::vector<DcgmNs::ErrorThresholds::Threshold> thresholds);

    /**
     * Value of a loaded threshold.
     *
     * @param[in] name   Name of the threshold.
     *
     * @return The threshold's value.
     */
    [[nodiscard]] double ThresholdValue(std::string_view name) const;

    // Monitored XIDs regardless of enabled subsystems.
    // Set once at construction and const afterwards: ClearXidHistory() sizes its storage from this and
    // m_subsystemXids without the lock, as the keys of m_gpuXidHistory are always among their XIDs.
    std::unordered_map<uint64_t, XidHealthInfo> m_devastatingXids;

    // XIDs monitored based on enabled subsystems. Set once at construction and const afterwards; see above.
    std::unordered_map<dcgmHealthSystems_t, std::unordered_map<uint64_t, XidHealthInfo>> m_subsystemXids;

    // Track all GPUs that have had specific XIDs. Only XIDs in m_devastatingXids or m_subsystemXids are keys.
    std::unordered_map<uint64_t, std::unordered_set<dcgm_field_eid_t>> m_gpuXidHistory;

    /* Error thresholds fetched from the hostengine at construction. Thresholds are static
       for the lifetime of a hostengine process, so they are fetched once. */
    std::map<std::string, DcgmNs::ErrorThresholds::Threshold, std::less<>> m_thresholds;

    // Friend class for testing
    friend class DcgmHealthWatchTestHelper;

    static constexpr int computeCapabilityAmpere    = 8;
    static constexpr int computeCapabilityBlackWell = 10;
};

#endif //_DCGM_HEALTH_WATCH_H
