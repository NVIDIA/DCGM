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
#pragma once

#include <DcgmCoreProxy.h>
#include <DcgmNvSwitchManagerBase.h>
#include <DcgmWatchTable.h>
#include <dcgm_nvsdm.h>
#include <dcgm_structs.h>

#include <optional>
#include <unordered_map>

#include "NvsdmLib.h"

namespace DcgmNs
{

struct PciInfo
{
    uint16_t domain = 0;
    uint16_t bus    = 0;
    uint16_t dev    = 0;
    uint16_t func   = 0;
};

struct RemoteDeviceInfo
{
    nvsdmPort_t port        = nullptr;
    unsigned int portNum    = 0;
    uint64_t deviceGuid     = 0;
    unsigned int deviceType = 0; // NVSDM_DEV_TYPE_SWITCH, NVSDM_DEV_TYPE_CA, etc.
    std::optional<PciInfo> pci;
};

struct NvsdmPort
{
    unsigned int id;
    nvsdmPort_t port;
    dcgmNvLinkLinkState_t state;
    unsigned int nvsdmDeviceId;
    unsigned int num;
    uint16_t lid;
    uint64_t guid;
    uint8_t gid[16];
    std::optional<RemoteDeviceInfo> remoteDevice;
};

struct NvsdmDevice
{
    unsigned int id;
    nvsdmDevice_t device;
    std::string longName;
    size_t portIndices[DCGM_NVLINK_MAX_LINKS_PER_NVSWITCH];
    unsigned int numOfPorts;
    uint16_t devID;
    uint32_t vendorID;
    uint64_t guid;
    std::optional<std::string> name;
    std::optional<PciInfo> pci;
    std::string firmwareVersion;
};

struct IbCxDevice
{
    NvsdmDevice nvsdmDevice;
    dcgm_ib_cx_info_t info;
};

class DcgmNvsdmManager : public DcgmNvSwitchManagerBase
{
public:
    /*************************************************************************/
    explicit DcgmNvsdmManager(dcgmCoreCallbacks_t *dcc);
    explicit DcgmNvsdmManager(dcgmCoreCallbacks_t *dcc, std::unique_ptr<NvsdmBase> nvsdm);

    /*************************************************************************/
    ~DcgmNvsdmManager() override;

    /*************************************************************************/
    /*
     * Attach to NVSDM and scan for NvSwitches + link statuses
     *
     * Returns DCGM_ST_OK on success.
     *         DCGM_ST_? on error.
     */
    dcgmReturn_t AttachToNvsdm();

    /*************************************************************************/
    /*
     * Detach from NVSDM, unloading its driver.
     *
     * Returns DCGM_ST_OK on success.
     *         DCGM_ST_? on error.
     */
    dcgmReturn_t DetachFromNvsdm();

    /*************************************************************************/
    /**
     * Read switch status for all switches and update their information
     */
    dcgmReturn_t ReadNvSwitchStatusAllSwitches() override;

    /*************************************************************************/
    /**
     * Read IB CX cards status for all IB CX cards and update their information
     */
    dcgmReturn_t ReadIbCxStatusAllIbCxCards() override;

    /*************************************************************************/
    /**
     * Update fields for NVSWITCH from NVSDM library.
     *
     * @param fieldId[in]  - Field id to update.
     * @param buf[out]     - DcgmFvBuffer type which needs to be populated with fieldId value.
     * @param entities[in] - Vector of dcgm_field_update_info_t to access entityGroupId and entityId.
     * @param now[in]      - Current time
     *
     * Returns DCGM_ST_OK on success.
     *         DCGM_ST_? on error.
     */
    dcgmReturn_t UpdateFieldsFromNvswitchLibrary(unsigned short fieldId,
                                                 DcgmFvBuffer &buf,
                                                 const std::vector<dcgm_field_update_info_t> &entities,
                                                 timelib64_t now) override;

    /*************************************************************************/
    /**
     * Initialize Switch Manager
     *
     * Calling this method creates an NVSDM session for communicating with
     * switches and NVLINKs
     *
     *
     * @return DCGM_ST_OK:            Successfully initialized
     *         DCGM_ST_BADPARAM:      Already initialized
     *         DCGM_ST_NVML_ERROR:    NVSDM returned an error during session creation
     */
    dcgmReturn_t Init() override;

    /**
     * @brief Pauses the Switch Manager.
     *
     * When paused, the Switch Manager will detach from NVSDM and not update any fields.
     * The paused state is not considered as uninitialized and any update function will return \c DCGM_ST_STALE_DATA
     * instead of \c DCGM_ST_UNINITIALIZED.
     *
     *
     * @return \c DCGM_ST_OK:            Successfully paused
     * @return \c DCGM_ST_UNINITIALIZED: Switch Manager is not initialized
     */
    dcgmReturn_t Pause() override;
    /**
     * @brief Resumes the Switch Manager.
     *
     * When resumed, the Switch Manager will reattach to NVSDM.
     *
     *
     * @return \c DCGM_ST_OK:           Successfully resumed
     * @return Error code similar to \c Init() otherwise
     */
    dcgmReturn_t Resume() override;

    /*************************************************************************/
    /**
     * Get the name of the active backend
     *
     * @param msg[in/out]          - Message object querying backend name
     *
     * Returns DCGM_ST_OK on success.
     *         DCGM_ST_? on error.
     */
    dcgmReturn_t GetBackend(dcgm_nvswitch_msg_get_backend_t *msg) override;

    /*************************************************************************/
    /**
     * Populate entities with the ids which present on the system.
     *
     * @param count[in/out]    - passed in as the maximum number of link ids that can be placed in entities. Set
     *                           to the number of entities present on the system.
     * @param entities[out]    - populated with the ids of the entities on the host.
     * @param entityGroup[in]  - wanted entity group.
     * @param flags            - specify a characteristic to get a subset of ids
     *                           (unused for now)
     *
     * @return DCGM_ST_OK:                all desired link ids added to buffer
     *         DCGM_ST_INSUFFICIENT_SIZE: the buffer wasn't big enough to add all desired link ids
     */
    dcgmReturn_t GetEntityList(unsigned int &count,
                               unsigned int *entities,
                               dcgm_field_entity_group_t entityGroup,
                               int64_t const flags) override;

protected:
    std::unique_ptr<NvsdmBase> m_nvsdm;         // NVSDM Library functions
    std::vector<NvsdmDevice> m_nvSwitchDevices; // NVSDM NvSwitch Devices
    std::vector<NvsdmPort> m_nvSwitchPorts;     // NVSDM NvSwitch Ports
    std::unordered_map<dcgm_field_eid_t, size_t>
        m_portIdToIndex;                                    // Maps encoded link entity ID -> m_nvSwitchPorts index
    std::vector<IbCxDevice> m_ibCxDevices;                  // NVSDM IB ConnectX Devices
    bool m_attachedToNvsdm = false;                         // Have we attached to nvsdm yet? */
    DcgmNvSwitchError m_fatalErrors[DCGM_MAX_NUM_SWITCHES]; // Fatal errors. Max 1 per switch
    bool m_paused                   = false;                // Is the Switch Manager paused?
    unsigned int m_numNvSwitchPorts = 0;                    // Number of entries in m_nvSwitchPorts that are valid

    /*************************************************************************/
    /**
     * Returns true if the specified switch id is present on the host, false otherwise
     */
    bool IsValidNvSwitchId(dcgm_field_eid_t entityId);

    /*************************************************************************/
    /**
     * Resolve a packed DCGM_FE_LINK entity id (dcgm_link_t.raw) to m_nvSwitchPorts index.
     * Uses m_portIdToIndex for O(1) average lookup. This is the single boundary
     * translation between external packed link entity IDs and internal vector indices;
     * all public entry points that take a DCGM_FE_LINK entityId call this once at the
     * boundary and then operate on the returned size_t index.
     *
     * @param[in] entityId  The packed link entity ID to resolve.
     *
     * @return Index into m_nvSwitchPorts if the entity ID is valid and found, std::nullopt otherwise.
     */
    [[nodiscard]] std::optional<size_t> FindPortVectorIndex(dcgm_field_eid_t entityId) const;

    /*************************************************************************/
    /**
     * Returns true if the specified ConnectX id is present on the host, false otherwise
     */
    bool IsValidConnectXId(dcgm_field_eid_t entityId);

    /*************************************************************************/
    /**
     * Handles composite fieldIds to aggregate telemetry values.
     */
    dcgmReturn_t HandleCompositeFieldId(const dcgm_field_entity_group_t entityGroupId,
                                        const unsigned int entityId,
                                        unsigned short fieldId,
                                        nvsdmTelemParam_t &param,
                                        timelib64_t now,
                                        DcgmFvBuffer &buf);

    /*************************************************************************/
    /**
     * Handles info/topology fieldIds that return cached values from discovery.
     * These fields use NVSDM info APIs (not telemetry) like nvsdmDeviceGetPCIInfo.
     * Always writes an entry to @p buf for supported @p entityGroupId values
     * (DCGM_FE_SWITCH, DCGM_FE_LINK, and DCGM_FE_CONNECTX); per-entry status is
     * DCGM_ST_NOT_SUPPORTED when the underlying info was unavailable at discovery
     * time or the field is not handled for that entity group.
     *
     * @param[in]     entityGroupId  DCGM_FE_SWITCH, DCGM_FE_LINK, or DCGM_FE_CONNECTX.
     * @param[in]     entityId       Switch index into m_nvSwitchDevices, packed
     *                               dcgm_link_t.raw for links, or ConnectX index
     *                               into m_ibCxDevices.
     * @param[in]     fieldId        Info field ID (isInfoFieldId() == true).
     * @param[in]     now            Timestamp in microseconds since epoch.
     * @param[in,out] buf            Buffer to which the result entry is appended.
     *
     * @return DCGM_ST_OK            Entry written (value or NOT_SUPPORTED sentinel).
     * @return DCGM_ST_BADPARAM      @p entityId out of range; no entry written.
     */
    dcgmReturn_t HandleInfoField(dcgm_field_entity_group_t entityGroupId,
                                 unsigned int entityId,
                                 unsigned short fieldId,
                                 timelib64_t now,
                                 DcgmFvBuffer &buf);

    /*************************************************************************/
    /**
     * Returns a pointer to the internal NvSwitch object by looking up its
     * physical ID (entityId). Returns nullptr on error.
     *
     * For links (entityGroupId==DCGM_FE_LINK),
     *
     * @return  Pointer to the internal NvSwitch object on success
     *          nullptr on error
     */
    dcgm_nvswitch_info_t *GetNvSwitchObject(dcgm_field_entity_group_t entityGroupId,
                                            dcgm_field_eid_t entityId) override;

    /*************************************************************************/
    /**
     * Scan the NVSDM driver for NvSwitches and ConnectX devices, and do:
     *    - Update m_nvSwitchDevices with any new switches discovered.
     *    - Update m_ibCxDevices with any new ConnectX devices found.
     *    - Set link states for each port on the nvSwitch.
     */
    dcgmReturn_t AttachNvsdmDevices();


    std::optional<NvsdmDevice> InitNvsdmDevice(nvsdmDevice_t const device);

    /*************************************************************************/
    /**
     * Read link status for each link belonging to any switch and update switch
     * information accordingly
     */
    dcgmReturn_t ReadLinkStatesAllSwitches() override;

    /*************************************************************************/
    /**
     * Read fatal errors for all switches
     */
    dcgmReturn_t ReadNvSwitchFatalErrorsAllSwitches() override;

    /*************************************************************************/
    /**
     * Scan the NVSDM driver for nvsdmPorts and add any new Ports to m_nvSwitchPorts.
     */
    dcgmReturn_t AttachNvLinks();

    /*************************************************************************/
    /**
     * Scan all the ports from the provided device.
     */
    std::optional<std::vector<NvsdmPort>> ScanPorts(NvsdmDevice const &dev);

    /*************************************************************************/
    /**
     * Populate linkIds with the ids of each NvLink present on the system.
     *
     * @param count[in/out]    - passed in as the maximum number of link ids that can be placed in linkIds. Set
     *                           to the number of link ids placed in linkIds
     * @param linkIds[out]     - populated with the physical ids of the NvLinks on the host.
     * @param flags            - specify a characteristic to get a subset of link ids placed in linkIds
     *                           (unused for now)
     *
     * @return DCGM_ST_OK:                all desired link ids added to buffer
     *         DCGM_ST_INSUFFICIENT_SIZE: the buffer wasn't big enough to add all desired link ids
     */
    dcgmReturn_t GetNvLinkList(unsigned int &count, unsigned int *linkIds, int64_t flags) override;

    /*************************************************************************/
    /**
     * Populate IB CX with the ids present on the system.
     *
     * @param count[in/out]    - passed in as the maximum number of ib cx port ids that can be placed in ibCxIds. Set
     *                           to the number of ib cx ids on the host.
     * @param ibCxIds[out]      - populated with the IB CX cards on the host.
     * @param flags            - specify a characteristic to get a subset of IB CX cards.
     *                           (unused for now)
     *
     * @return DCGM_ST_OK:                all desired link ids added to buffer
     *         DCGM_ST_INSUFFICIENT_SIZE: the buffer wasn't big enough to add all desired link ids
     */
    dcgmReturn_t GetIbCxList(unsigned int &count, unsigned int *ibCxIds, int64_t flags);

    /*************************************************************************/
    /**
     * Process a dcgm_nvswitch_msg_get_entity_status_t message.
     */
    dcgmReturn_t GetEntityStatus(dcgm_nvswitch_msg_get_entity_status_t *msg) override;
    dcgmReturn_t GetNvSwitchStatus(dcgm_nvswitch_msg_get_entity_status_t *msg);
    dcgmReturn_t GetNvLinkStatus(dcgm_nvswitch_msg_get_entity_status_t *msg);
    dcgmReturn_t GetIbCxStatus(dcgm_nvswitch_msg_get_entity_status_t *msg);

    /**
     * @brief Returns the connection status of the Switch Manager.
     * @return \c ConnectionStatus::Ok:           The Switch Manager is connected to the NVSDM
     * @return \c ConnectionStatus::Disconnected: The Switch Manager is not connected to the NVSDM
     * @return \c ConnectionStatus::Paused:       The Switch Manager is paused and not connected to the NVSDM
     */
    ConnectionStatus CheckConnectionStatus() const override;

    dcgmReturn_t UpdateDeviceState(DcgmNs::NvsdmDevice const &dev, auto &info);

    dcgmReturn_t UpdatePortState(DcgmNs::NvsdmPort &port);

    bool UsingMockNvsdm() const;
};

} // namespace DcgmNs
