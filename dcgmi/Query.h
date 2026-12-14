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
 * Query.h
 *
 */

#ifndef QUERY_H_
#define QUERY_H_

#include "Command.h"
#include "DcgmiOutput.h"

#include <DcgmOpsAnyRef.hpp>
#include <dcgm_structs_internal.h>

#include <utility>
#include <vector>

class Query
{
public:
    explicit Query(DcgmNs::DcgmOpsAnyRef dcgmOps);
    virtual ~Query();

    /*****************************************************************************
     * This method is used to display the GPUs on the host-engine represented
     * by the DCGM handle
     *
     * @param[in] mNvcmHandle DCGM handle
     * @param[in] showAll     If true, display all GPUs with status. If false, only show active GPUs
     *****************************************************************************/
    dcgmReturn_t DisplayDiscoveredDevices(dcgmHandle_t mNvcmHandle, bool showAll);

    /*****************************************************************************
     * This method is used to display GPU info for the specified device on the
     * host engine represented by the DCGM handle
     *****************************************************************************/
    dcgmReturn_t DisplayDeviceInfo(dcgmHandle_t dcgmHandle, unsigned int requestedGpuId, std::string const &attributes);

    /*****************************************************************************
     * This method is used to display CPU info for the specified device on the
     * host engine represented by the DCGM handle
     *****************************************************************************/
    dcgmReturn_t DisplayCpuInfo(dcgmHandle_t dcgmHandle, unsigned int requestedCpuId, std::string const &attributes);

    /*****************************************************************************
     * This method is used to display the gpus in the specified group on the
     * host-engine represented by the DCGM handle
     *****************************************************************************/
    dcgmReturn_t DisplayGroupInfo(dcgmHandle_t mNvcmHandle,
                                  unsigned int requestedGroupId,
                                  std::string const &attributes,
                                  bool verbose);

    /*****************************************************************************
     * This method is used to display the hierarchy of GPUs, instances, and
     * compute instances
     *****************************************************************************/
    dcgmReturn_t DisplayHierarchyInfo(dcgmHandle_t handle);

private:
    /*****************************************************************************
     * Helper method to acquire a list of All entities of a given entityGroup on the system
     *****************************************************************************/
    dcgmReturn_t HelperGetEntityList(dcgmHandle_t dcgmHandle,
                                     dcgm_field_entity_group_t entityGroup,
                                     std::vector<dcgm_field_eid_t> &entityIds);

    /*****************************************************************************
     * Helper method to format the display of clock information
     *****************************************************************************/
    std::string HelperFormatClock(dcgmClockSet_v1 clock);

    /*****************************************************************************
     * Helper method to format the display of clock information
     *****************************************************************************/
    dcgmReturn_t HelperValidInput(std::string const &attributes);

    /*****************************************************************************
     * Helper method to format the display of clock information
     *****************************************************************************/
    dcgmReturn_t HelperDisplayNonVerboseGroup(dcgmHandle_t mNvcmHandle,
                                              dcgmGroupInfo_t &stNvcmGroupInfo,
                                              std::string attributes);

    /*****************************************************************************
     * These functions pass the information to the output controller to be displayed
     * bitvectors are used if the function replaces values with "****" to indicate
     * that the values are not homogenous across the group. Each bit references one
     * of the output values in order of how its displayed from top (bit 0) to bottom
     *****************************************************************************/
    void HelperDisplayClocks(dcgmDeviceSupportedClockSets_t &clocks);
    void HelperDisplayThermals(dcgmDeviceThermals_t thermals, unsigned int bitvector);
    void HelperDisplayPowerLimits(dcgmDevicePowerLimits_t powerLimits, unsigned int bitvector);
    void HelperDisplayIdentifiers(dcgmDeviceIdentifiers_t &identifiers, unsigned int bitvector);
    void HelperDisplayWorkloadPowerProfiles(dcgmHandle_t dcgmHandle, unsigned int gpuId);

    dcgmReturn_t HelperDisplayDiscoveredCpus(dcgmHandle_t dcgmHandle);

    DcgmNs::DcgmOpsAnyRef m_dcgmOps;
};

/*****************************************************************************
 * Define classes to extend commands
 ****************************************************************************/

/**
 * Query info invoker class
 */
class QueryDeviceInfo : public Command
{
public:
    QueryDeviceInfo(std::string hostname, unsigned int device, std::string attributes, DcgmNs::DcgmOpsAnyRef dcgmOps);

protected:
    dcgmReturn_t DoExecuteConnected() override;

private:
    Query queryObj;
    unsigned int deviceNum;
    std::string attributes;
};

/**
 * Query info invoker class
 */
class QueryCpuInfo : public Command
{
public:
    QueryCpuInfo(std::string hostname, unsigned int cpu, std::string attributes, DcgmNs::DcgmOpsAnyRef dcgmOps);

protected:
    dcgmReturn_t DoExecuteConnected() override;

private:
    Query queryObj;
    unsigned int cpuNum;
    std::string attributes;
};

/**
 * Query info invoker class
 */
class QueryGroupInfo : public Command
{
public:
    QueryGroupInfo(std::string hostname,
                   unsigned int device,
                   std::string attributes,
                   bool verbose,
                   DcgmNs::DcgmOpsAnyRef dcgmOps);

protected:
    dcgmReturn_t DoExecuteConnected() override;

private:
    Query queryObj;
    unsigned int groupNum;
    std::string attributes;
    bool verbose;
};

/**
 * Query device list invoker class
 */
class QueryDeviceList : public Command
{
public:
    QueryDeviceList(std::string hostname, bool showAll, DcgmNs::DcgmOpsAnyRef dcgmOps);

protected:
    dcgmReturn_t DoExecuteConnected() override;

private:
    Query queryObj;
    bool m_showAll;
};

class QueryHierarchyInfo : public Command
{
public:
    explicit QueryHierarchyInfo(std::string hostname, DcgmNs::DcgmOpsAnyRef dcgmOps);

protected:
    dcgmReturn_t DoExecuteConnected() override;

private:
    Query m_queryObj;
};

/*****************************************************************************
 * Helper method to interpret the CPU->core bitmask as a sequence of ranges
 *****************************************************************************/
std::vector<std::pair<uint32_t, uint32_t>> HelperGetCpuRangesFromBitmask(uint64_t *bitmask, uint32_t numBits);

/*****************************************************************************
 * Helper method to convert the CPU ranges
 *****************************************************************************/
std::string HelperBuildCpuListFromRanges(std::vector<std::pair<uint32_t, uint32_t>> ranges);

/*****************************************************************************
 * Populates GPU device information into the output structure
 *****************************************************************************/
void HelperPopulateGpuDeviceOutput(DcgmiOutput &out,
                                   dcgm_field_eid_t gpuId,
                                   DcgmEntityStatus_t status,
                                   dcgmDeviceAttributes_t const &attributes,
                                   bool showAll);

std::string FormatMigHierarchy(dcgmMigHierarchy_v2 &hierarchy);

#endif /* QUERY_H_ */
