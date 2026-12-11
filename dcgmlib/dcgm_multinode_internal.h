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
#include "dcgm_structs.h"

#define DCGM_MAX_TEST_PREFIX_LEN 64

/** Maximum size in bytes of a workload file delivered with the run-parameter broadcast. */
#define DCGM_MNDIAG_MAX_WORKLOAD_SIZE 16384

#ifdef __cplusplus
extern "C" {
#endif

typedef enum dcgmMultinodeTestType_enum
{
    mnubergemm    = 0,
    nvloom        = 1,
    mnnvbandwidth = 2,
} dcgmMultinodeTestType_t;

typedef enum dcgmMultinodeRequestType_enum
{
    ReserveResources,
    ReleaseResources,
    DetectProcess,
    AuthorizeConnection,
    RevokeAuthorization,
    BroadcastRunParameters,
    GetNodeInfo,
} dcgmMultinodeRequestType_t;

typedef enum dcgmMultinodeStatus_enum
{
    UNKNOWN,
    READY,
    RUNNING,
    RESERVED,
    COMPLETED,
    FAILED
} dcgmMultinodeStatus_t;

typedef struct
{
    char driverVersion[DCGM_MAX_STR_LENGTH];
    char dcgmVersion[DCGM_MAX_STR_LENGTH];
} dcgmMultinodeNodeInfo_v1;

typedef struct
{
    unsigned int gpuId; //!< DCGM GPU ID on this host.
    char uuid[128];     //!< GPU UUID.
} dcgmMultinodeGpuInfo_v1;

typedef struct
{
    char driverVersion[DCGM_MAX_STR_LENGTH];            //!< NVIDIA driver version.
    char dcgmVersion[DCGM_MAX_STR_LENGTH];              //!< DCGM version.
    unsigned int numGpus;                               //!< Number of valid entries in @ref gpus.
    dcgmMultinodeGpuInfo_v1 gpus[DCGM_MAX_NUM_DEVICES]; //!< Active GPU inventory.
} dcgmMultinodeNodeInfo_v2;

typedef struct
{
    char driverVersion[DCGM_MAX_STR_LENGTH];            //!< NVIDIA driver version.
    char dcgmVersion[DCGM_MAX_STR_LENGTH];              //!< DCGM version.
    unsigned int numGpus;                               //!< Number of valid entries in @ref gpus.
    dcgmMultinodeGpuInfo_v1 gpus[DCGM_MAX_NUM_DEVICES]; //!< Active GPU inventory.
    char hostname[DCGM_MAX_STR_LENGTH];                 //!< Name this host reports for itself.
} dcgmMultinodeNodeInfo_v3;

typedef struct
{
    unsigned int headNodeId;
    dcgmMultinodeStatus_t response;
} dcgmMultinodeResource_v1;

typedef struct
{
    unsigned int headNodeId;
} dcgmMultinodeAuthorization_v1;


typedef struct
{
    unsigned int headNodeId;
    dcgmRunMnDiag_v1 runMnDiag;
    char mnubergemmPath[DCGM_MAX_STR_LENGTH];
} dcgmMultinodeRunParams_v1;

typedef struct
{
    unsigned int headNodeId;
    dcgmRunMnDiag_v2 runMnDiag;
    char testBinaryPath[DCGM_MAX_STR_LENGTH];
    unsigned int timeToRunSeconds;
    char testPrefix[DCGM_MAX_TEST_PREFIX_LEN];
} dcgmMultinodeRunParams_v2;

typedef struct
{
    unsigned int headNodeId;
    dcgmRunMnDiag_v2 runMnDiag;
    char testBinaryPath[DCGM_MAX_STR_LENGTH];
    unsigned int timeToRunSeconds;
    unsigned int startupAllowanceSeconds; /*!< Startup allowance in seconds added to timeToRunSeconds;
                                               0 means the default. */
    char testPrefix[DCGM_MAX_TEST_PREFIX_LEN];
    char sessionUserName[DCGM_MAX_STR_LENGTH];  /*!< Head-node session user name; each node resolves its own UID for
                                                     it, and that UID owns the workload file on every node. */
    char workloadFileName[DCGM_MAX_STR_LENGTH]; //!< Bare workload file name; empty when the run has no workload file.
    unsigned int workloadSize;                  //!< Number of valid bytes in @ref workloadContent.
    char workloadContent[DCGM_MNDIAG_MAX_WORKLOAD_SIZE]; //!< Workload file bytes, not NUL-terminated.
} dcgmMultinodeRunParams_v3;

typedef struct
{
    unsigned int version;
    dcgmMultinodeTestType_t testType;
    dcgmMultinodeRequestType_t requestType;
    union
    {
        dcgmMultinodeResource_v1 resource;
        dcgmMultinodeAuthorization_v1 authorization;
        dcgmMultinodeRunParams_v1 runParams;
        dcgmMultinodeNodeInfo_v1 nodeInfo;
    } requestData;
} dcgmMultinodeRequest_v1;

typedef struct
{
    unsigned int version;
    dcgmMultinodeTestType_t testType;
    dcgmMultinodeRequestType_t requestType;
    union
    {
        dcgmMultinodeResource_v1 resource;
        dcgmMultinodeAuthorization_v1 authorization;
        dcgmMultinodeRunParams_v2 runParams;
        dcgmMultinodeNodeInfo_v1 nodeInfo;
    } requestData;
} dcgmMultinodeRequest_v2;

typedef struct
{
    unsigned int version;
    dcgmMultinodeTestType_t testType;
    dcgmMultinodeRequestType_t requestType;
    union
    {
        dcgmMultinodeResource_v1 resource;
        dcgmMultinodeAuthorization_v1 authorization;
        dcgmMultinodeRunParams_v2 runParams;
        dcgmMultinodeNodeInfo_v2 nodeInfo;
    } requestData;
} dcgmMultinodeRequest_v3;

typedef struct
{
    unsigned int version;
    dcgmMultinodeTestType_t testType;
    dcgmMultinodeRequestType_t requestType;
    union
    {
        dcgmMultinodeResource_v1 resource;
        dcgmMultinodeAuthorization_v1 authorization;
        dcgmMultinodeRunParams_v2 runParams;
        dcgmMultinodeNodeInfo_v3 nodeInfo;
    } requestData;
} dcgmMultinodeRequest_v4;

typedef struct
{
    unsigned int version;
    dcgmMultinodeTestType_t testType;
    dcgmMultinodeRequestType_t requestType;
    union
    {
        dcgmMultinodeResource_v1 resource;
        dcgmMultinodeAuthorization_v1 authorization;
        dcgmMultinodeRunParams_v3 runParams;
        dcgmMultinodeNodeInfo_v3 nodeInfo;
    } requestData;
} dcgmMultinodeRequest_v5;

typedef dcgmMultinodeRequest_v5 dcgmMultinodeRequest_t;
#define dcgmMultinodeRequest_version1 MAKE_DCGM_VERSION(dcgmMultinodeRequest_v1, 1)
#define dcgmMultinodeRequest_version2 MAKE_DCGM_VERSION(dcgmMultinodeRequest_v2, 2)
#define dcgmMultinodeRequest_version3 MAKE_DCGM_VERSION(dcgmMultinodeRequest_v3, 3)
#define dcgmMultinodeRequest_version4 MAKE_DCGM_VERSION(dcgmMultinodeRequest_v4, 4)
#define dcgmMultinodeRequest_version5 MAKE_DCGM_VERSION(dcgmMultinodeRequest_v5, 5)
#define dcgmMultinodeRequest_version  dcgmMultinodeRequest_version5

dcgmReturn_t DCGM_PUBLIC_API dcgmMultinodeRequest(dcgmHandle_t pDcgmHandle, dcgmMultinodeRequest_t *pRequest);

#ifdef __cplusplus
}
#endif
