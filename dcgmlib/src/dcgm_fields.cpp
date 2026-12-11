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
#include "dcgm_fields.h"

#include "DcgmStringHelpers.h"
#include "MurmurHash3.h"
#include "dcgm_fields_internal.hpp"
#include "hashtable.h"
#include <DcgmLogging.h>
#include <dcgm_nvml.h>

#include <fmt/format.h>
#include <malloc.h>
#include <string.h>

/* Not using an object on purpose in case this code needs to be ported to C */


/**
 * Width and unit enums for field values.
 */
enum UNIT
{
    DCGM_FIELD_UNIT_TEMP_C,      /* Temperature in Celcius */
    DCGM_FIELD_UNIT_POW_W,       /* Watts */
    DCGM_FIELD_UNIT_BW_KBPS,     /* KB/sec */
    DCGM_FIELD_UNIT_BW_MBPS,     /* MB/sec */
    DCGM_FIELD_UNIT_BW_MbPS,     /* Mb/sec */
    DCGM_FIELD_UNIT_MILLIJOULES, /* mJ (milliJoules) */
};

enum WIDTH
{
    DCGM_FIELD_WIDTH_40,
    DCGM_FIELD_WIDTH_20,
    DCGM_FIELD_WIDTH_7,
    DCGM_FIELD_WIDTH_5,
    DCGM_FIELD_WIDTH_16,
    DCGM_FIELD_WIDTH_10
};

/* Has this module been initialized? */
static int dcgmFieldsInitialized = 0;
hashtable_t dcgmFieldsKeyToIdMap = {};

/*****************************************************************************/
/* Static field information. Call DcgmFieldsPopulateOneFieldWithFormatting() to add entries to this table */
static dcgm_field_meta_t *dcgmFieldMeta[DCGM_FI_SYSTEM_FIELD_MAX_IDS] = { 0 };

/*****************************************************************************/

/**
 * The function returns int value of enum for width
 */
static int getWidthForEnum(enum WIDTH enumVal)
{
    switch (enumVal)
    {
        case DCGM_FIELD_WIDTH_40:
            return 40;
            break;

        case DCGM_FIELD_WIDTH_20:
            return 20;
            break;

        case DCGM_FIELD_WIDTH_7:
            return 7;
            break;

        case DCGM_FIELD_WIDTH_5:
            return 5;
            break;

        case DCGM_FIELD_WIDTH_16:
            return 16;
            break;

        case DCGM_FIELD_WIDTH_10:
            return 10;
            break;

        default:
            return 10;
            break;
    }
}

/**
 * The function returns string value of enum for Units.
 */
static const char *getTextForEnum(enum UNIT enumVal)
{
    switch (enumVal)
    {
        case DCGM_FIELD_UNIT_TEMP_C:
            return " C";
            break;

        case DCGM_FIELD_UNIT_POW_W:
            return " W";
            break;

        case DCGM_FIELD_UNIT_BW_KBPS:
            return "KB/s";
            break;

        case DCGM_FIELD_UNIT_BW_MBPS:
            return "MB/s";
            break;

        case DCGM_FIELD_UNIT_BW_MbPS:
            return "Mb/s";
            break;

        case DCGM_FIELD_UNIT_MILLIJOULES:
            return " mJ";
            break;

        default:
            return "";
            break;
    }
}

/*****************************************************************************/
static int DcgmFieldsPopulateOneFieldWithFormatting(unsigned short fieldId,
                                                    char fieldType,
                                                    unsigned char size,
                                                    const char *tag,
                                                    int scope,
                                                    int nvmlFieldId,
                                                    const char *unit,
                                                    dcgm_field_entity_group_t entityLevel,
                                                    short width)
{
    dcgm_field_meta_t *fieldMeta = 0;

    if (!fieldId || fieldId >= DCGM_FI_SYSTEM_FIELD_MAX_IDS)
        return -1;

    fieldMeta = (dcgm_field_meta_t *)malloc(sizeof(*fieldMeta));
    if (!fieldMeta)
        return -3; /* Out of memory */

    memset(fieldMeta, 0, sizeof(*fieldMeta));

    fieldMeta->fieldId   = fieldId;
    fieldMeta->fieldType = fieldType;
    fieldMeta->size      = size;
    SafeCopyTo(fieldMeta->tag, tag);
    fieldMeta->scope       = scope;
    fieldMeta->nvmlFieldId = nvmlFieldId;
    fieldMeta->entityLevel = entityLevel;

    fieldMeta->valueFormat = (dcgm_field_output_format_t *)malloc(sizeof(*fieldMeta->valueFormat));
    if (NULL == fieldMeta->valueFormat)
    {
        free(fieldMeta);
        return -3;
    }
    memset(fieldMeta->valueFormat, 0, sizeof(*fieldMeta->valueFormat));

    SafeCopyTo(fieldMeta->valueFormat->unit, unit);
    fieldMeta->valueFormat->width = width;
    fieldMeta->entityLevel        = entityLevel;

    dcgmFieldMeta[fieldMeta->fieldId] = fieldMeta;
    return 0;
}

static void DcgmFieldsPopulateNvLinkProfileFieldRange(unsigned short firstFieldId,
                                                      unsigned short lastFieldId,
                                                      unsigned int firstLinkId)
{
    for (unsigned int fieldId = firstFieldId; fieldId <= lastFieldId; fieldId++)
    {
        unsigned int linkId = firstLinkId + (fieldId - firstFieldId) / 2;
        bool isRx           = (fieldId - firstFieldId) & 1;

        std::string tag = fmt::format("nvlink_l{}_{}_bytes", linkId, (isRx ? "rx" : "tx"));

        DcgmFieldsPopulateOneFieldWithFormatting(fieldId,
                                                 DCGM_FT_INT64,
                                                 0,
                                                 tag.c_str(),
                                                 DCGM_FS_DEVICE,
                                                 0,
                                                 "",
                                                 DCGM_FE_GPU,
                                                 getWidthForEnum(DCGM_FIELD_WIDTH_20));
    }
}

/* Do static initialization of the global field list */
static int DcgmFieldsPopulateFieldTableWithFormatting(void)
{
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_DRIVER_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "driver_version",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "#",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_NVML_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "nvml_version",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "#",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_PROCESS_NAME,
                                             DCGM_FT_STRING,
                                             0,
                                             "process_name",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_CUDA_DRIVER_VERSION,
                                             DCGM_FT_INT64,
                                             0,
                                             "cuda_driver_version",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "#",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_GPU_QUANTITY,
                                             DCGM_FT_INT64,
                                             8,
                                             "device_count",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_NAME,
                                             DCGM_FT_STRING,
                                             0,
                                             "name",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_BRAND,
                                             DCGM_FT_STRING,
                                             0,
                                             "brand",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVML_INDEX,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvml_index",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5)); //
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_SERIAL,
                                             DCGM_FT_STRING,
                                             0,
                                             "serial_number",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_AFFINITY_0,
                                             DCGM_FT_INT64,
                                             8,
                                             "cpu_affinity_0",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_AFFINITY_1,
                                             DCGM_FT_INT64,
                                             8,
                                             "cpu_affinity_1",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_AFFINITY_2,
                                             DCGM_FT_INT64,
                                             8,
                                             "cpu_affinity_2",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_AFFINITY_3,
                                             DCGM_FT_INT64,
                                             8,
                                             "cpu_affinity_3",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_UUID,
                                             DCGM_FT_STRING,
                                             0,
                                             "uuid",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_40));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_MINOR_NUMBER,
                                             DCGM_FT_INT64,
                                             8,
                                             "minor_number",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_INFOROM_OEM_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "oem_inforom_version",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_INFOROM_ECC_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "ecc_inforom_version",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_INFOROM_POWER_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "power_inforom_version",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_INFOROM_IMAGE_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "inforom_image_version",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_INFOROM_CHECKSUM,
                                             DCGM_FT_INT64,
                                             8,
                                             "inforom_config_checksum",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCI_BUS_ID,
                                             DCGM_FT_STRING,
                                             0,
                                             "pci_busid",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCI_COMBINED_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "pci_combined_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCI_SUBSYS_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "pci_subsys_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_TX_THROUGHPUT,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_tx_throughput",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_KBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_RX_THROUGHPUT,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_rx_throughput",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_KBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_REPLAY_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_replay_counter",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "#",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SM_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "sm_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEM_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "memory_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VIDEO_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "video_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_APP_SM_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "sm_app_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_APP_MEM_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "mem_app_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_EVENT_REASONS,
                                             DCGM_FT_INT64,
                                             0,
                                             "current_clocks_event_reasons",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MAX_SM_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "sm_max_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MAX_MEM_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "memory_max_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MAX_VIDEO_CLOCK,
                                             DCGM_FT_INT64,
                                             8,
                                             "video_max_clock",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_AUTOBOOST_MODE,
                                             DCGM_FT_INT64,
                                             8,
                                             "autoboost",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_temp",
                                             DCGM_FS_DEVICE,
                                             0,
                                             (char *)getTextForEnum(DCGM_FIELD_UNIT_TEMP_C),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_MAX_OP_TEMP_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_mem_max_op_temp",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_TEMP_C),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_MAX_OP_TEMP_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_max_op_temp",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_TEMP_C),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_TEMP_MARGIN_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_temp_tlimit",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_TEMP_C),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_TEMP_SLOWDOWN_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "slowdown_temp",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_TEMP_C),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_TEMP_SHUTDOWN_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "shutdown_temp",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_TEMP_C),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_THROUGHPUT_TX,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_throughput_tx",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_THROUGHPUT_RX,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_throughput_rx",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_PHYSICAL_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_physical_id",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_RESET_REQUIRED,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_reset_required",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_nvlink_status",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_TYPE,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_nvlink_dev_type",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_REMOTE_PCIE_BUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "link_pcie_remote_bus",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_REMOTE_PCIE_DEVICE,
                                             DCGM_FT_INT64,
                                             8,
                                             "link_pcie_remote_dev",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_REMOTE_PCIE_DOMAIN,
                                             DCGM_FT_INT64,
                                             8,
                                             "link_pcie_remote_dom",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_REMOTE_PCIE_FUNCTION,
                                             DCGM_FT_INT64,
                                             8,
                                             "link_pcie_remote_func",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_REMOTE_LINK_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "link_dev_link_id",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_REMOTE_LINK_SID,
                                             DCGM_FT_STRING,
                                             0,
                                             "link_dev_link_sid",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_UUID,
                                             DCGM_FT_STRING,
                                             8,
                                             "link_dev_uuid",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_40));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_NAME,
                                             DCGM_FT_STRING,
                                             0,
                                             "nvswitch_name",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_40));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L0,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L1,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L2,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L3,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L4,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link4",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L5,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link5",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L6,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link6",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L7,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link7",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L8,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link8",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L9,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link9",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L10,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link10",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L11,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link11",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L12,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link12",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L13,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link13",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L14,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link14",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L15,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link15",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L16,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link16",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L17,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_link17",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_PCIE_BUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_pcie_bus",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_PCIE_DEVICE,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_pcie_dev",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_PCIE_DOMAIN,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_pcie_dom",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_PCIE_FUNCTION,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_pcie_fun",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_LIMIT_REQUESTED_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_management_limit",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_POW_W),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_LIMIT_MIN_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_management_limit_min",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_POW_W),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_LIMIT_MAX_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_management_limit_max",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_POW_W),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_LIMIT_DEFAULT_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_management_limit_default",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_POW_W),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_usage",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_POW_W),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_RAW_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_usage_instant",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_POW_W),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION,
                                             DCGM_FT_INT64,
                                             8,
                                             "total_energy_consumption",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION,
                                             getTextForEnum(DCGM_FIELD_UNIT_MILLIJOULES),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "enforced_power_limit",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_POW_W),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FABRIC_MANAGER_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "fabric_manager_status",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FABRIC_MANAGER_ERROR,
                                             DCGM_FT_INT64,
                                             8,
                                             "fabric_manager_failure_code",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FABRIC_CLUSTER_UUID,
                                             DCGM_FT_STRING,
                                             0,
                                             "fabric_cluster_uuid",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FABRIC_CLIQUE_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "fabric_clique_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FABRIC_HEALTH_MASK,
                                             DCGM_FT_INT64,
                                             8,
                                             "fabric_health_mask",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FABRIC_HEALTH_SUMMARY,
                                             DCGM_FT_INT64,
                                             8,
                                             "fabric_health_summary",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_PSTATE,
                                             DCGM_FT_INT64,
                                             8,
                                             "pstate",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FAN_SPEED,
                                             DCGM_FT_INT64,
                                             8,
                                             "fan_speed",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_COMPUTE_MODE,
                                             DCGM_FT_INT64,
                                             8,
                                             "compute_mode",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_PROFILE_REQUESTED_MASK,
                                             DCGM_FT_BINARY,
                                             0,
                                             "req_power_prof",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_PROFILE_SUPPORTED_MASK,
                                             DCGM_FT_BINARY,
                                             0,
                                             "val_power_prof",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_POWER_PROFILE_ENFORCED_MASK,
                                             DCGM_FT_BINARY,
                                             0,
                                             "enf_power_prof",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_PERSISTENCE_MODE,
                                             DCGM_FT_INT64,
                                             8,
                                             "persistance_mode",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MIG_MODE,
                                             DCGM_FT_INT64,
                                             8,
                                             "mig_mode",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CC_MODE,
                                             DCGM_FT_INT64,
                                             8,
                                             "cc_mode",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPM_SUPPORT,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpm_support",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_CUDA_GPU_VISIBLE_DEVICES,
                                             DCGM_FT_STRING,
                                             0,
                                             "cuda_visible_devices",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MIG_MAX_SLICES,
                                             DCGM_FT_INT64,
                                             8,
                                             "mig_max_slices",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MIG_GI_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "mig_gi_info",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MIG_CI_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "mig_ci_info",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MIG_ATTRIBUTES,
                                             DCGM_FT_BINARY,
                                             0,
                                             "mig_attributes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_MODE,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_ECC_CURRENT,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_PENDING,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_pending",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_ECC_PENDING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_ECC_SBE_VOL_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_ECC_DBE_VOL_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_ECC_SBE_AGG_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_ECC_DBE_AGG_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_L1,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_l1",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_VOL_L1*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_L1,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_l1",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_VOL_L1*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_L2,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_l2",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_VOL_L2*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_L2,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_l2",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_VOL_L2*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_DEV,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_device",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_VOL_DEV*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_DEV,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_device",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_VOL_DEV*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_REG,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_register",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_VOL_REG*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_REG,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_register",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_VOL_REG*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_TEX,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_texture",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_VOL_TEX*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_TEX,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_texture",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_VOL_TEX*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_L1,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_l1",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_AGG_L1*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_L1,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_l1",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_AGG_L1*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_L2,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_l2",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_AGG_L2*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_L2,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_l2",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_AGG_L2*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_DEV,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_device",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_AGG_DEV*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_DEV,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_device",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_AGG_DEV*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_REG,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_register",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_AGG_REG*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_REG,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_register",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_AGG_REG*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_TEX,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_texture",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_SBE_AGG_TEX*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_TEX,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_texture",
                                             DCGM_FS_DEVICE,
                                             0, /*NVML_FI_DEV_ECC_DBE_AGG_TEX*/
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_SHM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_shared",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_SHM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_shared",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_CBU,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_cbu",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_CBU,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_cbu",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_VOL_SRM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_volatile_sram",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_VOL_SRM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_volatile_sram",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_SHM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_shared",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_SHM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_shared",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_CBU,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_cbu",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_CBU,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_cbu",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_SBE_AGG_SRM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_sbe_aggregate_sram",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ECC_DBE_AGG_SRM,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_dbe_aggregate_sram",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SRAM_EXCEEDED,
                                             DCGM_FT_INT64,
                                             8,
                                             "ecc_threshold_sram",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_UTIL,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_utilization",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEM_COPY_UTIL,
                                             DCGM_FT_INT64,
                                             8,
                                             "mem_copy_utilization",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ENC_UTIL,
                                             DCGM_FT_INT64,
                                             8,
                                             "enc_utilization",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DEC_UTIL,
                                             DCGM_FT_INT64,
                                             8,
                                             "dec_utilization",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VBIOS_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "vbios_version",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_AFFINITY_0,
                                             DCGM_FT_INT64,
                                             8,
                                             "mem_affinity_0",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_AFFINITY_1,
                                             DCGM_FT_INT64,
                                             8,
                                             "mem_affinity_1",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_AFFINITY_2,
                                             DCGM_FT_INT64,
                                             8,
                                             "mem_affinity_2",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_AFFINITY_3,
                                             DCGM_FT_INT64,
                                             8,
                                             "mem_affinity_3",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BAR1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "bar1_total",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BAR1_USED,
                                             DCGM_FT_INT64,
                                             8,
                                             "bar1_used",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BAR1_FREE,
                                             DCGM_FT_INT64,
                                             8,
                                             "bar1_free",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_total",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_FREE,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_free",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_USED,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_used",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_RESERVED,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_resv",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_USED_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "fb_USDP",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_VIRTUAL_MODE,
                                             DCGM_FT_INT64,
                                             8,
                                             "virtualization_mode",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_INSTANCE_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "active_vgpu_instance_ids",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_UTIL_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_instance_utilizations",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_PROCESS_UTIL_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_instance_per_process_utilization",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_VM_ID,
                                             DCGM_FT_STRING,
                                             0,
                                             "vgpu_instance_vm_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_VM_NAME,
                                             DCGM_FT_STRING,
                                             0,
                                             "vgpu_instance_vm_name",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_TYPE,
                                             DCGM_FT_INT64,
                                             8,
                                             "vgpu_instance_type",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_UUID,
                                             DCGM_FT_STRING,
                                             0,
                                             "vgpu_instance_uuid",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_DRIVER_VERSION,
                                             DCGM_FT_STRING,
                                             0,
                                             "vgpu_instance_driver_version",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_MEMORY_USAGE,
                                             DCGM_FT_INT64,
                                             8,
                                             "vgpu_instance_memory_usage",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_INSTANCE_LICENSE_STATUS,
                                             DCGM_FT_STRING,
                                             0,
                                             "vgpu_instance_license_state",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_40));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_LICENSE_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "vgpu_instance_license_status",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_FRAME_RATE_LIMIT,
                                             DCGM_FT_INT64,
                                             8,
                                             "vgpu_instance_frame_rate_limit",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_PCI_ID,
                                             DCGM_FT_STRING,
                                             0,
                                             "vgpu_instance_pci_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_ENC_STATS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_instance_enc_stats",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_ENC_SESSIONS_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_instance_enc_sessions_info",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_FBC_STATS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_instance_fbc_stats",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_FBC_SESSIONS_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_instance_fbc_sessions_info",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_GPU_INSTANCE_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "vgpu_instance_gpu_instance_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_SUPPORTED_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "supported_type_info",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_SUPPORTED_IDS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_type_ids",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_TYPE_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_type_info",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_TYPE_NAME,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_type_name",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_TYPE_CLASS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_type_class",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_TYPE_LICENSE,
                                             DCGM_FT_BINARY,
                                             0,
                                             "vgpu_type_license",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_CREATABLE_IDS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "creatable_vgpu_type_ids",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ENC_STATS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "enc_stats",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FBC_STATS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "fbc_stats",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FBC_SESSIONS_INFO,
                                             DCGM_FT_BINARY,
                                             0,
                                             "fbc_sessions_info",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "accounting_data",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "retired_pages_sbe",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "retired_pages_dbe",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_RETIRED_DBE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GRAPHICS_PIDS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "graphics_pids",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_COMPUTE_PIDS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "compute_pids",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_SUPPORTED,
                                             DCGM_FT_BINARY,
                                             0,
                                             "supported_clocks",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_GPU_SYNC_BOOST,
                                             DCGM_FT_BINARY,
                                             0,
                                             "sync_boost",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PAGE_RETIRED_PENDING,
                                             DCGM_FT_INT64,
                                             8,
                                             "retired_pages_pending",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_RETIRED_PENDING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ROW_REMAP_UNCORRECTABLE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "uncorrectable_remapped_rows",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_REMAPPED_UNC,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BANK_REMAP_AVAIL_MAX,
                                             DCGM_FT_INT64,
                                             8,
                                             "remap_rows_avail_max",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BANK_REMAP_AVAIL_HIGH,
                                             DCGM_FT_INT64,
                                             8,
                                             "remap_rows_avail_high",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BANK_REMAP_AVAIL_PARTIAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "remap_rows_avail_partial",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BANK_REMAP_AVAIL_LOW,
                                             DCGM_FT_INT64,
                                             8,
                                             "remap_rows_avail_low",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BANK_REMAP_AVAIL_NONE,
                                             DCGM_FT_INT64,
                                             8,
                                             "remap_rows_avail_none",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ROW_REMAP_CORRECTABLE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "correctable_remapped_rows",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_REMAPPED_COR,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ROW_REMAP_FAILED,
                                             DCGM_FT_INT64,
                                             8,
                                             "row_remap_failure",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_REMAPPED_FAILURE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ROW_REMAP_PENDING,
                                             DCGM_FT_INT64,
                                             8,
                                             "row_remap_pending",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_REMAPPED_PENDING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_INFOROM_VALID,
                                             DCGM_FT_INT64,
                                             8,
                                             "inforom_config_valid",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_XID_ERROR,
                                             DCGM_FT_INT64,
                                             8,
                                             "xid_errors",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_MAX_LINK_GEN,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_max_link_gen",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_MAX_LINK_WIDTH,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_max_link_width",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_LINK_GEN,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_link_gen",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_LINK_WIDTH,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_link_width",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_POWER_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_POWER,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_THERMAL_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "thermal_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_THERMAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_PCI_TOPOLOGY,
                                             DCGM_FT_BINARY,
                                             0,
                                             "system_topology_pci",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_NVLINK_TOPOLOGY,
                                             DCGM_FT_BINARY,
                                             0,
                                             "system_topology_nvlink",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_GPU_AFFINITY,
                                             DCGM_FT_BINARY,
                                             0,
                                             "system_affinity",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SYNC_BOOST_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "sync_boost_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_SYNC_BOOST,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BOARD_LIMIT_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "board_limit_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_BOARD_LIMIT,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_LOW_UTIL_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "low_util_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_LOW_UTILIZATION,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_RELIABILITY_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "reliability_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_RELIABILITY,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_TOTAL_APP_CLOCKS_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "app_clock_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_TOTAL_APP_CLOCKS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_TOTAL_BASE_CLOCKS_VIOLATION,
                                             DCGM_FT_INT64,
                                             8,
                                             "base_clock_violation",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_TOTAL_BASE_CLOCKS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEM_COPY_UTIL_SAMPLES,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "mem_util_samples",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_UTIL_SAMPLES,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_util_samples",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l0",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l1",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L1,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l2",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L2,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l3",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L3,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L4_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l4",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L4,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L5_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l5",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L5,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l0",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l1",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L1,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l2",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L2,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l3",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L3,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L4_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l4",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L4,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L5_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l5",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L5,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l0",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l1",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L1,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l2",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L2,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l3",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L3,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L4_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l4",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L4,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L5_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l5",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L5,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l0",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l1",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L1,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l2",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L2,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l3",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L3,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L4_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l4",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L4,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L5_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l5",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L5,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L0,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l0",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L1,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l1",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L2,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l2",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L3,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l3",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L4,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l4",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L5,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l5",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_total",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_total",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_total",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L6_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l6",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L6,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L7_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l7",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L7,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L8_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l8",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L8,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L9_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l9",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L9,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L10_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l10",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L10,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L11_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l11",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L11,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L12_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l12",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L13_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l13",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L14_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l14",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L15_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l15",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L16_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l16",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L17_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_l17",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L6_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l6",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L6,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L7_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l7",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L7,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L8_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l8",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L8,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L9_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l9",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L9,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L10_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l10",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L10,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L11_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l11",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L11,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L12_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l12",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L13_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l13",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L14_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l14",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L15_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l15",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L16_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l16",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L17_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_l17",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L6_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l6",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L6,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L7_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l7",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L7,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L8_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l8",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L8,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L9_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l9",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L9,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L10_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l10",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L10,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L11_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l11",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L11,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L12_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l12",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L13_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l13",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L14_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l14",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L15_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l15",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L16_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l16",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L17_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_l17",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L6_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l6",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L6,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L7_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l7",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L7,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L8_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l8",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L8,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L9_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l9",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L9,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L10_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l10",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L10,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L11_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l11",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L11,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L12_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l12",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L13_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l13",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L14_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l14",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L15_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l15",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L16_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l16",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L17_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_l17",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L6,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l6",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L7,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l7",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L8,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l8",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L9,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l9",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L10,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l10",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L11,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l11",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L12,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l12",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L13,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l13",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L14,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l14",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L15,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l15",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L16,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l16",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L17,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_l17",
                                             DCGM_FS_DEVICE,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_crc_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_ERROR_DL_CRC,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_ERROR_DL_RECOVERY,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_ERROR_DL_REPLAY,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(
        DCGM_FI_DEV_NVLINK_LINK_STATUS,
        DCGM_FT_INT64,
        8,
        "nvlink_state",
        DCGM_FS_ENTITY,
        /* NVML_FI_DEV_NVLINK_GET_STATE - override, to allow FE_LINK entity handling */
        0,
        "",
        DCGM_FE_LINK,
        getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_ibpc_port_xmit_wait",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_TEMP_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "memory_temp",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "C",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_ERROR,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_nvlink_errors",
                                             DCGM_FE_GPU,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_VOLTAGE_MVOLT,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_voltage_mvolt",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_CURRENT_IDDQ,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_current_iddq",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_CURRENT_IDDQ_REV,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_current_iddq_rev",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_CURRENT_IDDQ_DVDD,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_current_iddq_dvdd",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_POWER_VDD_WATTS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_power_vdd",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_POWER_DVDD_WATTS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_power_dvdd",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_POWER_HVDD_WATTS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_power_hvdd",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_THROUGHPUT_TX,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_tx",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_THROUGHPUT_RX,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_throughput_rx",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_FATAL_ERRORS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_fatal_errors",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_NON_FATAL_ERRORS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_non_fatal_errors",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_RECOVERY_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_recovery_errors",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_REPLAY_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_replay_errors",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_FLIT_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_flit_errors",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_LOW_VC0,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_low_vc0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_LOW_VC1,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_low_vc1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_LOW_VC2,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_low_vc2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_LOW_VC3,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_low_vc",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_MEDIUM_VC0,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_medium_vc0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_MEDIUM_VC1,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_medium_vc1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_MEDIUM_VC2,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_medium_vc2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_MEDIUM_VC3,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_medium_vc3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_HIGH_VC0,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_high_vc0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_HIGH_VC1,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_high_vc1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_HIGH_VC2,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_high_vc2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_HIGH_VC3,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_high_vc3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_PANIC_VC0,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_panic_vc0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_PANIC_VC1,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_panic_vc1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_PANIC_VC2,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_panic_vc2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_PANIC_VC3,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_panic_vc3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_SAMPLE_VC0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_count_vc0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_SAMPLE_VC1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_count_vc1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_SAMPLE_VC2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_count_vc2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_LATENCY_SAMPLE_VC3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_latency_count_vc3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L4_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane4",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L5_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane5",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L6_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane6",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_CRC_ERROR_L7_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_crc_errors_lane7",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L4_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane4",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L5_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane5",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L6_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane6",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_ECC_ERROR_L7_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_ecc_errors_lane7",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L0,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link0",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L1,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link1",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L2,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link2",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L3,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link3",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L4,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link4",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L5,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link5",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L6,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link6",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L7,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link7",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L8,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link8",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L9,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link9",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L10,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link10",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L11,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link11",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L12,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link12",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L13,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link13",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L14,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link14",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L15,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link15",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L16,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link16",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L17,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_link17",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SXID_FATAL_ERROR,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_fatal_error",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SXID_NON_FATAL_ERROR,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_non_fatal_error",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_TEMP_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_current_temperature",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "C",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_TEMP_SLOWDOWN_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_slowdown_temperature",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "C",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_TEMP_SHUTDOWN_CELSIUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_shutdown_temperature",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "C",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_CUDA_GPU_COMPUTE_CAPABILITY,
                                             DCGM_FT_INT64,
                                             0,
                                             "cuda_compute_capability",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_P2P_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "p2p_nvlink_status",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "C",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "gr_engine_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_SM_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "sm_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_SM_OCCUPANCY_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "sm_occupancy",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_TENSOR_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "tensor_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_DRAM_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "dram_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_I,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_FP64_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "fp64_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_FP32_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "fp32_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_FP16_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "fp16_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "pcie_tx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "pcie_rx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "prof_nvlink_tx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "prof_nvlink_rx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_IMMA_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "tensor_imma_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_HMMA_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "tensor_hmma_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_DFMA_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "tensor_dfma_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_INT_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "integer_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_utilization_total",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU_CORE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_UTIL_USER_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_utilization_user",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU_CORE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_UTIL_NICE_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_utilization_nice",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU_CORE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_UTIL_SYS_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_utilization_sys",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU_CORE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_UTIL_IRQ_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_utilization_irq",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU_CORE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_TEMP_CELSIUS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_temp",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_TEMP_WARNING_CELSIUS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_temp_warn",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_TEMP_CRITICAL_CELSIUS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_temp_crit",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_CLOCK_CURRENT,
                                             DCGM_FT_INT64,
                                             8,
                                             "cpu_clock",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU_CORE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_POWER_LIMIT_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_power_limit",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_POWER_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cpu_power_utilization",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MODULE_POWER_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "module_power_utilization",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SYSIO_POWER_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "sysio_power_utilization",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_VENDOR,
                                             DCGM_FT_STRING,
                                             0,
                                             "cpu_vendor_name",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_MODEL,
                                             DCGM_FT_STRING,
                                             0,
                                             "cpu_model_name",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_LINK_QUANTITY,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_link_count",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_COUNT,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_LINK_STATUS,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_link_status",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_GET_STATUS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_MAX_BANDWIDTH,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_max_bandwidth",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_GET_MAX_BW,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    for (unsigned int fieldId = DCGM_FI_PROF_NVDEC_UTIL_0_RATIO; fieldId <= DCGM_FI_PROF_NVDEC_UTIL_7_RATIO; fieldId++)
    {
        std::string tag = fmt::format("nvdec{}_active", fieldId - DCGM_FI_PROF_NVDEC_UTIL_0_RATIO);

        DcgmFieldsPopulateOneFieldWithFormatting(fieldId,
                                                 DCGM_FT_DOUBLE,
                                                 0,
                                                 tag.c_str(),
                                                 DCGM_FS_DEVICE,
                                                 0,
                                                 "",
                                                 DCGM_FE_GPU,
                                                 getWidthForEnum(DCGM_FIELD_WIDTH_5));
    }

    for (unsigned int fieldId = DCGM_FI_PROF_NVJPG_UTIL_0_RATIO; fieldId <= DCGM_FI_PROF_NVJPG_UTIL_7_RATIO; fieldId++)
    {
        std::string tag = fmt::format("nvjpg{}_active", fieldId - DCGM_FI_PROF_NVJPG_UTIL_0_RATIO);

        DcgmFieldsPopulateOneFieldWithFormatting(fieldId,
                                                 DCGM_FT_DOUBLE,
                                                 0,
                                                 tag.c_str(),
                                                 DCGM_FS_DEVICE,
                                                 0,
                                                 "",
                                                 DCGM_FE_GPU,
                                                 getWidthForEnum(DCGM_FIELD_WIDTH_5));
    }

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_NVOFA_UTIL_0_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "nvofa0_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_NVOFA_UTIL_1_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "nvofa1_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_MEMORY_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "gpu_memory_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_DIAGNOSTIC_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "diagnostics_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_PCIE_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "pcie_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_TARGETED_STRESS_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "targeted_stress_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_TARGETED_POWER_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "targeted_power_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_MEMORY_BANDWIDTH_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "memory_bandwidth_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_MEMTEST_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "memory_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_PULSE_TEST_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "pulse_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_EUD_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "eud_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_CPU_EUD_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "cpu_eud_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_SOFTWARE_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "software_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_NVBANDWIDTH_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "nvbandwidth_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_NCCL_TESTS_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "nccl_tests_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_CPU_SDC_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "cpu_sdc_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_NIC_EUD_RESULT,
                                             DCGM_FT_INT64,
                                             sizeof(std::int64_t),
                                             "nic_eud_test_result",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_xmit_packets",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_XMIT_PACKETS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_xmit_bytes",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_XMIT_BYTES,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rcv_packets",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_RCV_PACKETS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rcv_bytes",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_RCV_BYTES,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_PACKET_MALFORMED_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_malformed_packets_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_MALFORMED_PACKET_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_PACKET_DROPPED_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_buffer_overrun_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_BUFFER_OVERRUN_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rcv_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_RCV_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_REMOTE_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rcv_remote_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_RCV_REMOTE_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_GENERAL_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rcv_general_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_RCV_GENERAL_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_INTEGRITY_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rcv_local_link_integrity_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_LOCAL_LINK_INTEGRITY_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_DISCARD_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_xmit_discards",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_XMIT_DISCARDS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_SUCCESSFUL_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_link_recovery_successful",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_LINK_RECOVERY_SUCCESSFUL_EVENTS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_link_recovery_failed",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_LINK_RECOVERY_FAILED_EVENTS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_EVENT_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_link_recovery",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_LINK_RECOVERY_EVENTS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_SYMBOL_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_symbol_err",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_SYMBOL_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_SYMBOL_BER_RAW,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_symbol_ber",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_SYMBOL_BER,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_SYMBOL_BER_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "nvlink_symbol_ber_float",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RAW,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_effective_ber",
                                             DCGM_FS_ENTITY,
                                             NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_BER,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "nvlink_effective_ber_float",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "BER",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_EFFECTIVE_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_effective_errors",
                                             DCGM_FS_ENTITY,
                                             NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_ECC_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ecc_data_error_count_total",
                                             DCGM_FS_ENTITY,
                                             NVML_FI_DEV_NVLINK_ECC_DATA_ERROR_COUNT_TOTAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DIAG_STATUS,
                                             DCGM_FT_BINARY,
                                             0,
                                             "diag_status",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_HEALTH,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_health",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_ACTIVE_PCIE_LINK_WIDTH,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_active_pcie_link_width",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_ACTIVE_PCIE_LINK_SPEED,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_active_pcie_link_speed",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_EXPECT_PCIE_LINK_WIDTH,
                                             DCGM_FT_INT64,
                                             8,
                                             "connectx_expect_pcie_link_width",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_EXPECT_PCIE_LINK_SPEED,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_expect_pcie_link_speed",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_7));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_CORRECTABLE_ERROR_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_correctable_err_status",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_CORRECTABLE_ERROR_MASK,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_correctable_err_mask",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_uncorrectable_err_status",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_uncorrectable_err_mask",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_uncorrectable_err_severity",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_TEMP_CELSIUS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "cx_dev_temp",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_GUID,
                                             DCGM_FT_STRING,
                                             0,
                                             "cx_guid",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_NAME,
                                             DCGM_FT_STRING,
                                             0,
                                             "cx_name",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_40));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_PCI_BUS_ID,
                                             DCGM_FT_STRING,
                                             0,
                                             "cx_pci_bus_id",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    /* Per-link NVLink metrics keyed by a dcgm_link_t entity (DCGM_FE_LINK). A single field id
       covers every link; the link index is carried in the entity, so these scale to any number
       of links without new field ids. The legacy L0-L17 fields above remain for compatibility. */
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_PER_LINK_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_flit_crc_error_count_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_PER_LINK_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_data_crc_error_count_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_PER_LINK_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_replay_error_count_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_PER_LINK_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_recovery_error_count_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_PER_LINK,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_throughput_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_PER_LINK,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_throughput_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             getTextForEnum(DCGM_FIELD_UNIT_BW_MBPS),
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_bytes_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_bytes_per_link",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateNvLinkProfileFieldRange(
        DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_FIRST_ID, DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_LAST_ID, 0);

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_C2C_TX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_tx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_C2C_TX_DATA_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_tx_data_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_C2C_RX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_rx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_C2C_RX_DATA_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_rx_data_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_HOSTMEM_CACHE_HIT,
                                             DCGM_FT_INT64,
                                             0,
                                             "hostmem_cache_hit",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_HOSTMEM_CACHE_MISS,
                                             DCGM_FT_INT64,
                                             0,
                                             "hostmem_cache_miss",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PEERMEM_CACHE_HIT,
                                             DCGM_FT_INT64,
                                             0,
                                             "peermem_cache_hit",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PEERMEM_CACHE_MISS,
                                             DCGM_FT_INT64,
                                             0,
                                             "peermem_cache_miss",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    /* Cumulative GPM counter fields - core metrics */
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_SM_CYCLES_ELAPSED_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "sm_cycles_elapsed",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_SM_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "sm_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_MMA_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "mma_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_DMMA_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "dmma_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_HMMA_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "hmma_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_IMMA_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "imma_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_DFMA_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "dfma_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PCIE_TX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "pcie_tx_bytes_total",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PCIE_RX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "pcie_rx_bytes_total",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_INT_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "integer_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_FP64_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "fp64_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_FP32_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "fp32_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_FP16_CYCLES_ACTIVE_TOTAL,
                                             DCGM_FT_INT64,
                                             0,
                                             "fp16_cycles_active",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID,
                                             DCGM_FT_STRING,
                                             0,
                                             "infiniband_guid",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_40));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER,
                                             DCGM_FT_STRING,
                                             0,
                                             "chassis_serial",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_40));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER,
                                             DCGM_FT_INT64,
                                             0,
                                             "chassis_slot_number",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PLATFORM_TRAY_INDEX,
                                             DCGM_FT_INT64,
                                             0,
                                             "tray_index",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PLATFORM_HOST_ID,
                                             DCGM_FT_INT64,
                                             0,
                                             "host_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PLATFORM_PEER_TYPE,
                                             DCGM_FT_INT64,
                                             0,
                                             "peer_type",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PLATFORM_MODULE_ID,
                                             DCGM_FT_INT64,
                                             0,
                                             "module_id",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    // Link-based PRM metrics using dcgm_link_t entities
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPRM_OPER_RECOVERY,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_pprm_oper_recovery",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SINCE_LAST_SECONDS,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_recovery_since_last_seconds",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_TIME_BETWEEN_LAST_TWO,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_recovery_time_between_last_two",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SUCCESSFUL_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_recovery_total_successful_events",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_RECOVERY_SUCCESSFUL_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_physical_successful_recovery_events",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_LINK_DOWN_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_physical_link_down_counter",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_plr_rcv_codes",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_plr_rcv_code_err",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_UNCORRECTABLE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_plr_rcv_uncorrectable_code",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_CODE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_plr_xmit_codes",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_CODE_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_plr_xmit_retry_codes",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_EVENT_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_plr_xmit_retry_events",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_PLR_SYNC_EVENT_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_ppcnt_plr_sync_events",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_LINK_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "c2c_link_error_intr",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_ERROR_INTR,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_LINK_REPLAY_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "c2c_link_error_replay",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_ERROR_REPLAY,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_LINK_REPLAY_ERROR_B2B_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "c2c_link_error_replay_b2b",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_ERROR_REPLAY_B2B,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_LINK_POWER_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "c2c_link_power_state",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_POWER_STATE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_0_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count0",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_1_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count1",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_1,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_2_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count2",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_2,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_3_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count3",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_3,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_4_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count4",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_4,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_5_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count5",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_5,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_6_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count6",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_6,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_7_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count7",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_7,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_8_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count8",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_8,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_9_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count9",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_9,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_10_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count10",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_10,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_11_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count11",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_11,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_12_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count12",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_12,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_13_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count13",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_13,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_14_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count14",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_14,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_FEC_HISTORY_15_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_fec_history_count15",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_15,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP_NS,
                                             DCGM_FT_INT64,
                                             8,
                                             "clocks_event_power_cap_ns",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST_NS,
                                             DCGM_FT_INT64,
                                             8,
                                             "clocks_event_boost_ns",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN_NS,
                                             DCGM_FT_INT64,
                                             8,
                                             "clocks_event_sw_thermal_slowdown_ns",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN_NS,
                                             DCGM_FT_INT64,
                                             8,
                                             "clocks_event_hw_thermal_slowdown_ns",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN_NS,
                                             DCGM_FT_INT64,
                                             8,
                                             "clocks_event_power_brake_slowdown_ns",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ENABLED,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_smoothing_enabled",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ENABLED,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_PRIV_LVL,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_smoothing_priv_level",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_PRIV_LVL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_IMM_RAMP_DOWN_ENABLED,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_smoothing_imm_ramp_down_enabled",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_IMM_RAMP_DOWN_ENABLED,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_APPLIED_TMP_CEIL_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_applied_tmp_ceil",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_APPLIED_TMP_CEIL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_APPLIED_TMP_FLOOR_WATTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_applied_tmp_floor",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_APPLIED_TMP_FLOOR,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_MAX_PERCENT_TMP_FLOOR_SETTING,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_max_percent_tmp_floor_setting",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_MAX_PERCENT_TMP_FLOOR_SETTING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_MIN_PERCENT_TMP_FLOOR_SETTING,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_min_percent_tmp_floor_setting",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_MIN_PERCENT_TMP_FLOOR_SETTING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_HW_CIRCUITRY_PERCENT_LIFETIME_REMAINING,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_hw_circuitry_percent_lifetime_remaining",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_HW_CIRCUITRY_PERCENT_LIFETIME_REMAINING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_MAX_PRESET_PROFILES,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_smoothing_max_num_preset_profiles",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_MAX_NUM_PRESET_PROFILES,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_PERCENT_TMP_FLOOR,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_profile_percent_tmp_floor",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_PROFILE_PERCENT_TMP_FLOOR,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_UP_RATE,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_profile_ramp_up_rate",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_PROFILE_RAMP_UP_RATE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_DOWN_RATE,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_profile_ramp_down_rate",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_PROFILE_RAMP_DOWN_RATE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_VAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_smoothing_profile_ramp_down_hyst_val",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_VAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ACTIVE_PRESET_PROFILE,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_smoothing_active_preset_profile",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ACTIVE_PRESET_PROFILE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_PERCENT_TMP_FLOOR,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_admin_override_percent_tmp_floor",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_PERCENT_TMP_FLOOR,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_UP_RATE,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_admin_override_ramp_up_rate",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_UP_RATE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_RATE,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_admin_override_ramp_down_rate",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_RATE,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_VAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "power_smoothing_admin_override_ramp_down_hyst_val",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_VAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PCIE_CORRECTABLE_ERROR_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "pcie_count_correctable_errors",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PCIE_COUNT_CORRECTABLE_ERRORS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_IMEX_DOMAIN_STATUS,
                                             DCGM_FT_STRING,
                                             0,
                                             "imex_domain_status",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_IMEX_DAEMON_STATUS,
                                             DCGM_FT_INT64,
                                             8,
                                             "imex_daemon_status",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "#",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_UNREPAIRABLE,
                                             DCGM_FT_INT64,
                                             8,
                                             "memory_unrepairable_flag",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_RECOVERY_ACTION,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_recovery_action",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_GET_GPU_RECOVERY_ACTION,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_FIRMWARE_VERSION,
                                             DCGM_FT_STRING,
                                             8,
                                             "nvswitch_firmware_version",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_SYSTEM_GPU_BIND_EVENT,
                                             DCGM_FT_INT64,
                                             8,
                                             "bind_unbind_event",
                                             DCGM_FS_GLOBAL,
                                             0,
                                             "",
                                             DCGM_FE_NONE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_5));

    /* Base unit fields (1600-1799) */
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BAR1_CAPACITY_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "bar1_capacity_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BAR1_USED_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "bar1_used_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_BAR1_FREE_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "bar1_free_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SM_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "sm_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "memory_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VIDEO_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "video_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SM_APP_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "sm_app_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_APP_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "memory_app_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SM_MAX_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "sm_max_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_MAX_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "memory_max_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VIDEO_MAX_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "video_max_clock_hertz",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "gpu_energy_joules_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FAN_SPEED_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "fan_speed_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_util_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "memory_util_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_ENC_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "enc_util_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_DEC_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "dec_util_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_POWER_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_power_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_POWER,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_thermal_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_THERMAL,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_SYNC_BOOST_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_sync_boost_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_SYNC_BOOST,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_LIMIT_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_limit_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_BOARD_LIMIT,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_LOW_UTIL_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_low_util_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_LOW_UTILIZATION,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_RELIABILITY_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_reliability_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_RELIABILITY,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_APP_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_app_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_TOTAL_APP_CLOCKS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_BASE_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_base_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_PERF_POLICY_TOTAL_BASE_CLOCKS,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_CAPACITY_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_capacity_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_FREE_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_free_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_USED_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_used_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_FB_RESERVED_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "fb_reserved_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU_CI,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_C2C_MAX_BANDWIDTH_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "c2c_max_bandwidth_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_C2C_LINK_GET_MAX_BW,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L0_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l0_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L1_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l1_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L2_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l2_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L3_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l3_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L4_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l4_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L5_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l5_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L6_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l6_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L7_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l7_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L8_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l8_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L9_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l9_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L10_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l10_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L11_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l11_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L12_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l12_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L13_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l13_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L14_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l14_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L15_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l15_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L16_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l16_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_L17_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_l17_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_throughput_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_VGPU_FB_USED_BYTES,
                                             DCGM_FT_INT64,
                                             8,
                                             "vgpu_fb_used_bytes",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_VGPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_LAST_GAP_SECONDS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "nvlink_ppcnt_recovery_last_gap_seconds",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "nvswitch_voltage_volts",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_IDDQ_AMPS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "nvswitch_iddq_amps",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_IDDQ_REV_AMPS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "nvswitch_iddq_rev_amps",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_IDDQ_DVDD_AMPS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "nvswitch_iddq_dvdd_amps",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_TX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_tx_bytes_total",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_LINK_RX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_link_rx_bytes_total",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    for (unsigned short fieldId = DCGM_FI_DEV_NVLINK_TX_L0_BYTES_PER_SECOND;
         fieldId <= DCGM_FI_DEV_NVLINK_TX_L17_BYTES_PER_SECOND;
         ++fieldId)
    {
        unsigned short const lane = fieldId - DCGM_FI_DEV_NVLINK_TX_L0_BYTES_PER_SECOND;
        auto const tag            = fmt::format("nvlink_tx_l{}_bytes_per_second", lane);
        DcgmFieldsPopulateOneFieldWithFormatting(fieldId,
                                                 DCGM_FT_INT64,
                                                 0,
                                                 tag.c_str(),
                                                 DCGM_FS_DEVICE,
                                                 0,
                                                 "",
                                                 DCGM_FE_GPU,
                                                 getWidthForEnum(DCGM_FIELD_WIDTH_20));
    }
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_tx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    for (unsigned short fieldId = DCGM_FI_DEV_NVLINK_RX_L0_BYTES_PER_SECOND;
         fieldId <= DCGM_FI_DEV_NVLINK_RX_L17_BYTES_PER_SECOND;
         ++fieldId)
    {
        unsigned short const lane = fieldId - DCGM_FI_DEV_NVLINK_RX_L0_BYTES_PER_SECOND;
        auto const tag            = fmt::format("nvlink_rx_l{}_bytes_per_second", lane);
        DcgmFieldsPopulateOneFieldWithFormatting(fieldId,
                                                 DCGM_FT_INT64,
                                                 0,
                                                 tag.c_str(),
                                                 DCGM_FS_DEVICE,
                                                 0,
                                                 "",
                                                 DCGM_FE_GPU,
                                                 getWidthForEnum(DCGM_FIELD_WIDTH_20));
    }
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             0,
                                             "nvlink_rx_bytes_per_second",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_tx_bytes_total",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvswitch_rx_bytes_total",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B",
                                             DCGM_FE_SWITCH,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_HOSTMEM_CACHE_HIT_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "hostmem_cache_hit_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_HOSTMEM_CACHE_MISS_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "hostmem_cache_miss_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PEERMEM_CACHE_HIT_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "peermem_cache_hit_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_PROF_PEERMEM_CACHE_MISS_RATIO,
                                             DCGM_FT_DOUBLE,
                                             0,
                                             "peermem_cache_miss_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CPU_CLOCK_HERTZ,
                                             DCGM_FT_INT64,
                                             8,
                                             "cpu_clock_hertz",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "Hz",
                                             DCGM_FE_CPU_CORE,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_ACTIVE_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_active_pcie_link_bandwidth_bytes_per_second",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B/s",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_CONNECTX_EXPECT_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             8,
                                             "cx_expect_pcie_link_bandwidth_bytes_per_second",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B/s",
                                             DCGM_FE_CONNECTX,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_16));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_SW_THERMAL_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_sw_thermal_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN,
                                             "s",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_HW_THERMAL_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_hw_thermal_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN,
                                             "s",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_GPU_HW_POWER_BRAKE_THROTTLE_SECONDS_TOTAL,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "gpu_hw_power_brake_throttle_seconds_total",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN,
                                             "s",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_SECONDS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_profile_ramp_down_hyst_seconds",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_VAL,
                                             "s",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_SECONDS,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_admin_override_ramp_down_hyst_seconds",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_VAL,
                                             "s",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_MAX_TMP_FLOOR_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_max_tmp_floor_ratio",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_MAX_PERCENT_TMP_FLOOR_SETTING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_MIN_TMP_FLOOR_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_min_tmp_floor_ratio",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_MIN_PERCENT_TMP_FLOOR_SETTING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_LIFETIME_REMAINING_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_lifetime_remaining_ratio",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_HW_CIRCUITRY_PERCENT_LIFETIME_REMAINING,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_TMP_FLOOR_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_profile_tmp_floor_ratio",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_PROFILE_PERCENT_TMP_FLOOR,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_TMP_FLOOR_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "power_smoothing_admin_override_tmp_floor_ratio",
                                             DCGM_FS_DEVICE,
                                             NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_PERCENT_TMP_FLOOR,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_throughput_per_link_bytes_per_second",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B/s",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_TX_PER_LINK_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_tx_per_link_bytes_per_second",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B/s",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_NVLINK_RX_PER_LINK_BYTES_PER_SECOND,
                                             DCGM_FT_INT64,
                                             8,
                                             "nvlink_rx_per_link_bytes_per_second",
                                             DCGM_FS_ENTITY,
                                             0,
                                             "B/s",
                                             DCGM_FE_LINK,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_20));

    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "memory_process_util_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));
    DcgmFieldsPopulateOneFieldWithFormatting(DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO,
                                             DCGM_FT_DOUBLE,
                                             8,
                                             "sm_process_util_ratio",
                                             DCGM_FS_DEVICE,
                                             0,
                                             "",
                                             DCGM_FE_GPU,
                                             getWidthForEnum(DCGM_FIELD_WIDTH_10));

    return 0;
}

/*****************************************************************************/
/*
 * Hash function for measurementcollection keys (char *)
 *
 */
static unsigned int DcgmFieldsKeyHashCB(const void *key)
{
    char *val = (char *)key;
    int len   = (int)strlen(val);
    unsigned int retVal;

    MurmurHash3_x86_32(val, len, 0, &retVal);
    return retVal;
}

/*****************************************************************************/
/*
 * Key compare function
 *
 * Hashtable wants a non-zero return for equal keys, so invert strcmp()'s return
 */
static int DcgmFieldsKeyCmpCB(const void *key1, const void *key2)
{
    int st = strcmp((const char *)key1, (const char *)key2); /* Case sensitive, just like the hash function */

    return (!st); /* Inverted on purpose */
}

/*****************************************************************************/
/*
 * Key free function
 *
 */
static void DcgmFieldsKeyFreeCB(void *key)
{
    /* Since this is a malloc'd string, free it */
    free(key);
}

/*****************************************************************************/
/*
 * Value free function
 *
 */
static void DcgmFieldsValueFreeCB(void *value)
{
    dcgm_field_meta_t *fieldMeta = (dcgm_field_meta_t *)value;
    if (fieldMeta->valueFormat)
    {
        free(fieldMeta->valueFormat);
    }
}

/*****************************************************************************/
static int DcgmFieldsPopulateHashTable(void)
{
    int st, i;
    dcgm_field_meta_t *fieldMeta = nullptr;
    dcgm_field_meta_p found      = nullptr;

    st = hashtable_init(
        &dcgmFieldsKeyToIdMap, DcgmFieldsKeyHashCB, DcgmFieldsKeyCmpCB, DcgmFieldsKeyFreeCB, DcgmFieldsValueFreeCB);
    if (st)
        return -1;

    for (i = 0; i < DCGM_FI_SYSTEM_FIELD_MAX_IDS; i++)
    {
        fieldMeta = dcgmFieldMeta[i];
        if (!fieldMeta)
            continue;

        /* Make sure the field tag doesn't exist already */
        found = (dcgm_field_meta_p)hashtable_get(&dcgmFieldsKeyToIdMap, fieldMeta->tag);
        if (found != nullptr)
        {
            /* log_error("Found duplicate tag {} with id {} while inserting id {}", */
            /*             fieldMeta->tag, found->fieldId, fieldMeta->fieldId); */
            hashtable_close(&dcgmFieldsKeyToIdMap);
            return -1;
        }

        /* Doesn't exist. Insert ours, using tag as the key */
        st = hashtable_set(&dcgmFieldsKeyToIdMap, strdup(fieldMeta->tag), fieldMeta);
        if (st)
        {
            /* log_error( "Error {} while inserting tag {}", st, fieldMeta->tag); */
            hashtable_close(&dcgmFieldsKeyToIdMap);
            return -1;
        }
    }

    return 0;
}

/*****************************************************************************/
extern "C" DCGM_PUBLIC_API int DcgmFieldsInit(void)
{
    int st;

    if (dcgmFieldsInitialized)
        return 0;

    st = DcgmFieldsPopulateFieldTableWithFormatting();
    if (st)
        return -1;

    /* Create the hash table of tags to IDs */
    st = DcgmFieldsPopulateHashTable();
    if (st)
        return -1;

    dcgmFieldsInitialized = 1;
    return 0;
}

/*****************************************************************************/
extern "C" DCGM_PUBLIC_API int DcgmFieldsTerm(void)
{
    int i;

    if (!dcgmFieldsInitialized)
        return 0; /* Nothing to do */

    hashtable_close(&dcgmFieldsKeyToIdMap);

    /* Zero the structure just to be sure */
    memset(&dcgmFieldsKeyToIdMap, 0, sizeof(dcgmFieldsKeyToIdMap));

    for (i = 0; i < DCGM_FI_SYSTEM_FIELD_MAX_IDS; i++)
    {
        if (!dcgmFieldMeta[i])
            continue;

        free(dcgmFieldMeta[i]);
        dcgmFieldMeta[i] = 0;
    }

    dcgmFieldsInitialized = 0;
    return 0;
}

/*****************************************************************************/
extern "C" DCGM_PUBLIC_API dcgm_field_meta_p DcgmFieldGetById(unsigned short fieldId)
{
    if (!dcgmFieldsInitialized)
        return 0;
    if (fieldId >= DCGM_FI_SYSTEM_FIELD_MAX_IDS)
        return 0;

    return dcgmFieldMeta[fieldId];
}

/*****************************************************************************/
extern "C" DCGM_PUBLIC_API dcgm_field_meta_p DcgmFieldGetByTag(const char *tag)
{
    dcgm_field_meta_p retVal = 0;

    if (!dcgmFieldsInitialized || !tag)
        return 0;

    retVal = (dcgm_field_meta_p)hashtable_get(&dcgmFieldsKeyToIdMap, tag);
    return retVal;
}

/*****************************************************************************/
extern "C" DCGM_PUBLIC_API const char *DcgmFieldsGetEntityGroupString(dcgm_field_entity_group_t entityGroupId)
{
    switch (entityGroupId)
    {
        case DCGM_FE_GPU:
            return "GPU";
        case DCGM_FE_VGPU:
            return "vGPU";
        case DCGM_FE_SWITCH:
            return "Switch";
        case DCGM_FE_GPU_I:
            return "GPU_I";
        case DCGM_FE_GPU_CI:
            return "GPU_CI";
        case DCGM_FE_LINK:
            return "LINK";
        case DCGM_FE_CPU:
            return "CPU";
        case DCGM_FE_CPU_CORE:
            return "CPU_CORE";
        case DCGM_FE_CONNECTX:
            return "ConnectX";
        default:
        case DCGM_FE_NONE:
            return "None";
    }
}

/*****************************************************************************/
/*
 * Map an NVLink link index and direction to the matching NVML GPM per-link metric id.
 *
 * The GPM enums are laid out as two contiguous RX/TX pairs: links 0-17 start at
 * NVML_GPM_METRIC_NVLINK_L0_RX_PER_SEC and links 18-35 at
 * NVML_GPM_METRIC_NVLINK_L18_RX_PER_SEC. Returns 0 if the link is out of range.
 */
static unsigned int NvLinkLinkIndexToGpmMetricId(unsigned int linkIndex, bool isRx)
{
    if (linkIndex <= 17)
    {
        unsigned int base = isRx ? NVML_GPM_METRIC_NVLINK_L0_RX_PER_SEC : NVML_GPM_METRIC_NVLINK_L0_TX_PER_SEC;
        return base + 2 * linkIndex;
    }
    if (linkIndex <= 35)
    {
        unsigned int base = isRx ? NVML_GPM_METRIC_NVLINK_L18_RX_PER_SEC : NVML_GPM_METRIC_NVLINK_L18_TX_PER_SEC;
        return base + 2 * (linkIndex - 18);
    }
    return 0;
}

unsigned int DcgmFieldIdToNvmlGpmMetricId(unsigned int fieldId,
                                          dcgm_field_entity_group_t entityGroupId,
                                          bool &isPercentageField,
                                          unsigned int linkIndex)
{
    static_assert(DCGM_FI_PROF_FIELD_LAST_ID == DCGM_FI_PROF_FP16_CYCLES_ACTIVE_TOTAL);

    isPercentageField = false;

    if (fieldId >= DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_FIRST_ID
        && fieldId <= DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_LAST_ID)
    {
        unsigned int const offset          = fieldId - DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_FIRST_ID;
        unsigned int const legacyLinkIndex = offset / 2;
        bool const isRx                    = (offset % 2) != 0;
        return NvLinkLinkIndexToGpmMetricId(legacyLinkIndex, isRx);
    }

    switch (fieldId)
    {
        case DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID:
            return NvLinkLinkIndexToGpmMetricId(linkIndex, /* isRx */ false);

        case DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID:
            return NvLinkLinkIndexToGpmMetricId(linkIndex, /* isRx */ true);

        case DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_GRAPHICS_UTIL;

        case DCGM_FI_PROF_SM_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_SM_UTIL;

        case DCGM_FI_PROF_SM_OCCUPANCY_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_SM_OCCUPANCY;

        case DCGM_FI_PROF_TENSOR_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_ANY_TENSOR_UTIL;

        case DCGM_FI_PROF_DRAM_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_DRAM_BW_UTIL;

        case DCGM_FI_PROF_FP64_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_FP64_UTIL;

        case DCGM_FI_PROF_FP32_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_FP32_UTIL;

        case DCGM_FI_PROF_FP16_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_FP16_UTIL;

        case DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND:
            return NVML_GPM_METRIC_PCIE_TX_PER_SEC;

        case DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND:
            return NVML_GPM_METRIC_PCIE_RX_PER_SEC;

        case DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND:
            if (entityGroupId == DCGM_FE_LINK)
            {
                return NvLinkLinkIndexToGpmMetricId(linkIndex, /* isRx */ false);
            }
            return NVML_GPM_METRIC_NVLINK_TOTAL_TX_PER_SEC;

        case DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND:
            if (entityGroupId == DCGM_FE_LINK)
            {
                return NvLinkLinkIndexToGpmMetricId(linkIndex, /* isRx */ true);
            }
            return NVML_GPM_METRIC_NVLINK_TOTAL_RX_PER_SEC;

        case DCGM_FI_PROF_IMMA_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_IMMA_TENSOR_UTIL;

        case DCGM_FI_PROF_HMMA_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_HMMA_TENSOR_UTIL;

        case DCGM_FI_PROF_DFMA_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_DFMA_TENSOR_UTIL;

        case DCGM_FI_PROF_INT_UTIL_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_INTEGER_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_0_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_0_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_1_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_1_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_2_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_2_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_3_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_3_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_4_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_4_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_5_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_5_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_6_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_6_UTIL;

        case DCGM_FI_PROF_NVDEC_UTIL_7_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVDEC_7_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_0_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_0_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_1_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_1_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_2_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_2_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_3_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_3_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_4_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_4_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_5_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_5_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_6_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_6_UTIL;

        case DCGM_FI_PROF_NVJPG_UTIL_7_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVJPG_7_UTIL;

        case DCGM_FI_PROF_NVOFA_UTIL_0_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVOFA_0_UTIL;

        case DCGM_FI_PROF_NVOFA_UTIL_1_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_NVOFA_1_UTIL;

        case DCGM_FI_PROF_C2C_TX_BYTES_PER_SECOND:
            return NVML_GPM_METRIC_C2C_TOTAL_TX_PER_SEC;

        case DCGM_FI_PROF_C2C_TX_DATA_BYTES_PER_SECOND:
            return NVML_GPM_METRIC_C2C_DATA_TX_PER_SEC;

        case DCGM_FI_PROF_C2C_RX_BYTES_PER_SECOND:
            return NVML_GPM_METRIC_C2C_TOTAL_RX_PER_SEC;

        case DCGM_FI_PROF_C2C_RX_DATA_BYTES_PER_SECOND:
            return NVML_GPM_METRIC_C2C_DATA_RX_PER_SEC;

        case DCGM_FI_PROF_HOSTMEM_CACHE_HIT:
            return NVML_GPM_METRIC_HOSTMEM_CACHE_HIT;

        case DCGM_FI_PROF_HOSTMEM_CACHE_MISS:
            return NVML_GPM_METRIC_HOSTMEM_CACHE_MISS;

        case DCGM_FI_PROF_PEERMEM_CACHE_HIT:
            return NVML_GPM_METRIC_PEERMEM_CACHE_HIT;

        case DCGM_FI_PROF_PEERMEM_CACHE_MISS:
            return NVML_GPM_METRIC_PEERMEM_CACHE_MISS;

        case DCGM_FI_PROF_HOSTMEM_CACHE_HIT_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_HOSTMEM_CACHE_HIT;

        case DCGM_FI_PROF_HOSTMEM_CACHE_MISS_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_HOSTMEM_CACHE_MISS;

        case DCGM_FI_PROF_PEERMEM_CACHE_HIT_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_PEERMEM_CACHE_HIT;

        case DCGM_FI_PROF_PEERMEM_CACHE_MISS_RATIO:
            isPercentageField = true;
            return NVML_GPM_METRIC_PEERMEM_CACHE_MISS;

        /* Cumulative GPM counter metrics */
        case DCGM_FI_PROF_SM_CYCLES_ELAPSED_TOTAL:
            return NVML_GPM_METRIC_SM_CYCLES_ELAPSED;

        case DCGM_FI_PROF_SM_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_SM_CYCLES_ACTIVE;

        case DCGM_FI_PROF_MMA_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_MMA_CYCLES_ACTIVE;

        case DCGM_FI_PROF_DMMA_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_DMMA_CYCLES_ACTIVE;

        case DCGM_FI_PROF_HMMA_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_HMMA_CYCLES_ACTIVE;

        case DCGM_FI_PROF_IMMA_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_IMMA_CYCLES_ACTIVE;

        case DCGM_FI_PROF_DFMA_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_DFMA_CYCLES_ACTIVE;

        case DCGM_FI_PROF_PCIE_TX_BYTES_TOTAL:
            return NVML_GPM_METRIC_PCIE_TX;

        case DCGM_FI_PROF_PCIE_RX_BYTES_TOTAL:
            return NVML_GPM_METRIC_PCIE_RX;

        case DCGM_FI_PROF_INT_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_INTEGER_CYCLES_ACTIVE;

        case DCGM_FI_PROF_FP64_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_FP64_CYCLES_ACTIVE;

        case DCGM_FI_PROF_FP32_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_FP32_CYCLES_ACTIVE;

        case DCGM_FI_PROF_FP16_CYCLES_ACTIVE_TOTAL:
            return NVML_GPM_METRIC_FP16_CYCLES_ACTIVE;

        default:
            DCGM_LOG_ERROR << "Unknown profiling fieldId " << fieldId;
            return 0;
    }

    return 0;
}

/*****************************************************************************/
int DcgmFieldGetAllFieldIds(std::vector<unsigned short> &fieldIds)
{
    if (!dcgmFieldsInitialized)
    {
        DCGM_LOG_ERROR << "Called before fields were initialized";
        return -1;
    }

    fieldIds.clear();

    for (int i = 0; i < DCGM_FI_SYSTEM_FIELD_MAX_IDS; i++)
    {
        if (dcgmFieldMeta[i] != nullptr)
        {
            fieldIds.push_back(dcgmFieldMeta[i]->fieldId);
        }
    }

    return 0;
}

/*****************************************************************************/
