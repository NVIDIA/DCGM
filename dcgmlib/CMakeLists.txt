# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

target_include_directories(dcgm_interface INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}>)

# Hide deprecated field aliases in source-tree builds while preserving them for installed consumers
target_compile_definitions(dcgm_interface INTERFACE
    $<BUILD_INTERFACE:DCGM_DEPRECATED=0>
)

target_link_libraries(dcgm_interface INTERFACE $<BUILD_INTERFACE:sdk_nvml_interface>)
target_link_libraries(dcgm_interface INTERFACE $<BUILD_INTERFACE:error_thresholds>)

install(
    FILES
        dcgm_agent.h
        dcgm_structs.h
        dcgm_fields.h
        dcgm_errors.h
        dcgm_helpers.h
        dcgm_api_export.h
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}"
    COMPONENT Development)

add_subdirectory(src)
