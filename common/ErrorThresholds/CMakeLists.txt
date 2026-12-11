# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

target_include_directories(error_thresholds PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

configure_file(error_thresholds.yaml.in error_thresholds.yaml @ONLY)

configure_file(error_thresholds.yaml.in
               "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_DATAROOTDIR}/${PROJECT_NAME}/error_thresholds.yaml"
               @ONLY)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/error_thresholds.yaml"
              error_thresholds.schema.yaml
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/${PROJECT_NAME}"
        PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ
        COMPONENT libdcgm)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/error_thresholds.yaml"
              "${CMAKE_CURRENT_SOURCE_DIR}/error_thresholds.schema.yaml"
        DESTINATION "${DCGM_TESTS_INSTALL_DIR}/${CMAKE_INSTALL_DATAROOTDIR}/${PROJECT_NAME}"
        PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ
        COMPONENT Tests)

target_sources(error_thresholds PRIVATE
    DcgmErrorThresholds.cpp
    DcgmErrorThresholds.hpp
    DcgmErrorThresholds.inl
)

target_link_libraries(error_thresholds
    PUBLIC
        common_interface
    PRIVATE
        dcgm_logging
        dl
        fmt::fmt
        sdk_nvml_essentials_objects
        yaml-cpp::yaml-cpp
)

add_subdirectory(tests)
