# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
if (NOT BUILD_TESTING)
  return()
endif()

add_executable(dcgmlibtests)
target_sources(dcgmlibtests
    PRIVATE
        CacheTests.cpp
        DcgmAccountingManagerTests.cpp
        MigManagerTests.cpp
        ApiTests.cpp
        DcgmGroupManagerTests.cpp
        GpuInstanceTests.cpp
        KeyedVectorTests.cpp
        dcgm_error_tests.cpp
        GpmTests.cpp
        DcgmKmsgReaderTests.cpp
        DcgmNvmlSystemEventThreadTests.cpp
        DcgmResourceManagerTests.cpp
        DcgmTopologyTests.cpp
        DcgmImexManagerTests.cpp
        DcgmCMUtilsTests.cpp
        DcgmNvLinkCachedWatchTests.cpp
        NvmlTaskRunnerTests.cpp
        DcgmModuleCoreTests.cpp
        DcgmModuleCommandValidationTests.cpp
        DcgmCoreCommunicationTests.cpp
        DcgmFieldGroupTests.cpp
        DcgmEntityTypesTests.cpp
        DcgmClientHandlerTests.cpp
        DcgmGpmManagerTests.cpp
        DcgmProfilesTests.cpp
        DcgmHostEngineHandlerTests.cpp
        dcgm_fields_tests.cpp
        DcgmVersionTests.cpp
        DcgmVgpuTests.cpp
)

add_library(dcgm_hostengine_loadmodule_test_module SHARED
        DcgmHostEngineHandlerLoadModuleTestModule.cpp
)
target_link_libraries(dcgm_hostengine_loadmodule_test_module PRIVATE
        dcgm
        dcgm_common
        dcgm_logging
        dcgm_mutex
        fmt::fmt
        modules_objects
)
target_compile_definitions(dcgm_hostengine_loadmodule_test_module PRIVATE DCGM_API_EXPORT=1)

add_library(dcgm_hostengine_loadmodule_missing_symbols_test_module SHARED
        DcgmHostEngineHandlerLoadModuleTestModule.cpp
)
target_link_libraries(dcgm_hostengine_loadmodule_missing_symbols_test_module PRIVATE
        dcgm
        dcgm_common
        dcgm_logging
        dcgm_mutex
        fmt::fmt
        modules_objects
)
target_compile_definitions(dcgm_hostengine_loadmodule_missing_symbols_test_module PRIVATE
        DCGM_API_EXPORT=1
        DCGM_LOAD_MODULE_TEST_OMIT_ALLOC=1
)

add_library(dcgm_hostengine_loadmodule_null_alloc_test_module SHARED
        DcgmHostEngineHandlerLoadModuleTestModule.cpp
)
target_link_libraries(dcgm_hostengine_loadmodule_null_alloc_test_module PRIVATE
        dcgm
        dcgm_common
        dcgm_logging
        dcgm_mutex
        fmt::fmt
        modules_objects
)
target_compile_definitions(dcgm_hostengine_loadmodule_null_alloc_test_module PRIVATE
        DCGM_API_EXPORT=1
        DCGM_LOAD_MODULE_TEST_NULL_ALLOC=1
)

add_dependencies(dcgmlibtests
        dcgm_hostengine_loadmodule_test_module
        dcgm_hostengine_loadmodule_missing_symbols_test_module
        dcgm_hostengine_loadmodule_null_alloc_test_module
)

target_link_libraries(dcgmlibtests PRIVATE
        dcgmtest_interface
        common_interface
        dcgm_interface
        health_interface
        policy_interface
        test-utils
)

target_link_libraries(dcgmlibtests
    PRIVATE
        -Wl,--whole-archive
            mock_objects
            modules_objects
            dcgm_common
            dcgm_logging
            dcgm_mutex
            dcgm_static_private
            transport_objects
            sdk_nvml_essentials_objects
            sdk_nvml_loader
        -Wl,--no-whole-archive
        dcgm_module_transport
        dcgm
        Catch2::Catch2WithMain
        Threads::Threads
        fmt::fmt
        rt
        dl
)

if (${LINK_INJECTION_LIB} STREQUAL "true")
    target_link_libraries(dcgmlibtests PRIVATE nvml_injection)
endif()

if (CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    catch_discover_tests(dcgmlibtests EXTRA_ARGS --colour-mode ansi PROPERTIES RESOURCE_LOCK serial_tests)
endif()
