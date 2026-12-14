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

add_subdirectory(tests)

if (BUILD_TESTING)
    target_sources(targetedstresstests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/TargetedStress_wrapper.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/TargetedStress_wrapper.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/TargetedStressPluginInfo.cpp")
endif()

declare_nvvs_plugin(targetedstress .)

foreach(CUDA_VER IN LISTS SUPPORTED_CUDA_VERSIONS)
    add_subdirectory(Cuda${CUDA_VER})
    target_link_libraries(TargetedStress_${CUDA_VER}
        PRIVATE
            cublas_ops${CUDA_VER})
endforeach()
