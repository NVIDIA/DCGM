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

#include <DcgmModule.h>
#include <dcgm_api_export.h>

class DcgmHostEngineHandlerLoadModuleTestModule : public DcgmModule
{
public:
    dcgmReturn_t ProcessMessage(dcgm_module_command_header_t *) override
    {
#ifdef DCGM_LOAD_MODULE_TEST_PROCESS_RET
        return DCGM_LOAD_MODULE_TEST_PROCESS_RET;
#else
        return DCGM_ST_OK;
#endif
    }
};

extern "C" {
#ifndef DCGM_LOAD_MODULE_TEST_OMIT_ALLOC
DCGM_PUBLIC_API DcgmModule *dcgm_alloc_module_instance(dcgmCoreCallbacks_t *)
{
#ifdef DCGM_LOAD_MODULE_TEST_NULL_ALLOC
    return nullptr;
#else
    return new DcgmHostEngineHandlerLoadModuleTestModule;
#endif
}
#endif

#ifndef DCGM_LOAD_MODULE_TEST_OMIT_FREE
DCGM_PUBLIC_API void dcgm_free_module_instance(DcgmModule *freeMe)
{
    delete freeMe;
}
#endif

#ifndef DCGM_LOAD_MODULE_TEST_OMIT_PROCESS_MESSAGE
DCGM_PUBLIC_API dcgmReturn_t dcgm_module_process_message(DcgmModule *module,
                                                         dcgm_module_command_header_t *moduleCommand)
{
    return PassMessageToModule(module, moduleCommand);
}
#endif
}
