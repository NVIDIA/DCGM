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

#include "NvmlFuncReturn.h"
#include "dcgm_nvml.h"
#include "nvml_injection_structs.h"
#include <DcgmStringHelpers.h>
#include <InjectedNvml.h>
#include <InjectionKeys.h>
#include <NvmlLogging.h>
#include <NvmlReturnDeserializer.h>
#include <TimestampedData.h>

#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <yaml-cpp/node/node.h>

namespace
{

constexpr char c_injectionFolderEnv[]        = "DCGM_NVML_INJECTION_FOLDER";
constexpr char c_disableGoeEventsEnv[]       = "NVML_INJECTION_DISABLE_GOE_EVENTS";
constexpr char c_legacyXidAccessorErrorEnv[] = "NVML_INJECTION_LEGACY_XID_ACCESSOR_ERROR";

/**
 * Returns the folder the event files are read from.
 *
 * Processes that must not see each other's events, such as parallel test
 * workers, set DCGM_NVML_INJECTION_FOLDER to a folder of their own.
 *
 * @return DCGM_NVML_INJECTION_FOLDER if it is set and non-empty, and
 *         "/run/nvml-injection" otherwise.
 */
static std::string GetInjectionFolder()
{
    char const *folder = std::getenv(c_injectionFolderEnv);
    if (folder == nullptr || folder[0] == '\0')
    {
        return "/run/nvml-injection";
    }

    return folder;
}

static std::string const s_eventFilePathStorage = GetInjectionFolder() + "/event.yaml";
char const *const c_eventFilePath               = s_eventFilePathStorage.c_str();

void SleepForEventTimeout(unsigned int timeoutms)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(timeoutms));
}

template <typename T>
void ParseOptionalEventField(YAML::Node const &root, char const *fieldName, T &value)
{
    if (auto const node = root[fieldName])
    {
        value = node.as<T>();
    }
}

bool IsDeviceFunc(const std::string &funcname, const std::vector<InjectionArgument> &args)
{
    return (funcname.starts_with("nvmlDeviceGet") || funcname.starts_with("nvmlGpmQueryDevice")
            || funcname == "nvmlDeviceValidateInforom" || funcname.starts_with("nvmlDeviceWorkloadPowerProfile")
            || funcname.starts_with("nvmlDeviceReadWritePRM_v") || funcname.starts_with("nvmlDeviceReadPRMCounters_v")
            || funcname.starts_with("nvmlGpmQueryDeviceSupport"))
           && args.size() >= 1 && args[0].GetType() == INJECTION_DEVICE;
}

bool IsGpuInstanceFunc(const std::string &funcname, const std::vector<InjectionArgument> &args)
{
    return funcname.starts_with("nvmlGpuInstanceGet") && args.size() >= 1 && args[0].GetType() == INJECTION_GPUINSTANCE;
}

bool IsComputeInstanceFunc(const std::string &funcname, const std::vector<InjectionArgument> &args)
{
    return funcname.starts_with("nvmlComputeInstanceGet") && args.size() >= 1
           && args[0].GetType() == INJECTION_COMPUTEINSTANCE;
}

bool IsVgpuTypeFunc(const std::string &funcname, const std::vector<InjectionArgument> &args)
{
    return funcname.starts_with("nvmlVgpuTypeGet") && args.size() >= 1;
}

bool IsVgpuInstanceFunc(const std::string &funcname, const std::vector<InjectionArgument> &args)
{
    return funcname.starts_with("nvmlVgpuInstanceGet") && args.size() >= 1;
}

template <typename underlyType, typename resultType>
std::optional<InjectionArgument> BasicKeyParser(const YAML::Node &node)
{
    if (!node)
    {
        return std::nullopt;
    }
    return static_cast<resultType>(node.as<underlyType>());
}

bool MemoryErrorCounterParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    for (YAML::const_iterator layer1 = node.begin(); layer1 != node.end(); ++layer1)
    {
        auto layer1Key = BasicKeyParser<int, nvmlMemoryErrorType_t>(layer1->first);
        auto layer1Val = layer1->second;

        if (!layer1Key)
        {
            return false;
        }
        for (YAML::const_iterator layer2 = layer1Val.begin(); layer2 != layer1Val.end(); ++layer2)
        {
            auto layer2Key = BasicKeyParser<int, nvmlEccCounterType_t>(layer2->first);
            auto layer2Val = layer2->second;

            if (!layer2Key)
            {
                return false;
            }
            for (YAML::const_iterator layer3 = layer2Val.begin(); layer3 != layer2Val.end(); ++layer3)
            {
                auto layer3Key = BasicKeyParser<int, nvmlMemoryLocation_t>(layer3->first);
                auto value     = layer3->second;

                if (!layer3Key)
                {
                    return false;
                }

                if (!value[FUNCTION_RETURN])
                {
                    ah.SetAttribute(key,
                                    layer1Key.value(),
                                    layer2Key.value(),
                                    layer3Key.value(),
                                    NvmlFuncReturn(NVML_ERROR_UNKNOWN));
                }
                auto ret = static_cast<nvmlReturn_t>(value[FUNCTION_RETURN].as<int>());
                if (ret != NVML_SUCCESS)
                {
                    ah.SetAttribute(key, layer1Key.value(), layer2Key.value(), layer3Key.value(), NvmlFuncReturn(ret));
                    continue;
                }
                auto counter = value[RETURN_VALUE].as<unsigned long long>();
                ah.SetAttribute(
                    key, layer1Key.value(), layer2Key.value(), layer3Key.value(), NvmlFuncReturn(ret, counter));
            }
        }
    }
    return true;
}

bool RemappedRowsParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node || !node[FUNCTION_RETURN])
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    auto ret = static_cast<nvmlReturn_t>(node[FUNCTION_RETURN].as<int>());
    if (ret != NVML_SUCCESS)
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    if (!node[RETURN_VALUE] || !node[RETURN_VALUE]["corrRows"] || !node[RETURN_VALUE]["uncRows"]
        || !node[RETURN_VALUE]["isPending"] || !node[RETURN_VALUE]["failureOccurred"])
    {
        return false;
    }
    std::vector<InjectionArgument> args;
    args.emplace_back(node[RETURN_VALUE]["corrRows"].as<unsigned int>());
    args.emplace_back(node[RETURN_VALUE]["uncRows"].as<unsigned int>());
    args.emplace_back(node[RETURN_VALUE]["isPending"].as<unsigned int>());
    args.emplace_back(node[RETURN_VALUE]["failureOccurred"].as<unsigned int>());
    ah.SetAttribute(key, NvmlFuncReturn(ret, args));
    return true;
}

bool VmIdParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlVgpuInstance_t> &ah)
{
    if (!node || !node[FUNCTION_RETURN])
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    auto ret = static_cast<nvmlReturn_t>(node[FUNCTION_RETURN].as<int>());
    if (ret != NVML_SUCCESS)
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    if (!node[RETURN_VALUE] || !node[RETURN_VALUE]["vmId"] || !node[RETURN_VALUE]["vmIdType"])
    {
        return false;
    }
    std::vector<InjectionArgument> args;
    args.emplace_back(node[RETURN_VALUE]["vmId"].as<std::string>());
    args.emplace_back(static_cast<nvmlVgpuVmIdType_t>(node[RETURN_VALUE]["vmIdType"].as<int>()));
    ah.SetAttribute(key, NvmlFuncReturn(ret, args));
    return true;
}

bool ProcessUtilizationParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node || !node[0])
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    // we record ProcessUtilization using timestamp 0
    auto processes = node[0];
    auto ret       = static_cast<nvmlReturn_t>(processes[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (ret != NVML_SUCCESS || !processes[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    ah.SetAttribute(key, NvmlFuncReturn(NVML_SUCCESS));
    for (YAML::const_iterator it = processes[RETURN_VALUE].begin(); it != processes[RETURN_VALUE].end(); ++it)
    {
        auto process = *it;
        if (!process["decUtil"] || !process["encUtil"] || !process["memUtil"] || !process["pid"] || !process["smUtil"]
            || !process["timeStamp"])
        {
            NVML_LOG_ERR("process info misses expectation");
            return false;
        }

        nvmlProcessUtilizationSample_t sample;
        sample.decUtil   = process["decUtil"].as<unsigned int>();
        sample.encUtil   = process["encUtil"].as<unsigned int>();
        sample.memUtil   = process["memUtil"].as<unsigned int>();
        sample.pid       = process["pid"].as<unsigned int>();
        sample.smUtil    = process["smUtil"].as<unsigned int>();
        sample.timeStamp = process["timeStamp"].as<unsigned long long>();
        ah.AddProcessUtilizationRecord(sample.timeStamp, sample);
    }
    return true;
}

bool VgpuProcessUtilizationParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node || !node[0])
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    // we record ProcessUtilization using timestamp 0
    auto processes = node[0];
    auto ret       = static_cast<nvmlReturn_t>(processes[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (ret != NVML_SUCCESS || !processes[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    ah.SetAttribute(key, NvmlFuncReturn(NVML_SUCCESS));
    for (YAML::const_iterator it = processes[RETURN_VALUE].begin(); it != processes[RETURN_VALUE].end(); ++it)
    {
        auto process = *it;
        if (!process["decUtil"] || !process["encUtil"] || !process["memUtil"] || !process["pid"] || !process["smUtil"]
            || !process["timeStamp"] || !process["processName"] || !process["vgpuInstance"])
        {
            NVML_LOG_ERR("process info misses expectation");
            return false;
        }

        nvmlVgpuProcessUtilizationSample_t sample;
        sample.decUtil   = process["decUtil"].as<unsigned int>();
        sample.encUtil   = process["encUtil"].as<unsigned int>();
        sample.memUtil   = process["memUtil"].as<unsigned int>();
        sample.pid       = process["pid"].as<unsigned int>();
        sample.smUtil    = process["smUtil"].as<unsigned int>();
        sample.timeStamp = process["timeStamp"].as<unsigned long long>();
        snprintf(
            sample.processName, sizeof(sample.processName), "%s", process["processName"].as<std::string>().c_str());
        sample.vgpuInstance = process["vgpuInstance"].as<unsigned int>();
        ah.AddVgpuProcessUtilizationRecord(sample.timeStamp, sample);
    }
    return true;
}

bool VgpuInstanceUtilizationParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node || !node[0])
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    // we record ProcessUtilization using timestamp 0
    auto instances = node[0];
    auto ret       = static_cast<nvmlReturn_t>(instances[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (ret != NVML_SUCCESS || !instances[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    ah.SetAttribute(key, NvmlFuncReturn(NVML_SUCCESS));
    for (YAML::const_iterator it = instances[RETURN_VALUE].begin(); it != instances[RETURN_VALUE].end(); ++it)
    {
        auto instance = *it;
        if (!instance["decUtil"] || !instance["encUtil"] || !instance["memUtil"] || !instance["smUtil"]
            || !instance["timeStamp"] || !instance["vgpuInstance"])
        {
            NVML_LOG_ERR("instance info misses expectation");
            return false;
        }

        nvmlVgpuInstanceUtilizationSample_t sample;
        sample.decUtil.uiVal = instance["decUtil"].as<unsigned int>();
        sample.encUtil.uiVal = instance["encUtil"].as<unsigned int>();
        sample.memUtil.uiVal = instance["memUtil"].as<unsigned int>();
        sample.smUtil.uiVal  = instance["smUtil"].as<unsigned int>();
        sample.timeStamp     = instance["timeStamp"].as<unsigned long long>();
        sample.vgpuInstance  = instance["vgpuInstance"].as<unsigned int>();
        ah.AddVgpuInstanceUtilizationRecord(sample.timeStamp, { NVML_VALUE_TYPE_UNSIGNED_INT, sample });
    }
    return true;
}

/*
 * This function is used to parse the GPM metrics (GpmMetrics from nvml recorded YAML file).
 * @param[in] key The key of the attribute.
 * @param[in] node The YAML node of the attribute.
 * @param[out] ah The attribute holder.
 * @return True if successful, false otherwise
 */
bool GpmMetricsParser(std::string const &key, YAML::Node const &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node || !node[FUNCTION_RETURN])
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    auto ret = static_cast<nvmlReturn_t>(node[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (ret != NVML_SUCCESS || !node[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }

    nvmlGpmMetricsGet_t metricsGet {};
    metricsGet.numMetrics = node[RETURN_VALUE].size();
    for (unsigned int i = 0; i < NVML_GPM_METRIC_MAX; i++)
    {
        metricsGet.metrics[i].nvmlReturn = NVML_ERROR_INVALID_ARGUMENT;
    }
    for (YAML::const_iterator it = node[RETURN_VALUE].begin(); it != node[RETURN_VALUE].end(); ++it)
    {
        auto metricId = it->first.as<unsigned int>();
        auto value    = it->second;
        if (metricId == 0 || metricId > NVML_GPM_METRIC_MAX)
        {
            continue;
        }
        metricsGet.metrics[metricId - 1].metricId = metricId;
        metricsGet.metrics[metricId - 1].nvmlReturn
            = static_cast<nvmlReturn_t>(value[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
        if (!value[RETURN_VALUE] || !value[RETURN_VALUE]["value"])
        {
            continue;
        }
        metricsGet.metrics[metricId - 1].value = value[RETURN_VALUE]["value"].as<double>();
    }
    ah.SetAttribute(key, NvmlFuncReturn(NVML_SUCCESS, metricsGet));
    return true;
}

// We have a time frame that InjectedNvml will be freed during handling the bind/unbind event.
// So we need to record the bind/unbind gpus in a global variable.
// These 2 variables are used to record the bind/unbind gpus that are recorded but have not been handled.
// The reason that we have to defer the handling is that we need to keep the device count before nvml re-init.
// i.e., when we receive the event that includes bind/unbind GPUs, we will wait till the next time nvmlInit to
// restore/remove the GPUs.
std::vector<std::string> g_bindGpus;
std::vector<std::string> g_unbindGpus;
// We have a time frame that InjectedNvml will be freed during handling the bind/unbind event.
// To emulate the behavior that GPUs are detached, we have to keep the last round removed gpus.
// This is for the case that, some GPUs are removed and user does a nvml re-init.
std::vector<std::string> g_lastRoundRemovedGpus;

// To emulate GPU detachment before host engine initialization, we check an environment variable during the first call
// to `nvmlInit_v2`. Subsequent calls rely on `g_lastRoundRemovedGpus`. This flag indicates that the environment
// variable has been checked. This is to handle the scenario where `nvmlDeviceGetCount` returns fewer GPUs than
// specified in the YAML file, allowing for testing the increase in the number of GPUs (`m_gpus`) in the
// cache manager during the next attachment event.
bool g_GpuDetachedBeforehandHandled = false;

} //namespace

InjectedNvml *InjectedNvml::m_injectedNvmlInstance = nullptr;

InjectedNvml *InjectedNvml::Init()
{
    if (m_injectedNvmlInstance == nullptr)
    {
        m_injectedNvmlInstance = new InjectedNvml();
    }

    return m_injectedNvmlInstance;
}

InjectedNvml *InjectedNvml::GetInstance()
{
    return m_injectedNvmlInstance;
}

InjectedNvml::InjectedNvml()
{
    m_injectedNvmlInstance = this;
    m_fileSystemOp         = std::make_unique<FileSystemOperator>();
}

InjectedNvml::~InjectedNvml()
{
    for (auto const &[uuid, _] : m_removedGpus)
    {
        g_lastRoundRemovedGpus.push_back(uuid);
    }
    for (auto &[_, ah] : m_vgpuInstances)
    {
        ah.Clear();
    }
    for (auto &[_, ah] : m_vgpuTypeIds)
    {
        ah.Clear();
    }
    for (auto &[_, ah] : m_gpuInstances)
    {
        ah.Clear();
    }
    for (auto &[_, ah] : m_computeInstances)
    {
        ah.Clear();
    }
    for (auto &ah : m_deviceCollection)
    {
        ah.Clear();
    }
    for (auto &ah : m_migDeviceCollection)
    {
        ah.Clear();
    }
    for (auto &[_, ret] : m_globalAttributes)
    {
        ret.Clear();
    }
}

void InjectedNvml::Reset()
{
    m_injectedNvmlInstance = nullptr;
}

void InjectedNvml::SetAllowAttach(bool allowAttach)
{
    m_allowAttach = allowAttach;
}

bool InjectedNvml::AllowAttach() const
{
    return m_allowAttach;
}

bool InjectedNvml::DeviceOrderParser(const YAML::Node &node)
{
    for (const std::string &deviceUUID : node.as<std::vector<std::string>>())
    {
        nvmlDevice_t device = GenNextNvmlDevice();

        m_deviceCollection.emplace_back(device);
        m_deviceCollection.back().SetAttribute(INJECTION_UUID_KEY, NvmlFuncReturn(NVML_SUCCESS, deviceUUID));
        m_devices[device]          = std::prev(m_deviceCollection.end());
        m_uuidToDevice[deviceUUID] = std::prev(m_deviceCollection.end());
        m_indexToDevice.emplace_back(std::prev(m_deviceCollection.end()));
    }
    return true;
}

bool InjectedNvml::ParseGlobal(const YAML::Node &global)
{
    NvmlReturnDeserializer nvmlReturnDeserializer;
    std::unordered_map<std::string, std::function<bool(const YAML::Node &)>> handlers {
        { "DeviceOrder", std::bind(&InjectedNvml::DeviceOrderParser, this, std::placeholders::_1) },
    };

    if (!global)
    {
        return false;
    }

    for (YAML::const_iterator it = global.begin(); it != global.end(); ++it)
    {
        auto key         = it->first.as<std::string>();
        YAML::Node value = it->second;

        if (handlers.contains(key))
        {
            // DeviceOrder is a fake key for recording the order of device.
            // We don't need to store it just execute it for preparing internal members.
            handlers[key](value);
            continue;
        }
        auto parsedResultOpt = nvmlReturnDeserializer.GeneralHandle(key, value);
        if (!parsedResultOpt)
        {
            NVML_LOG_ERR("failed to parse key [%s]", key.c_str());
            return false;
        }
        m_globalAttributes[key] = parsedResultOpt.value();
    }
    return true;
}

bool InjectedNvml::ActiveVgpusParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node || !node[FUNCTION_RETURN])
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    auto ret = static_cast<nvmlReturn_t>(node[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (ret != NVML_SUCCESS || !node[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    std::vector<InjectionArgument> injectedArgs;
    auto elements    = node[RETURN_VALUE].as<std::vector<unsigned>>();
    auto numElements = static_cast<unsigned>(elements.size());
    injectedArgs.emplace_back(numElements);
    auto *elementsPtr = reinterpret_cast<nvmlVgpuInstance_t *>(malloc(numElements * sizeof(nvmlVgpuInstance_t)));
    for (unsigned i = 0; i < numElements; ++i)
    {
        elementsPtr[i]                  = static_cast<nvmlVgpuInstance_t>(elements[i]);
        m_vgpuInstances[elementsPtr[i]] = AttributeHolder<nvmlVgpuInstance_t>();
    }
    injectedArgs.emplace_back(elementsPtr, numElements, true);
    ah.SetAttribute(key, NvmlFuncReturn(ret, std::move(injectedArgs)));
    return true;
}

bool InjectedNvml::GpuInstancesParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    for (YAML::const_iterator it = node.begin(); it != node.end(); ++it)
    {
        auto key2    = it->first.as<unsigned int>();
        auto profile = it->second;
        if (!profile[FUNCTION_RETURN])
        {
            NVML_LOG_ERR("profile lacks of FunctionReturn");
            return false;
        }
        auto profileRet = static_cast<nvmlReturn_t>(profile[FUNCTION_RETURN].as<int>());
        if (profileRet != NVML_SUCCESS)
        {
            ah.SetAttribute(key, key2, NvmlFuncReturn(profileRet));
            continue;
        }
        auto profileVale     = profile[RETURN_VALUE].as<std::vector<std::string>>();
        auto *gpuInstanceArr = reinterpret_cast<nvmlGpuInstance_t *>(malloc(sizeof(&profileVale) * profileVale.size()));
        unsigned int idx     = 0;
        for (const auto &gpuInstance : profileVale)
        {
            m_gpuInstanceCollection.emplace_back(gpuInstance);
            gpuInstanceArr[idx]                 = reinterpret_cast<nvmlGpuInstance_t>(&m_gpuInstanceCollection.back());
            m_gpuInstances[gpuInstanceArr[idx]] = AttributeHolder<nvmlGpuInstance_t>();
            idx += 1;
        }
        std::vector<InjectionArgument> args;
        args.emplace_back(gpuInstanceArr, static_cast<unsigned int>(idx), true);
        args.emplace_back(idx);
        ah.SetAttribute(key, key2, NvmlFuncReturn(profileRet, args));
    }
    return true;
}

bool InjectedNvml::TopologyCommonAncestorParser(const std::string &key,
                                                const YAML::Node &node,
                                                AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    for (YAML::const_iterator it = node.begin(); it != node.end(); ++it)
    {
        auto device2UUID     = it->first.as<std::string>();
        nvmlDevice_t device2 = m_uuidToDevice[device2UUID]->GetIdentifier();
        auto ancestor        = it->second;
        if (!ancestor[FUNCTION_RETURN])
        {
            NVML_LOG_ERR("ancestor lacks of FunctionReturn");
            return false;
        }
        auto nvmlRet = static_cast<nvmlReturn_t>(ancestor[FUNCTION_RETURN].as<int>());
        if (nvmlRet != NVML_SUCCESS)
        {
            ah.SetAttribute(key, device2, NvmlFuncReturn(nvmlRet));
            continue;
        }
        nvmlGpuTopologyLevel_t gpuTopologyLevel = static_cast<nvmlGpuTopologyLevel_t>(ancestor[RETURN_VALUE].as<int>());
        ah.SetAttribute(key, device2, NvmlFuncReturn(nvmlRet, gpuTopologyLevel));
    }
    return true;
}

bool InjectedNvml::MigDeviceUUIDParser(const std::string &, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        return true;
    }
    unsigned int idx    = 0;
    auto migDeviceUUIDs = node.as<std::vector<std::string>>();
    for (const auto &migDeviceUUID : migDeviceUUIDs)
    {
        nvmlDevice_t *newDevicePtr = reinterpret_cast<nvmlDevice_t *>(malloc(sizeof(nvmlDevice_t)));
        *newDevicePtr              = GenNextNvmlDevice();
        m_migDeviceCollection.emplace_back(AttributeHolder<nvmlDevice_t>());
        m_uuidToDevice[migDeviceUUID] = std::prev(m_migDeviceCollection.end());
        m_devices[*newDevicePtr]      = std::prev(m_migDeviceCollection.end());
        ah.SetAttribute(
            "MigDeviceHandleByIndex", idx, NvmlFuncReturn(NVML_SUCCESS, InjectionArgument(newDevicePtr, true)));
        idx += 1;
    }
    return true;
}

bool InjectedNvml::OnSameBoardParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        return true;
    }
    for (YAML::const_iterator it = node.begin(); it != node.end(); ++it)
    {
        auto device2UUID     = it->first.as<std::string>();
        nvmlDevice_t device2 = m_uuidToDevice[device2UUID]->GetIdentifier();
        auto value           = it->second;
        if (!value[FUNCTION_RETURN])
        {
            NVML_LOG_ERR("ancestor lacks of FunctionReturn");
            return false;
        }
        auto nvmlRet = static_cast<nvmlReturn_t>(value[FUNCTION_RETURN].as<int>());
        if (nvmlRet != NVML_SUCCESS)
        {
            ah.SetAttribute(key, device2, NvmlFuncReturn(nvmlRet));
            continue;
        }
        int onSameBoard = static_cast<int>(value[RETURN_VALUE].as<bool>());
        ah.SetAttribute(key, device2, NvmlFuncReturn(nvmlRet, onSameBoard));
    }
    return true;
}

bool InjectedNvml::P2PStatusParser(std::string const &key, YAML::Node const &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        return true;
    }
    for (YAML::const_iterator it = node.begin(); it != node.end(); ++it)
    {
        auto device2UUID     = it->first.as<std::string>();
        nvmlDevice_t device2 = m_uuidToDevice[device2UUID]->GetIdentifier();
        auto value           = it->second;
        for (YAML::const_iterator p2pIt = value.begin(); p2pIt != value.end(); ++p2pIt)
        {
            auto p2pCapsIndex  = static_cast<nvmlGpuP2PCapsIndex_t>(p2pIt->first.as<int>());
            auto recordedValue = p2pIt->second;

            if (!recordedValue[FUNCTION_RETURN])
            {
                NVML_LOG_ERR("Expected node 'FunctionReturn'");
                return false;
            }
            auto nvmlRet = static_cast<nvmlReturn_t>(recordedValue[FUNCTION_RETURN].as<int>());
            if (nvmlRet != NVML_SUCCESS)
            {
                ah.SetAttribute(key, device2, p2pCapsIndex, NvmlFuncReturn(nvmlRet));
                continue;
            }
            nvmlGpuP2PStatus_t p2pStatus = static_cast<nvmlGpuP2PStatus_t>(recordedValue[RETURN_VALUE].as<int>());
            ah.SetAttribute(key, device2, p2pCapsIndex, NvmlFuncReturn(nvmlRet, p2pStatus));
        }
    }
    return true;
}

bool InjectedNvml::TopologyNearestGpuParser(const std::string &key,
                                            const YAML::Node &node,
                                            AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    for (YAML::const_iterator it = node.begin(); it != node.end(); ++it)
    {
        auto level = static_cast<nvmlGpuTopologyLevel_t>(it->first.as<int>());
        auto gpus  = it->second;
        if (!gpus[FUNCTION_RETURN])
        {
            NVML_LOG_ERR("gpus lacks of FunctionReturn");
            return false;
        }
        auto nvmlRet = static_cast<nvmlReturn_t>(gpus[FUNCTION_RETURN].as<int>());
        if (nvmlRet != NVML_SUCCESS)
        {
            ah.SetAttribute(key, level, NvmlFuncReturn(nvmlRet));
            continue;
        }
        unsigned int size = gpus[RETURN_VALUE].size();
        int idx           = 0;
        auto *deviceArr   = reinterpret_cast<nvmlDevice_t *>(malloc(sizeof(nvmlDevice_t) * size));
        for (YAML::const_iterator gpuIt = gpus[RETURN_VALUE].begin(); gpuIt != gpus[RETURN_VALUE].end(); ++gpuIt)
        {
            int deviceIdx       = gpuIt->as<int>();
            nvmlDevice_t device = m_indexToDevice[deviceIdx]->GetIdentifier();
            deviceArr[idx++]    = device;
        }
        std::vector<InjectionArgument> args;
        args.emplace_back(size);
        args.emplace_back(deviceArr, size, true);
        ah.SetAttribute(key, level, NvmlFuncReturn(nvmlRet, args));
    }
    return true;
}

bool InjectedNvml::FieldValuesParser(const std::string &key, const YAML::Node &node, AttributeHolder<nvmlDevice_t> &ah)
{
    if (!node)
    {
        ah.SetAttribute(key, NvmlFuncReturn(NVML_ERROR_UNKNOWN));
        return false;
    }
    auto ret = static_cast<nvmlReturn_t>(node[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (ret != NVML_SUCCESS || !node[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    ah.SetAttribute(key, NvmlFuncReturn(NVML_SUCCESS));
    for (YAML::const_iterator it = node[RETURN_VALUE].begin(); it != node[RETURN_VALUE].end(); ++it)
    {
        auto fieldValue = it->second;
        if (!fieldValue["fieldId"] || !fieldValue["scopeId"] || !fieldValue["timestamp"] || !fieldValue["latencyUsec"]
            || !fieldValue["valueType"] || !fieldValue["nvmlReturn"] || !fieldValue["value"])
        {
            NVML_LOG_ERR("fieldValue misses expectation");
            return false;
        }

        nvmlFieldValue_t value;
        value.fieldId     = fieldValue["fieldId"].as<unsigned int>();
        value.scopeId     = fieldValue["scopeId"].as<unsigned int>();
        value.timestamp   = fieldValue["timestamp"].as<long long>();
        value.latencyUsec = fieldValue["latencyUsec"].as<long long>();
        value.valueType   = static_cast<nvmlValueType_t>(fieldValue["valueType"].as<int>());
        value.nvmlReturn  = static_cast<nvmlReturn_t>(fieldValue["nvmlReturn"].as<int>());
        switch (value.valueType)
        {
            case NVML_VALUE_TYPE_DOUBLE:
                value.value.dVal = fieldValue["value"].as<double>();
                break;
            case NVML_VALUE_TYPE_UNSIGNED_INT:
                value.value.uiVal = fieldValue["value"].as<unsigned int>();
                break;
            case NVML_VALUE_TYPE_UNSIGNED_LONG:
                value.value.ulVal = fieldValue["value"].as<unsigned long>();
                break;
            case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
                value.value.ullVal = fieldValue["value"].as<unsigned long long>();
                break;
            case NVML_VALUE_TYPE_SIGNED_LONG_LONG:
                value.value.sllVal = fieldValue["value"].as<signed long long>();
                break;
            default:
                NVML_LOG_ERR("not handled value type: %d", value.valueType);
                return false;
        }

        ah.SetFieldValue(value);
    }
    return true;
}

bool InjectedNvml::ParseOneDevice(const YAML::Node &device, AttributeHolder<nvmlDevice_t> &ah)
{
    NvmlReturnDeserializer nvmlReturnDeserializer;
    // key -> value parser
    std::unordered_map<std::string,
                       std::function<bool(const std::string &, const YAML::Node &, AttributeHolder<nvmlDevice_t> &)>>
        handlers {
            { INJECTION_ACTIVEVGPUS_KEY,
              std::bind(&InjectedNvml::ActiveVgpusParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_GPUINSTANCES_KEY,
              std::bind(&InjectedNvml::GpuInstancesParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_TOPOLOGYCOMMONANCESTOR_KEY,
              std::bind(&InjectedNvml::TopologyCommonAncestorParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_TOPOLOGYNEARESTGPUS_KEY,
              std::bind(&InjectedNvml::TopologyNearestGpuParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { "MigDeviceUUID",
              std::bind(&InjectedNvml::MigDeviceUUIDParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_ONSAMEBOARD_KEY,
              std::bind(&InjectedNvml::OnSameBoardParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_P2PSTATUS_KEY,
              std::bind(&InjectedNvml::P2PStatusParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_FIELDVALUES_KEY,
              std::bind(&InjectedNvml::FieldValuesParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_MEMORYERRORCOUNTER_KEY, MemoryErrorCounterParser },
            { INJECTION_REMAPPEDROWS_KEY, RemappedRowsParser },
            { INJECTION_PROCESSUTILIZATION_KEY, ProcessUtilizationParser },
            { INJECTION_VGPUPROCESSUTILIZATION_KEY, VgpuProcessUtilizationParser },
            { INJECTION_VGPUUTILIZATION_KEY, VgpuInstanceUtilizationParser },
            { "GpmMetrics", GpmMetricsParser },
        };

    if (!device)
    {
        return false;
    }

    for (YAML::const_iterator it = device.begin(); it != device.end(); ++it)
    {
        auto key         = it->first.as<std::string>();
        YAML::Node value = it->second;

        if (!value)
        {
            // Some key may not always be recorded (e.g. nvmlDeviceGetAccountingStats)
            continue;
        }

        if (handlers.contains(key))
        {
            if (!handlers[key](key, value, ah))
            {
                NVML_LOG_ERR("failed to handle key [%s].", key.c_str());
            }
            continue;
        }

        auto parsedResultOpt = nvmlReturnDeserializer.DeviceHandle(key, value);
        if (parsedResultOpt)
        {
            ah.SetAttribute(key, parsedResultOpt.value());
            continue;
        }
        auto extraKeyParsedRetOpt = nvmlReturnDeserializer.DeviceExtraKeyHandle(key, value);
        if (extraKeyParsedRetOpt)
        {
            for (const auto &[key2, ret] : extraKeyParsedRetOpt.value())
            {
                ah.SetAttribute(key, key2, ret);
            }
            continue;
        }
        auto threeKeysParsedRetOpt = nvmlReturnDeserializer.DeviceThreeKeysHandle(key, value);
        if (threeKeysParsedRetOpt)
        {
            for (const auto &[key2, key3, ret] : threeKeysParsedRetOpt.value())
            {
                ah.SetAttribute(key, key2, key3, ret);
            }
            continue;
        }
    }
    return true;
}

bool InjectedNvml::ParseDevices(const YAML::Node &devices)
{
    if (!devices)
    {
        return true;
    }

    for (auto iter = m_deviceCollection.begin(); iter != m_deviceCollection.end(); iter++)
    {
        auto &ah = *iter;
        std::string deviceUUID
            = ah.GetAttribute(INJECTION_UUID_KEY).GetCompoundValue().AsInjectionArgument().AsString();

        if (!devices[deviceUUID])
        {
            NVML_LOG_ERR("missing UUID [%s] in device section", deviceUUID.c_str());
            return false;
        }
        if (!ParseOneDevice(devices[deviceUUID], ah))
        {
            NVML_LOG_ERR("failed to parse UUID [%s] in device section", deviceUUID.c_str());
            return false;
        }

        std::string deviceSerial
            = ah.GetAttribute(INJECTION_SERIAL_KEY).GetCompoundValue().AsInjectionArgument().AsString();
        if (!deviceSerial.empty()) // Some GPUs do not support serial number
        {
            m_serialToDevice[deviceSerial] = iter;
        }
        if (ah.GetAttribute(INJECTION_PCIINFO_KEY).GetCompoundValue().AsInjectionArgument().AsPciInfoPtr() != nullptr)
        {
            nvmlPciInfo_t pciInfo
                = *ah.GetAttribute(INJECTION_PCIINFO_KEY).GetCompoundValue().AsInjectionArgument().AsPciInfoPtr();
            m_busIdToDevice[pciInfo.busId] = iter;
        }
    }

    return true;
}

bool InjectedNvml::ComputeInstancesParser(const std::string &key,
                                          const YAML::Node &node,
                                          AttributeHolder<nvmlGpuInstance_t> &ah)
{
    if (!node)
    {
        return true;
    }
    for (YAML::const_iterator it = node.begin(); it != node.end(); ++it)
    {
        auto profileId            = it->first.as<unsigned int>();
        auto fakeComputeInstances = it->second.as<std::vector<std::string>>();
        auto *computeInstanceArr  = reinterpret_cast<nvmlComputeInstance_t *>(
            malloc(sizeof(nvmlComputeInstance_t) * fakeComputeInstances.size()));
        int idx = 0;
        for (const auto &computeInstance : fakeComputeInstances)
        {
            m_computeInstanceCollection.emplace_back(computeInstance);
            computeInstanceArr[idx] = reinterpret_cast<nvmlComputeInstance_t>(&m_computeInstanceCollection.back());
            m_computeInstances[computeInstanceArr[idx]] = AttributeHolder<nvmlComputeInstance_t>();
            idx += 1;
        }
        std::vector<InjectionArgument> args;
        args.emplace_back(computeInstanceArr, static_cast<unsigned int>(idx), true);
        args.emplace_back(idx);
        ah.SetAttribute(key, profileId, NvmlFuncReturn(NVML_SUCCESS, args));
    }
    return true;
}

bool InjectedNvml::GpuInstanceInfoParser(const std::string &key,
                                         const YAML::Node &node,
                                         AttributeHolder<nvmlGpuInstance_t> &ah)
{
    if (!node || !node[FUNCTION_RETURN])
    {
        return false;
    }
    auto ret = static_cast<nvmlReturn_t>(node[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (!node[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    if (!node[RETURN_VALUE]["device"] || !node[RETURN_VALUE]["id"] || !node[RETURN_VALUE]["placement"]
        || !node[RETURN_VALUE]["profileId"] || !node[RETURN_VALUE]["placement"]["size"]
        || !node[RETURN_VALUE]["placement"]["start"])
    {
        NVML_LOG_ERR("failed to parse GPU instance info due to missing entries");
        return false;
    }
    auto *info            = reinterpret_cast<nvmlGpuInstanceInfo_t *>(malloc(sizeof(nvmlGpuInstanceInfo_t)));
    info->device          = m_uuidToDevice[node[RETURN_VALUE]["device"].as<std::string>()]->GetIdentifier();
    info->id              = node[RETURN_VALUE]["id"].as<unsigned int>();
    info->profileId       = node[RETURN_VALUE]["profileId"].as<unsigned int>();
    info->placement.size  = node[RETURN_VALUE]["placement"]["size"].as<unsigned int>();
    info->placement.start = node[RETURN_VALUE]["placement"]["start"].as<unsigned int>();
    ah.SetAttribute(key, NvmlFuncReturn(ret, InjectionArgument(info, true)));
    return true;
}

bool InjectedNvml::ComputeInstanceInfoParser(const std::string &key,
                                             const YAML::Node &node,
                                             AttributeHolder<nvmlComputeInstance_t> &ah)
{
    if (!node || !node[FUNCTION_RETURN])
    {
        return false;
    }
    auto ret = static_cast<nvmlReturn_t>(node[FUNCTION_RETURN].as<int>(NVML_ERROR_UNKNOWN));
    if (!node[RETURN_VALUE])
    {
        ah.SetAttribute(key, NvmlFuncReturn(ret));
        return true;
    }
    if (!node[RETURN_VALUE]["device"] || !node[RETURN_VALUE]["gpuInstance"] || !node[RETURN_VALUE]["id"]
        || !node[RETURN_VALUE]["profileId"] || !node[RETURN_VALUE]["placement"]["size"]
        || !node[RETURN_VALUE]["placement"]["start"])
    {
        NVML_LOG_ERR("failed to parse GPU instance info due to missing entries");
        return false;
    }

    nvmlGpuInstance_t gpuInstance = nullptr;
    for (auto &gpuInstanceFakeId : m_gpuInstanceCollection)
    {
        if (gpuInstanceFakeId == node[RETURN_VALUE]["gpuInstance"].as<std::string>())
        {
            gpuInstance = reinterpret_cast<nvmlGpuInstance_t>(&gpuInstanceFakeId);
        }
    }

    if (!gpuInstance)
    {
        return false;
    }
    auto *info            = reinterpret_cast<nvmlComputeInstanceInfo_t *>(malloc(sizeof(nvmlComputeInstanceInfo_t)));
    info->device          = m_uuidToDevice[node[RETURN_VALUE]["device"].as<std::string>()]->GetIdentifier();
    info->gpuInstance     = gpuInstance;
    info->id              = node[RETURN_VALUE]["id"].as<unsigned int>();
    info->profileId       = node[RETURN_VALUE]["profileId"].as<unsigned int>();
    info->placement.size  = node[RETURN_VALUE]["placement"]["size"].as<unsigned int>();
    info->placement.start = node[RETURN_VALUE]["placement"]["start"].as<unsigned int>();
    ah.SetAttribute(key, NvmlFuncReturn(ret, InjectionArgument(info, true)));
    return true;
}

bool InjectedNvml::ParseOneGpuInstance(const YAML::Node &gpuInstance, AttributeHolder<nvmlGpuInstance_t> &ah)
{
    NvmlReturnDeserializer nvmlReturnDeserializer;
    // key -> value parser
    std::unordered_map<
        std::string,
        std::function<bool(const std::string &, const YAML::Node &, AttributeHolder<nvmlGpuInstance_t> &)>>
        handlers {
            { INJECTION_COMPUTEINSTANCES_KEY,
              std::bind(&InjectedNvml::ComputeInstancesParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
            { INJECTION_INFO_KEY,
              std::bind(&InjectedNvml::GpuInstanceInfoParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
        };

    for (YAML::const_iterator it = gpuInstance.begin(); it != gpuInstance.end(); ++it)
    {
        auto key   = it->first.as<std::string>();
        auto value = it->second;

        if (handlers.contains(key))
        {
            if (!handlers[key](key, value, ah))
            {
                NVML_LOG_ERR("failed to handle key [%s]", key.c_str());
            }
            continue;
        }

        auto parsedResultOpt = nvmlReturnDeserializer.GpuInstanceHandle(key, value);
        if (parsedResultOpt)
        {
            ah.SetAttribute(key, parsedResultOpt.value());
            continue;
        }
        auto extraKeyParsedRetOpt = nvmlReturnDeserializer.GpuInstanceExtraKeyHandle(key, value);
        if (extraKeyParsedRetOpt)
        {
            for (const auto &[key2, ret] : extraKeyParsedRetOpt.value())
            {
                ah.SetAttribute(key, key2, ret);
            }
            continue;
        }
        auto threeKeysParsedRetOpt = nvmlReturnDeserializer.GpuInstanceThreeKeysHandle(key, value);
        if (threeKeysParsedRetOpt)
        {
            for (const auto &[key2, key3, ret] : threeKeysParsedRetOpt.value())
            {
                ah.SetAttribute(key, key2, key3, ret);
            }
            continue;
        }
    }
    return true;
}

bool InjectedNvml::ParseGpuInstances(const YAML::Node &gpuInstances)
{
    if (!gpuInstances)
    {
        // some devices may not have it
        return true;
    }

    for (auto &gpuInstanceFakeId : m_gpuInstanceCollection)
    {
        AttributeHolder<nvmlGpuInstance_t> &ah
            = m_gpuInstances[reinterpret_cast<nvmlGpuInstance_t>(&gpuInstanceFakeId)];

        if (!gpuInstances[gpuInstanceFakeId])
        {
            NVML_LOG_ERR("missing GPU instance [%s] in GpuInstance section", gpuInstanceFakeId.c_str());
            return false;
        }
        if (!ParseOneGpuInstance(gpuInstances[gpuInstanceFakeId], ah))
        {
            NVML_LOG_ERR("failed to parse GPU instance [%s] in GpuInstance section", gpuInstanceFakeId.c_str());
            return false;
        }
    }

    return true;
}

bool InjectedNvml::ParseOneComputeInstance(const YAML::Node &computeInstance,
                                           AttributeHolder<nvmlComputeInstance_t> &ah)
{
    NvmlReturnDeserializer nvmlReturnDeserializer;
    // key -> value parser
    std::unordered_map<
        std::string,
        std::function<bool(const std::string &, const YAML::Node &, AttributeHolder<nvmlComputeInstance_t> &)>>
        handlers {
            { INJECTION_INFO_KEY,
              std::bind(&InjectedNvml::ComputeInstanceInfoParser,
                        this,
                        std::placeholders::_1,
                        std::placeholders::_2,
                        std::placeholders::_3) },
        };

    for (YAML::const_iterator it = computeInstance.begin(); it != computeInstance.end(); ++it)
    {
        auto key   = it->first.as<std::string>();
        auto value = it->second;

        if (handlers.contains(key))
        {
            if (!handlers[key](key, value, ah))
            {
                NVML_LOG_ERR("failed to handle key [%s]", key.c_str());
            }
            continue;
        }
        auto parsedResultOpt = nvmlReturnDeserializer.ComputeInstanceHandle(key, value);
        if (parsedResultOpt)
        {
            ah.SetAttribute(key, parsedResultOpt.value());
            continue;
        }
    }
    return true;
}

bool InjectedNvml::ParseComputeInstances(const YAML::Node &computeInstances)
{
    if (!computeInstances)
    {
        // some devices may not have it
        return true;
    }

    for (auto &computeInstanceFakeId : m_computeInstanceCollection)
    {
        AttributeHolder<nvmlComputeInstance_t> &ah
            = m_computeInstances[reinterpret_cast<nvmlComputeInstance_t>(&computeInstanceFakeId)];

        if (!computeInstances[computeInstanceFakeId])
        {
            NVML_LOG_ERR("missing compute instance [%s] in ComputeInstance section", computeInstanceFakeId.c_str());
            return false;
        }
        if (!ParseOneComputeInstance(computeInstances[computeInstanceFakeId], ah))
        {
            NVML_LOG_ERR("failed to parse compute instance [%s] in ComputeInstance section",
                         computeInstanceFakeId.c_str());
            return false;
        }
    }

    return true;
}

bool InjectedNvml::ParseOneVgpuType(const YAML::Node &vgpuType, AttributeHolder<nvmlVgpuTypeId_t> &ah)
{
    NvmlReturnDeserializer nvmlReturnDeserializer;

    for (YAML::const_iterator it = vgpuType.begin(); it != vgpuType.end(); ++it)
    {
        auto key   = it->first.as<std::string>();
        auto value = it->second;

        auto parsedResultOpt = nvmlReturnDeserializer.VgpuTypeHandle(key, value);
        if (parsedResultOpt)
        {
            ah.SetAttribute(key, parsedResultOpt.value());
            continue;
        }
        auto extraKeyParsedRetOpt = nvmlReturnDeserializer.VgpuTypeExtraKeyHandle(key, value);
        if (extraKeyParsedRetOpt)
        {
            for (const auto &[key2, ret] : extraKeyParsedRetOpt.value())
            {
                ah.SetAttribute(key, key2, ret);
            }
            continue;
        }
    }
    return true;
}

bool InjectedNvml::ParseVgpuTypes(const YAML::Node &vgpuType)
{
    if (!vgpuType)
    {
        // some devices may not have it
        return true;
    }

    for (YAML::const_iterator it = vgpuType.begin(); it != vgpuType.end(); ++it)
    {
        auto vgpuTypeId           = static_cast<nvmlVgpuTypeId_t>(it->first.as<unsigned int>());
        m_vgpuTypeIds[vgpuTypeId] = AttributeHolder<nvmlVgpuTypeId_t>();

        if (!ParseOneVgpuType(it->second, m_vgpuTypeIds[vgpuTypeId]))
        {
            NVML_LOG_ERR("failed to parse vGPU type [%u] in vGPUType section", vgpuTypeId);
            return false;
        }
    }

    return true;
}

bool InjectedNvml::ParseOneVgpuInstance(const YAML::Node &vgpuInstance, AttributeHolder<nvmlVgpuInstance_t> &ah)
{
    NvmlReturnDeserializer nvmlReturnDeserializer;
    // key -> value parser
    std::unordered_map<
        std::string,
        std::function<bool(const std::string &, const YAML::Node &, AttributeHolder<nvmlVgpuInstance_t> &)>>
        handlers {
            { INJECTION_VMID_KEY, VmIdParser },
        };

    for (YAML::const_iterator it = vgpuInstance.begin(); it != vgpuInstance.end(); ++it)
    {
        auto key   = it->first.as<std::string>();
        auto value = it->second;

        if (handlers.contains(key))
        {
            if (!handlers[key](key, value, ah))
            {
                NVML_LOG_ERR("failed to handle key [%s]", key.c_str());
            }
            continue;
        }
        auto parsedResultOpt = nvmlReturnDeserializer.VgpuInstanceHandle(key, value);
        if (parsedResultOpt)
        {
            ah.SetAttribute(key, parsedResultOpt.value());
            continue;
        }
    }
    return true;
}

bool InjectedNvml::ParseVgpuInstances(const YAML::Node &vgpuInstances)
{
    if (!vgpuInstances)
    {
        // some devices may not have it
        return true;
    }

    for (YAML::const_iterator it = vgpuInstances.begin(); it != vgpuInstances.end(); ++it)
    {
        auto vgpuInstance             = static_cast<nvmlVgpuInstance_t>(it->first.as<unsigned int>());
        m_vgpuInstances[vgpuInstance] = AttributeHolder<nvmlVgpuInstance_t>();

        if (!ParseOneVgpuInstance(it->second, m_vgpuInstances[vgpuInstance]))
        {
            NVML_LOG_ERR("failed to parse vGPU instance [%u] in vGPUType section", vgpuInstance);
            return false;
        }
    }

    return true;
}

bool InjectedNvml::ParseMigDevices(const YAML::Node &migDevices)
{
    if (!migDevices)
    {
        // some devices may not have it
        return true;
    }

    for (YAML::const_iterator it = migDevices.begin(); it != migDevices.end(); ++it)
    {
        auto migDeviceUUID = it->first.as<std::string>();
        auto &ah           = m_uuidToDevice[migDeviceUUID];

        if (!ParseOneDevice(it->second, *ah))
        {
            NVML_LOG_ERR("failed to parse mig device UUID [%s] in MigDevice section", migDeviceUUID.c_str());
            return false;
        }
    }

    return true;
}

/*****************************************************************************/
bool InjectedNvml::LoadFromFile(const std::string &path)
{
    YAML::Node root;

    try
    {
        root = YAML::LoadFile(path);
    }
    catch (const std::exception &e)
    {
        NVML_LOG_ERR("failed to YAML load [%s], reason [%s]", path.c_str(), e.what());
        return false;
    }

    if (!LoadFromYamlNode(root))
    {
        NVML_LOG_ERR("failed to parse file [%s]", path.c_str());
        return false;
    }
    return true;
}

/*****************************************************************************/
bool InjectedNvml::LoadFromString(const std::string &yamlContent)
{
    YAML::Node root;

    try
    {
        root = YAML::Load(yamlContent);
    }
    catch (const std::exception &e)
    {
        NVML_LOG_ERR("failed to YAML load [%s], reason [%s]", yamlContent.c_str(), e.what());
        return false;
    }

    if (!LoadFromYamlNode(root))
    {
        NVML_LOG_ERR("failed to parse content [%s]", yamlContent.c_str());
        return false;
    }
    return true;
}

/*****************************************************************************/
bool InjectedNvml::LoadFromYamlNode(const YAML::Node &root)
{
    if (!ParseGlobal(root[GLOBAL]))
    {
        NVML_LOG_ERR("failed to parse global part");
        return false;
    }

    if (!ParseDevices(root[DEVICE]))
    {
        NVML_LOG_ERR("failed to parse device part");
        return false;
    }

    if (!ParseGpuInstances(root[GPU_INSTANCE]))
    {
        NVML_LOG_ERR("failed to parse GPU instance part");
        return false;
    }

    if (!ParseComputeInstances(root[COMPUTE_INSTANCE]))
    {
        NVML_LOG_ERR("failed to parse vGPU instance part");
        return false;
    }

    if (!ParseVgpuTypes(root[VGPU_TYPE]))
    {
        NVML_LOG_ERR("failed to parse vGPU type part");
        return false;
    }

    if (!ParseVgpuInstances(root[VGPU_INSTANCE]))
    {
        NVML_LOG_ERR("failed to parse vGPU instance part");
        return false;
    }

    if (!ParseMigDevices(root[MIG_DEVICE]))
    {
        NVML_LOG_ERR("failed to parse vGPU instance part");
        return false;
    }
    return true;
}

/*****************************************************************************/
bool InjectedNvml::IsGetter(const std::string &funcname) const
{
    if (funcname.starts_with("nvmlDeviceGet") || funcname.starts_with("nvmlGpuInstanceGet")
        || funcname.starts_with("nvmlComputeInstanceGet") || funcname.starts_with("nvmlVgpuInstanceGet")
        || funcname.starts_with("nvmlVgpuTypeGet") || funcname.starts_with("nvmlDeviceWorkloadPowerProfile")
        || funcname == "nvmlDeviceValidateInforom" || funcname.starts_with("nvmlDeviceReadWritePRM_v")
        || funcname.starts_with("nvmlDeviceReadPRMCounters_v") || funcname.starts_with("nvmlGpmQueryDeviceSupport"))
    {
        return true;
    }
    return false;
}

/*****************************************************************************/
bool InjectedNvml::IsEventApi(const std::string &funcname) const
{
    return funcname.starts_with("nvmlSystemEvent") || funcname == "nvmlSystemRegisterEvents"
           || funcname == "nvmlEventSetCreate" || funcname == "nvmlEventSetFree"
           || funcname == "nvmlDeviceRegisterEvents" || funcname == "nvmlEventSetWait_v2"
           || funcname == "nvmlEventSetRegisterGpuOperationalEvents_v1" || funcname == "nvmlEventSetWait_v3"
           || funcname == "nvmlEventSetGetContextCount_v1" || funcname == "nvmlEventSetGetContextInfo_v1"
           || funcname == "nvmlEventSetGetContextData_v1"
           || funcname == "nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1";
}

/*****************************************************************************/
bool InjectedNvml::IsSetter(const std::string & /* funcname */) const
{
    return false;
}

/*****************************************************************************/
std::optional<nvmlReturn_t> InjectedNvml::GetWrapperSpecialCase(const std::string &funcname,
                                                                const std::string &key,
                                                                std::vector<InjectionArgument> &args,
                                                                std::vector<InjectionArgument> &values)
{
    // funcname -> return NVML_ERROR_INSUFFICIENT_SIZE when has element
    std::unordered_map<std::string, bool> queryArraySizeFuncs {
        { "nvmlDeviceGetSupportedVgpus", true },         { "nvmlDeviceGetActiveVgpus", true },
        { "nvmlDeviceGetFBCSessions", false },           { "nvmlDeviceGetCreatableVgpus", true },
        { "nvmlVgpuInstanceGetEncoderSessions", false }, { "nvmlVgpuInstanceGetFBCSessions", false },
    };
    auto queryArraySizeHandler = [&](const bool returnInsufficientSizeWhenHasValue) -> std::optional<nvmlReturn_t> {
        if (IsDeviceFunc(funcname, args) && !m_devices.contains(args[0].AsDevice()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        if (IsVgpuInstanceFunc(funcname, args) && !m_vgpuInstances.contains(args[0].AsUInt()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        if (values.size() != 2 || values[0].GetType() != INJECTION_UINT_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        if (*values[0].AsUIntPtr() == 0)
        {
            NvmlFuncReturn nvmlFuncReturn;
            if (IsDeviceFunc(funcname, args))
            {
                nvmlFuncReturn = m_devices[args[0].AsDevice()]->GetAttribute(key);
            }
            else
            {
                nvmlFuncReturn = m_vgpuInstances[args[0].AsUInt()].GetAttribute(key);
            }
            if (!nvmlFuncReturn.IsNvmlSucces())
            {
                return nvmlFuncReturn.GetRet();
            }
            // Store CompoundValue to prevent use-after-free (GetCompoundValue returns by value)
            CompoundValue compoundValue = nvmlFuncReturn.GetCompoundValue();
            auto &rawValues             = compoundValue.RawValues();
            if (rawValues.size() < 1)
            {
                return NVML_ERROR_UNKNOWN;
            }
            *values[0].AsUIntPtr() = rawValues[0].AsUInt();
            if (*values[0].AsUIntPtr())
            {
                return returnInsufficientSizeWhenHasValue ? NVML_ERROR_INSUFFICIENT_SIZE : NVML_SUCCESS;
            }
            return NVML_SUCCESS;
        }
        return std::nullopt;
    };

    auto it = queryArraySizeFuncs.find(funcname);
    if (it != queryArraySizeFuncs.end())
    {
        return queryArraySizeHandler(it->second);
    }
    if (funcname == "nvmlGpuInstanceGetComputeInstances")
    {
        nvmlGpuInstance_t gpuInstance           = args[0].AsGpuInstance();
        nvmlComputeInstance_t *computeInstances = values[0].AsComputeInstancePtr();
        unsigned int *count                     = values[1].AsUIntPtr();
        NvmlFuncReturn nvmlFuncReturn
            = m_gpuInstances[gpuInstance].GetAttribute(INJECTION_COMPUTEINSTANCES_KEY, args[1]);
        if (!nvmlFuncReturn.IsNvmlSucces())
        {
            return nvmlFuncReturn.GetRet();
        }
        // Store the CompoundValue in a local variable to prevent use-after-free
        // GetCompoundValue() returns by value, and its destructor frees heap-allocated data
        CompoundValue compoundValue                   = nvmlFuncReturn.GetCompoundValue();
        auto &rawValues                               = compoundValue.RawValues();
        nvmlComputeInstance_t *actualComputeInstances = rawValues[0].AsComputeInstancePtr();
        unsigned actualCount                          = rawValues[1].AsUInt();
        for (unsigned i = 0; i < actualCount; ++i)
        {
            std::memcpy(&computeInstances[i], &actualComputeInstances[i], sizeof(nvmlComputeInstance_t));
        }
        *count = actualCount;
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlDeviceGetGpuInstances")
    {
        if (args.size() != 2 || args[0].GetType() != INJECTION_DEVICE || args[1].GetType() != INJECTION_UINT
            || values.size() != 2 || values[0].GetType() != INJECTION_GPUINSTANCE_PTR
            || values[0].AsGpuInstancePtr() == nullptr || values[1].GetType() != INJECTION_UINT_PTR
            || values[1].AsUIntPtr() == nullptr || !m_devices.contains(args[0].AsDevice()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }

        NvmlFuncReturn nvmlFuncRet = m_devices[args[0].AsDevice()]->GetAttribute(key, args[1].AsUInt());
        if (!nvmlFuncRet.IsNvmlSucces())
        {
            return nvmlFuncRet.GetRet();
        }
        // Store CompoundValue to prevent use-after-free (GetCompoundValue returns by value)
        CompoundValue compoundValue = nvmlFuncRet.GetCompoundValue();
        auto &rawValues             = compoundValue.RawValues();
        for (unsigned i = 0; i < rawValues[1].AsUInt(); ++i)
        {
            std::memcpy(
                &values[0].AsGpuInstancePtr()[i], &rawValues[0].AsGpuInstancePtr()[i], sizeof(nvmlGpuInstance_t));
        }
        values[1].SetValueFrom(rawValues[1]);
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlVgpuInstanceGetVmID")
    {
        if (args.size() != 2 || values.size() != 2 || values[0].GetType() != INJECTION_CHAR_PTR
            || !m_vgpuInstances.contains(args[0].AsUInt()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        auto nvmlFuncReturn = m_vgpuInstances[args[0].AsUInt()].GetAttribute(key);
        if (!nvmlFuncReturn.IsNvmlSucces())
        {
            return nvmlFuncReturn.GetRet();
        }
        // Store CompoundValue to prevent use-after-free (GetCompoundValue returns by value)
        CompoundValue compoundValue = nvmlFuncReturn.GetCompoundValue();
        auto &rawValues             = compoundValue.RawValues();
        if (rawValues.size() < 2)
        {
            return NVML_ERROR_UNKNOWN;
        }
        auto vmId = rawValues[0].AsString();
        if (vmId.size() > args[1].AsUInt())
        {
            return NVML_ERROR_INSUFFICIENT_SIZE;
        }
        snprintf(values[0].AsStr(), vmId.size(), "%s", vmId.c_str());
        values[1].SetValueFrom(rawValues[1]);
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlDeviceGetProcessUtilization")
    {
        if (args.size() != 2 || args[0].GetType() != INJECTION_DEVICE || args[1].GetType() != INJECTION_ULONG_LONG
            || values.size() != 2 || values[0].GetType() != INJECTION_PROCESSUTILIZATIONSAMPLE_PTR
            || values[1].GetType() != INJECTION_UINT_PTR || values[1].AsUIntPtr() == nullptr
            || !m_devices.contains(args[0].AsDevice()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        auto funcRet = m_devices[args[0].AsDevice()]->GetAttribute(key);
        if (!funcRet.IsNvmlSucces())
        {
            return funcRet.GetRet();
        }
        auto records = m_devices[args[0].AsDevice()]->GetProcessUtilizationRecord(args[1].AsULongLong());
        // special case for querying size
        if (values[0].AsProcessUtilizationSamplePtr() == nullptr || *values[1].AsUIntPtr() < records.size())
        {
            *values[1].AsUIntPtr() = records.size();
            return NVML_ERROR_INSUFFICIENT_SIZE;
        }
        *values[1].AsUIntPtr() = records.size();
        for (size_t i = 0; i < records.size(); ++i)
        {
            std::memcpy(&values[0].AsProcessUtilizationSamplePtr()[i], &records[i], sizeof(records[i]));
        }
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlDeviceGetVgpuProcessUtilization")
    {
        if (args.size() != 2 || args[0].GetType() != INJECTION_DEVICE || args[1].GetType() != INJECTION_ULONG_LONG
            || values.size() != 2 || values[0].GetType() != INJECTION_UINT_PTR
            || values[1].GetType() != INJECTION_VGPUPROCESSUTILIZATIONSAMPLE_PTR || values[0].AsUIntPtr() == nullptr
            || !m_devices.contains(args[0].AsDevice()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        auto funcRet = m_devices[args[0].AsDevice()]->GetAttribute(key);
        if (!funcRet.IsNvmlSucces())
        {
            return funcRet.GetRet();
        }
        auto records = m_devices[args[0].AsDevice()]->GetVgpuProcessUtilizationRecord(args[1].AsULongLong());
        // special case for querying size
        if (values[1].AsVgpuProcessUtilizationSamplePtr() == nullptr || *values[0].AsUIntPtr() < records.size())
        {
            *values[0].AsUIntPtr() = records.size();
            return NVML_ERROR_INSUFFICIENT_SIZE;
        }
        *values[0].AsUIntPtr() = records.size();
        for (size_t i = 0; i < records.size(); ++i)
        {
            std::memcpy(&values[1].AsVgpuProcessUtilizationSamplePtr()[i], &records[i], sizeof(records[i]));
        }
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlDeviceGetVgpuUtilization")
    {
        if (args.size() != 2 || args[0].GetType() != INJECTION_DEVICE || args[1].GetType() != INJECTION_ULONG_LONG
            || values.size() != 3 || values[0].GetType() != INJECTION_VALUETYPE_PTR
            || values[1].GetType() != INJECTION_UINT_PTR || values[1].AsUIntPtr() == nullptr
            || values[2].GetType() != INJECTION_VGPUINSTANCEUTILIZATIONSAMPLE_PTR
            || !m_devices.contains(args[0].AsDevice()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        auto funcRet = m_devices[args[0].AsDevice()]->GetAttribute(key);
        if (!funcRet.IsNvmlSucces())
        {
            return funcRet.GetRet();
        }
        auto records = m_devices[args[0].AsDevice()]->GetVgpuInstanceUtilizationRecord(args[1].AsULongLong());
        // special case for querying size
        if (values[2].AsVgpuInstanceUtilizationSamplePtr() == nullptr || *values[1].AsUIntPtr() < records.size())
        {
            *values[1].AsUIntPtr() = records.size();
            if (records.size() == 0)
            {
                return NVML_SUCCESS;
            }
            return NVML_ERROR_INSUFFICIENT_SIZE;
        }
        *values[1].AsUIntPtr() = records.size();
        for (size_t i = 0; i < records.size(); ++i)
        {
            auto &[valueType, sample]   = records[i];
            *values[0].AsValueTypePtr() = valueType;
            std::memcpy(&values[2].AsVgpuInstanceUtilizationSamplePtr()[i], &sample, sizeof(sample));
        }
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlDeviceGetMemoryInfo")
    {
        if (args.size() != 1 || args[0].GetType() != INJECTION_DEVICE || values.size() != 1
            || values[0].GetType() != INJECTION_MEMORY_PTR || !m_devices.contains(args[0].AsDevice()))
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }

        NvmlFuncReturn nvmlFuncRet = m_devices[args[0].AsDevice()]->GetAttribute(key);
        if (!nvmlFuncRet.IsNvmlSucces())
        {
            return nvmlFuncRet.GetRet();
        }
        // Store CompoundValue to prevent use-after-free (GetCompoundValue returns by value)
        CompoundValue compoundValue = nvmlFuncRet.GetCompoundValue();
        auto &rawValues             = compoundValue.RawValues();
        if (rawValues.size() < 1)
        {
            return NVML_ERROR_UNKNOWN;
        }
        values[0].AsMemoryPtr()->free  = rawValues[0].AsMemory_v2Ptr()->free;
        values[0].AsMemoryPtr()->used  = rawValues[0].AsMemory_v2Ptr()->used;
        values[0].AsMemoryPtr()->total = rawValues[0].AsMemory_v2Ptr()->total;
        return NVML_SUCCESS;
    }
    return std::nullopt;
}

NvmlFuncReturn InjectedNvml::DeviceGetWrapper(const std::string &key, std::vector<InjectionArgument> &args)
{
    if (args.size() < 1 || args[0].GetType() != INJECTION_DEVICE || !m_devices.contains(args[0].AsDevice()))
    {
        return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
    }
    if (args.size() == 1)
    {
        return m_devices[args[0].AsDevice()]->GetAttribute(key);
    }
    if (args.size() == 2)
    {
        return m_devices[args[0].AsDevice()]->GetAttribute(key, args[1]);
    }
    if (args.size() == 3)
    {
        return m_devices[args[0].AsDevice()]->GetAttribute(key, args[1], args[2]);
    }
    if (args.size() == 4)
    {
        return m_devices[args[0].AsDevice()]->GetAttribute(key, args[1], args[2], args[3]);
    }
    return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
}

NvmlFuncReturn InjectedNvml::GpuInstanceGetWrapper(const std::string &key, std::vector<InjectionArgument> &args)
{
    if (args.size() < 1 || args[0].GetType() != INJECTION_GPUINSTANCE
        || !m_gpuInstances.contains(args[0].AsGpuInstance()))
    {
        return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
    }
    if (args.size() == 1)
    {
        return m_gpuInstances[args[0].AsGpuInstance()].GetAttribute(key);
    }
    if (args.size() == 2)
    {
        return m_gpuInstances[args[0].AsGpuInstance()].GetAttribute(key, args[1]);
    }
    if (args.size() == 3)
    {
        return m_gpuInstances[args[0].AsGpuInstance()].GetAttribute(key, args[1], args[2]);
    }
    return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
}

NvmlFuncReturn InjectedNvml::ComputeInstanceGetWrapper(const std::string &key, std::vector<InjectionArgument> &args)
{
    if (args.size() < 1 || args[0].GetType() != INJECTION_COMPUTEINSTANCE
        || !m_computeInstances.contains(args[0].AsComputeInstance()))
    {
        return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
    }
    if (args.size() == 1)
    {
        return m_computeInstances[args[0].AsComputeInstance()].GetAttribute(key);
    }
    if (args.size() == 2)
    {
        return m_computeInstances[args[0].AsComputeInstance()].GetAttribute(key, args[1]);
    }
    if (args.size() == 3)
    {
        return m_computeInstances[args[0].AsComputeInstance()].GetAttribute(key, args[1], args[2]);
    }
    return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
}

NvmlFuncReturn InjectedNvml::VgpuTypeIdGetWrapper(const std::string &key, std::vector<InjectionArgument> &args)
{
    if (args.size() < 1 || !m_vgpuTypeIds.contains(args[0].AsUInt()))
    {
        return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
    }
    if (args.size() == 1)
    {
        return m_vgpuTypeIds[args[0].AsUInt()].GetAttribute(key);
    }
    return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
}

NvmlFuncReturn InjectedNvml::VgpuInstanceGetWrapper(const std::string &key, std::vector<InjectionArgument> &args)
{
    if (args.size() < 1 || !m_vgpuInstances.contains(args[0].AsUInt()))
    {
        return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
    }
    if (args.size() == 1)
    {
        return m_vgpuInstances[args[0].AsUInt()].GetAttribute(key);
    }
    return NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
}

/*****************************************************************************/
nvmlReturn_t InjectedNvml::GetWrapper(const std::string &funcname,
                                      const std::string &key,
                                      std::vector<InjectionArgument> &args,
                                      std::vector<InjectionArgument> &values)
{
    // dcgm may try to call the following functions for testing, using the list to avoid misleading infomation
    std::unordered_set<std::string> allowNotInjectedFuncs {
        "nvmlGpuInstanceGetComputeInstanceProfileInfo",
        "nvmlDeviceGetGpuInstanceProfileInfo",
        "nvmlDeviceGetMigDeviceHandleByIndex",
    };

    std::lock_guard<std::mutex> guard(m_mutex);

    std::optional<nvmlReturn_t> nvmlRetOpt = GetWrapperSpecialCase(funcname, key, args, values);
    if (nvmlRetOpt.has_value())
    {
        return nvmlRetOpt.value();
    }

    NvmlFuncReturn nvmlFuncReturn;
    if (IsDeviceFunc(funcname, args))
    {
        nvmlFuncReturn = DeviceGetWrapper(key, args);
    }
    else if (IsGpuInstanceFunc(funcname, args))
    {
        nvmlFuncReturn = GpuInstanceGetWrapper(key, args);
    }
    else if (IsComputeInstanceFunc(funcname, args))
    {
        nvmlFuncReturn = ComputeInstanceGetWrapper(key, args);
    }
    else if (IsVgpuTypeFunc(funcname, args))
    {
        nvmlFuncReturn = VgpuTypeIdGetWrapper(key, args);
    }
    else if (IsVgpuInstanceFunc(funcname, args))
    {
        nvmlFuncReturn = VgpuInstanceGetWrapper(key, args);
    }
    else
    {
        NVML_LOG_ERR("Calling function [%s] not injected.", funcname.c_str());
        nvmlFuncReturn = NvmlFuncReturn(NVML_ERROR_INVALID_ARGUMENT);
    }

    if (!nvmlFuncReturn.HasValue())
    {
        if (!allowNotInjectedFuncs.contains(funcname))
        {
            NVML_LOG_ERR("calling a function [%s] without injection.", funcname.c_str());
        }
    }
    if (!nvmlFuncReturn.IsNvmlSucces())
    {
        return nvmlFuncReturn.GetRet();
    }
    // Store CompoundValue to prevent use-after-free (GetCompoundValue returns by value)
    CompoundValue compoundValue = nvmlFuncReturn.GetCompoundValue();
    auto &rawValues             = compoundValue.RawValues();
    if (values.size() > rawValues.size())
    {
        NVML_LOG_ERR("value of key [%s] is not expected", key.c_str());
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    for (size_t i = 0; i < values.size(); ++i)
    {
        auto nvmlRet = values[i].SetValueFrom(rawValues[i]);
        if (nvmlRet != NVML_SUCCESS)
        {
            return nvmlRet;
        }
    }
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::EventApiWrapper(const std::string &funcname,
                                           const std::string & /* key */,
                                           std::vector<InjectionArgument> &args,
                                           std::vector<InjectionArgument> &values)
{
    // let event related flow control success to prevent failing on starting process.
    if (funcname == "nvmlEventSetCreate" || funcname == "nvmlDeviceRegisterEvents"
        || funcname == "nvmlSystemEventSetCreate" || funcname == "nvmlSystemEventSetFree")
    {
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlEventSetFree")
    {
        if (args.size() != 1 || args[0].GetType() != INJECTION_EVENTSET)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        std::lock_guard eventGuard(m_eventMutex);
        m_eventContexts.erase(args[0].AsEventSet());
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlEventSetRegisterGpuOperationalEvents_v1")
    {
        std::lock_guard eventGuard(m_eventMutex);
        if (args.size() != 1 || args[0].GetType() != INJECTION_EVENTSET || values.size() != 1
            || values[0].GetType() != INJECTION_CONST_GPUOPERATIONALEVENTCONFIG_V1_PTR
            || values[0].AsConstGpuOperationalEventConfig_v1Ptr() == nullptr)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        if (std::getenv(c_disableGoeEventsEnv) != nullptr)
        {
            return NVML_ERROR_NOT_SUPPORTED;
        }
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlEventSetWait_v2")
    {
        if (args.size() != 2 || args[0].GetType() != INJECTION_EVENTSET || args[1].GetType() != INJECTION_UINT
            || values.size() != 1 || values[0].GetType() != INJECTION_EVENTDATA_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlEventSetWaitImpl(values[0].AsEventDataPtr(), args[1].AsUInt());
    }
    if (funcname == "nvmlEventSetWait_v3")
    {
        if (args.size() != 1 || args[0].GetType() != INJECTION_EVENTSET || values.size() != 1
            || values[0].GetType() != INJECTION_EVENTSETWAIT_V3_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlEventSetWaitImpl(args[0].AsEventSet(), values[0].AsEventSetWait_v3Ptr());
    }
    if (funcname == "nvmlEventSetGetContextCount_v1")
    {
        std::lock_guard eventGuard(m_eventMutex);
        if (args.size() != 1 || args[0].GetType() != INJECTION_EVENTSET || values.size() != 1
            || values[0].GetType() != INJECTION_EVENTSETGETCONTEXTCOUNT_V1_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlEventSetGetContextCountImpl(args[0].AsEventSet(), values[0].AsEventSetGetContextCount_v1Ptr());
    }
    if (funcname == "nvmlEventSetGetContextInfo_v1")
    {
        std::lock_guard eventGuard(m_eventMutex);
        if (args.size() != 1 || args[0].GetType() != INJECTION_EVENTSET || values.size() != 1
            || values[0].GetType() != INJECTION_EVENTSETGETCONTEXTINFO_V1_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlEventSetGetContextInfoImpl(args[0].AsEventSet(), values[0].AsEventSetGetContextInfo_v1Ptr());
    }
    if (funcname == "nvmlEventSetGetContextData_v1")
    {
        std::lock_guard eventGuard(m_eventMutex);
        if (args.size() != 1 || args[0].GetType() != INJECTION_EVENTSET || values.size() != 1
            || values[0].GetType() != INJECTION_EVENTSETGETCONTEXTDATA_V1_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlEventSetGetContextDataImpl(args[0].AsEventSet(), values[0].AsEventSetGetContextData_v1Ptr());
    }
    if (funcname == "nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1")
    {
        std::lock_guard eventGuard(m_eventMutex);
        if (args.size() != 1 || args[0].GetType() != INJECTION_EVENTSET || values.size() != 1
            || values[0].GetType() != INJECTION_EVENTSETGETGPUOPERATIONALEVENTCONTEXTLEGACYXID_V1_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        if (auto const *forcedError = std::getenv(c_legacyXidAccessorErrorEnv))
        {
            std::string_view const error { forcedError };
            if (error == "NOT_FOUND")
            {
                return NVML_ERROR_NOT_FOUND;
            }
            if (error == "NOT_SUPPORTED")
            {
                return NVML_ERROR_NOT_SUPPORTED;
            }
            if (error == "FUNCTION_NOT_FOUND")
            {
                return NVML_ERROR_FUNCTION_NOT_FOUND;
            }
        }
        return nvmlEventSetGetGpuOperationalEventContextLegacyXidImpl(
            args[0].AsEventSet(), values[0].AsEventSetGetGpuOperationalEventContextLegacyXid_v1Ptr());
    }
    if (funcname == "nvmlSystemRegisterEvents")
    {
        if (args.size() != 1 || args[0].GetType() != INJECTION_SYSTEMREGISTEREVENTREQUEST_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        auto *request = args[0].AsSystemRegisterEventRequestPtr();
        if (!request || request->version != nvmlSystemRegisterEventRequest_v1)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        m_registeredEventTypes = request->eventTypes;
        return NVML_SUCCESS;
    }
    if (funcname == "nvmlSystemEventSetWait")
    {
        if (values.size() != 1 || values[0].GetType() != INJECTION_SYSTEMEVENTSETWAITREQUEST_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        auto *request = values[0].AsSystemEventSetWaitRequestPtr();
        auto ret      = nvmlSystemEventSetWaitImpl(request);
        if (ret != NVML_SUCCESS)
        {
            return ret;
        }
        values[0].SetValueFrom(request);
        return NVML_SUCCESS;
    }
    return NVML_SUCCESS;
}

/*****************************************************************************/
nvmlReturn_t InjectedNvml::DeviceSetWrapper(const std::string &funcname,
                                            const std::string &key,
                                            nvmlDevice_t nvmlDevice,
                                            std::vector<InjectionArgument> &args)
{
    std::lock_guard<std::mutex> guard(m_mutex);

    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    if (funcname == "nvmlDeviceResetNvLinkErrorCounters")
    {
        if (args.size() != 2 || args[1].GetType() != INJECTION_UINT)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }

        nvmlReturn_t overallRet = NVML_SUCCESS;

        for (unsigned int i = 0; i < NVML_NVLINK_ERROR_COUNT; i++)
        {
            InjectionArgument arg(static_cast<nvmlNvLinkErrorCounter_t>(i));
            nvmlReturn_t ret = m_devices[nvmlDevice]->ClearAttribute(key, args[1], arg);
            if (ret != NVML_SUCCESS)
            {
                overallRet = ret;
            }
        }

        return overallRet;
    }

    return NVML_ERROR_NOT_SUPPORTED;
}

/*****************************************************************************/
nvmlReturn_t InjectedNvml::SetWrapper(const std::string &funcname,
                                      const std::string & /* key */,
                                      std::vector<InjectionArgument> & /* args */,
                                      std::vector<InjectionArgument> & /* values */)
{
    NVML_LOG_ERR("Calling function [%s] not injected.", funcname.c_str());
    return NVML_ERROR_NOT_SUPPORTED;
}

/*****************************************************************************/
void InjectedNvml::AddFuncCallCount(std::string_view funcName)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    auto const &mapIt = m_nvmlFuncCallCounts.find(funcName);
    if (mapIt != m_nvmlFuncCallCounts.end())
    {
        mapIt->second++;
        return;
    }
    m_nvmlFuncCallCounts.emplace(funcName, 1);
}

/*****************************************************************************/
void InjectedNvml::ResetFuncCallCounts()
{
    std::lock_guard<std::mutex> guard(m_mutex);
    m_nvmlFuncCallCounts.clear();
}

/*****************************************************************************/
funcCallMap_t InjectedNvml::GetFuncCallCounts()
{
    std::lock_guard<std::mutex> guard(m_mutex);
    return m_nvmlFuncCallCounts;
}

/*****************************************************************************/
nvmlDevice_t InjectedNvml::GetNvmlDevice(InjectionArgument &arg, const std::string &identifier)
{
    std::lock_guard<std::mutex> guard(m_mutex);

    if (arg.GetType() == INJECTION_UINT)
    {
        auto index = arg.AsUInt();
        if (index >= m_indexToDevice.size())
        {
            return (nvmlDevice_t)0;
        }
        return m_indexToDevice[index]->GetIdentifier();
    }
    else if (identifier == "UUID")
    {
        if (!m_uuidToDevice.contains(arg.AsString()))
        {
            return (nvmlDevice_t)0;
        }
        return m_uuidToDevice[arg.AsString()]->GetIdentifier();
    }
    else if (identifier == "Serial")
    {
        if (!m_serialToDevice.contains(arg.AsString()))
        {
            return (nvmlDevice_t)0;
        }
        return m_serialToDevice[arg.AsString()]->GetIdentifier();
    }
    else if (identifier == "PciBusId")
    {
        if (!m_busIdToDevice.contains(arg.AsString()))
        {
            return (nvmlDevice_t)0;
        }
        return m_busIdToDevice[arg.AsString()]->GetIdentifier();
    }

    return (nvmlDevice_t)0;
}

InjectionArgument InjectedNvml::ObjectlessGet(const std::string &key)
{
    std::lock_guard<std::mutex> guard(m_mutex);

    return m_globalAttributes[key].GetCompoundValue().AsInjectionArgument();
}

InjectionArgument InjectedNvml::ObjectlessGetNoLock(const std::string &key)
{
    return m_globalAttributes[key].GetCompoundValue().AsInjectionArgument();
}

void InjectedNvml::ObjectlessSet(const std::string &key, const InjectionArgument &value)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    m_globalAttributes[key] = NvmlFuncReturn(NVML_SUCCESS, value);
}

void InjectedNvml::ObjectlessSetNoLock(const std::string &key, const InjectionArgument &value)
{
    m_globalAttributes[key] = NvmlFuncReturn(NVML_SUCCESS, value);
}

nvmlReturn_t InjectedNvml::GetCompoundValue(nvmlDevice_t nvmlDevice, const std::string &key, CompoundValue &cv)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    return cv.SetValueFrom(m_devices[nvmlDevice]->GetAttribute(key).GetCompoundValue());
}

std::pair<nvmlReturn_t, std::string> InjectedNvml::GetString(InjectionArgument &arg, const std::string &key)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    switch (arg.GetType())
    {
        case INJECTION_DEVICE:
        {
            if (!m_devices.contains(arg.AsDevice()))
            {
                return { NVML_ERROR_INVALID_ARGUMENT, "" };
            }
            auto nvmlFuncRet = m_devices[arg.AsDevice()]->GetAttribute(key);
            return { nvmlFuncRet.GetRet(), nvmlFuncRet.GetCompoundValue().AsInjectionArgument().AsString() };
            break;
        }
        case INJECTION_UINT:
        {
            // nvmlVgpuTypeId_t is typedef for unsigned int, so comes in as INJECTION_UINT
            auto vgpuTypeId = static_cast<nvmlVgpuTypeId_t>(arg.AsUInt());
            if (!m_vgpuTypeIds.contains(vgpuTypeId))
            {
                return { NVML_ERROR_INVALID_ARGUMENT, "" };
            }
            auto nvmlFuncRet = m_vgpuTypeIds[vgpuTypeId].GetAttribute(key);
            return { nvmlFuncRet.GetRet(), nvmlFuncRet.GetCompoundValue().AsInjectionArgument().AsString() };
            break;
        }
        default:
            break;
    }
    return { NVML_ERROR_INVALID_ARGUMENT, "" };
}

std::pair<nvmlReturn_t, std::string> InjectedNvml::GetString(InjectionArgument &arg,
                                                             const std::string &key,
                                                             const InjectionArgument &key2)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    switch (arg.GetType())
    {
        case INJECTION_DEVICE:
        {
            if (!m_devices.contains(arg.AsDevice()))
            {
                return { NVML_ERROR_INVALID_ARGUMENT, "" };
            }
            auto nvmlFuncRet = m_devices[arg.AsDevice()]->GetAttribute(key, key2);
            return { nvmlFuncRet.GetRet(), nvmlFuncRet.GetCompoundValue().AsInjectionArgument().AsString() };
            break;
        }
        case INJECTION_UINT:
        {
            // nvmlVgpuTypeId_t is typedef for unsigned int, so comes in as INJECTION_UINT
            auto vgpuTypeId = static_cast<nvmlVgpuTypeId_t>(arg.AsUInt());
            if (!m_vgpuTypeIds.contains(vgpuTypeId))
            {
                return { NVML_ERROR_INVALID_ARGUMENT, "" };
            }
            auto nvmlFuncRet = m_vgpuTypeIds[vgpuTypeId].GetAttribute(key, key2);
            return { nvmlFuncRet.GetRet(), nvmlFuncRet.GetCompoundValue().AsInjectionArgument().AsString() };
            break;
        }
        default:
            break;
    }
    return { NVML_ERROR_INVALID_ARGUMENT, "" };
}

nvmlReturn_t InjectedNvml::DeviceSet(nvmlDevice_t nvmlDevice,
                                     const std::string &key,
                                     const std::vector<InjectionArgument> &extraKeys,
                                     const NvmlFuncReturn &nvmlFunRet)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    return DeviceSetNoLock(nvmlDevice, key, extraKeys, nvmlFunRet);
}

nvmlReturn_t InjectedNvml::DeviceSetNoLock(nvmlDevice_t nvmlDevice,
                                           const std::string &key,
                                           const std::vector<InjectionArgument> &extraKeys,
                                           const NvmlFuncReturn &nvmlFunRet)
{
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (extraKeys.empty())
    {
        m_devices[nvmlDevice]->SetAttribute(key, nvmlFunRet);
    }
    else if (extraKeys.size() == 1)
    {
        m_devices[nvmlDevice]->SetAttribute(key, extraKeys[0], nvmlFunRet);
    }
    else if (extraKeys.size() == 2)
    {
        m_devices[nvmlDevice]->SetAttribute(key, extraKeys[0], extraKeys[1], nvmlFunRet);
    }
    else if (extraKeys.size() == 3)
    {
        m_devices[nvmlDevice]->SetAttribute(key, extraKeys[0], extraKeys[1], extraKeys[2], nvmlFunRet);
    }
    else
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::DeviceInject(nvmlDevice_t nvmlDevice,
                                        const std::string &key,
                                        const std::vector<InjectionArgument> &extraKeys,
                                        const NvmlFuncReturn &nvmlFunRet)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (extraKeys.empty())
    {
        m_devices[nvmlDevice]->InjectAttribute(key, false, { nvmlFunRet });
    }
    else if (extraKeys.size() == 1)
    {
        m_devices[nvmlDevice]->InjectAttribute(key, extraKeys[0], false, { nvmlFunRet });
    }
    else if (extraKeys.size() == 2)
    {
        m_devices[nvmlDevice]->InjectAttribute(key, extraKeys[0], extraKeys[1], false, { nvmlFunRet });
    }
    else if (extraKeys.size() == 3)
    {
        m_devices[nvmlDevice]->InjectAttribute(key, extraKeys[0], extraKeys[1], extraKeys[2], false, { nvmlFunRet });
    }
    else
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::DeviceInjectForFollowingCalls(nvmlDevice_t nvmlDevice,
                                                         const std::string &key,
                                                         const std::vector<InjectionArgument> &extraKeys,
                                                         const std::list<NvmlFuncReturn> &nvmlFunRets)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (extraKeys.empty())
    {
        m_devices[nvmlDevice]->InjectAttribute(key, true, nvmlFunRets);
    }
    else if (extraKeys.size() == 1)
    {
        m_devices[nvmlDevice]->InjectAttribute(key, extraKeys[0], true, nvmlFunRets);
    }
    else if (extraKeys.size() == 2)
    {
        m_devices[nvmlDevice]->InjectAttribute(key, extraKeys[0], extraKeys[1], true, nvmlFunRets);
    }
    else if (extraKeys.size() == 3)
    {
        m_devices[nvmlDevice]->InjectAttribute(key, extraKeys[0], extraKeys[1], extraKeys[2], true, nvmlFunRets);
    }
    else
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::DeviceReset(nvmlDevice_t nvmlDevice)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    m_devices[nvmlDevice]->ResetInjectedAttribute();
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::IncrementDeviceCount()
{
    unsigned int count = ObjectlessGetNoLock(INJECTION_COUNT_KEY).AsUInt();
    count++;
    ObjectlessSetNoLock(INJECTION_COUNT_KEY, InjectionArgument(count));
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::DecrementDeviceCount()
{
    unsigned int count = ObjectlessGetNoLock(INJECTION_COUNT_KEY).AsUInt();
    if (count == 0)
    {
        return NVML_ERROR_UNKNOWN;
    }
    count--;
    ObjectlessSetNoLock(INJECTION_COUNT_KEY, InjectionArgument(count));
    return NVML_SUCCESS;
}

unsigned int InjectedNvml::GetGpuCount()
{
    std::lock_guard<std::mutex> guard(m_mutex);
    return ObjectlessGetNoLock(INJECTION_COUNT_KEY).AsUInt();
}

nvmlDevice_t InjectedNvml::GenNextNvmlDevice() const
{
    unsigned int deviceInt = m_nvmlDeviceStart + m_deviceCollection.size() + m_migDeviceCollection.size();
    nvmlDevice_t device;

    memset(&device, 0, sizeof(device));
    memcpy(&device, &deviceInt, sizeof(deviceInt));
    return device;
}

void InjectedNvml::InitializeGpuDefaults(nvmlDevice_t device, unsigned int index)
{
    char attribute[512];
    snprintf(attribute, sizeof(attribute), "GPU-1feed7b9-beef-fade-6d19-e5ce8489eb%02d", index);
    std::string paramAttr(attribute);

    m_deviceCollection.emplace_back(device);
    m_devices[device] = std::prev(m_deviceCollection.end());
    m_indexToDevice.emplace_back(std::prev(m_deviceCollection.end()));

    InjectionArgument uuid(paramAttr);
    m_deviceCollection.back().SetAttribute(INJECTION_UUID_KEY, NvmlFuncReturn(NVML_SUCCESS, uuid));
    m_uuidToDevice[paramAttr] = std::prev(m_deviceCollection.end());

    snprintf(attribute, sizeof(attribute), "03207190049%02d", index);
    paramAttr = attribute;
    InjectionArgument serial(paramAttr);
    m_deviceCollection.back().SetAttribute(INJECTION_SERIAL_KEY, NvmlFuncReturn(NVML_SUCCESS, serial));
    m_serialToDevice[paramAttr] = std::prev(m_deviceCollection.end());

    snprintf(attribute, sizeof(attribute), "00000000:%02d:00.0", 3 * index + 1);
    paramAttr = attribute;
    InjectionArgument pciBusId(paramAttr);
    m_deviceCollection.back().SetAttribute(INJECTION_PCIBUSID_KEY, NvmlFuncReturn(NVML_SUCCESS, pciBusId));
    m_busIdToDevice[paramAttr] = std::prev(m_deviceCollection.end());

    nvmlBrandType_t tBrand = NVML_BRAND_TESLA;
    InjectionArgument brand(tBrand);
    DeviceSetNoLock(device, INJECTION_BRAND_KEY, {}, NvmlFuncReturn(NVML_SUCCESS, brand));

    std::string name("V100");
    InjectionArgument devName(name);
    DeviceSetNoLock(device, INJECTION_NAME_KEY, {}, NvmlFuncReturn(NVML_SUCCESS, devName));

    auto *pciInfo = reinterpret_cast<nvmlPciInfo_t *>(malloc(sizeof(nvmlPciInfo_t)));
    if (pciInfo)
    {
        memset(pciInfo, 0, sizeof(*pciInfo));
        snprintf(pciInfo->busId, sizeof(pciInfo->busId), "00000000:%02d:00.0", 3 * index + 1);
        InjectionArgument pciInfoArg(pciInfo, true);
        DeviceSetNoLock(device, INJECTION_PCIINFO_KEY, {}, NvmlFuncReturn(NVML_SUCCESS, pciInfoArg));
    }

    int major = 7;
    int minor = 6;
    std::vector<InjectionArgument> values;
    values.push_back(InjectionArgument(major));
    values.push_back(InjectionArgument(minor));
    CompoundValue cv(values);
    DeviceSetNoLock(device, INJECTION_CUDACOMPUTECAPABILITY_KEY, {}, NvmlFuncReturn(NVML_SUCCESS, cv));

    DeviceSetNoLock(device, INJECTION_MIGMODE_KEY, {}, NvmlFuncReturn(NVML_ERROR_NOT_SUPPORTED));
}

nvmlReturn_t InjectedNvml::SimpleDeviceCreate(const std::string &key, InjectionArgument &value)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    unsigned int const nextDeviceIndex = m_indexToDevice.size();
    bool valid                         = false;
    nvmlDevice_t device                = GenNextNvmlDevice();

    std::string identifier;

    if (value.GetType() == INJECTION_UINT && key == INJECTION_INDEX_KEY)
    {
        auto givenIndex = value.AsUInt();
        if (givenIndex != nextDeviceIndex)
        {
            // Either this GPU already exists, or the user is trying to insert a GPU
            // out-of-order. Do not allow out-of-order device insertions. It is
            // complicated to track the missing indices/devices. Keep it simple.
            return NVML_ERROR_INVALID_ARGUMENT;
        }

        valid = true;
        InitializeGpuDefaults(device, givenIndex);
        m_devices[device]->SetAttribute(key, NvmlFuncReturn(NVML_SUCCESS, value));
    }
    else if (value.GetType() == INJECTION_CONST_CHAR_PTR)
    {
        identifier = value.AsConstStr();
    }
    else if (value.GetType() == INJECTION_CHAR_PTR)
    {
        identifier = value.AsStr();
    }

    if (identifier.size() > 0)
    {
        if (key == INJECTION_UUID_KEY)
        {
            if (m_uuidToDevice.count(identifier) > 0)
            {
                // This GPU already exists
                return NVML_ERROR_INVALID_ARGUMENT;
            }
        }
        else if (key == INJECTION_SERIAL_KEY)
        {
            if (m_serialToDevice.count(identifier) > 0)
            {
                // This GPU already exists
                return NVML_ERROR_INVALID_ARGUMENT;
            }
        }
        else if (key == INJECTION_PCIBUSID_KEY)
        {
            // The YAML file does not seem to contain this entry.
            // This is available only if the user injects the value.
            if (m_busIdToDevice.count(identifier) > 0)
            {
                // This GPU already exists
                return NVML_ERROR_INVALID_ARGUMENT;
            }
        }

        InitializeGpuDefaults(device, nextDeviceIndex);
        m_devices[device]->SetAttribute(key, NvmlFuncReturn(NVML_SUCCESS, value));
        valid = true;
    }

    if (valid)
    {
        IncrementDeviceCount();
        return NVML_SUCCESS;
    }
    else
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
}

nvmlReturn_t InjectedNvml::SetFieldValue(nvmlDevice_t nvmlDevice, const nvmlFieldValue_t &fieldValue)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    m_devices[nvmlDevice]->SetAttribute(INJECTION_FIELDVALUES_KEY, NvmlFuncReturn(NVML_SUCCESS));
    m_devices[nvmlDevice]->SetFieldValue(fieldValue);
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::InjectFieldValue(nvmlDevice_t nvmlDevice, const nvmlFieldValue_t &fieldValue)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    m_devices[nvmlDevice]->InjectAttribute(INJECTION_FIELDVALUES_KEY, false, { NvmlFuncReturn(NVML_SUCCESS) });
    m_devices[nvmlDevice]->InjectFieldValue(fieldValue);
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::GetFieldValues(nvmlDevice_t nvmlDevice, int valuesCount, nvmlFieldValue_t *values)
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!m_devices.contains(nvmlDevice))
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (values == nullptr)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto funcRet = m_devices[nvmlDevice]->GetAttribute(INJECTION_FIELDVALUES_KEY);
    if (!funcRet.IsNvmlSucces())
    {
        return funcRet.GetRet();
    }

    for (int i = 0; i < valuesCount; i++)
    {
        nvmlFieldValue_t val = m_devices[nvmlDevice]->GetFieldValue(values[i].fieldId);
        memcpy(&values[i], &val, sizeof(values[i]));
    }

    return NVML_SUCCESS;
}

void InjectedNvml::SetupDefaultEnv()
{
    // Set baseline global data
    std::string nvmlVersion("11.0");
    std::string driverVersion("520.49");
    ObjectlessSet(INJECTION_NVMLVERSION_KEY, InjectionArgument(nvmlVersion));
    ObjectlessSet(INJECTION_DRIVERVERSION_KEY, InjectionArgument(driverVersion));
    InjectionArgument cudaDriverVersion(11010);
    ObjectlessSet(INJECTION_CUDADRIVERVERSION_KEY, cudaDriverVersion);

    // Create one GPU because DCGM quits if there are no GPUs
    InjectionArgument indexArg((unsigned int)0);
    SimpleDeviceCreate(INJECTION_INDEX_KEY, indexArg);
}

nvmlReturn_t InjectedNvml::RemoveGpu(std::string const &uuid, bool lock)
{
    std::unique_lock<std::mutex> guard(m_mutex, std::defer_lock);
    if (lock)
    {
        guard.lock();
    }

    if (!m_uuidToDevice.contains(uuid))
    {
        NVML_LOG_ERR("Provided uuid [%s] does not exist.", uuid.c_str());
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    // Remove device from all cached containers
    auto ahIter = m_uuidToDevice[uuid];
    auto device = ahIter->GetIdentifier();
    m_devices.erase(device);
    m_uuidToDevice.erase(uuid);

    std::string serial = ahIter->GetAttribute(INJECTION_SERIAL_KEY).GetCompoundValue().AsInjectionArgument().AsString();
    unsigned int index = ahIter->GetAttribute(INJECTION_INDEX_KEY).GetCompoundValue().AsInjectionArgument().AsUInt();
    nvmlPciInfo_t pciInfo
        = *ahIter->GetAttribute(INJECTION_PCIINFO_KEY).GetCompoundValue().AsInjectionArgument().AsPciInfoPtr();

    m_indexToDevice.erase(m_indexToDevice.begin() + index);
    m_serialToDevice.erase(serial);
    m_busIdToDevice.erase(pciInfo.busId);

    // Update index attribute of remaining devices based on new index
    for (unsigned int i = 0; i < m_indexToDevice.size(); i++)
    {
        auto curAhIter = m_indexToDevice[i];
        curAhIter->SetAttribute(INJECTION_INDEX_KEY, NvmlFuncReturn(NVML_SUCCESS, i));
    }

    nvmlDeviceWithIdentifiers devIds = {
        .pciBusId = pciInfo.busId,
        .uuid     = uuid,
        .serial   = std::move(serial),
        .index    = index,
        .ah       = std::move(*ahIter),
    };

    // Store removed device info for restoration later
    m_removedGpus[uuid] = std::move(devIds);
    m_deviceCollection.erase(ahIter);
    DecrementDeviceCount();

    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::RestoreGpu(std::string const &uuid, bool lock)
{
    std::unique_lock<std::mutex> guard(m_mutex, std::defer_lock);
    if (lock)
    {
        guard.lock();
    }

    if (!m_removedGpus.contains(uuid))
    {
        NVML_LOG_ERR("Provided uuid [%s] does not exist.", uuid.c_str());
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    auto &devIds                = m_removedGpus[uuid];
    auto &ah                    = devIds.ah;
    unsigned int const newIndex = m_indexToDevice.size();

    ah.SetAttribute(INJECTION_INDEX_KEY, NvmlFuncReturn(NVML_SUCCESS, newIndex));
    auto const &device = ah.GetIdentifier();

    auto const &deviceIter = m_deviceCollection.emplace(m_deviceCollection.end(), std::move(ah));

    m_devices[device]    = deviceIter;
    m_uuidToDevice[uuid] = deviceIter;
    m_indexToDevice.emplace_back(deviceIter);
    if (!devIds.serial.empty())
    {
        m_serialToDevice[devIds.serial] = deviceIter;
    }
    m_busIdToDevice[devIds.pciBusId] = deviceIter;

    m_removedGpus.erase(uuid);
    IncrementDeviceCount();
    return NVML_SUCCESS;
}

void InjectedNvml::SetFileSystemOp(std::unique_ptr<FileSystemOperator> fsOp)
{
    m_fileSystemOp = std::move(fsOp);
}

void InjectedNvml::HandleGpuDetachedBeforeHand()
{
    auto env = std::getenv("DCGM_NVML_INJECTION_GPU_DETACHED_BEFORE_HAND");
    if (env == nullptr)
    {
        return;
    }

    std::vector<unsigned int> affectedGpus;
    std::stringstream ss(env);
    std::string flag;
    while (std::getline(ss, flag, ','))
    {
        try
        {
            affectedGpus.push_back(std::stoi(flag));
        }
        catch (const std::exception &e)
        {
            NVML_LOG_ERR("failed to convert [%s] to unsigned int, reason [%s]", flag.c_str(), e.what());
        }
    }

    for (auto const &gpu : affectedGpus)
    {
        if (gpu >= m_indexToDevice.size())
        {
            NVML_LOG_ERR("gpu index [%u] is out of range", gpu);
            continue;
        }
        auto const &ah = m_indexToDevice[gpu];
        g_lastRoundRemovedGpus.push_back(
            ah->GetAttribute(INJECTION_UUID_KEY).GetCompoundValue().AsInjectionArgument().AsString());
    }
}

void InjectedNvml::HandleBindUnbindEvent()
{
    std::lock_guard<std::mutex> guard(m_mutex);
    if (!g_GpuDetachedBeforehandHandled)
    {
        HandleGpuDetachedBeforeHand();
        g_GpuDetachedBeforehandHandled = true;
    }
    for (auto const &uuid : g_lastRoundRemovedGpus)
    {
        RemoveGpu(uuid, false);
    }
    g_lastRoundRemovedGpus.clear();

    for (auto const &uuid : g_bindGpus)
    {
        RestoreGpu(uuid, false);
    }
    for (auto const &uuid : g_unbindGpus)
    {
        RemoveGpu(uuid, false);
    }
    g_bindGpus.clear();
    g_unbindGpus.clear();
}

std::optional<YAML::Node> InjectedNvml::ReadEventFile(unsigned int timeoutms)
{
    auto const fileContent = m_fileSystemOp->Read(c_eventFilePath);
    if (!fileContent)
    {
        SleepForEventTimeout(timeoutms);
        return std::nullopt;
    }

    try
    {
        auto root = YAML::Load(*fileContent);
        if (!root.IsMap() && !root.IsSequence())
        {
            NVML_LOG_ERR("event file [%s] must contain a YAML map or sequence", c_eventFilePath);
            SleepForEventTimeout(timeoutms);
            return std::nullopt;
        }
        return root;
    }
    catch (std::exception const &e)
    {
        NVML_LOG_ERR("failed to YAML load [%s], reason [%s]", c_eventFilePath, e.what());
        SleepForEventTimeout(timeoutms);
        return std::nullopt;
    }
}

nvmlReturn_t InjectedNvml::nvmlEventSetWaitImpl(nvmlEventData_t *data, unsigned int timeoutms)
{
    if (data == nullptr)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto deliverPendingEventLocked = [this, data]() -> bool {
        if (m_pendingV2Events.empty())
        {
            return false;
        }
        *data = m_pendingV2Events.front();
        m_pendingV2Events.pop_front();
        return true;
    };

    {
        std::lock_guard eventGuard(m_eventMutex);
        if (deliverPendingEventLocked())
        {
            return NVML_SUCCESS;
        }
    }

    auto const root = ReadEventFile(timeoutms);
    if (!root)
    {
        return NVML_ERROR_TIMEOUT;
    }

    std::deque<nvmlEventData_t> parsedEvents;
    try
    {
        auto parseEvent = [this, &parsedEvents](YAML::Node const &eventNode) {
            if (!eventNode.IsMap())
            {
                throw std::runtime_error("each event must be a YAML map");
            }

            nvmlEventData_t eventData {};
            eventData.gpuInstanceId     = NVML_GPU_INSTANCE_ID_ANY;
            eventData.computeInstanceId = NVML_COMPUTE_INSTANCE_ID_ANY;
            auto const uuid             = eventNode["uuid"].as<std::string>();
            {
                std::lock_guard<std::mutex> guard(m_mutex);
                auto const deviceIt = m_uuidToDevice.find(uuid);
                if (deviceIt != m_uuidToDevice.end())
                {
                    eventData.device = deviceIt->second->GetIdentifier();
                }
            }
            if (eventData.device == nullptr)
            {
                throw std::runtime_error("unknown GPU UUID '" + uuid + "'");
            }

            ParseOptionalEventField(eventNode, "eventType", eventData.eventType);
            ParseOptionalEventField(eventNode, "eventData", eventData.eventData);
            ParseOptionalEventField(eventNode, "gpuInstanceId", eventData.gpuInstanceId);
            ParseOptionalEventField(eventNode, "computeInstanceId", eventData.computeInstanceId);
            parsedEvents.push_back(eventData);
        };

        if (root->IsSequence())
        {
            if (root->size() == 0)
            {
                throw std::runtime_error("event sequence must not be empty");
            }
            for (auto const &eventNode : *root)
            {
                parseEvent(eventNode);
            }
        }
        else if (auto const events = (*root)["events"])
        {
            if (!events.IsSequence() || events.size() == 0)
            {
                throw std::runtime_error("events must be a non-empty YAML sequence");
            }
            for (auto const &eventNode : events)
            {
                parseEvent(eventNode);
            }
        }
        else
        {
            parseEvent(*root);
        }
    }
    catch (std::exception const &e)
    {
        NVML_LOG_ERR("failed to parse event file [%s], reason [%s]", c_eventFilePath, e.what());
        SleepForEventTimeout(timeoutms);
        return NVML_ERROR_TIMEOUT;
    }

    m_fileSystemOp->Unlink(c_eventFilePath);
    {
        std::lock_guard eventGuard(m_eventMutex);
        m_pendingV2Events = std::move(parsedEvents);
        return deliverPendingEventLocked() ? NVML_SUCCESS : NVML_ERROR_TIMEOUT;
    }
}

nvmlReturn_t InjectedNvml::nvmlEventSetWaitImpl(nvmlEventSet_t set, nvmlEventSetWait_v3_t *params)
{
    if (params == nullptr)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto deliverPendingEventLocked = [this, set, params]() -> bool {
        if (m_pendingV3Events.empty())
        {
            return false;
        }

        auto event = std::move(m_pendingV3Events.front());
        m_pendingV3Events.pop_front();
        auto const timeoutMs = params->timeoutMs;
        *params              = event.data;
        params->timeoutMs    = timeoutMs;
        m_eventContexts[set] = std::move(event.contexts);
        return true;
    };

    {
        std::lock_guard eventGuard(m_eventMutex);
        if (deliverPendingEventLocked())
        {
            return NVML_SUCCESS;
        }
    }

    auto const timeoutMs = params->timeoutMs;
    auto const root      = ReadEventFile(timeoutMs);
    if (!root)
    {
        return NVML_ERROR_TIMEOUT;
    }

    std::deque<EventDataV3> parsedEvents;

    try
    {
        auto parseEvent = [&parsedEvents](YAML::Node const &eventNode) {
            if (!eventNode.IsMap())
            {
                throw std::runtime_error("each event must be a YAML map");
            }

            EventDataV3 event;
            event.data.gpuInstanceId     = NVML_GPU_INSTANCE_ID_ANY;
            event.data.computeInstanceId = NVML_COMPUTE_INSTANCE_ID_ANY;

            auto const uuid = eventNode["uuid"].as<std::string>();
            SafeCopyTo(event.data.uuid, uuid.c_str());
            if (auto const sourceModule = eventNode["sourceModule"])
            {
                auto const value = sourceModule.as<std::string>();
                SafeCopyTo(event.data.sourceModule, value.c_str());
            }

            ParseOptionalEventField(eventNode, "eventType", event.data.eventType);
            ParseOptionalEventField(eventNode, "eventData", event.data.eventData);
            ParseOptionalEventField(eventNode, "groupCursor", event.data.groupCursor);
            ParseOptionalEventField(eventNode, "instanceId", event.data.instanceId);
            ParseOptionalEventField(eventNode, "timestampUsec", event.data.timestampUsec);
            ParseOptionalEventField(eventNode, "traceId", event.data.traceId);
            ParseOptionalEventField(eventNode, "dataType", event.data.dataType);
            ParseOptionalEventField(eventNode, "gpuInstanceId", event.data.gpuInstanceId);
            ParseOptionalEventField(eventNode, "computeInstanceId", event.data.computeInstanceId);
            ParseOptionalEventField(eventNode, "severity", event.data.severity);
            ParseOptionalEventField(eventNode, "categoryId", event.data.categoryId);
            ParseOptionalEventField(eventNode, "moduleEventCode", event.data.moduleEventCode);
            ParseOptionalEventField(eventNode, "scope", event.data.scope);
            ParseOptionalEventField(eventNode, "originator", event.data.originator);
            ParseOptionalEventField(eventNode, "moduleInstance", event.data.moduleInstance);
            ParseOptionalEventField(eventNode, "chipletId", event.data.chipletId);
            ParseOptionalEventField(eventNode, "logLevel", event.data.logLevel);
            ParseOptionalEventField(eventNode, "attributes", event.data.attributes);
            ParseOptionalEventField(eventNode, "groupCperSize", event.data.groupCperSize);
            ParseOptionalEventField(eventNode, "groupAttributes", event.data.groupAttributes);

            unsigned int groupSize = 0;
            ParseOptionalEventField(eventNode, "groupSize", groupSize);
            unsigned int groupIndex = 0;
            ParseOptionalEventField(eventNode, "groupIndex", groupIndex);
            if (!std::in_range<unsigned char>(groupSize) || !std::in_range<unsigned char>(groupIndex))
            {
                throw std::runtime_error("groupSize or groupIndex is out of range");
            }
            event.data.groupSize  = static_cast<unsigned char>(groupSize);
            event.data.groupIndex = static_cast<unsigned char>(groupIndex);

            if (auto const contexts = eventNode["contexts"])
            {
                if (!contexts.IsSequence())
                {
                    throw std::runtime_error("contexts must be a YAML sequence");
                }
                for (auto const &contextNode : contexts)
                {
                    if (!contextNode.IsMap())
                    {
                        throw std::runtime_error("each context must be a YAML map");
                    }

                    EventContext context;
                    context.info.nvmlGpuOperationalEventContextType
                        = contextNode["nvmlGpuOperationalEventContextType"].as<unsigned int>();
                    context.info.sourceEventContextType = contextNode["sourceEventContextType"].as<unsigned int>();
                    context.info.dataFormatVersion      = contextNode["dataFormatVersion"].as<unsigned short>();

                    if (auto const payload = contextNode["data"])
                    {
                        if (!payload.IsSequence())
                        {
                            throw std::runtime_error("context data must be a YAML sequence");
                        }
                        for (auto const &byteNode : payload)
                        {
                            auto const value = byteNode.as<unsigned int>();
                            if (!std::in_range<unsigned char>(value))
                            {
                                throw std::runtime_error("context data byte is out of range");
                            }
                            context.data.push_back(static_cast<unsigned char>(value));
                        }
                    }
                    if (!std::in_range<unsigned int>(context.data.size()))
                    {
                        throw std::runtime_error("context data is too large");
                    }
                    context.info.dataSize = static_cast<unsigned int>(context.data.size());
                    event.contexts.push_back(std::move(context));
                }
            }

            parsedEvents.push_back(std::move(event));
        };

        if (root->IsSequence())
        {
            if (root->size() == 0)
            {
                throw std::runtime_error("event sequence must not be empty");
            }
            for (auto const &eventNode : *root)
            {
                parseEvent(eventNode);
            }
        }
        else if (auto const events = (*root)["events"])
        {
            if (!events.IsSequence() || events.size() == 0)
            {
                throw std::runtime_error("events must be a non-empty YAML sequence");
            }
            for (auto const &eventNode : events)
            {
                parseEvent(eventNode);
            }
        }
        else
        {
            parseEvent(*root);
        }
    }
    catch (std::exception const &e)
    {
        NVML_LOG_ERR("failed to parse event file [%s], reason [%s]", c_eventFilePath, e.what());
        SleepForEventTimeout(timeoutMs);
        return NVML_ERROR_TIMEOUT;
    }

    m_fileSystemOp->Unlink(c_eventFilePath);
    {
        std::lock_guard eventGuard(m_eventMutex);
        m_pendingV3Events = std::move(parsedEvents);
        return deliverPendingEventLocked() ? NVML_SUCCESS : NVML_ERROR_TIMEOUT;
    }
}

nvmlReturn_t InjectedNvml::nvmlEventSetGetContextCountImpl(nvmlEventSet_t set, nvmlEventSetGetContextCount_v1_t *params)
{
    if (params == nullptr)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto const contexts = m_eventContexts.find(set);
    if (contexts == m_eventContexts.end())
    {
        return NVML_ERROR_NOT_FOUND;
    }
    if (!std::in_range<unsigned int>(contexts->second.size()))
    {
        return NVML_ERROR_UNKNOWN;
    }
    params->count = static_cast<unsigned int>(contexts->second.size());
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::nvmlEventSetGetContextInfoImpl(nvmlEventSet_t set, nvmlEventSetGetContextInfo_v1_t *params)
{
    if (params == nullptr)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto const contexts = m_eventContexts.find(set);
    if (contexts == m_eventContexts.end())
    {
        return NVML_ERROR_NOT_FOUND;
    }
    if (params->index >= contexts->second.size())
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    auto const index = params->index;
    *params          = contexts->second[index].info;
    params->index    = index;
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::nvmlEventSetGetContextDataImpl(nvmlEventSet_t set, nvmlEventSetGetContextData_v1_t *params)
{
    if (params == nullptr)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto const contexts = m_eventContexts.find(set);
    if (contexts == m_eventContexts.end())
    {
        return NVML_ERROR_NOT_FOUND;
    }
    if (params->index >= contexts->second.size())
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto const &payload = contexts->second[params->index].data;
    auto const required = static_cast<unsigned int>(payload.size());
    if (params->data == nullptr || params->dataSize < required)
    {
        params->dataSize = required;
        return required == 0 ? NVML_SUCCESS : NVML_ERROR_INSUFFICIENT_SIZE;
    }

    std::memcpy(params->data, payload.data(), payload.size());
    params->dataSize = required;
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::nvmlEventSetGetGpuOperationalEventContextLegacyXidImpl(
    nvmlEventSet_t set,
    nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1_t *params)
{
    if (params == nullptr)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto const contexts = m_eventContexts.find(set);
    if (contexts == m_eventContexts.end())
    {
        return NVML_ERROR_NOT_FOUND;
    }
    if (params->index >= contexts->second.size())
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    auto const &context = contexts->second[params->index];
    if (context.info.nvmlGpuOperationalEventContextType != NVML_GPU_OPERATIONAL_EVENT_CONTEXT_TYPE_LEGACY_XID)
    {
        return NVML_ERROR_NOT_FOUND;
    }
    if (context.data.size() < sizeof(params->xidCode))
    {
        return NVML_ERROR_UNKNOWN;
    }

    std::memcpy(&params->xidCode, context.data.data(), sizeof(params->xidCode));
    return NVML_SUCCESS;
}

nvmlReturn_t InjectedNvml::nvmlSystemEventSetWaitImpl(nvmlSystemEventSetWaitRequest_t *request)
{
    if (!request || request->version != nvmlSystemEventSetWaitRequest_v1)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    if (m_registeredEventTypes == 0)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(request->timeoutms));
        return NVML_ERROR_TIMEOUT;
    }

    std::string const flagFilePath = GetInjectionFolder() + "/sys-event.yaml";
    auto flagFileContentOpt        = m_fileSystemOp->Read(flagFilePath);
    if (!flagFileContentOpt)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(request->timeoutms));
        return NVML_ERROR_TIMEOUT;
    }

    /*
    File cotent example:
    ```
    bind:
      - GPU-26a0ce63-ce32-b34e-acf2-5a0273328ee5
      - GPU-1ae4048a-9b19-f6c5-a7ed-1160943cdd18
      - GPU-e0e72b86-70f7-3d26-5a3f-f836ee6163c1
      - GPU-3e635e09-4cdc-f86d-7ef5-14a5db271778
    unbind:
      - GPU-7c8e65a1-5685-a4b6-2846-b23f0807183e
      - GPU-7abaca14-e9f5-a2e5-2814-97a4bc44d716
      - GPU-8c52e150-ab3b-77f7-34c0-107fb2163182
      - GPU-36c8c920-ef08-c7ea-4b12-0660e1cb3ed0
    ```
    */
    std::string const &flagFileContent = flagFileContentOpt.value();
    YAML::Node root;
    try
    {
        root = YAML::Load(flagFileContent);
    }
    catch (const std::exception &e)
    {
        NVML_LOG_ERR("failed to YAML load [%s], reason [%s]", flagFilePath.c_str(), e.what());
        std::this_thread::sleep_for(std::chrono::milliseconds(request->timeoutms));
        return NVML_ERROR_TIMEOUT;
    }

    request->numEvent = 0;

    std::unique_lock<std::mutex> lock(m_mutex);
    if ((m_registeredEventTypes & nvmlSystemEventTypeGpuDriverBind) && root["bind"])
    {
        for (auto const &uuid : root["bind"])
        {
            auto const &uuidStr = uuid.as<std::string>();
            // we can only bind back the gpu that was unbound before
            if (!m_removedGpus.contains(uuidStr))
            {
                continue;
            }

            // the previous round has already unbind this GPU.
            auto unbindIt = std::find(g_unbindGpus.begin(), g_unbindGpus.end(), uuidStr);
            if (unbindIt != g_unbindGpus.end())
            {
                continue;
            }

            if (request->dataSize <= request->numEvent)
            {
                request->numEvent += 1;
                continue;
            }
            request->data[request->numEvent].eventType = nvmlSystemEventTypeGpuDriverBind;
            // this gpu was unbound before, so we don't know its index
            request->data[request->numEvent].gpuId = UINT32_MAX;
            request->numEvent += 1;
            g_bindGpus.push_back(uuidStr);
        }
    }

    if ((m_registeredEventTypes & nvmlSystemEventTypeGpuDriverUnbind) && root["unbind"])
    {
        for (auto const &uuid : root["unbind"])
        {
            auto const &uuidStr = uuid.as<std::string>();
            AttributeHolder<nvmlDevice_t> *attrHolder;
            // the gpu must exist in the system
            auto deviceIt = m_uuidToDevice.find(uuidStr);
            if (deviceIt == m_uuidToDevice.end())
            {
                continue;
            }

            // the previous round has already bind this GPU.
            auto bindIt = std::find(g_bindGpus.begin(), g_bindGpus.end(), uuidStr);
            if (bindIt != g_bindGpus.end())
            {
                continue;
            }

            attrHolder = &*deviceIt->second;
            if (request->dataSize <= request->numEvent)
            {
                request->numEvent += 1;
                continue;
            }
            request->data[request->numEvent].eventType = nvmlSystemEventTypeGpuDriverUnbind;
            unsigned int const index
                = attrHolder->GetAttribute(INJECTION_INDEX_KEY).GetCompoundValue().AsInjectionArgument().AsUInt();
            request->data[request->numEvent].gpuId = index;
            request->numEvent += 1;
            g_unbindGpus.push_back(uuidStr);
        }
    }

    if (request->numEvent == 0)
    {
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(request->timeoutms));
        return NVML_ERROR_TIMEOUT;
    }

    // prevent future nvmlInit_v2 calls
    SetAllowAttach(false);
    if (request->dataSize < request->numEvent)
    {
        return NVML_ERROR_INSUFFICIENT_SIZE;
    }
    // to prevent keeping sending events, we delete the flag file
    m_fileSystemOp->Unlink(flagFilePath);
    return NVML_SUCCESS;
}

struct nvmlGpmSample_st
{
    nvmlDevice_t device; //!< store device ptr so that when doing nvmlGpmMetricsGet, we can get the device index.
};

/*
 * This function is used to allocate a GPM sample.
 * @param[in] gpmSample The GPM sample pointer.
 * @return NVML_SUCCESS if successful, error code otherwise.
 */
nvmlReturn_t InjectedNvml::nvmlGpmSampleAllocImpl(nvmlGpmSample_t *gpmSample)
{
    if (!gpmSample)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    *gpmSample = (nvmlGpmSample_t)malloc(sizeof(nvmlGpmSample_st));
    if (!*gpmSample)
    {
        return NVML_ERROR_MEMORY;
    }
    return NVML_SUCCESS;
}

/*
 * This function is used to free a GPM sample.
 * @param[in] gpmSample The GPM sample pointer.
 * @return NVML_SUCCESS if successful, error code otherwise.
 */
nvmlReturn_t InjectedNvml::nvmlGpmSampleFreeImpl(nvmlGpmSample_t gpmSample)
{
    if (!gpmSample)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    free(gpmSample);
    return NVML_SUCCESS;
}

/*
 * This function is used to get a GPM sample.
 * Note that, in injection implementation, we store the device pointer in the GPM sample so that when doing
 * nvmlGpmMetricsGet, we can get the device index.
 * @param[in] device The device pointer.
 * @param[in] gpmSample The GPM sample pointer.
 * @return NVML_SUCCESS if successful, error code otherwise.
 */
nvmlReturn_t InjectedNvml::nvmlGpmSampleGetImpl(nvmlDevice_t device, nvmlGpmSample_t gpmSample)
{
    if (!gpmSample)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    gpmSample->device = device;
    return NVML_SUCCESS;
}

/*
 * This function is used to get the GPM metrics.
 * @param[in] metricsGet The GPM metrics pointer.
 * @return NVML_SUCCESS if successful, error code otherwise.
 */
nvmlReturn_t InjectedNvml::nvmlGpmMetricsGetImpl(nvmlGpmMetricsGet_t *metricsGet)
{
    if (!metricsGet || !metricsGet->sample1)
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> guard(m_mutex);
    nvmlDevice_t device = (nvmlDevice_t)metricsGet->sample1->device;
    auto deviceIter     = m_devices.find(device);
    if (deviceIter == m_devices.end())
    {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    auto &ah                     = *deviceIter->second;
    NvmlFuncReturn gpmMetricsRet = ah.GetAttribute("GpmMetrics");
    if (!gpmMetricsRet.IsNvmlSucces())
    {
        return gpmMetricsRet.GetRet();
    }
    auto const gpmMetrics = gpmMetricsRet.GetCompoundValue().AsInjectionArgument().AsGpmMetricsGet();
    for (unsigned int i = 0; i < metricsGet->numMetrics; i++)
    {
        auto metricId = metricsGet->metrics[i].metricId;
        if (metricId == 0 || metricId > NVML_GPM_METRIC_MAX)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        metricsGet->metrics[i].nvmlReturn = gpmMetrics.metrics[metricId - 1].nvmlReturn;
        metricsGet->metrics[i].value      = gpmMetrics.metrics[metricId - 1].value;
    }
    return NVML_SUCCESS;
}

/*
 * This function is used to wrap the GPM API calls. This function is called by the generated stubs.
 * @param[in] funcname The name of the function.
 * @param[in] args The arguments of the function.
 * @param[in] preparedValues The prepared values of the function.
 * @return NVML_SUCCESS if successful, error code otherwise.
 */
nvmlReturn_t InjectedNvml::GpmApiWrapper(std::string const &funcname,
                                         std::vector<InjectionArgument> &args,
                                         std::vector<InjectionArgument> &preparedValues)
{
    if (funcname == "nvmlGpmSampleAlloc")
    {
        if (preparedValues.size() != 1 || preparedValues[0].GetType() != INJECTION_GPMSAMPLE_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        nvmlGpmSample_t sample;
        auto nvmlRet = nvmlGpmSampleAllocImpl(&sample);
        if (nvmlRet != NVML_SUCCESS)
        {
            return nvmlRet;
        }
        return preparedValues[0].SetValueFrom(InjectionArgument(&sample));
    }
    if (funcname == "nvmlGpmSampleFree")
    {
        if (args.size() != 1 || args[0].GetType() != INJECTION_GPMSAMPLE)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlGpmSampleFreeImpl(args[0].AsGpmSample());
    }
    if (funcname == "nvmlGpmSampleGet")
    {
        if (args.size() != 2 || args[0].GetType() != INJECTION_DEVICE || args[1].GetType() != INJECTION_GPMSAMPLE)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlGpmSampleGetImpl(args[0].AsDevice(), args[1].AsGpmSample());
    }
    if (funcname == "nvmlGpmMetricsGet")
    {
        if (preparedValues.size() != 1 || preparedValues[0].GetType() != INJECTION_GPMMETRICSGET_PTR)
        {
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        return nvmlGpmMetricsGetImpl(preparedValues[0].AsGpmMetricsGetPtr());
    }
    return NVML_ERROR_NOT_SUPPORTED;
}
