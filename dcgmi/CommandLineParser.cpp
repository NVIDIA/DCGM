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

#define TCLAP_SETBASE_ZERO 1

#include "CommandLineParser.h"

#include "Config.h"
#include "DcgmiProfile.h"
#include "DcgmiSettings.h"
#include "DcgmiTest.h"
#include "DeviceMonitor.h"
#include "Diag.h"
#include "EntityListHelpers.h"
#include "Environment.h"
#include "FieldGroup.h"
#include "Group.h"
#include "Health.h"
#include "Introspect.h"
#include "MnDiag.h"
#include "Module.h"
#include "NvcmTCLAP.h"
#include "Nvlink.h"
#include "Policy.h"
#include "ProcessStats.h"
#include "Query.h"
#include "Topo.h"
#include "Version.h"

#include <DcgmBuildInfo.hpp>
#include <DcgmDiagCommon.h>
#include <DcgmPolicyUtils.h>
#include <DcgmStringConversions.h>
#include <DcgmStringHelpers.h>
#include <MnDiagCommon.h>
#include <PluginStrings.h>
#include <dcgm_fields.h>
#include <dcgm_structs.h>
#include <dcgm_structs_internal.h>
#include <timelib.h>

#include <fmt/ranges.h>
#include <tclap/ArgException.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#define CHECK_TCLAP_ARG_NEGATIVE_VALUE(arg, name) \
    if (arg.getValue() < 0)                       \
    throw TCLAP::CmdLineParseException("Positive value expected, negative value found", name)

namespace
{
constexpr std::array<std::string_view, 4> c_mnDiagBareParameters {
    "mnnvbandwidth.skipVerification",
    "mnnvbandwidth.disableAffinity",
    "mnnvbandwidth.useHugePages",
    "mnnvbandwidth.useMean",
};

void ValidateMnDiagParameterPrefixes(std::string_view parameters, std::string_view testName)
{
    std::vector<std::string> parameterList;
    dcgmTokenizeString(std::string(parameters), ";", parameterList);

    std::string const testPrefix = std::string(testName) + ".";
    for (auto const &parameter : parameterList)
    {
        if (parameter.empty())
        {
            continue;
        }

        if (std::string_view(parameter).starts_with(testPrefix) || std::string_view(parameter).starts_with("openmpi."))
        {
            continue;
        }

        throw TCLAP::CmdLineParseException(
            fmt::format(
                "Parameter '{}' must use either the '{}' prefix or the 'openmpi.' prefix", parameter, testPrefix),
            "parameters");
    }
}

uint64_t ParsePolicyId(std::string const &value)
{
    try
    {
        size_t parsedLength = 0;
        auto const policyId = std::stoull(value, &parsedLength);
        if (value.empty() || value.front() == '-' || parsedLength != value.size())
        {
            throw TCLAP::CmdLineParseException("Expected unsigned integer policy ID", "policy-id");
        }
        return policyId;
    }
    catch (TCLAP::ArgException const &)
    {
        throw;
    }
    catch (std::exception const &)
    {
        throw TCLAP::CmdLineParseException("Expected unsigned integer policy ID", "policy-id");
    }
}

dcgmPolicyOperator_t ParsePolicyOperator(std::string value)
{
    std::transform(
        value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    static std::unordered_map<std::string, std::string> const aliases {
        { ">", "GREATER_THAN" },
        { "gt", "GREATER_THAN" },
        { "greater", "GREATER_THAN" },
        { ">=", "GREATER_THAN_OR_EQUAL" },
        { "ge", "GREATER_THAN_OR_EQUAL" },
        { "gte", "GREATER_THAN_OR_EQUAL" },
        { "<", "LESS_THAN" },
        { "lt", "LESS_THAN" },
        { "less", "LESS_THAN" },
        { "<=", "LESS_THAN_OR_EQUAL" },
        { "le", "LESS_THAN_OR_EQUAL" },
        { "lte", "LESS_THAN_OR_EQUAL" },
        { "==", "EQUAL" },
        { "=", "EQUAL" },
        { "eq", "EQUAL" },
        { "!=", "NOT_EQUAL" },
        { "ne", "NOT_EQUAL" },
        { "changed", "CHANGED" },
        { "change", "CHANGED" },
    };
    if (auto const it = aliases.find(value); it != aliases.end())
    {
        value = it->second;
    }
    else
    {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
    }

    if (auto const policyOperator = DcgmPolicyUtils::StringToOperator(value); policyOperator.has_value())
    {
        return *policyOperator;
    }
    throw TCLAP::CmdLineParseException("Expected one of >, >=, <, <=, ==, !=, changed", "operator");
}

unsigned int ParsePolicyChannels(std::string const &value)
{
    std::vector<std::string> tokens;
    dcgmTokenizeString(value, ",", tokens);
    unsigned int mask = 0;
    for (auto token : tokens)
    {
        if (token.empty())
        {
            continue;
        }
        std::transform(token.begin(), token.end(), token.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
        if (auto const channel = DcgmPolicyUtils::StringToChannel(token); channel.has_value())
        {
            mask |= *channel;
        }
        else
        {
            throw TCLAP::CmdLineParseException("Expected channels from console,file,callback", "channels");
        }
    }
    if (mask == 0)
    {
        throw TCLAP::CmdLineParseException("At least one channel is required", "channels");
    }
    return mask;
}

std::vector<dcgmGroupEntityPair_t> ParsePolicyEntities(std::string const &value)
{
    if (value.empty() || value == "all")
    {
        return {};
    }

    std::vector<dcgmGroupEntityPair_t> entities;
    if (auto const parseError = DcgmNs::EntityListParser(value, entities); !parseError.empty())
    {
        throw TCLAP::CmdLineParseException(parseError, "entities");
    }
    if (std::any_of(
            entities.begin(), entities.end(), [](auto const &entity) { return entity.entityGroupId != DCGM_FE_GPU; }))
    {
        throw TCLAP::CmdLineParseException("Field policies only support GPU entities for now", "entities");
    }
    return entities;
}
} // namespace

namespace
{
constexpr char const *c_defaultHostAddressEnvVar = "DCGMI_HOSTENGINE_ADDRESS";

/**
 * Returns the host engine address to use when --host is not given.
 *
 * The DCGMI_HOSTENGINE_ADDRESS environment variable, when set and non-empty, overrides the built-in default. It takes
 * the same forms as --host, for example "127.0.0.1:5546" or "unix:///path/to/socket".
 *
 * @return The address from the environment, or "localhost" if it is unset or empty.
 */
std::string GetDefaultHost()
{
    char const *envValue = std::getenv(c_defaultHostAddressEnvVar);
    if (envValue == nullptr || envValue[0] == '\0')
    {
        return "localhost";
    }

    return envValue;
}
} // namespace

static const std::string g_hostnameHelpText
    = "Connects to specified IP or fully-qualified domain name. To connect to a host engine that was started with -d (unix socket), prefix the unix socket filename with 'unix://'. [default = localhost, or the value of the DCGMI_HOSTENGINE_ADDRESS environment variable if set]";

static const std::string g_supportedEntitiesAndExamples
    = "\nSupported entities: compute_instance, core, cpu, cx, gpu, gpu_link, instance, link, switch_link, nvswitch, vgpu."
      "\nExamples:"
      "\n- Basic GPU IDs: '0,1,2' (GPUs 0, 1, and 2)"
      "\n- Mixed entities: 'gpu:7,instance:1,compute_instance:2,nvswitch:5,cpu:3,core:4'"
      "\n- Full names: 'gpu:3,instance:1,compute_instance:2,vgpu:1,nvswitch:0,cpu:0,core:0,cx:0,link:0,gpu_link:0:5,switch_link:0:5'"
      "\n- Short names: 'g:0,i:1,c:2,v:1,n:0,cpu:0,core:0,cx:0,l:0,gpu_link:0:5,switch_link:0:5'"
      "\n- Range syntax: '{0-2},instance:{0-1},cpu:{0-3}'"
      "\n- GPU NVLink per-port: 'gpu_link:0:5' (GPU 0, link index 5)"
      "\n- GPU NVLink range: 'gpu_link:0:{0-5}' (GPU 0, links 0-5), 'gpu_link:{0-1}:{0-3}' (GPUs 0-1, links 0-3)"
      "\n- NvSwitch NVLink per-port: 'switch_link:0:5' (NvSwitch 0, link index 5)"
      "\n- NvSwitch NVLink range: 'switch_link:0:{0-5}' (NvSwitch 0, links 0-5), "
      "'switch_link:{0-1}:{0-3}' (NvSwitches 0-1, links 0-3)"
      "\n- Hex raw link ID: 'link:0x103' (same as link:259)"
      "\n- Wildcards:"
      "\n\t'*,cpu:*' (all available GPUs and CPUs)"
      "\n\t'*/*' (all MIG GPU instances)"
      "\n\t'*/*/*' (all Compute Instances)"
      "\n\t'0/*' (all MIG GPU instances on GPU 0)"
      "\n\t'0/*/0' (all Compute Instances 0 on all GPU Instance on GPU 0)"
      "\n\t'*,*/*,*/*/*' (all possible GPUs, MIG GPU instances, and Compute Instances)"
      "\n\t'cx:*' (all available CXs)";

static const std::string HW_SLOWDOWN("hw_slowdown");
static const std::string SW_THERMAL("sw_thermal");
static const std::string HW_THERMAL("hw_thermal");
static const std::string HW_POWER_BRAKE("hw_power_brake");

/*****************************************************************************
 * The following classes/functions process the command line parameters and
 * display help if needed using the TCLAP library.
 */


CommandLineParser::StaticConstructor::StaticConstructor()
{
    // fill in the available subsystems and their appropriate pointers
    m_functionMap.insert(std::make_pair("discovery", &CommandLineParser::ProcessQueryCommandLine));
    m_functionMap.insert(std::make_pair("policy", &CommandLineParser::ProcessPolicyCommandLine));
    m_functionMap.insert(std::make_pair("group", &CommandLineParser::ProcessGroupCommandLine));
    m_functionMap.insert(std::make_pair("fieldgroup", &CommandLineParser::ProcessFieldGroupCommandLine));
    m_functionMap.insert(std::make_pair("config", &CommandLineParser::ProcessConfigCommandLine));
    m_functionMap.insert(std::make_pair("health", &CommandLineParser::ProcessHealthCommandLine));
    m_functionMap.insert(std::make_pair("diag", &CommandLineParser::ProcessDiagCommandLine));
    m_functionMap.insert(std::make_pair("stats", &CommandLineParser::ProcessStatsCommandLine));
    m_functionMap.insert(std::make_pair("topo", &CommandLineParser::ProcessTopoCommandLine));
    m_functionMap.insert(std::make_pair("introspect", &CommandLineParser::ProcessIntrospectCommandLine));
    m_functionMap.insert(std::make_pair("nvlink", &CommandLineParser::ProcessNvlinkCommandLine));
    m_functionMap.insert(std::make_pair("dmon", &CommandLineParser::ProcessDmonCommandLine));
    m_functionMap.insert(std::make_pair("modules", &CommandLineParser::ProcessModuleCommandLine));
    m_functionMap.insert(std::make_pair("profile", &CommandLineParser::ProcessProfileCommandLine));
    m_functionMap.insert(std::make_pair("set", &CommandLineParser::ProcessSettingsCommandLine));
    m_functionMap.insert(std::make_pair("test", &CommandLineParser::ProcessAdminCommandLine));
    m_functionMap.insert(std::make_pair("mndiag", &CommandLineParser::ProcessMnDiagCommandLine));
}

/* Entry method into this class for a given command line provided by main()
 */
dcgmReturn_t CommandLineParser::ProcessCommandLine(int argc, char const *const *argv, DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    try
    {
        // declare the main class that will handle processing
        // the two macros will be displayed as part of the help information
        TCLAP::CmdLine cmd(_DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));

        // override the output so that usage can display the cudatools address
        DCGMEntryOutput nvout;
        cmd.setOutput(&nvout);

        // parameters
        TCLAP::SwitchArg versionArg("v", "vv", "Get DCGMI version information");

        TCLAP::UnlabeledValueArg<std::string> subsystemArg("subsystem",
                                                           "The desired subsystem to be accessed."
                                                           "\n Subsystems Available:",
                                                           false,
                                                           "",
                                                           "subsystem");

        TCLAP::OneOf input;
        input.add(versionArg).add(subsystemArg);
        cmd.add(input);
#ifdef DEBUG
        TCLAP::ValueArg<std::string> testArg(
            "", "test", "Tests and Cache Manager [dcgmi test -h for more info]", false, "", "", cmd);
#endif
        TCLAP::ValueArg<std::string> topoArg(
            "", "topo", "GPU Topology [dcgmi topo -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> statsArg(
            "", "stats", "Process Statistics [dcgmi stats -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> diagArg(
            "", "diag", "System Validation/Diagnostic [dcgmi diag -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> policyArg(
            "", "policy", "Policy Management [dcgmi policy -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> healthArg(
            "", "health", "Health Monitoring [dcgmi health -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> configArg(
            "", "config", "Configuration Management [dcgmi config -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> groupArg(
            "", "group", "GPU Group Management [dcgmi group -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> fieldGroupArg(
            "", "fieldgroup", "Field Group Management [dcgmi fieldgroup -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> queryArg(
            "", "discovery", "Discover GPUs on the system [dcgmi discovery -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> introspectArg(
            "", "introspect", "Gather info about DCGM itself [dcgmi introspect -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> nvlinkArg(
            "",
            "nvlink",
            "Displays NvLink link statuses and error counts [dcgmi nvlink -h for more info]",
            false,
            "",
            "",
            cmd);
        TCLAP::ValueArg<std::string> dmonArg(
            "", "dmon", "Stats Monitoring of GPUs [dcgmi dmon -h for more info]", false, "", "", cmd);
        TCLAP::ValueArg<std::string> moduleArg("", "modules", "Control and list DCGM modules", false, "", "", cmd);
        TCLAP::ValueArg<std::string> profileArg(
            "", "profile", "Control and list DCGM profiling metrics", false, "", "", cmd);
        TCLAP::ValueArg<std::string> settingsArg("", "set", "Configure hostengine settings", false, "", "", cmd);
        TCLAP::ValueArg<std::string> mnDiagArg(
            "",
            "mndiag",
            "Multi Node System Validation/Diagnostic [dcgmi mndiag -h for more info]",
            false,
            "",
            "",
            cmd);

        nvout.addToGroup("1", &subsystemArg);
        nvout.addToGroup("2", &versionArg);
        nvout.addFooter("Please email dcgm-support@nvidia.com with any questions, bug reports, etc.\n");
        // normally we would pass all of argc and argv.  But for this, we want just the first two
        if (argc < 2)
        {
            cmd.parse(argc, argv);
        }

        std::vector<std::string> args;
        for (int i = 0; i < 2; i++)
        {
            args.emplace_back(argv[i]);
        }
        cmd.parse(args);

        if (versionArg.getValue())
        {
            return ProcessVersionInfoCommandLine(argc, argv, dcgmOps);
        }

        // Validate CUDA_VISIBLE_DEVICES environment variable
        ValidateEnvironmentInfo(argc, argv, "CUDA_VISIBLE_DEVICES", dcgmOps);

        // call the correct subsystem
        auto it = m_functionMap.find(subsystemArg.getValue());
        if (it != m_functionMap.end())
        {
            result = std::invoke(m_functionMap[subsystemArg.getValue()], argc, argv, dcgmOps);
        }
        else
        {
            std::cout << "ERROR: Invalid subsystem." << std::endl << std::endl;
            nvout.usage(cmd);
            return DCGM_ST_BADPARAM;
        }
    }
    catch (TCLAP::ArgException &e)
    {
        std::cerr << "Error: " << e.error();
        if (e.argId().size() > 10)
        {
            // Substring needed since `argId()` prepends 'Argument: ' to the argument name
            std::cerr << " for arg " << e.argId().substr(10);
        }
        // When raising CmdLineParseException, do not add trailing '.' to message since error handler will add it.
        std::cerr << "." << std::endl;
        throw std::runtime_error("An error occurred trying to parse the command line.");
    }
    return result;
}

// the below subsystem processing commands assume two things
// 1) that the calling structure is already in a try block
// 2) that the argc and argv commands have not been modified
dcgmReturn_t CommandLineParser::ProcessQueryCommandLine(int argc,
                                                        char const *const *argv,
                                                        DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "discovery";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    // args are displayed in reverse order to this list
    TCLAP::ValueArg<std::string> getInfo(
        "i",
        "info",
        "Specify which information to return. [default = atp] \n a - device info\n p - power limits\n t - thermal limits\n c - clocks\n w - workload power profiles",
        false,
        "atp",
        "flags");
    TCLAP::ValueArg<int> gpuId("", "gpuid", "The GPU ID to query.", false, 0, "gpuId", cmd);
    TCLAP::ValueArg<int> groupId("g", "group", "The group ID to query.", false, DCGM_GROUP_ALL_GPUS, "groupId", cmd);
    TCLAP::ValueArg<int> cpuId("", "cpuid", "The CPU ID to query.", false, 0, "cpuId", cmd);
    TCLAP::SwitchArg verbose("v", "verbose", "Display policy information per GPU.", cmd, false);
    TCLAP::SwitchArg allGpus("a", "all", "Display all GPUs including inactive ones.", false);
    TCLAP::SwitchArg getList(
        "l",
        "list",
        "List GPUs and NVIDIA CPUs discovered on the host. By default, only active GPUs are shown.",
        false);
    TCLAP::SwitchArg computeInstances(
        "c", "compute-hierarchy", "List all of the gpu instances and compute instances", false);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&getList);
    xors.push_back(&getInfo);
    xors.push_back(&computeInstances);
    cmd.xorAdd(xors);
    cmd.add(&hostAddress);
    cmd.add(&allGpus);

    // Set help output information
    helpOutput.addDescription("discovery -- Used to discover and identify GPUs and their attributes.");
    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &getList);
    helpOutput.addToGroup("1", &allGpus);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &getInfo);
    helpOutput.addToGroup("2", &cpuId);
    helpOutput.addToGroup("2", &groupId);
    helpOutput.addToGroup("2", &verbose);

    helpOutput.addToGroup("3", &computeInstances);

    cmd.parse(argc, argv);

    // Check for negative (invalid) inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(gpuId, "gpuid");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(groupId, "group");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(cpuId, "cpuid");

    if (groupId.isSet() && (gpuId.isSet() || cpuId.isSet()))
    {
        throw TCLAP::CmdLineParseException("Both GPU and Group specified at command line");
    }

    if (computeInstances.isSet() && (groupId.isSet() || gpuId.isSet()))
    {
        throw TCLAP::CmdLineParseException("For now, hierarchy must be used by itself");
    }

    if (getList.isSet())
    {
        result = ExecuteCommand(QueryDeviceList(hostAddress.getValue(), allGpus.isSet(), dcgmOps));
    }
    else if (computeInstances.isSet())
    {
        result = ExecuteCommand(QueryHierarchyInfo(hostAddress.getValue(), dcgmOps));
    }
    else if (gpuId.isSet())
    {
        result = ExecuteCommand(QueryDeviceInfo(hostAddress.getValue(), gpuId.getValue(), getInfo.getValue(), dcgmOps));
    }
    else if (groupId.isSet())
    {
        result = ExecuteCommand(
            QueryGroupInfo(hostAddress.getValue(), groupId.getValue(), getInfo.getValue(), verbose.isSet(), dcgmOps));
    }
    else if (cpuId.isSet())
    {
        result = ExecuteCommand(QueryCpuInfo(hostAddress.getValue(), cpuId.getValue(), getInfo.getValue(), dcgmOps));
    }
    else if (getInfo.isSet())
    {
        result = ExecuteCommand(
            QueryGroupInfo(hostAddress.getValue(), DCGM_GROUP_ALL_GPUS, getInfo.getValue(), verbose.isSet(), dcgmOps));
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessPolicyCommandLine(int argc,
                                                         char const *const *argv,
                                                         DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "policy";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));

    cmd.setOutput(&helpOutput);
    // args are displayed in reverse order to this list

    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");
    TCLAP::SwitchArg clearPolicy("", "clear", "Deprecated: clear the legacy violation policy.", false);
    TCLAP::SwitchArg getPolicy(
        "",
        "get",
        "Deprecated without --field: get the legacy violation policy; use --field for field policies.",
        false);
    TCLAP::SwitchArg regPolicy(
        "",
        "reg",
        "Deprecated: register this process for legacy policy updates. This process will sit in an infinite loop waiting "
        "for updates from the policy manager.",
        false);
    TCLAP::ValueArg<std::string> setPolicyArg(
        "",
        "set",
        "Deprecated: set the legacy violation policy. Use csv action,validation (ie. 1,2)"
        "\n-----"
        "\nAction to take when any of the violations specified occur.\n 0 - None\n 1 - GPU Reset"
        "\n-----"
        "\nValidation to take after the violation action has been performed."
        "\n 0 - None\n 1 - System Validation (short)\n 2 - System Validation (medium)\n 3 - System Validation (long)",
        false,
        "0,1",
        "actn,val");
    TCLAP::ValueArg<int> groupId(
        "g", "group", "The GPU group to query on the specified host.", false, DCGM_GROUP_ALL_GPUS, "groupId", cmd);
    TCLAP::SwitchArg verbose("v", "verbose", "Display policy information per GPU.", cmd, false);
    TCLAP::ValueArg<int> maxpages("M",
                                  "maxpages",
                                  "Specify the maximum number of retired pages that will trigger a violation.",
                                  false,
                                  0,
                                  "max",
                                  cmd);
    TCLAP::ValueArg<int> thermal(
        "T",
        "maxtemp",
        "Specify the maximum temperature a group's GPUs can reach before triggering a violation.",
        false,
        0,
        "max",
        cmd);
    TCLAP::ValueArg<int> power("P",
                               "maxpower",
                               "Specify the maximum power a group's GPUs can reach before triggering a violation.",
                               false,
                               0,
                               "max",
                               cmd);
    TCLAP::SwitchArg eccdbe("e", "eccerrors", "Add ECC double bit errors to the policy conditions.", cmd, false);
    TCLAP::SwitchArg pciError("p", "pcierrors", "Add PCIe replay errors to the policy conditions.", cmd, false);
    TCLAP::SwitchArg nvlinkError("n", "nvlinkerrors", "Add NVLink errors to the policy conditions.", cmd, false);
    TCLAP::SwitchArg xidError("x", "xiderrors", "Add XID errors to the policy conditions.", cmd, false);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);
    TCLAP::SwitchArg createFieldPolicy("", "create", "Create a field-based policy.", false);
    TCLAP::SwitchArg listFieldPolicies("", "list", "List field-based policies.", false);
    TCLAP::SwitchArg modifyFieldPolicy("", "modify", "Modify a field-based policy.", false);
    TCLAP::SwitchArg deleteFieldPolicy("", "delete", "Delete a field-based policy.", false);
    TCLAP::SwitchArg enableFieldPolicy("", "enable", "Enable a field-based policy.", false);
    TCLAP::SwitchArg disableFieldPolicy("", "disable", "Disable a field-based policy.", false);
    TCLAP::SwitchArg watchFieldPolicies("", "watch", "Display field-based policy violations.", false);
    TCLAP::SwitchArg deleteAllFieldPolicies(
        "", "all", "Apply the selected field-policy operation to all policies.", cmd, false);
    TCLAP::SwitchArg disabledFieldPolicy("", "disabled", "Create the field-based policy disabled.", cmd, false);
    TCLAP::SwitchArg watchOnce("", "once", "Fetch field-policy violations once and exit.", cmd, false);
    TCLAP::ValueArg<std::string> importFieldPolicies(
        "", "import", "Import field-based policies from YAML.", false, "", "path");
    TCLAP::ValueArg<int> fieldPolicyFieldId(
        "f", "field", "DCGM field ID for field-policy operations.", false, 0, "fieldId", cmd);
    TCLAP::ValueArg<std::string> fieldPolicyId("", "policy-id", "Field-based policy ID.", false, "", "policyId", cmd);
    TCLAP::ValueArg<std::string> fieldPolicyName("", "name", "Field-based policy name.", false, "", "name", cmd);
    TCLAP::ValueArg<double> fieldPolicyThreshold(
        "", "threshold", "Field-based policy threshold.", false, 0.0, "threshold", cmd);
    TCLAP::ValueArg<std::string> fieldPolicyOperator(
        "", "operator", "Field-based policy operator.", false, "", "operator", cmd);
    TCLAP::ValueArg<std::string> fieldPolicyEntities(
        "", "entities", "Comma-separated GPU entities or all.", false, "", "entities", cmd);
    TCLAP::ValueArg<std::string> fieldPolicyChannels(
        "", "channels", "Comma-separated channels: console,file,callback.", false, "console", "channels", cmd);
    TCLAP::ValueArg<int> fieldPolicyRateLimit("", "rate-limit", "Rate limit in seconds.", false, 60, "seconds", cmd);
    TCLAP::ValueArg<std::string> fieldPolicySince(
        "", "since", "Return violations since this timestamp in usec.", false, "0", "timestamp", cmd);
    TCLAP::ValueArg<int> fieldPolicyMaxViolations(
        "", "max-violations", "Maximum violations to return.", false, DCGM_POLICY_MAX_VIOLATIONS, "count", cmd);
    TCLAP::ValueArg<int> fieldPolicyWatchInterval(
        "", "interval", "Watch interval in seconds.", false, 1, "seconds", cmd);

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&getPolicy);
    xors.push_back(&regPolicy);
    xors.push_back(&setPolicyArg);
    xors.push_back(&clearPolicy);
    xors.push_back(&createFieldPolicy);
    xors.push_back(&listFieldPolicies);
    xors.push_back(&modifyFieldPolicy);
    xors.push_back(&deleteFieldPolicy);
    xors.push_back(&enableFieldPolicy);
    xors.push_back(&disableFieldPolicy);
    xors.push_back(&watchFieldPolicies);
    xors.push_back(&importFieldPolicies);
    cmd.xorAdd(xors);
    cmd.add(&hostAddress);

    helpOutput.addDescription("policy -- Manage field-based policies and deprecated legacy group violation policies.");
    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &groupId);
    helpOutput.addToGroup("1", &getPolicy);
    helpOutput.addToGroup("1", &json);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &groupId);
    helpOutput.addToGroup("2", &regPolicy);

    helpOutput.addToGroup("3", &hostAddress);
    helpOutput.addToGroup("3", &groupId);
    helpOutput.addToGroup("3", &setPolicyArg);
    helpOutput.addToGroup("3", &maxpages);
    helpOutput.addToGroup("3", &thermal);
    helpOutput.addToGroup("3", &power);
    helpOutput.addToGroup("3", &eccdbe);
    helpOutput.addToGroup("3", &pciError);
    helpOutput.addToGroup("3", &nvlinkError);
    helpOutput.addToGroup("3", &xidError);

    // --clear has its own group: it only needs host and group, not the set condition flags.
    helpOutput.addToGroup("5", &hostAddress);
    helpOutput.addToGroup("5", &groupId);
    helpOutput.addToGroup("5", &clearPolicy);

    helpOutput.addToGroup("4", &hostAddress);
    helpOutput.addToGroup("4", &getPolicy);
    helpOutput.addToGroup("4", &json);
    helpOutput.addToGroup("4", &createFieldPolicy);
    helpOutput.addToGroup("4", &listFieldPolicies);
    helpOutput.addToGroup("4", &modifyFieldPolicy);
    helpOutput.addToGroup("4", &deleteFieldPolicy);
    helpOutput.addToGroup("4", &enableFieldPolicy);
    helpOutput.addToGroup("4", &disableFieldPolicy);
    helpOutput.addToGroup("4", &watchFieldPolicies);
    helpOutput.addToGroup("4", &importFieldPolicies);
    helpOutput.addToGroup("4", &fieldPolicyFieldId);
    helpOutput.addToGroup("4", &fieldPolicyId);
    helpOutput.addToGroup("4", &fieldPolicyName);
    helpOutput.addToGroup("4", &fieldPolicyThreshold);
    helpOutput.addToGroup("4", &fieldPolicyOperator);
    helpOutput.addToGroup("4", &fieldPolicyEntities);
    helpOutput.addToGroup("4", &fieldPolicyChannels);
    helpOutput.addToGroup("4", &fieldPolicyRateLimit);
    helpOutput.addToGroup("4", &deleteAllFieldPolicies);
    helpOutput.addToGroup("4", &disabledFieldPolicy);
    helpOutput.addToGroup("4", &watchOnce);
    helpOutput.addToGroup("4", &fieldPolicySince);
    helpOutput.addToGroup("4", &fieldPolicyMaxViolations);
    helpOutput.addToGroup("4", &fieldPolicyWatchInterval);

    cmd.parse(argc, argv);

    // Check for negative (invalid) inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(maxpages, "maxpages");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(thermal, "maxtemp");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(power, "maxpower");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(groupId, "group");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(fieldPolicyFieldId, "field");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(fieldPolicyRateLimit, "rate-limit");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(fieldPolicyMaxViolations, "max-violations");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(fieldPolicyWatchInterval, "interval");

    if (getPolicy.isSet() && fieldPolicyId.isSet() && !fieldPolicyFieldId.isSet())
    {
        throw TCLAP::CmdLineParseException("--get with --policy-id requires --field", "get");
    }

    bool const isFieldGet           = getPolicy.isSet() && fieldPolicyFieldId.isSet();
    bool const hasFieldPolicyAction = createFieldPolicy.isSet() || listFieldPolicies.isSet()
                                      || modifyFieldPolicy.isSet() || deleteFieldPolicy.isSet()
                                      || enableFieldPolicy.isSet() || disableFieldPolicy.isSet()
                                      || watchFieldPolicies.isSet() || importFieldPolicies.isSet() || isFieldGet;
    if (hasFieldPolicyAction)
    {
        if (fieldPolicyFieldId.getValue() < 0
            || fieldPolicyFieldId.getValue() > std::numeric_limits<unsigned short>::max())
        {
            throw TCLAP::CmdLineParseException("Field ID must fit in an unsigned short", "field");
        }
        if (fieldPolicyMaxViolations.getValue() == 0 || fieldPolicyWatchInterval.getValue() == 0)
        {
            throw TCLAP::CmdLineParseException("Maximum violations and interval must be greater than zero", "watch");
        }

        FieldPolicyOptions options;
        options.hasFieldId       = fieldPolicyFieldId.isSet();
        options.hasPolicyId      = fieldPolicyId.isSet();
        options.hasName          = fieldPolicyName.isSet();
        options.hasThreshold     = fieldPolicyThreshold.isSet();
        options.hasOperator      = fieldPolicyOperator.isSet();
        options.hasEntities      = fieldPolicyEntities.isSet();
        options.hasChannels      = fieldPolicyChannels.isSet();
        options.hasRateLimit     = fieldPolicyRateLimit.isSet();
        options.fieldId          = static_cast<unsigned short>(fieldPolicyFieldId.getValue());
        options.name             = fieldPolicyName.getValue();
        options.threshold        = fieldPolicyThreshold.getValue();
        options.enabled          = !disabledFieldPolicy.isSet();
        options.rateLimitSec     = fieldPolicyRateLimit.getValue();
        options.deleteAll        = deleteAllFieldPolicies.isSet();
        options.watchOnce        = watchOnce.isSet();
        options.maxViolations    = static_cast<unsigned int>(fieldPolicyMaxViolations.getValue());
        options.watchIntervalSec = static_cast<unsigned int>(fieldPolicyWatchInterval.getValue());
        try
        {
            options.sinceTimestamp = std::stoll(fieldPolicySince.getValue());
            if (options.sinceTimestamp < 0)
            {
                throw std::out_of_range("negative timestamp");
            }
        }
        catch (std::exception const &)
        {
            throw TCLAP::CmdLineParseException("Expected non-negative integer timestamp", "since");
        }
        if (options.hasPolicyId)
            options.policyId = ParsePolicyId(fieldPolicyId.getValue());
        if (options.hasOperator)
            options.policyOperator = ParsePolicyOperator(fieldPolicyOperator.getValue());
        if (options.hasEntities)
            options.entities = ParsePolicyEntities(fieldPolicyEntities.getValue());
        if (options.hasChannels)
            options.channelMask = ParsePolicyChannels(fieldPolicyChannels.getValue());

        if (createFieldPolicy.isSet())
        {
            options.action = FieldPolicyAction::Create;
            if (!options.hasFieldId || !options.hasName || !options.hasOperator)
            {
                throw TCLAP::CmdLineParseException("--create requires --field, --name, and --operator", "create");
            }
            if (options.policyOperator != DCGM_POLICY_OP_CHANGED && !options.hasThreshold)
            {
                throw TCLAP::CmdLineParseException("--create requires --threshold except with --operator changed",
                                                   "create");
            }
        }
        else if (listFieldPolicies.isSet())
            options.action = FieldPolicyAction::List;
        else if (isFieldGet)
            options.action = FieldPolicyAction::Get;
        else if (modifyFieldPolicy.isSet())
        {
            options.action = FieldPolicyAction::Modify;
            if (!options.hasFieldId || !options.hasPolicyId)
            {
                throw TCLAP::CmdLineParseException("--modify requires --field and --policy-id", "modify");
            }
            if (!(options.hasName || options.hasThreshold || options.hasOperator || options.hasEntities
                  || options.hasChannels || options.hasRateLimit))
            {
                throw TCLAP::CmdLineParseException("No field-policy modifications specified", "modify");
            }
        }
        else if (deleteFieldPolicy.isSet())
        {
            options.action = FieldPolicyAction::Delete;
            if (!options.deleteAll && (!options.hasFieldId || !options.hasPolicyId))
                throw TCLAP::CmdLineParseException("--delete requires --field and --policy-id unless --all is used",
                                                   "delete");
        }
        else if (enableFieldPolicy.isSet() || disableFieldPolicy.isSet())
        {
            options.action = enableFieldPolicy.isSet() ? FieldPolicyAction::Enable : FieldPolicyAction::Disable;
            if (!options.hasFieldId || !options.hasPolicyId)
                throw TCLAP::CmdLineParseException("--enable/--disable requires --field and --policy-id", "policy-id");
        }
        else if (importFieldPolicies.isSet())
        {
            options.action     = FieldPolicyAction::Import;
            options.importPath = importFieldPolicies.getValue();
        }
        else
            options.action = FieldPolicyAction::Watch;
        return ExecuteCommand(FieldPolicy(hostAddress.getValue(), std::move(options), json.getValue(), dcgmOps));
    }

    if (setPolicyArg.isSet()
        && !(maxpages.isSet() || thermal.isSet() || power.isSet() || eccdbe.isSet() || pciError.isSet()
             || nvlinkError.isSet() || xidError.isSet()))
    {
        throw TCLAP::CmdLineParseException("No conditions specified", "set");
    }

    if (setPolicyArg.isSet())
    {
        // Verify that the given value is in the correct action,validation format and has length 3
        if (setPolicyArg.getValue().find(',') == std::string::npos || setPolicyArg.getValue().size() != 3)
        {
            throw TCLAP::CmdLineParseException("Must use action,validation (csv) format", "set");
        }

        // Verify the action is a valid integer between 0 and 1
        if (!isdigit(setPolicyArg.getValue().at(0)) || (setPolicyArg.getValue().at(0) - '0') > 1
            || (setPolicyArg.getValue().at(0) - '0') < 0)
        {
            throw TCLAP::CmdLineParseException("The action must be 0 or 1", "set");
        }

        // Verify validation is a valid integer between 0 and 3
        if (!isdigit(setPolicyArg.getValue().at(2)) || (setPolicyArg.getValue().at(2) - '0') > 3
            || (setPolicyArg.getValue().at(2) - '0') < 0)
        {
            throw TCLAP::CmdLineParseException("The validation must be between 0 and 3 (inclusive)", "set");
        }
    }

    if (verbose.isSet() && !getPolicy.isSet())
    {
        throw TCLAP::CmdLineParseException("Verbose option only available with the get policy arg (--get)");
    }

    if (getPolicy.getValue())
    {
        result = ExecuteCommand(
            GetPolicy(hostAddress.getValue(), groupId.getValue(), verbose.isSet(), json.getValue(), dcgmOps));
    }

    int buffer = 0;

    if (clearPolicy.isSet())
    {
        dcgmPolicy_t setPolicy = {};

        setPolicy.version    = dcgmPolicy_version;
        setPolicy.condition  = (dcgmPolicyCondition_t)0;
        setPolicy.mode       = DCGM_POLICY_MODE_MANUAL;    // ignored for now
        setPolicy.isolation  = DCGM_POLICY_ISOLATION_NONE; // ignored for now
        setPolicy.action     = DCGM_POLICY_ACTION_NONE;
        setPolicy.validation = DCGM_POLICY_VALID_NONE;
        setPolicy.response   = DCGM_POLICY_FAILURE_NONE; // ignored for now

        result = ExecuteCommand(SetPolicy(hostAddress.getValue(), setPolicy, groupId.getValue(), dcgmOps));
    }
    else if (setPolicyArg.isSet())
    {
        dcgmPolicy_t setPol;
        setPol.version = dcgmPolicy_version;

        setPol.parms[0].tag = dcgmPolicyConditionParams_t::BOOL;
        if (eccdbe.isSet())
        {
            setPol.parms[0].val.boolean = true;
            buffer += DCGM_POLICY_COND_DBE;
        }
        setPol.parms[1].tag = dcgmPolicyConditionParams_t::BOOL;
        if (pciError.isSet())
        {
            setPol.parms[1].val.boolean = true;
            buffer += DCGM_POLICY_COND_PCI;
        }
        setPol.parms[2].tag = dcgmPolicyConditionParams_t::LLONG;
        if (maxpages.isSet())
        {
            setPol.parms[2].val.llval = maxpages.getValue();
            buffer += DCGM_POLICY_COND_MAX_PAGES_RETIRED;
        }
        setPol.parms[3].tag = dcgmPolicyConditionParams_t::LLONG;
        if (thermal.isSet())
        {
            setPol.parms[3].val.llval = thermal.getValue();
            buffer += DCGM_POLICY_COND_THERMAL;
        }
        setPol.parms[4].tag = dcgmPolicyConditionParams_t::LLONG;
        if (power.isSet())
        {
            setPol.parms[4].val.llval = power.getValue();
            buffer += DCGM_POLICY_COND_POWER;
        }
        setPol.parms[5].tag = dcgmPolicyConditionParams_t::BOOL;
        if (nvlinkError.isSet())
        {
            setPol.parms[5].val.boolean = true;
            buffer += DCGM_POLICY_COND_NVLINK;
        }
        setPol.parms[6].tag = dcgmPolicyConditionParams_t::BOOL;
        if (xidError.isSet())
        {
            setPol.parms[6].val.boolean = true;
            buffer += DCGM_POLICY_COND_XID;
        }

        setPol.condition = (dcgmPolicyCondition_t)buffer;

        setPol.mode       = DCGM_POLICY_MODE_MANUAL;    // ignored for now
        setPol.isolation  = DCGM_POLICY_ISOLATION_NONE; // ignored for now
        setPol.action     = (dcgmPolicyAction_t)(setPolicyArg.getValue().at(0) - '0');
        setPol.validation = (dcgmPolicyValidation_t)(setPolicyArg.getValue().at(2) - '0');
        setPol.response   = DCGM_POLICY_FAILURE_NONE; // ignored for now

        result = ExecuteCommand(SetPolicy(hostAddress.getValue(), setPol, groupId.getValue(), dcgmOps));
    }
    else if (regPolicy.isSet())
    {
        if (pciError.isSet())
        {
            buffer += DCGM_POLICY_COND_PCI;
        }
        if (eccdbe.isSet())
        {
            buffer += DCGM_POLICY_COND_DBE;
        }
        if (maxpages.isSet())
        {
            buffer += DCGM_POLICY_COND_MAX_PAGES_RETIRED;
        }
        if (thermal.isSet())
        {
            buffer += DCGM_POLICY_COND_THERMAL;
        }
        if (power.isSet())
        {
            buffer += DCGM_POLICY_COND_POWER;
        }
        if (nvlinkError.isSet())
        {
            buffer += DCGM_POLICY_COND_NVLINK;
        }
        if (xidError.isSet())
        {
            buffer += DCGM_POLICY_COND_XID;
        }
        result = ExecuteCommand(RegPolicy(hostAddress.getValue(), groupId.getValue(), buffer, dcgmOps));
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessGroupCommandLine(int argc,
                                                        char const *const *argv,
                                                        DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "group";
    DCGMOutput helpOutput;
    Group groupObj(dcgmOps);

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    // args are displayed in reverse order to this list
    TCLAP::SwitchArg listGroup("l", "list", "List the groups that currently exist for a host.", false);
    TCLAP::SwitchArg infoGroup("i", "info", "Display the information for the specified group ID.", false);
    TCLAP::SwitchArg defaultGroup("", "default", "Adds all available GPUs to the group being created.", false);
    TCLAP::SwitchArg defaultNvSwitchGroup(
        "", "defaultnvswitches", "Adds all available NvSwitches to the group being created.", false);
    TCLAP::ValueArg<int> groupId("g", "group", "The GPU group to query on the specified host.", false, 1, "groupId");
    TCLAP::ValueArg<std::string> createGroup(
        "c", "create", "Create a group on the remote host.", false, "generic", "groupName");
    TCLAP::ValueArg<int> deleteGroup("d", "delete", "Delete a group on the remote host.", false, 0, "groupId");
    TCLAP::ValueArg<std::string> addDevice(
        "a",
        "add",
        fmt::format(
            "Add device(s) to group. (csv gpuIds or entityIds similar to gpu:0, instance:1, compute_instance:2, nvswitch:994, cpu:3, core:4).{}",
            g_supportedEntitiesAndExamples),
        false,
        "",
        "entityId");
    TCLAP::ValueArg<std::string> removeDevice(
        "r",
        "remove",
        "Remove device(s) from group. (csv gpuIds, or entityIds like gpu:0,nvswitch:994). Please refer to add option's help for examples.",
        false,
        "",
        "entityId");
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", false);

    cmd.add(&infoGroup);
    cmd.add(&removeDevice);
    cmd.add(&addDevice);
    cmd.add(&defaultGroup);
    cmd.add(&defaultNvSwitchGroup);
    cmd.add(&json);

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&listGroup);
    xors.push_back(&groupId);
    xors.push_back(&deleteGroup);
    xors.push_back(&createGroup);
    cmd.xorAdd(xors);
    cmd.add(&hostAddress);

    helpOutput.addDescription(
        "group -- Used to create and maintain groups of GPUs. Groups of GPUs can then be uniformly controlled through other DCGMI subsystems.");
    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &listGroup);
    helpOutput.addToGroup("1", &json);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &createGroup);
    helpOutput.addToGroup("2", &defaultGroup);
    helpOutput.addToGroup("2", &defaultNvSwitchGroup);

    helpOutput.addToGroup("3", &hostAddress);
    helpOutput.addToGroup("3", &createGroup);
    helpOutput.addToGroup("3", &addDevice);

    helpOutput.addToGroup("4", &hostAddress);
    helpOutput.addToGroup("4", &deleteGroup);

    helpOutput.addToGroup("5", &hostAddress);
    helpOutput.addToGroup("5", &groupId);
    helpOutput.addToGroup("5", &infoGroup);
    helpOutput.addToGroup("5", &json);

    helpOutput.addToGroup("6", &hostAddress);
    helpOutput.addToGroup("6", &groupId);
    helpOutput.addToGroup("6", &addDevice);

    helpOutput.addToGroup("7", &hostAddress);
    helpOutput.addToGroup("7", &groupId);
    helpOutput.addToGroup("7", &removeDevice);

    cmd.parse(argc, argv);

    // Check for negative (invalid) inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(deleteGroup, "delete");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(groupId, "group");

    if (groupId.isSet() && !(infoGroup.isSet() || addDevice.isSet() || removeDevice.isSet()))
    {
        throw TCLAP::CmdLineParseException("No action has been specified for the group");
    }
    if (addDevice.isSet() && (deleteGroup.isSet() || infoGroup.isSet()))
    {
        throw TCLAP::CmdLineParseException("Add device(s) cannot be used with the delete group (--delete) "
                                           "or group info (--info) options");
    }
    if (removeDevice.isSet() && (deleteGroup.isSet() || infoGroup.isSet()))
    {
        throw TCLAP::CmdLineParseException("Remove device(s) cannot be used with the delete group (--delete) "
                                           "or group info (--info) options");
    }
    if (removeDevice.isSet() && addDevice.isSet())
    {
        throw TCLAP::CmdLineParseException("Both add and remove device are set. Please use one at a time");
    }

    if (createGroup.isSet()
        && (!createGroup.getValue().compare("--default") || !createGroup.getValue().compare("--defaultnvswitches")
            || !createGroup.getValue().compare("-a") || !createGroup.getValue().compare("--add")))
    {
        throw TCLAP::CmdLineParseException("No group name given", "create");
    }

    if (listGroup.isSet())
    {
        result = ExecuteCommand(GroupList(hostAddress.getValue(), json.getValue(), dcgmOps));
    }
    else if (createGroup.isSet())
    {
        dcgmGroupType_t groupType = DCGM_GROUP_EMPTY;
        groupObj.SetGroupName(createGroup.getValue());
        groupObj.SetGroupInfo(addDevice.getValue());

        if (defaultGroup.isSet() && defaultNvSwitchGroup.isSet())
        {
            throw TCLAP::CmdLineParseException("Both --default and --defaultnvswitches are set. "
                                               "Please use one at a time");
        }

        if (defaultGroup.isSet())
        {
            groupType = DCGM_GROUP_DEFAULT;
        }
        else if (defaultNvSwitchGroup.isSet())
        {
            groupType = DCGM_GROUP_DEFAULT_NVSWITCHES;
        }
        result = ExecuteCommand(GroupCreate(hostAddress.getValue(), groupObj, groupType, dcgmOps));
    }
    else if (deleteGroup.isSet())
    {
        groupObj.SetGroupId(deleteGroup.getValue());
        result = ExecuteCommand(GroupDestroy(hostAddress.getValue(), groupObj, dcgmOps));
    }
    else if (groupId.isSet())
    {
        groupObj.SetGroupId(groupId.getValue());

        if (infoGroup.isSet())
        {
            result = ExecuteCommand(GroupInfo(hostAddress.getValue(), groupObj, json.getValue(), dcgmOps));
        }
        else if (addDevice.isSet())
        {
            groupObj.SetGroupInfo(addDevice.getValue());
            result = ExecuteCommand(GroupAddTo(hostAddress.getValue(), groupObj, dcgmOps));
        }
        else if (removeDevice.isSet())
        {
            groupObj.SetGroupInfo(removeDevice.getValue());
            result = ExecuteCommand(GroupDeleteFrom(hostAddress.getValue(), groupObj, dcgmOps));
        }
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessFieldGroupCommandLine(int argc,
                                                             char const *const *argv,
                                                             DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "fieldgroup";
    DCGMOutput helpOutput;
    FieldGroup fieldGroupObj(dcgmOps);

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    // args are displayed in reverse order to this list
    TCLAP::SwitchArg listGroup("l", "list", "List the field groups that currently exist for a host.", false);
    TCLAP::SwitchArg infoGroup("i", "info", "Display the information for the specified field group ID.", false);
    TCLAP::ValueArg<int> fieldGroupId(
        "g", "fieldgroup", "The field group to query on the specified host.", false, -1, "fieldGroupId");
    TCLAP::ValueArg<std::string> fieldIds(
        "f",
        "fieldids",
        "Comma-separated list of the field ids to add to a field group when creating a new one.",
        false,
        "",
        "fieldIds");
    TCLAP::ValueArg<std::string> createFieldGroup(
        "c", "create", "Create a field group on the remote host.", false, "generic", "fieldGroupName");
    TCLAP::SwitchArg deleteFieldGroup("d", "delete", "Delete a field group on the remote host.", false);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", false);

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&listGroup);
    xors.push_back(&infoGroup);
    xors.push_back(&deleteFieldGroup);
    xors.push_back(&createFieldGroup);
    cmd.xorAdd(xors);
    cmd.add(&hostAddress);
    cmd.add(&fieldGroupId);
    cmd.add(&fieldIds);
    cmd.add(&json);

    helpOutput.addDescription("fieldgroup -- Used to create and maintain groups of field IDs. "
                              "Groups of field IDs can then be uniformly controlled through "
                              "other DCGMI subsystems.");
    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &listGroup);
    helpOutput.addToGroup("1", &json);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &createFieldGroup);
    helpOutput.addToGroup("2", &fieldIds);

    helpOutput.addToGroup("3", &hostAddress);
    helpOutput.addToGroup("3", &infoGroup);
    helpOutput.addToGroup("3", &fieldGroupId);
    helpOutput.addToGroup("3", &json);

    helpOutput.addToGroup("4", &hostAddress);
    helpOutput.addToGroup("4", &deleteFieldGroup);
    helpOutput.addToGroup("4", &fieldGroupId);

    cmd.parse(argc, argv);

    /* Populate arguments that are used by multiple commands */
    if (fieldGroupId.isSet())
    {
        fieldGroupObj.SetFieldGroupId(fieldGroupId.getValue());
    }
    if (fieldIds.isSet())
    {
        fieldGroupObj.SetFieldIdsString(fieldIds.getValue());
    }
    if (createFieldGroup.isSet())
    {
        fieldGroupObj.SetFieldGroupName(createFieldGroup.getValue());
    }


    /* Decide on which command to run and do argument validation */
    if (listGroup.isSet())
    {
        result = ExecuteCommand(FieldGroupListAll(hostAddress.getValue(), json.getValue(), dcgmOps));
    }
    else if (infoGroup.isSet())
    {
        if (!fieldGroupId.isSet())
        {
            throw TCLAP::CmdLineParseException("No fieldGroupId given (specify with --fieldgroup)", "info");
        }

        result = ExecuteCommand(FieldGroupInfo(hostAddress.getValue(), fieldGroupObj, json.getValue(), dcgmOps));
    }
    else if (createFieldGroup.isSet())
    {
        if (!fieldIds.isSet())
        {
            throw TCLAP::CmdLineParseException("No field IDs given (specify with --fieldids)", "create");
        }

        result = ExecuteCommand(FieldGroupCreate(hostAddress.getValue(), fieldGroupObj, dcgmOps));
    }
    else if (deleteFieldGroup.isSet())
    {
        if (!fieldGroupId.isSet())
        {
            throw TCLAP::CmdLineParseException("No fieldGroupId given (specify with --fieldgroup)", "delete");
        }

        result = ExecuteCommand(FieldGroupDestroy(hostAddress.getValue(), fieldGroupObj, dcgmOps));
    }
    else
    {
        throw TCLAP::CmdLineParseException("No command has been specified. Run dcgmi fieldgroup --help for "
                                           "supported options");
    }

    return result;
}

dcgmWorkloadPowerProfile_t CommandLineParser::HelperProcessWorkloadPowerProfileCommandLine(
    int workloadPowerProfileBit,
    char workloadPowerProfileAction,
    int groupId)
{
    dcgmWorkloadPowerProfile_t mWorkloadPowerProfile {};
    mWorkloadPowerProfile.version = dcgmWorkloadPowerProfile_version1;
    mWorkloadPowerProfile.groupId = groupId;
    int val                       = workloadPowerProfileBit; // -1 to clear
    if (val >= 0)
    {
        switch (workloadPowerProfileAction)
        {
            case 'a':
                mWorkloadPowerProfile.action = DCGM_WORKLOAD_PROFILE_ACTION_SET;
                break;
            case 'c':
                mWorkloadPowerProfile.action = DCGM_WORKLOAD_PROFILE_ACTION_CLEAR;
                break;
            case 'o':
                mWorkloadPowerProfile.action = DCGM_WORKLOAD_PROFILE_ACTION_SET_AND_OVERWRITE;
                break;
            default:
                throw TCLAP::CmdLineParseException("Invalid workload power profile action", "set");
        }
        unsigned int pIndex = val / DCGM_POWER_PROFILE_MASK_BITS_PER_ELEM;
        if (pIndex >= DCGM_POWER_PROFILE_ARRAY_SIZE)
        {
            throw TCLAP::CmdLineParseException("Invalid workload power profile index", "set");
        }
        mWorkloadPowerProfile.profileMask[pIndex] = (1 << (val % DCGM_POWER_PROFILE_MASK_BITS_PER_ELEM));
    }
    else
    {
        mWorkloadPowerProfile.action = DCGM_WORKLOAD_PROFILE_ACTION_CLEAR;
        memset(mWorkloadPowerProfile.profileMask, 0xFF, sizeof(mWorkloadPowerProfile.profileMask));
    }
    return mWorkloadPowerProfile;
}

dcgmReturn_t CommandLineParser::ProcessConfigCommandLine(int argc,
                                                         char const *const *argv,
                                                         DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "config";
    DCGMOutput helpOutput;
    Config configObj(dcgmOps);

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    TCLAP::ValueArg<int> groupId(
        "g", "group", "The GPU group to query on the specified host.", false, DCGM_GROUP_ALL_GPUS, "groupId", cmd);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");
    TCLAP::SwitchArg setConfig("", "set", "Set configuration.", false); // For Command-line to set
    TCLAP::ValueArg<bool> eccMode("e",
                                  "eccmode",
                                  "Configure Ecc mode. (1 to Enable, 0 to Disable)",
                                  false,
                                  0,
                                  "0/1"); // Option 1 for set command-line

    TCLAP::ValueArg<bool> syncBoost("s",
                                    "syncboost",
                                    "Configure Syncboost. (1 to Enable, 0 to Disable)",
                                    false,
                                    0,
                                    "0/1"); // Option 2 for set command-line

    TCLAP::ValueArg<std::string> appClocks(
        "a",
        "appclocks",
        "Configure Application Clocks. Must use memory,proc clocks (csv) format(MHz). ",
        false,
        "",
        "mem,proc"); // Option 2 for set command-line
    TCLAP::ValueArg<int> powerLimit("P", "powerlimit", "Configure Power Limit (Watts).", false, 0, "limit");

    TCLAP::ValueArg<int> computeMode("c",
                                     "compmode",
                                     "Configure Compute Mode. Can be any of the following:"
                                     "\n0 - Unrestricted \n1 - Prohibited\n2 - Exclusive Process",
                                     false,
                                     0,
                                     "mode");

    TCLAP::ValueArg<int> workloadPowerProfile("o",
                                              "workloadpowerprofile",
                                              "Configure Workload Power Profile. Index of device specific profile.",
                                              false,
                                              0,
                                              " index (-1 to clear)");

    TCLAP::ValueArg<char> workloadPowerProfileAction("w",
                                                     "workloadpowerprofileaction",
                                                     "Configure Workload Power Profile. Action to take on the profile. "
                                                     "a - add, c - clear, o - overwrite",
                                                     false,
                                                     'a',
                                                     "action");

    TCLAP::SwitchArg verbose("v", "verbose", "Display policy information per GPU.", cmd, false);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);

    TCLAP::SwitchArg getConfig("",
                               "get",
                               "Get configuration. Displays the Target and the Current Configuration."
                               "\n------"
                               "\n 1.Sync Boost - Current and Target Sync Boost State"
                               "\n 2.SM Application Clock - Current and Target SM application clock values"
                               "\n 3.Memory Application Clock - Current and Target Memory application clock values"
                               "\n 4.ECC Mode - Current and Target ECC Mode"
                               "\n 5 Power Limit - Current and Target power limits"
                               "\n 6.Compute Mode - Current and Target compute mode"
                               "\n 7.Workload Power Profile - Requested profile index",
                               false); // Different command-line
    // Add more options to get command-line

    TCLAP::SwitchArg enforceConfig("", "enforce", "Enforce configuration.", false); // Different command-line
    // Add more options to enforce command-line

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&setConfig);
    xors.push_back(&getConfig);
    xors.push_back(&enforceConfig);
    cmd.xorAdd(xors);

    cmd.add(&eccMode);
    cmd.add(&syncBoost);
    cmd.add(&appClocks);
    cmd.add(&powerLimit);
    cmd.add(&computeMode);
    cmd.add(&workloadPowerProfile);
    cmd.add(&workloadPowerProfileAction);
    cmd.add(&hostAddress);

    helpOutput.addDescription("config -- Used to configure settings for groups of GPUs.");
    helpOutput.addToGroup("set", &hostAddress);
    helpOutput.addToGroup("set", &groupId);
    helpOutput.addToGroup("set", &setConfig);
    helpOutput.addToGroup("set", &eccMode);
    helpOutput.addToGroup("set", &syncBoost);
    helpOutput.addToGroup("set", &appClocks);
    helpOutput.addToGroup("set", &powerLimit);
    helpOutput.addToGroup("set", &computeMode);
    helpOutput.addToGroup("set", &workloadPowerProfile);
    helpOutput.addToGroup("set", &workloadPowerProfileAction);

    helpOutput.addToGroup("get", &hostAddress);
    helpOutput.addToGroup("get", &groupId);
    helpOutput.addToGroup("get", &getConfig);
    helpOutput.addToGroup("get", &verbose);
    helpOutput.addToGroup("get", &json);

    helpOutput.addToGroup("enforce", &hostAddress);
    helpOutput.addToGroup("enforce", &groupId);
    helpOutput.addToGroup("enforce", &enforceConfig);


    cmd.parse(argc, argv);

    // Check for negative (invalid) inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(powerLimit, "powerlimit");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(groupId, "group");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(computeMode, "compmode");

    if (setConfig.isSet()
        && !(eccMode.isSet() || syncBoost.isSet() || appClocks.isSet() || powerLimit.isSet() || computeMode.isSet()
             || workloadPowerProfile.isSet()))
    {
        throw TCLAP::CmdLineParseException("No configuration options given", "set");
    }

    // Process Set Command
    if (setConfig.isSet())
    {
        dcgmConfig_t mDeviceConfig {};

        /* Set all the Params as unknown */
        mDeviceConfig.eccMode                         = DCGM_INT32_BLANK;
        mDeviceConfig.perfState.syncBoost             = DCGM_INT32_BLANK;
        mDeviceConfig.perfState.targetClocks.memClock = DCGM_INT64_BLANK;
        mDeviceConfig.perfState.targetClocks.smClock  = DCGM_INT64_BLANK;
        mDeviceConfig.powerLimit.val                  = DCGM_INT32_BLANK;
        mDeviceConfig.computeMode                     = DCGM_INT32_BLANK;
        mDeviceConfig.gpuId                           = DCGM_INT32_BLANK;
        for (unsigned int i = 0; i < DCGM_POWER_PROFILE_ARRAY_SIZE; i++)
        {
            mDeviceConfig.workloadPowerProfiles[i] = DCGM_INT32_BLANK;
        }

        if (eccMode.isSet())
        {
            mDeviceConfig.eccMode = eccMode.getValue();
        }

        if (syncBoost.isSet())
        {
            mDeviceConfig.perfState.syncBoost = syncBoost.getValue();
        }

        if (appClocks.isSet())
        {
            string clocks = appClocks.getValue();
            unsigned int memClk, smClk;
            char tmp;

            if (sscanf(clocks.c_str(), "%u,%u%c", &memClk, &smClk, &tmp) != 2)
            {
                throw TCLAP::CmdLineParseException("Failed to parse application clocks");
            }

            mDeviceConfig.perfState.targetClocks.memClock = static_cast<long long>(memClk) * 1000000;
            mDeviceConfig.perfState.targetClocks.smClock  = static_cast<long long>(smClk) * 1000000;
        }

        if (powerLimit.isSet())
        {
            mDeviceConfig.powerLimit.type = DCGM_CONFIG_POWER_CAP_INDIVIDUAL;
            mDeviceConfig.powerLimit.val  = powerLimit.getValue();
        }

        if (computeMode.isSet())
        {
            unsigned int val          = computeMode.getValue();
            mDeviceConfig.computeMode = val;
        }

        if (workloadPowerProfile.isSet())
        {
            dcgmWorkloadPowerProfile_t mWorkloadPowerProfile = HelperProcessWorkloadPowerProfileCommandLine(
                workloadPowerProfile.getValue(), workloadPowerProfileAction.getValue(), groupId.getValue());
            configObj.SetWorkloadPowerProfileArg(&mWorkloadPowerProfile);
            result = ExecuteCommand(SetConfigWorkloadPowerProfile(hostAddress.getValue(), configObj, dcgmOps));
            if (result != DCGM_ST_OK)
            {
                return result;
            }
        }

        configObj.SetArgs(groupId.getValue(), &mDeviceConfig);

        result = ExecuteCommand(SetConfig(hostAddress.getValue(), configObj, dcgmOps));
    }
    else if (getConfig.isSet())
    {
        if (eccMode.isSet() || (appClocks.isSet()) || (powerLimit.isSet()) || (computeMode.isSet()))
        {
            throw TCLAP::CmdLineParseException("Additional parameters specified at command line", "get");
        }

        configObj.SetArgs(groupId.getValue(), 0);
        result = ExecuteCommand(GetConfig(hostAddress.getValue(), configObj, verbose.isSet(), json.isSet(), dcgmOps));
    }
    else if (enforceConfig.isSet())
    {
        if (eccMode.isSet() || (appClocks.isSet()) || (powerLimit.isSet()) || (computeMode.isSet()))
        {
            throw TCLAP::CmdLineParseException("Additional parameters specified at command line", "enforce");
        }

        configObj.SetArgs(groupId.getValue(), 0); // Set the required Args (groupId in this case)
        result = ExecuteCommand(EnforceConfig { hostAddress.getValue(), configObj, dcgmOps });
    }

    return result;
}

// Helper for checking duplicate flags given to the set watches argument for processHealthCommandLine
void CheckDuplicateFlagsForSetWatches(unsigned int i, const std::string &setWatches)
{
    for (unsigned int j = i + 1; j < setWatches.length(); j++)
    {
        if (setWatches.at(i) == setWatches.at(j))
        {
            throw TCLAP::CmdLineParseException("Duplicate flags detected", "set");
        }
    }
}

unsigned int CommandLineParser::CheckGroupIdArgument(const std::string &groupIdStr)
{
    static const char *groupErr = "The only allowed non-digit strings are g (gpus), s (switches), i (instances),"
                                  " c (compute instances), or a (all entities)";
    if (std::isdigit(groupIdStr[0]) == false)
    {
        if (groupIdStr == "g")
        {
            return DCGM_GROUP_ALL_GPUS;
        }
        if (groupIdStr == "s")
        {
            return DCGM_GROUP_ALL_NVSWITCHES;
        }
        if (groupIdStr == "i")
        {
            return DCGM_GROUP_ALL_INSTANCES;
        }
        if (groupIdStr == "c")
        {
            return DCGM_GROUP_ALL_COMPUTE_INSTANCES;
        }
        if (groupIdStr == "a")
        {
            return DCGM_GROUP_ALL_ENTITIES;
        }
        throw TCLAP::CmdLineParseException(groupErr);
    }

    long const groupId = std::strtol(groupIdStr.c_str(), nullptr, 10);
    if (groupId < 0)
    {
        throw TCLAP::CmdLineParseException("The value for the group ID cannot be negative.");
    }

    return groupId;
}

dcgmReturn_t CommandLineParser::ProcessHealthCommandLine(int argc,
                                                         char const *const *argv,
                                                         DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "health";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    TCLAP::ValueArg<std::string> groupIdArg(
        "g", "group", "The GPU group to query on the specified host.", false, "g", "groupId", cmd);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");
    TCLAP::SwitchArg clearWatches("", "clear", "Disable all watches being monitored.", false);
    TCLAP::SwitchArg getWatches("f", "fetch", "Fetch the current watch status.", false);
    TCLAP::SwitchArg checkWatches(
        "c",
        "check",
        "Check to see if any errors or warnings have occurred in the currently monitored watches.",
        false);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);
    TCLAP::ValueArg<std::string> setWatches("s",
                                            "set",
                                            "Set the watches to be monitored. [default = pm]\n a - all watches"
                                            "\n d - driver watches"
                                            "\n e - IMEX daemon/domain watches"
                                            "\n i - infoROM watches"
                                            "\n m - memory watches (*)"
                                            "\n n - NVLink watches (*)"
                                            "\n p - PCIe watches (*)"
                                            "\n t - thermal and power watches (*)"
                                            "\n x - ConnectX watches (*)"
                                            "\n (*) watch requires 60 sec before first query",
                                            false,
                                            "pm",
                                            "flags");
    // \n p - MCU and PCU watches \n d - driver watches
    TCLAP::ValueArg<double> maxKeepAge(
        "m", "max-keep-age", "How long DCGM should cache the samples in seconds.", false, 600.0, "seconds", cmd);
    TCLAP::ValueArg<double> updateInterval("u",
                                           "update-interval",
                                           "How often DCGM should retrieve health from the driver in seconds.",
                                           false,
                                           30.0,
                                           "seconds",
                                           cmd);

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&getWatches);
    xors.push_back(&setWatches);
    xors.push_back(&clearWatches);
    xors.push_back(&checkWatches);
    cmd.xorAdd(xors);
    cmd.add(&hostAddress);

    helpOutput.addDescription(
        "health --  Used to manage the health watches of a group. The health of the GPUs in a group can then be monitored during a process.");
    helpOutput.addToGroup("get", &hostAddress);
    helpOutput.addToGroup("get", &groupIdArg);
    helpOutput.addToGroup("get", &getWatches);
    helpOutput.addToGroup("get", &json);

    helpOutput.addToGroup("set", &hostAddress);
    helpOutput.addToGroup("set", &groupIdArg);
    helpOutput.addToGroup("set", &setWatches);
    helpOutput.addToGroup("set", &json);
    helpOutput.addToGroup("set", &maxKeepAge);
    helpOutput.addToGroup("set", &updateInterval);

    helpOutput.addToGroup("check", &hostAddress);
    helpOutput.addToGroup("check", &groupIdArg);
    helpOutput.addToGroup("check", &checkWatches);
    helpOutput.addToGroup("check", &json);

    cmd.parse(argc, argv);

    // Check for (invalid) inputs
    unsigned int groupId = CheckGroupIdArgument(groupIdArg.getValue());

    // Process Get Command
    if (getWatches.isSet())
    {
        result = ExecuteCommand(GetHealth(hostAddress.getValue(), groupId, json.getValue(), dcgmOps));
    }
    else if (clearWatches.isSet())
    {
        result = ExecuteCommand(
            SetHealth(hostAddress.getValue(), groupId, 0, updateInterval.getValue(), maxKeepAge.getValue(), dcgmOps));
    }
    else if (setWatches.isSet())
    {
        int bitwiseWatches = 0;

        // Some watches are commented out until supported
        for (unsigned int i = 0; i < setWatches.getValue().length(); i++)
        {
            switch (setWatches.getValue().at(i))
            {
                case 'p':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_PCIE;
                    // bitwiseWatches|= DCGM_HEALTH_WATCH_NVLINK;

                    // Check for duplicates
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                case 'm':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_MEM;
                    // bitwiseWatches|= DCGM_HEALTH_WATCH_SM;

                    // Check for duplicates
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                case 'i':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_INFOROM;

                    // Check for duplicates
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                    /*
                case 'u':
                        //bitwiseWatches|= DCGM_HEALTH_WATCH_MCU;
                        //bitwiseWatches|= DCGM_HEALTH_WATCH_PMU;
                     */
                case 'd':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_DRIVER;
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                case 'e':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_IMEX;
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                case 't':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_THERMAL;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_POWER;

                    // Check for duplicates
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                case 'n':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_NVLINK;

                    // Check for duplicates
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                case 'x':
                    bitwiseWatches |= DCGM_HEALTH_WATCH_CONNECTX;

                    // Check for duplicates
                    CheckDuplicateFlagsForSetWatches(i, setWatches.getValue());
                    break;
                case 'a':
                    // bitwiseWatches = DCGM_HEALTH_WATCH_ALL;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_PCIE;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_MEM;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_INFOROM;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_THERMAL;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_POWER;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_NVLINK;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_NVSWITCH_NONFATAL;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_NVSWITCH_FATAL;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_DRIVER;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_CONNECTX;
                    bitwiseWatches |= DCGM_HEALTH_WATCH_IMEX;

                    if (setWatches.getValue().length() > 1)
                    {
                        throw TCLAP::CmdLineParseException("Invalid flags detected", "set");
                    }

                    break;

                default:
                    throw TCLAP::CmdLineParseException("Invalid flags detected", "set");
            }
        }

        if (bitwiseWatches == 0)
        {
            throw TCLAP::CmdLineParseException("No flags detected", "set");
        }

        result = ExecuteCommand(SetHealth(hostAddress.getValue(),
                                          groupId,
                                          bitwiseWatches,
                                          updateInterval.getValue(),
                                          maxKeepAge.getValue(),
                                          dcgmOps));
    }
    else if (checkWatches.isSet())
    {
        result = ExecuteCommand(CheckHealth(hostAddress.getValue(), groupId, json.getValue(), dcgmOps));
    }

    return result;
}

void CommandLineParser::ValidateClocksEventMask(const std::string &clocksEventMask)
{
    std::stringstream buf;

    if (clocksEventMask.size() > DCGM_CLOCKS_EVENT_MASK_LEN - 1)
    {
        throw TCLAP::CmdLineParseException("clocksevent-mask has to be under 50 characters");
    }

    int isdigitRet = std::isdigit(clocksEventMask[0]);

    for (size_t i = 1; i < clocksEventMask.size(); i++)
    {
        if (std::isdigit(clocksEventMask[i]) != isdigitRet)
        {
            buf << "clocksevent-mask cannot mix numbers and letters, but we detected a mix of letters and numbers '"
                << clocksEventMask << "'.";
            throw TCLAP::CmdLineParseException(buf.str());
        }
    }

    if (isdigitRet)
    {
        // Check for valid numeric input
        uint64_t mask = std::strtoull(clocksEventMask.c_str(), NULL, 10);

        // Make sure the mask sets only valid bits
        mask &= ~DCGM_CLOCKS_EVENT_REASON_HW_SLOWDOWN;
        mask &= ~DCGM_CLOCKS_EVENT_REASON_SW_THERMAL;
        mask &= ~DCGM_CLOCKS_EVENT_REASON_HW_THERMAL;
        mask &= ~DCGM_CLOCKS_EVENT_REASON_HW_POWER_BRAKE;

        if (mask != 0)
        {
            buf << "Detected invalid bits set in the clocksevent-mask. Valid values for clocksevent-mask are 0, 8, 32, "
                << "64 and 128, and their additive permutations.";
            throw TCLAP::CmdLineParseException(buf.str());
        }
    }
    else
    {
        // Check for valid string input
        std::vector<std::string> reasons;
        dcgmTokenizeString(clocksEventMask, ",", reasons);
        for (size_t i = 0; i < reasons.size(); i++)
        {
            std::string tmp(reasons[i]);
            std::transform(tmp.begin(), tmp.end(), tmp.begin(), ::tolower);
            if ((tmp != HW_SLOWDOWN) && (tmp != SW_THERMAL) && (tmp != HW_THERMAL) && (tmp != HW_POWER_BRAKE))
            {
                buf << "Found '" << reasons[i] << "' in clocksevent-mask. Valid clocks event reasons are limited to "
                    << HW_SLOWDOWN << ", " << SW_THERMAL << ", " << HW_THERMAL << ", and " << HW_POWER_BRAKE << ".";
                throw TCLAP::CmdLineParseException(buf.str());
            }
        }
    }
}

void CommandLineParser::ValidateParameters(const std::string &parameters)
{
    std::vector<std::string> tokens;
    dcgmTokenizeString(parameters, ";", tokens);

    for (auto const &t : tokens)
    {
        if (t.size() >= DCGM_MAX_TEST_PARMS_LEN_V2)
        {
            throw TCLAP::CmdLineParseException(fmt::format("parameter [{}] is too long", t));
        }
    }
}

std::string CommandLineParser::ConcatenateParameters(std::vector<std::string> const &parameters)
{
    return ConcatenateParameters(parameters, std::span<std::string_view const> {});
}

std::string CommandLineParser::ConcatenateParameters(std::vector<std::string> const &parameters,
                                                     std::span<std::string_view const> parametersAllowingAbsentValues)
{
    std::unordered_map<std::string, std::function<void(std::string &, std::string const &)>> const
        multiDefinitionsHandlers {
            { "passthrough_args",
              [](std::string &parameter, std::string const &newParameter) {
                  // eud plugin uses space as passthrough_args's delimiter
                  parameter += " " + newParameter;
              } },
        };
    // Utilize map with sorting to ensure consistent output and enable reliable testing.
    std::map<std::string, std::optional<std::string>> parsedParameter;

    for (auto const &parameter : parameters)
    {
        // valid forms:
        //  * cpu_eud.passthrough_args=arg1;eud.passthrough_args=arg2
        //  * genericMode=true
        //  * mnnvbandwidth.skipVerification (when explicitly allowed)
        std::vector<std::string> tokens;
        dcgmTokenizeString(parameter, ";", tokens);

        for (auto const &t : tokens)
        {
            auto const idx      = t.find('=');
            bool const hasValue = idx != std::string::npos;
            std::string key     = hasValue ? t.substr(0, idx) : t;
            if (!hasValue
                && std::find(parametersAllowingAbsentValues.begin(), parametersAllowingAbsentValues.end(), key)
                       == parametersAllowingAbsentValues.end())
            {
                throw TCLAP::CmdLineParseException(fmt::format("incorrect parameter format: {}", t));
            }
            auto dotIdx = key.find('.');
            std::string argName;
            if (dotIdx == std::string::npos)
            {
                // Allow parameters with no test name to support global parameters
                argName = key;
            }
            else
            {
                argName = key.substr(dotIdx + 1);
            }

            std::optional<std::string> value;
            if (hasValue)
            {
                value.emplace(t.substr(idx + 1));
            }

            auto [parameterIt, inserted] = parsedParameter.try_emplace(key, std::move(value));
            if (inserted)
            {
                continue;
            }

            auto handler = multiDefinitionsHandlers.find(argName);
            if (handler == multiDefinitionsHandlers.end())
            {
                throw TCLAP::CmdLineParseException(fmt::format("multiple definitions of {} parameter", key));
            }
            if (!parameterIt->second.has_value() || !value.has_value())
            {
                throw TCLAP::CmdLineParseException(fmt::format("incorrect parameter format: {}", t));
            }
            handler->second(*parameterIt->second, *value);
        }
    }

    std::string ret;
    for (auto const &[key, value] : parsedParameter)
    {
        if (!ret.empty())
        {
            ret += ";";
        }
        ret += key;
        if (value.has_value())
        {
            ret += fmt::format("={}", *value);
        }
    }

    return ret;
}

// Helper function to expand range notation (e.g. "0-2" to "0,1,2")
std::string CommandLineParser::ExpandRange(std::string const &range)
{
    std::vector<unsigned int> indices;
    dcgmReturn_t result = DcgmNs::ParseRangeString(range, indices, DCGM_MAX_NUM_DEVICES);

    if (result == DCGM_ST_MAX_LIMIT)
    {
        throw TCLAP::CmdLineParseException(
            fmt::format("range {} exceeds maximum of {} devices", range, DCGM_MAX_NUM_DEVICES));
    }
    if (result != DCGM_ST_OK)
    {
        throw TCLAP::CmdLineParseException(fmt::format("invalid range format: {}", range));
    }

    return fmt::format("{}", fmt::join(indices, ","));
}

// Helper to validate and normalize Unix socket path
void CommandLineParser::NormalizeUnixSocketPath(std::string &hostname, std::string_view host)
{
    // Split the string at the first colon to get the base hostname
    size_t firstColonPos = hostname.find(':');
    if (firstColonPos == 0 || firstColonPos == std::string::npos)
    {
        throw TCLAP::CmdLineParseException(
            fmt::format("Invalid format in: {}. Expected format: hostname:unix:/path/to/socket", host));
    }

    std::string_view prefix(hostname.data() + firstColonPos + 1);

    // Check if the prefix starts with "unix://"
    if (!prefix.starts_with(DCGM_UNIX_SOCKET_PREFIX))
    {
        throw TCLAP::CmdLineParseException(
            fmt::format("Invalid Unix socket path in: {}. Expected format after hostname: unix://path", host));
    }

    // Validate remote socket path
    std::string_view socketPath = prefix.substr(strlen(DCGM_UNIX_SOCKET_PREFIX)); // Skip "unix://"

    // If the socket path is empty or doesn't start with '/', use the default socket path
    if (socketPath.empty())
    {
        hostname = fmt::format("{}{}", hostname, DCGM_DEFAULT_SOCKET_PATH);
    }
    else
    {
        // Check for additional colons in the socket path
        if (socketPath.find(':') != std::string_view::npos)
        {
            throw TCLAP::CmdLineParseException(
                fmt::format("Invalid remote socket path in: {}. Unexpected colon found in path.", host));
        }

        if (!socketPath.starts_with('/'))
        {
            throw TCLAP::CmdLineParseException(
                fmt::format("Invalid remote socket path in: {}. Socket path should start with '/'.", host));
        }
    }
}

// Helper to validate and normalize IP
void CommandLineParser::NormalizeIpAddress(std::string &hostname, std::string_view host)
{
    // Extract the hostname part without port for duplicate checking
    std::vector<std::string> hostnameParts = dcgmTokenizeString(hostname, ":");
    if (hostnameParts.empty())
    {
        throw TCLAP::CmdLineParseException(fmt::format("invalid hostname in: {}. hostname cannot be empty.", host));
    }

    if (hostnameParts.size() > 2)
    {
        throw TCLAP::CmdLineParseException(fmt::format(
            "invalid hostname format (too many colons) in: {}. expected format: hostname:port=gpu0,gpu1,gpu2", host));
    }
    else if (hostnameParts.size() == 2)
    {
        // hostname[0] = hostname, hostname[1] = portnumber
        if (hostnameParts[1].empty())
        {
            throw TCLAP::CmdLineParseException(
                fmt::format("empty port in: {}. expected format: hostname:port=gpu0,gpu1,gpu2", host));
        }

        // Validate all chars of port are digits
        if (!std::all_of(hostnameParts[1].begin(), hostnameParts[1].end(), ::isdigit))
        {
            throw TCLAP::CmdLineParseException(fmt::format("invalid port (non-numeric) in: {}", host));
        }

        // Validate if port in range
        try
        {
            unsigned long portNum = std::stoul(hostnameParts[1]);
            if (portNum > 65535)
            {
                throw TCLAP::CmdLineParseException(
                    fmt::format("port number out of range (must be 0-65535) in: {}", host));
            }
        }
        catch (std::out_of_range const &e)
        {
            throw TCLAP::CmdLineParseException(fmt::format("port number out of range in: {}", host));
        }
    }
    else
    {
        // If no port is specified, append the default port
        hostname += ":" + std::to_string(DCGM_HE_PORT_NUMBER);
    }
}

std::vector<std::string> CommandLineParser::ReadHostFile(std::string const &path)
{
    std::ifstream file(path);
    if (!file.is_open())
    {
        throw TCLAP::CmdLineParseException(fmt::format("Cannot open hostfile: {}", path), "hostfile");
    }

    std::string combinedHosts;
    std::string line;
    while (std::getline(file, line))
    {
        // Trim leading whitespace (including \r from Windows line endings)
        auto start = line.find_first_not_of(" \t\r");
        if (start == std::string::npos)
        {
            continue; // blank line
        }
        line = line.substr(start);

        // Skip comment lines
        if (line[0] == '#')
        {
            continue;
        }

        // Trim trailing whitespace
        auto end = line.find_last_not_of(" \t\r\n");
        if (end == std::string::npos)
        {
            continue; // line contains only whitespace characters
        }
        else
        {
            line = line.substr(0, end + 1);
        }

        if (!combinedHosts.empty())
        {
            combinedHosts += ';';
        }
        combinedHosts += line;
    }

    if (combinedHosts.empty())
    {
        throw TCLAP::CmdLineParseException("Hostfile is empty or contains only comments/blank lines", "hostfile");
    }

    return GetHostListVector(combinedHosts);
}

std::vector<std::string> CommandLineParser::GetHostListVector(std::string_view hostList)
{
    if (hostList.empty())
    {
        return {};
    }

    // Use map to ensure consistent ordering for testing
    std::map<std::string, std::string> parsedHosts;

    // Store formatted hosts
    std::vector<std::string> formattedHosts;

    // Split multiple host specifications (separated by semicolons)
    std::vector<std::string> hosts;
    dcgmTokenizeString(std::string(hostList), ";", hosts);

    // Check if the number of hosts exceeds the maximum allowed
    if (hosts.size() > DCGM_MNDIAG_MAX_NUM_HOSTS)
    {
        throw TCLAP::CmdLineParseException(fmt::format(
            "The number of hosts {} exceeds the maximum allowed {}", hosts.size(), DCGM_MNDIAG_MAX_NUM_HOSTS));
    }

    for (auto const &host : hosts)
    {
        std::string hostname;
        std::string gpuList;

        // ----------------------------------------
        // Process hostname and GPU list
        // Find the '=' separator between hostname and GPU list
        auto idx = host.find('=');
        if (idx == std::string::npos)
        {
            // If no '=' is found, treat the entire string as hostname
            // and use "*" to indicate all GPUs
            hostname = host;
            gpuList  = "*";
        }
        else
        {
            hostname = host.substr(0, idx);
            gpuList  = host.substr(idx + 1);

            // Explicitly check for empty GPU list when '=' is present
            if (gpuList.empty())
            {
                throw TCLAP::CmdLineParseException(fmt::format("empty GPU list in: {}", host));
            }
        }

        if (hostname.empty())
        {
            throw TCLAP::CmdLineParseException(fmt::format("invalid hostname in: {}. Hostname cannot be empty.", host));
        }

        // ----------------------------------------
        // Process GPU list if it's not "*"
        if (gpuList != "*")
        {
            // Expand any ranges in the GPU list
            std::vector<std::string> gpuRanges;
            dcgmTokenizeString(gpuList, ",", gpuRanges);

            std::string expandedGpuList;
            for (auto const &range : gpuRanges)
            {
                if (!expandedGpuList.empty())
                {
                    expandedGpuList += ",";
                }
                expandedGpuList += ExpandRange(range);
            }
            gpuList = std::move(expandedGpuList);

            // Remove redundant GPUs and automatically sort them
            std::set<unsigned int> uniqueNums;
            for (auto const &gpu : dcgmTokenizeString(gpuList, ","))
            {
                uniqueNums.insert(std::stoul(gpu));
            }

            // Rebuild gpuList in sorted order without duplicates
            gpuList = fmt::format("{}", fmt::join(uniqueNums, ","));

            // Get total number of GPUs and validate if its greater than max
            if (uniqueNums.size() > DCGM_MAX_NUM_DEVICES)
            {
                throw TCLAP::CmdLineParseException(
                    fmt::format("GPU list too large in: {}. It should be less than DCGM_MAX_NUM_DEVICES ({}).",
                                host,
                                DCGM_MAX_NUM_DEVICES));
            }
        }

        // ----------------------------------------
        // Process host and port/unix path
        // Check if this is a Unix socket path specification or an IP address
        if (hostname.find(DCGM_UNIX_SOCKET_PREFIX) != std::string::npos)
        {
            // Handle Unix socket path validation
            NormalizeUnixSocketPath(hostname, host);
        }
        else
        {
            // Handle IP address validation
            NormalizeIpAddress(hostname, host);
        }

        // Check for duplicate host+port/unix path combination
        if (parsedHosts.find(hostname) != parsedHosts.end())
        {
            throw TCLAP::CmdLineParseException(fmt::format("duplicate host specification for: {}", hostname));
        }

        parsedHosts[hostname] = gpuList;


        // Build the vector of formatted host strings
        std::string formattedHost = fmt::format("{}={}", hostname, gpuList);

        // Check range length
        if (formattedHost.length() > DCGM_MAX_STR_LENGTH)
        {
            throw TCLAP::CmdLineParseException(
                fmt::format("host name and gpulist range together - {} is too long", formattedHost));
        }

        formattedHosts.push_back(std::move(formattedHost));
    }

    return formattedHosts;
}

void CommandLineParser::CheckTestDurationAndTimeout(const std::string &parameters, unsigned int timeoutSeconds)
{
    unsigned int totalTestDuration = 0;
    std::vector<std::string> tokens;
    dcgmTokenizeString(parameters, ";", tokens);
    static const std::string testDuration = "test_duration=";
    for (const auto &t : tokens)
    {
        size_t pos = t.find(testDuration);
        if (pos != std::string::npos)
        {
            totalTestDuration += std::stoul(t.substr(pos + testDuration.size()));
        }
    }

    if (totalTestDuration >= timeoutSeconds)
    {
        throw TCLAP::CmdLineParseException(fmt::format(
            "The total test duration {} is too high for the timeout {}", totalTestDuration, timeoutSeconds));
    }
}

void CommandLineParser::ProcessAndValidateMnDiagParams(int argc,
                                                       char const *const *argv,
                                                       dcgmRunMnDiag_v2 &drmnd,
                                                       std::string &hostEngineAddressValue,
                                                       bool &hostAddressWasOverridden,
                                                       bool &jsonOutput)
{
    std::string myName = "mndiag";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    // ------------------------------------------------------------
    // Host specification (one of --hostList or --hostfile is required)

    // Hostlist to run diagnostic on (test nodes)
    TCLAP::ValueArg<std::string> hostAddressListArg("",
                                                    "hostList",
                                                    "\nSemi-colon separated list of hosts/test nodes."
                                                    "\nExamples:"
                                                    "\n  host1;host2 (all GPUs on both hosts)"
                                                    "\n  host1:42000;host2 (specify port, default port used is 5555)"
                                                    "\n  host1:unix:///path/to/socket (specify Unix socket path)"
                                                    "\nMutually exclusive with --hostfile.",
                                                    false,
                                                    "", // default value
                                                    "host1:42000;host2:unix:///path/to/socket",
                                                    cmd);

    // Hostfile: file containing host entries, one per line (same format as --hostList entries)
    TCLAP::ValueArg<std::string> hostFileArg("",
                                             "hostfile",
                                             "\nPath to a file containing host entries, one per line."
                                             "\nEach line uses the same format as --hostList entries."
                                             "\nBlank lines and lines starting with '#' are ignored."
                                             "\nMutually exclusive with --hostList.",
                                             false,
                                             "",
                                             "filepath",
                                             cmd);


    // Optional
    // Head node host
    TCLAP::ValueArg<std::string> hostEngineAddress(
        "",
        "hostEngineAddress",
        "\nConnects to specified IP or fully-qualified domain name for head node host engine. This is the primary node for diagnostics.",
        false,
        GetDefaultHost(),
        " IP/FQDN",
        cmd);

    // Test to run
    TCLAP::ValueArg<std::string> startMnDiag("r",
                                             "run",
                                             "Run multi-node diagnostic test(s)\n"
                                             "Available tests:\n"
                                             "  mnubergemm - Multi-node UBERGEMM test\n"
                                             "  nvloom     - Multi-node NVLink fabric test\n"
                                             "  mnnvbandwidth - Multi-node NVBandwidth test\n"
                                             "[default: mnubergemm]",
                                             false,
                                             "mnubergemm",
                                             "testname",
                                             cmd);

    // Parameters Arg
    TCLAP::MultiArg<std::string> parametersArg(
        "p",
        "parameters",
        "Test parameters to set for this run. Most use test_name.parameter_name=parameter_value.\n"
        "The following mnnvbandwidth flags take no value: mnnvbandwidth.skipVerification, "
        "mnnvbandwidth.disableAffinity, mnnvbandwidth.useHugePages, and mnnvbandwidth.useMean.",
        false,
        "test_name.parameter_name=parameter_value or listed bare flag",
        cmd);

    // JSON output flag
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);

    // ------------------------------------------------------------
    // Help output
    helpOutput.addDescription("mndiag -- Used to run multi-node diagnostics across a cluster of nodes.");
    helpOutput.addToGroup("1", &startMnDiag);
    helpOutput.addToGroup("1", &hostAddressListArg);
    helpOutput.addToGroup("1", &hostFileArg);
    helpOutput.addToGroup("1", &parametersArg);
    helpOutput.addToGroup("1", &json);
    helpOutput.addToGroup("1", &hostEngineAddress);

    // Parse cmd line args
    cmd.parse(argc, argv);

    // ------------------------------------------------------------
    // Validate and process args
    std::string runValue = startMnDiag.getValue();
    std::transform(runValue.begin(), runValue.end(), runValue.begin(), ::tolower);
    if (runValue != "mnubergemm" && runValue != "nvloom" && runValue != "mnnvbandwidth")
    {
        throw TCLAP::CmdLineParseException(
            "Invalid test name. Supported tests are 'mnubergemm', 'nvloom' and 'mnnvbandwidth'", "run");
    }

    // Validate mutual exclusivity of --hostList and --hostfile
    if (hostAddressListArg.isSet() && hostFileArg.isSet())
    {
        throw TCLAP::CmdLineParseException("--hostList and --hostfile are mutually exclusive");
    }
    if (!hostAddressListArg.isSet() && !hostFileArg.isSet())
    {
        throw TCLAP::CmdLineParseException("Either --hostList or --hostfile must be specified");
    }

    // Hostlist
    std::vector<std::string> hostListVector;
    if (hostAddressListArg.isSet())
    {
        std::string hostList = hostAddressListArg.getValue();

        if (hostList.empty())
        {
            throw TCLAP::CmdLineParseException("Host list cannot be empty");
        }

        hostListVector = GetHostListVector(hostList);
    }
    else if (hostFileArg.isSet())
    {
        std::string hostFilePath = hostFileArg.getValue();

        if (hostFilePath.empty())
        {
            throw TCLAP::CmdLineParseException("Hostfile path cannot be empty", "hostfile");
        }

        hostListVector = ReadHostFile(hostFilePath);
    }

    // Parameters
    std::string concatenatedParams;
    if (parametersArg.isSet())
    {
        std::vector<std::string> paramList = parametersArg.getValue();

        concatenatedParams = ConcatenateParameters(paramList, c_mnDiagBareParameters);

        if (dcgmTokenizeString(concatenatedParams, ";").size() > DCGM_MAX_TEST_PARMS)
        {
            throw TCLAP::CmdLineParseException(fmt::format("number of parameters {} exceeds the maximum allowed {}",
                                                           dcgmTokenizeString(concatenatedParams, ";").size(),
                                                           DCGM_MAX_TEST_PARMS));
        }
    }
    ValidateParameters(concatenatedParams);
    ValidateMnDiagParameterPrefixes(concatenatedParams, runValue);

    // Check for invalid head node address
    if (hostEngineAddress.isSet() && hostEngineAddress.getValue().empty())
    {
        throw TCLAP::CmdLineParseException("Head node address cannot be empty", "host");
    }

    // Set variables
    hostAddressWasOverridden = hostEngineAddress.isSet();
    hostEngineAddressValue   = hostEngineAddress.getValue();
    jsonOutput               = json.getValue();

    // Initialize with default
    drmnd.version = dcgmRunMnDiag_version2;

    PopulateRunMnDiag(drmnd, hostListVector, concatenatedParams, runValue);
}

dcgmReturn_t CommandLineParser::ProcessMnDiagCommandLine(int argc,
                                                         char const *const *argv,
                                                         DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    auto drmnd = std::make_unique<dcgmRunMnDiag_v2>();
    std::string hostEngineAddressValue;
    bool hostAddressWasOverridden;
    bool jsonOutput;

    ProcessAndValidateMnDiagParams(argc, argv, *drmnd, hostEngineAddressValue, hostAddressWasOverridden, jsonOutput);

    return ExecuteCommand(StartMnDiag(hostEngineAddressValue, *drmnd, jsonOutput, dcgmOps));
}

dcgmReturn_t CommandLineParser::ProcessDiagCommandLine(int argc, char const *const *argv, DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    static constexpr char retiredStatsPathMessage[]
        = "--statspath is no longer supported; use --stats-prefix with a filename prefix only";

    class DiagOutput : public DCGMOutput
    {
    public:
        explicit DiagOutput(TCLAP::Arg const &retiredStatsPath)
            : m_retiredStatsPath(retiredStatsPath)
        {}

        void failure(TCLAP::CmdLineInterface &cmd, TCLAP::ArgException &error) override
        {
            std::string const argId = error.argId();
            if (argId == "Argument: (--debugLogFile)" || argId.starts_with("Argument: --debugLogFile="))
            {
                throw TCLAP::CmdLineParseException(
                    "--debugLogFile is no longer supported; use --log-filename with a filename only");
            }
            if (m_retiredStatsPath.isSet() || argId == "Argument: (--statspath)"
                || argId.starts_with("Argument: --statspath="))
            {
                throw TCLAP::CmdLineParseException(retiredStatsPathMessage);
            }
            DCGMOutput::failure(cmd, error);
        }

    private:
        TCLAP::Arg const &m_retiredStatsPath;
    };

    // Check for stop diag request
    char const *value = std::getenv(STOP_DIAG_ENV_VARIABLE_NAME);
    if (value != nullptr)
    {
        AbortDiag abortDiag = AbortDiag(std::string(value), dcgmOps);
        return ExecuteCommand(abortDiag);
    }

    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "diag";
    TCLAP::ValueArg<std::string> deprecatedLogFile("", "debugLogFile", "", false, "", "filename");
    TCLAP::ValueArg<std::string> retiredStatsPath("", "statspath", "", false, "", "pathname");
    DiagOutput helpOutput(retiredStatsPath);

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.add(deprecatedLogFile);
    cmd.add(retiredStatsPath);
    helpOutput.hideArg("debugLogFile");
    helpOutput.hideArg("statspath");
    cmd.setOutput(&helpOutput);

    // args are displayed in reverse order to this list
    // TCLAP::SwitchArg viewDiag("v", "view", "Display diagnostic results.", cmd, false);
    // TCLAP::SwitchArg abortDiag("a", "abort", "Abort the diagnostic. Kills the NVVS/EUD process(es) on entire group",
    // cmd, false); 1 ⊂ 2 ⊂ 3
    TCLAP::ValueArg<std::string> startDiag("r",
                                           "run",
                                           "Run a diagnostic. (Note: higher numbered tests include all beneath.)  \n"
                                           " 1 - Quick (System Validation ~ seconds) \n"
                                           " 2 - Medium (Extended System Validation ~ 2 minutes) \n"
                                           " 3 - Long (System HW Diagnostics ~ 15 minutes) \n"
                                           " 4 - Extended (Longer-running System HW Diagnostics) \n"
                                           "Specific tests to run may be specified by name, and multiple tests may be "
                                           "specified as a comma separated list. For example, the command:\n\n"
                                           " dcgmi diag -r \"pcie,diagnostic\" \n\n"
                                           "would run the PCIE and Diagnostic tests together.",
                                           false,
                                           "1",
                                           "diag",
                                           cmd);
    TCLAP::ValueArg<unsigned int> groupId(
        "g", "group", "The group ID to query.", false, DCGM_GROUP_NULL, "groupId", cmd);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);
    TCLAP::MultiArg<std::string> parms("p",
                                       "parameters",
                                       "Test parameters to set for this run.",
                                       false,
                                       "test_name.variable_name=variable_value;test_name.variable_name2=variable_value",
                                       cmd);
    TCLAP::ValueArg<std::string> config(
        "c", "configfile", "Path to the configuration file.", false, "", "/full/path/to/config/file", cmd);
    TCLAP::ValueArg<std::string> fakeGpuList(
        "f",
        "fakeGpuList",
        "A comma-separated list of the fake gpus on which the diagnostic should run. For internal/testing use only. Cannot be used with -g/-i.",
        false,
        "",
        "fakeGpuList",
        cmd);
    TCLAP::ValueArg<std::string> gpuList(
        "",
        "gpuList",
        "A comma-separated list of the gpus on which the diagnostic should run. Cannot be used with -g. Deprecated: Please use entity-id instead.",
        false,
        "",
        "gpuList",
        cmd);
    TCLAP::ValueArg<std::string> expectedNumEntities(
        "n",
        "expectedNumEntities",
        "Expected number of active GPUs to run diagnostic. The diag will fail if the number of active GPUs does not match this value.\
            Format: gpu:N, where N is the number of expected GPUs (not GPU id). Cannot be used with -f/-i/--gpuList.",
        false,
        "",
        "expectedNumEntities",
        cmd);

    TCLAP::SwitchArg verbose("v", "verbose", "Show information and warnings for each test.", cmd, false);
    TCLAP::SwitchArg statsOnFail(
        "", "statsonfail", "Only output the statistics files if there was a failure", cmd, false);
    TCLAP::ValueArg<std::string> logFilename(
        "",
        "log-filename",
        "Filename for the diagnostic debug log. The file is written in the nvvs "
        "directory next to the hostengine log. Use '-' to send it through hostengine logging.",
        false,
        "",
        "filename",
        cmd);
    TCLAP::ValueArg<std::string> statsPrefix(
        "",
        "stats-prefix",
        "Filename prefix for statistics files (<name>_<plugin>.<extension>). Files are written in the nvvs "
        "directory next to the hostengine log, or in DCGM_HOME_DIR/nvvs when file logging is disabled "
        "(default /var/log/nvidia-dcgm/nvvs).",
        false,
        "",
        "prefix",
        cmd);
    TCLAP::ValueArg<std::string> debugLevel("d",
                                            "debugLevel",
                                            "Debug level (One of " DCGM_LOGGING_SEVERITY_OPTIONS
                                            "). Default: " DCGM_LOGGING_DEFAULT_NVVS_SEVERITY ". The logfile \
            can be specified by the --log-filename parameter.",
                                            false,
                                            "",
                                            "debug level",
                                            cmd);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);
    TCLAP::SwitchArg training(
        "",
        "train",
        "Run the diagnostic iteratively and generate a configuration file of golden values based on those results.",
        cmd,
        false);

    TCLAP::ValueArg<std::string> throttleMask(
        "", "throttle-mask", "Deprecated: please use clocksevent-mask instead.", false, "", "", cmd);

    TCLAP::ValueArg<std::string> clocksEventMask(
        "",
        "clocksevent-mask",
        "Specify which clocks event reasons should be ignored. You can provide a comma separated list of reasons. "
        "For example, specifying 'HW_SLOWDOWN,SW_THERMAL' would ignore the HW_SLOWDOWN and SW_THERMAL event "
        "reasons. Alternatively, you can specify the integer value of the ignore bitmask. For the bitmask, "
        "multiple reasons may be specified by the sum of their bit masks. For "
        "example, specifying '40' would ignore the HW_SLOWDOWN and SW_THERMAL event reasons.\n"
        "\nValid clocks event reasons and their corresponding bitmasks (given in parentheses) are:\n"
        "HW_SLOWDOWN (8)\nSW_THERMAL (32)\nHW_THERMAL (64)\nHW_POWER_BRAKE (128)",
        false,
        "",
        "",
        cmd);

    TCLAP::SwitchArg failEarly(
        "",
        "fail-early",
        "Enable early failure checks for the Targeted Power, Targeted Stress, SM Stress, and Diagnostic tests. "
        "When enabled, these tests check for a failure once every 5 seconds (can be modified by the "
        "--check-interval parameter) while the test is running instead of a single check performed after the "
        "test is complete. Disabled by default.",
        cmd,
        false);

    TCLAP::ValueArg<unsigned int> failCheckInterval(
        "",
        "check-interval",
        "Specify the interval (in seconds) at which the early failure checks should occur for the "
        "Targeted Power, Targeted Stress, SM Stress, and Diagnostic tests when early failure checks are enabled. "
        "Default is once every 5 seconds. Interval must be between 1 and 300",
        false,
        5,
        "failure check interval",
        cmd);

    TCLAP::ValueArg<unsigned int> iterations("",
                                             "iterations",
                                             "Specify a number of iterations of the diagnostic to run consecutively."
                                             " (Must be greater than 0.)",
                                             false,
                                             1,
                                             "iterations",
                                             cmd);
    TCLAP::ValueArg<std::string> entityIds(
        "i",
        "entity-id",
        fmt::format(" Comma-separated list of entities to run the diag on.{}", g_supportedEntitiesAndExamples),
        false,
        std::string(DcgmNs::c_defaultDiagEntityIds),
        "entityId",
        cmd);

    TCLAP::ValueArg<unsigned int> timeout(
        "t",
        "timeout",
        "Specify a timeout in seconds for the execution of the diagnostic. (Default is unlimited).",
        false,
        0,
        "timeout",
        cmd);

    TCLAP::ValueArg<unsigned int> watchFrequency("",
                                                 "watch-frequency",
                                                 "Specify the watch frequency of fieldIDs being watched.",
                                                 false,
                                                 5000000,
                                                 "watch frquency",
                                                 cmd);

    TCLAP::ValueArg<std::string> ignoreErrorCodes(
        "",
        "ignoreErrorCodes",
        "Specify error codes to be ignored on specific entities. Only GPUs are supported at this time."
        "Format: \n--ignoreErrorCodes \"28,140\" (ignore error codes 28 and 140 on all entities) \
                 \n--ignoreErrorCodes \"gpu0:28;gpu1:140\" (ignore error 28 on GPU 0 and error 140 on GPU 1) \
                 \n--ignoreErrorCodes \"*:*\" (ignore all errors that can be ignored on all entities)",
        false,
        "",
        "ignoreErrorCodes",
        cmd);
    TCLAP::SwitchArg enableHeartbeat("", "enable-heartbeat", "Enable heartbeat for the diagnostic.", cmd, false);

    // Set help output information
    helpOutput.addDescription("diag -- Used to run diagnostics on the system.");
    helpOutput.addFooter("Verbose diagnostic output is currently limited on client, for full diagnostic and validation "
                         "logs please check your server.\n");

    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &groupId);
    helpOutput.addToGroup("1", &startDiag);
    helpOutput.addToGroup("1", &parms);
    helpOutput.addToGroup("1", &config);
    helpOutput.addToGroup("1", &fakeGpuList);
    helpOutput.addToGroup("1", &gpuList);
    helpOutput.addToGroup("1", &expectedNumEntities);
    helpOutput.addToGroup("1", &verbose);
    helpOutput.addToGroup("1", &statsOnFail);
    helpOutput.addToGroup("1", &logFilename);
    helpOutput.addToGroup("1", &statsPrefix);
    helpOutput.addToGroup("1", &json);
    helpOutput.addToGroup("1", &training);
    helpOutput.addToGroup("1", &throttleMask);
    helpOutput.addToGroup("1", &clocksEventMask);
    helpOutput.addToGroup("1", &failEarly);
    helpOutput.addToGroup("1", &failCheckInterval);
    helpOutput.addToGroup("1", &iterations);
    helpOutput.addToGroup("1", &timeout);
    helpOutput.addToGroup("1", &watchFrequency);
    helpOutput.addToGroup("1", &ignoreErrorCodes);

    cmd.parse(argc, argv);

    if (deprecatedLogFile.isSet())
    {
        throw TCLAP::CmdLineParseException(
            "--debugLogFile is no longer supported; use --log-filename with a filename only");
    }

    if (retiredStatsPath.isSet())
    {
        throw TCLAP::CmdLineParseException(retiredStatsPathMessage);
    }

    if (training.isSet())
    {
        throw TCLAP::CmdLineParseException(
            "Specifying training is no longer supported and this code has been removed.");
    }

    // Checking string value so macro CHECK_TCLAP_ARG_NEGATIVE_VALUE is not used
    if (strtol(startDiag.getValue().c_str(), NULL, 10) < 0)
    {
        throw TCLAP::CmdLineParseException("Positive value expected, negative value found", "run");
    }

    if (fakeGpuList.isSet())
    {
        if (gpuList.isSet() || groupId.isSet())
        {
            throw TCLAP::CmdLineParseException(
                "Specifying a group id or gpu list with a fake gpu list is not supported");
        }
    }

    if (gpuList.isSet() && groupId.isSet())
    {
        throw TCLAP::CmdLineParseException("Specifying a group id and a gpu list are mutually exclusive");
    }

    if (gpuList.isSet() && entityIds.isSet())
    {
        throw TCLAP::CmdLineParseException("Specifying a entity id and a gpu list are mutually exclusive");
    }

    if (entityIds.isSet() && groupId.isSet())
    {
        throw TCLAP::CmdLineParseException("Specifying a group id and a entity id are mutually exclusive");
    }

    if (expectedNumEntities.isSet())
    {
        if (fakeGpuList.isSet())
        {
            throw TCLAP::CmdLineParseException("Specifying expectedNumEntities with a fake gpu list is not supported");
        }
        else if (gpuList.isSet())
        {
            throw TCLAP::CmdLineParseException("Specifying expectedNumEntities with a gpu list is not supported");
        }
    }

    // Reject both separator spellings independently of the host platform.
    if (logFilename.isSet() && logFilename.getValue() != "-"
        && !dcgm_diag_common_is_valid_log_filename(logFilename.getValue()))
    {
        throw TCLAP::CmdLineParseException("log-filename must be a basename under 128 characters");
    }

    if (statsPrefix.isSet() && !DcgmNs::IsValidDiagFilename(statsPrefix.getValue()))
    {
        throw TCLAP::CmdLineParseException("stats-prefix must be a basename under 128 characters");
    }

    if ((!debugLevel.getValue().empty()) && (!IsValidSeverity(debugLevel.getValue().c_str())))
    {
        throw TCLAP::CmdLineParseException("debugLevel must be one of " DCGM_LOGGING_SEVERITY_OPTIONS);
    }

    if (iterations.getValue() == 0)
    {
        throw TCLAP::CmdLineParseException("The value for iterations cannot be 0.");
    }

    std::string clocksEventMaskStr;

    if (clocksEventMask.getValue().size() > 0 && throttleMask.getValue().size() > 0)
    {
        throw TCLAP::CmdLineParseException("Must specify no more than one of: clocksevent-mask, throttle-mask");
    }

    if (clocksEventMask.getValue().size() > 0)
    {
        clocksEventMaskStr = clocksEventMask.getValue();
    }
    if (throttleMask.getValue().size() > 0)
    {
        clocksEventMaskStr = throttleMask.getValue();
    }

    if (clocksEventMaskStr.size() > DCGM_CLOCKS_EVENT_MASK_LEN - 1)
    {
        throw TCLAP::CmdLineParseException("clocksevent-mask has to be under 50 characters");
    }

    // This will throw an exception if an error occurs
    ValidateClocksEventMask(clocksEventMaskStr);

    if (failCheckInterval.isSet() && !failEarly.isSet())
    {
        throw TCLAP::CmdLineParseException("The --fail-early option must be enabled", "check-interval");
    }

    if (failCheckInterval.isSet() && (failCheckInterval.getValue() == 0 || failCheckInterval.getValue() > 300))
    {
        throw TCLAP::CmdLineParseException("Interval value must be between 1 and 300", "check-interval");
    }

    std::string concatenatedParams;
    if (parms.isSet())
    {
        std::vector<std::string> paramList = parms.getValue();
        concatenatedParams                 = ConcatenateParameters(paramList);
    }

    if (!concatenatedParams.empty() && timeout.getValue() > 0)
    {
        // This will throw an exception if the test durations exceed the timeout`
        CheckTestDurationAndTimeout(concatenatedParams, timeout.getValue());
    }

    std::string runValue;
    if (startDiag.isSet())
    {
        runValue = startDiag.getValue();
    }

    // Key this off isSet() rather than the parsed value: entity-id has a default of
    // c_defaultDiagEntityIds, so a run without -i is indistinguishable from an explicit
    // -i '*,cpu:*' by the time the request reaches Diag. NVVS lowercases test names, so
    // compare case-insensitively.
    if (entityIds.isSet() || gpuList.isSet() || groupId.isSet())
    {
        for (auto const &testName : dcgmTokenizeString(runValue, ","))
        {
            if (DcgmNs::EqualsAsciiCaseInsensitive(testName, NIC_EUD_PLUGIN_NAME))
            {
                throw TCLAP::CmdLineParseException("The '" NIC_EUD_PLUGIN_NAME
                                                   "' test does not accept entity selection (-i or -g).");
            }
        }
    }

    ValidateParameters(concatenatedParams);

    // Check if DCGM_DIAG_REMOVED environment variable is set
    EnvironmentInfo envInfo = EnvironmentInfo(hostAddress.getValue(), "DCGM_DIAG_REMOVED", dcgmOps);
    envInfo.CheckDiagEnabledEnvVar();

    dcgmRunDiag_v12 drd = {};
    drd.version         = dcgmRunDiag_version12;
    std::string error;

    // We set it to BLANK by default so the processes underneath can use the ENV
    // if logging settings are set. BLANK says "check the env and use defaults
    // if not set". (severityInt != BLANK) means the user provided an arg and
    // that should override ENV
    int severityInt = DCGM_INT32_BLANK;
    if (!debugLevel.getValue().empty())
    {
        severityInt = LoggingSeverityFromString(debugLevel.getValue().c_str(), DcgmLoggingSeverityDebug);
    }

    result = dcgm_diag_common_populate_run_diag(drd,
                                                runValue,
                                                concatenatedParams,
                                                "",
                                                fakeGpuList.getValue(),
                                                gpuList.getValue(),
                                                verbose.getValue(),
                                                statsOnFail.getValue(),
                                                logFilename.getValue(),
                                                statsPrefix.getValue(),
                                                severityInt,
                                                clocksEventMaskStr,
                                                groupId.getValue(),
                                                failEarly.getValue(),
                                                failCheckInterval.getValue(),
                                                timeout.getValue(),
                                                entityIds.getValue(),
                                                expectedNumEntities.getValue(),
                                                watchFrequency.getValue(),
                                                ignoreErrorCodes.getValue(),
                                                enableHeartbeat.getValue(),
                                                error);

    if (result == DCGM_ST_BADPARAM)
    {
        throw TCLAP::CmdLineParseException(error);
    }

    bool hostAddressWasOverridden = hostAddress.isSet();

    return ExecuteCommand(StartDiag { hostAddress.getValue(),
                                      hostAddressWasOverridden,
                                      concatenatedParams,
                                      config.getValue(),
                                      json.getValue(),
                                      drd,
                                      iterations.getValue(),
                                      dcgmOps });
}

dcgmReturn_t CommandLineParser::ProcessStatsCommandLine(int argc,
                                                        char const *const *argv,
                                                        DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "stats";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    // args are displayed in reverse order to this list
    TCLAP::SwitchArg verbose("v", "verbose", "Show process information for each GPU.", cmd, false);
    TCLAP::ValueArg<std::string> jobStart(
        "s", "jstart", "Start recording job statistics.", false, "Default Job", "job id");
    TCLAP::ValueArg<std::string> jobStop(
        "x", "jstop", "Stop recording job statistics.", false, "Default Job", "job id");
    TCLAP::ValueArg<std::string> jobStats("j", "job", "Display job statistics.", false, "Default Job", "job id");
    TCLAP::ValueArg<std::string> jobRemove("r", "jremove", "Remove job statistics.", false, "Default Job", "job id");
    TCLAP::ValueArg<int> pid("p", "pid", "View statistics for the specified pid.", false, 1, "pid");
    TCLAP::SwitchArg enableWatches("e", "enable", "Enable system watches and start recording information.", false);
    TCLAP::SwitchArg disableWatches("d", "disable", "Disable system watches and stop recording information.", false);
    TCLAP::SwitchArg jobRemoveAll("a", "jremoveall", "Remove all job statistics.", false);
    TCLAP::ValueArg<int> groupId(
        "g", "group", "The GPU group to query on the specified host.", false, DCGM_GROUP_ALL_GPUS, "groupId", cmd);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");
    /* Note: leaving the units blank for updateInterval and maxKeepAge since the formatting engine can't display them
     * correctly */
    TCLAP::ValueArg<int> updateInterval(
        "u", "update-interval", "How often to update the underlying job stats in ms.", false, 30000, "");
    TCLAP::ValueArg<int> maxKeepAge("m",
                                    "max-keep-age",
                                    "How long to retain job stats data for in seconds. "
                                    "This should be longer than your job/process duration.",
                                    false,
                                    3600,
                                    "");

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&pid);
    xors.push_back(&enableWatches);
    xors.push_back(&disableWatches);
    xors.push_back(&jobStart);
    xors.push_back(&jobStop);
    xors.push_back(&jobStats);
    xors.push_back(&jobRemove);
    xors.push_back(&jobRemoveAll);
    cmd.xorAdd(xors);
    cmd.add(&hostAddress);
    cmd.add(&updateInterval);
    cmd.add(&maxKeepAge);

    // Set help output information

    std::string footer =

        "Process Statistics Information:\n"

        "\n--  Execution Stats --\n"
        "Start Time                (*) - Process start time\n"
        "End Time                  (*) - Process end time\n"
        "Total Execution Time      (*) - Total execution time in seconds\n"
        "No. Conflicting Processes (*) - Number of other processes that ran\n"
        "Conflicting Compute PID       - PID of conflicting compute process\n"
        "Conflicting Graphics PID      - PID of conflicting graphics process\n"

        "\n--  Performance Stats --\n"
        "Energy Consumed         - Total energy consumed during process in joules\n"
        "Max GPU Memory Used (*) - Maximum amount of GPU memory used in bytes\n"
        "SM Clock                - Statistics for SM clocks(s) in MHz\n"
        "Memory Clock            - Statistics for memory clock(s) in MHz\n"
        "SM Utilization          - Utilization of the GPU's SMs in percent\n"
        "Memory Utilization      - Utilization of the GPU's memory in percent\n"
        "PCIe Rx Bandwidth       - PCIe bytes read from the GPU\n"
        "PCIe Tx Bandwidth       - PCIe bytes written to the GPU\n"

        "\n--  Event Stats --\n"
        "Single Bit ECC Errors - Number of ECC single bit errors that occurred\n"
        "Double Bit ECC Errors - Number of ECC double bit errors that occurred\n"
        "PCIe Replay Warnings  - Number of PCIe replay warnings\n"
        "Critical XID Errors   - Number of critical XID Errors\n"
        "XID                   - Time of XID error in since start of process\n"

        "\n--  Slowdown Stats --\n"
        "Power           - Runtime % at reduced clocks due to power violation\n"
        "Thermal         - Runtime % at reduced clocks due to thermal limit\n"
        "Reliability     - Runtime % at reduced clocks due to reliability limit\n"
        "Board Limit     - Runtime % at reduced clocks due to board's voltage limit\n"
        "Low Utilization - Runtime % at reduced clocks due to low utilization\n"
        "Sync Boost      - Runtime % at reduced clocks due to sync boost\n"
        "\n(*) Represents a process statistic. Otherwise device statistic during"
        "\n     process lifetime listed.";


    helpOutput.addFooter(std::move(footer));
    helpOutput.addDescription("stats -- Used to view process statistics.");

    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &groupId);
    helpOutput.addToGroup("1", &enableWatches);
    helpOutput.addToGroup("1", &updateInterval);
    helpOutput.addToGroup("1", &maxKeepAge);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &groupId);
    helpOutput.addToGroup("2", &disableWatches);

    helpOutput.addToGroup("3", &hostAddress);
    helpOutput.addToGroup("3", &groupId);
    helpOutput.addToGroup("3", &pid);
    helpOutput.addToGroup("3", &verbose);

    helpOutput.addToGroup("4", &hostAddress);
    helpOutput.addToGroup("4", &groupId);
    helpOutput.addToGroup("4", &jobStart);

    helpOutput.addToGroup("5", &hostAddress);
    helpOutput.addToGroup("5", &jobStop);

    helpOutput.addToGroup("6", &hostAddress);
    helpOutput.addToGroup("6", &jobStats);
    helpOutput.addToGroup("6", &verbose);

    helpOutput.addToGroup("6", &hostAddress);
    helpOutput.addToGroup("6", &jobRemove);
    helpOutput.addToGroup("6", &verbose);

    helpOutput.addToGroup("7", &hostAddress);
    helpOutput.addToGroup("7", &jobRemoveAll);
    helpOutput.addToGroup("7", &verbose);

    cmd.parse(argc, argv);

    // Check for negative (invalid) inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(groupId, "group");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(pid, "pid");

    if (enableWatches.isSet())
    {
        result = ExecuteCommand(EnableWatches(
            hostAddress.getValue(), groupId.getValue(), updateInterval.getValue(), maxKeepAge.getValue(), dcgmOps));
    }
    else if (disableWatches.isSet())
    {
        result = ExecuteCommand(DisableWatches(hostAddress.getValue(), groupId.getValue(), dcgmOps));
    }
    else if (pid.isSet())
    {
        result = ExecuteCommand(
            ViewProcessStats(hostAddress.getValue(), groupId.getValue(), pid.getValue(), verbose.getValue(), dcgmOps));
    }
    else if (jobStart.isSet())
    {
        result = ExecuteCommand(StartJob(hostAddress.getValue(), groupId.getValue(), jobStart.getValue(), dcgmOps));
    }
    else if (jobStop.isSet())
    {
        result = ExecuteCommand(StopJob(hostAddress.getValue(), jobStop.getValue(), dcgmOps));
    }
    else if (jobStats.isSet())
    {
        result = ExecuteCommand(ViewJobStats(hostAddress.getValue(), jobStats.getValue(), verbose.getValue(), dcgmOps));
    }
    else if (jobRemove.isSet())
    {
        result = ExecuteCommand(RemoveJob(hostAddress.getValue(), jobRemove.getValue(), dcgmOps));
    }
    else if (jobRemoveAll.isSet())
    {
        result = ExecuteCommand(RemoveAllJobs(hostAddress.getValue(), dcgmOps));
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessTopoCommandLine(int argc, char const *const *argv, DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "topo";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    // args are displayed in reverse order to this list
    TCLAP::ValueArg<int> groupId("g", "group", "The group ID to query.", false, DCGM_GROUP_ALL_GPUS, "groupId", cmd);
    TCLAP::ValueArg<int> gpuId("", "gpuid", "The GPU ID to query.", false, 1, "gpuId", cmd);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);

    // Set help output information
    helpOutput.addDescription("topo -- Used to find the topology of GPUs on the system.");

    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &groupId);
    helpOutput.addToGroup("1", &json);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &gpuId);
    helpOutput.addToGroup("2", &json);

    cmd.parse(argc, argv);

    // Check for negative (invalid) inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(groupId, "group");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(gpuId, "gpuid");

    if (gpuId.isSet() && groupId.isSet())
    {
        throw TCLAP::CmdLineParseException("Both GPU and group ID are given");
    }

    if (gpuId.isSet())
    {
        result = ExecuteCommand(GetGPUTopo(hostAddress.getValue(), gpuId.getValue(), json.getValue(), dcgmOps));
    }
    else
    {
        result = ExecuteCommand(GetGroupTopo(hostAddress.getValue(), groupId.getValue(), json.getValue(), dcgmOps));
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessIntrospectCommandLine(int argc,
                                                             char const *const *argv,
                                                             DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "introspect";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    // args are displayed in reverse order to this list
    TCLAP::SwitchArg show("s",
                          "show",
                          "Show introspection info for the host engine.  "
                          "Must be accompanied by --hostengine.",
                          false);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN");

    std::vector<TCLAP::Arg *> cmdXors;
    cmdXors.push_back(&show);

    TCLAP::SwitchArg hostengineTarget(
        "H", "hostengine", "Specify the hostengine process as a target to retrieve introspection stats for.", false);

    cmd.xorAdd(cmdXors);
    cmd.add(&hostAddress);
    cmd.add(&hostengineTarget);

    // Set help output information
    helpOutput.addDescription("introspect -- Used to access info about DCGM itself.");

    helpOutput.addToGroup("summary", &hostAddress);
    helpOutput.addToGroup("summary", &show);
    helpOutput.addToGroup("summary", &hostengineTarget);

    cmd.parse(argc, argv);

    if (show.isSet())
    {
        if (!hostengineTarget.isSet())
        {
            throw TCLAP::CmdLineParseException("--hostengine must be provided with --show. "
                                               "See \"dcgmi introspect --help\"");
        }

        result = ExecuteCommand(DisplayIntrospectSummary(hostAddress.getValue(), hostengineTarget.getValue(), dcgmOps));
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessNvlinkCommandLine(int argc,
                                                         char const *const *argv,
                                                         DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_NOT_CONFIGURED;
    std::string myName  = "nvlink";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    TCLAP::ValueArg<int> gpuId("g", "gpuid", "The GPU ID to query. Required for -e", false, 1, "gpuId", cmd);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);
    TCLAP::SwitchArg showEntityIds("", "show-entity-ids", "Show dcgm_link_t entity IDs for each link.", cmd, false);

    TCLAP::SwitchArg printNvLinkErrors("e", "errors", "Print NvLink errors for a given gpuId (-g).", false);
    TCLAP::SwitchArg printLinkStatus(
        "s", "link-status", "Print NvLink link status for all GPUs and NvSwitches in the system.", false);

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&printNvLinkErrors);
    xors.push_back(&printLinkStatus);
    cmd.xorAdd(xors);

    helpOutput.addDescription(
        "nvlink -- Used to get NvLink link status or error counts for GPUs and NvSwitches in the system"
        "\n\n NVLINK Error description "
        "\n========================="
        "\n CRC FLIT Error => Data link receive flow control digit CRC error."
        "\n CRC Data Error => Data link receive data CRC error."
        "\n Replay Error   => Data link transmit replay error."
        "\n Recovery Error => Data link transmit recovery error.");


    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &gpuId);
    helpOutput.addToGroup("1", &printNvLinkErrors);
    helpOutput.addToGroup("1", &json);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &printLinkStatus);
    helpOutput.addToGroup("2", &showEntityIds);

    cmd.parse(argc, argv);

    if (gpuId.isSet() && gpuId.getValue() < 0)
    {
        throw TCLAP::CmdLineParseException("Positive value expected, negative value found", "gpuid");
    }

    if (printNvLinkErrors.isSet())
    {
        if (!gpuId.isSet())
        {
            throw TCLAP::CmdLineParseException("GPU ID is required (--gpuid)", "errors");
        }

        if (showEntityIds.isSet())
        {
            throw TCLAP::CmdLineParseException("--show-entity-ids is only supported with -s (link-status)");
        }

        result = ExecuteCommand(
            GetGpuNvlinkErrorCounts(hostAddress.getValue(), gpuId.getValue(), json.getValue(), dcgmOps));
    }
    else if (printLinkStatus.isSet())
    {
        result = ExecuteCommand(GetNvLinkLinkStatuses(hostAddress.getValue(), showEntityIds.getValue(), dcgmOps));
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessDmonCommandLine(int argc, char const *const *argv, DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    static const std::string myName = "dmon";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(myName, _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);

    TCLAP::ValueArg<std::string> entityIds(
        "i",
        "entity-id",
        fmt::format(" Comma-separated list of entities to run the dmon on. "
                    "Default is -1 which runs for all supported GPU. Run dcgmi discovery -c to "
                    "check list of available GPU entities.{}",
                    g_supportedEntitiesAndExamples),
        false,
        "-1",
        "entityId",
        cmd);

    TCLAP::ValueArg<std::string> groupId(
        "g", "group-id", " The group to query on the specified host.", false, "-1", "groupId", cmd);
    TCLAP::ValueArg<int> fieldGroupId(
        "f", "field-group-id", " The field group to query on the specified host.", false, 0, "fieldGroupId");
    TCLAP::ValueArg<std::string> fieldId("e", "field-id", " Field identifier to view/inject.", false, "-1", "fieldId");
    TCLAP::ValueArg<int> delay(
        "d",
        "delay",
        " In milliseconds. Integer representing how often to query results from DCGM and print them for all of the entities. [default = 1000 msec,  Minimum value = 1 msec.]",
        false,
        1000,
        "delay");

    TCLAP::ValueArg<int> count("c",
                               "count",
                               " Integer representing How many times to loop before exiting. [default- runs forever.]",
                               false,
                               0,
                               "count");
    TCLAP::SwitchArg list("l", "list", "List field names and field IDs used in the monitoring headers.", false);
    TCLAP::SwitchArg summary(
        "",
        "summary",
        "Print all field-230 XID samples retained by the current hostengine for each selected GPU and exit. "
        "Unlike normal dmon output, this shows cached history rather than only the latest value. "
        "There is no summary-specific sample limit; available history depends on the active watch retention settings. "
        "Each text timestamp is microseconds since the Unix epoch, followed by the UTC time in parentheses. "
        "The cache does not survive a hostengine restart, and historical dmesg is not parsed.",
        false);
    TCLAP::SwitchArg json("j", "json", "Print summary output as JSON.", false);

    // Set help output information
    helpOutput.addDescription(
        "dmon -- Used to monitor entities (e.g., GPUs, CPUs, etc) and their stats. Normal output shows the latest "
        "field value on each polling iteration, and --count controls the number of polling iterations. --summary "
        "instead prints retained XID history. Columns in normal output are labeled by field ID; "
        "use --list to look up field names.");
    helpOutput.addToGroup("1", &entityIds);
    helpOutput.addToGroup("1", &groupId);
    helpOutput.addToGroup("1", &fieldGroupId);
    helpOutput.addToGroup("1", &fieldId);
    helpOutput.addToGroup("1", &delay);
    helpOutput.addToGroup("1", &count);
    helpOutput.addToGroup("1", &list);
    helpOutput.addToGroup("1", &summary);
    helpOutput.addToGroup("1", &json);

    std::vector<TCLAP::Arg *> xorsFields;
    xorsFields.push_back(&fieldGroupId);
    xorsFields.push_back(&fieldId);
    xorsFields.push_back(&list);
    cmd.xorAdd(xorsFields);
    cmd.add(&delay);
    cmd.add(&count);
    cmd.add(&summary);
    cmd.add(&json);

    cmd.parse(argc, argv);

    std::string entityIdsStr = entityIds.getValue();

    if (groupId.isSet() && entityIds.isSet())
    {
        throw TCLAP::CmdLineParseException("Only one of --entity-id and --group-id can be provided");
    }

    if (fieldId.isSet() && fieldGroupId.isSet())
    {
        throw TCLAP::CmdLineParseException("Both field-id and field-group-id specified at command line. "
                                           "Only one of the options must be present");
    }

    if (summary.isSet())
    {
        if (!fieldId.isSet() || fieldId.getValue() != std::to_string(DCGM_FI_DEV_XID_ERROR))
        {
            throw TCLAP::CmdLineParseException(fmt::format("--summary currently requires -e {}", DCGM_FI_DEV_XID_ERROR),
                                               "summary");
        }
        if (count.isSet() || delay.isSet() || list.isSet() || fieldGroupId.isSet())
        {
            throw TCLAP::CmdLineParseException(
                "--summary cannot be combined with --count, --delay, --list, or --field-group-id", "summary");
        }
    }
    else if (json.isSet())
    {
        throw TCLAP::CmdLineParseException("--json is only supported with --summary", "json");
    }

    if (list.isSet()
        && (groupId.isSet() || entityIds.isSet() || fieldId.isSet() || fieldGroupId.isSet() || delay.isSet()
            || count.isSet() || summary.isSet() || json.isSet()))
    {
        throw TCLAP::CmdLineParseException("Invalid parameters with list arg. Usage : dmon -l");
    }

    if (list.isSet())
    {
        return ExecuteCommand(DeviceMonitor(hostAddress.getValue(),
                                            std::move(entityIdsStr),
                                            groupId.getValue(),
                                            fieldId.getValue(),
                                            fieldGroupId.getValue(),
                                            std::chrono::milliseconds(delay.getValue()),
                                            count.getValue(),
                                            true,
                                            false,
                                            false,
                                            dcgmOps));
    }

    // Check for negative + invalid inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(count, "count");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(fieldGroupId, "field-group-id");
    if (delay.getValue() < 1)
    {
        throw TCLAP::CmdLineParseException("Invalid value", "delay");
    }
    if (fieldId.isSet() && (fieldId.getValue().empty() || !isdigit(fieldId.getValue().at(0))))
    {
        throw TCLAP::CmdLineParseException("Invalid value", "field-id");
    }

    return ExecuteCommand(DeviceMonitor(hostAddress.getValue(),
                                        std::move(entityIdsStr),
                                        groupId.getValue(),
                                        fieldId.getValue(),
                                        fieldGroupId.getValue(),
                                        std::chrono::milliseconds(delay.getValue()),
                                        count.getValue(),
                                        false,
                                        summary.getValue(),
                                        json.getValue(),
                                        dcgmOps));
}

dcgmReturn_t CommandLineParser::ProcessProfileCommandLine(int argc,
                                                          char const *const *argv,
                                                          DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    const std::string myName = "profile";
    dcgmReturn_t result      = DCGM_ST_OK;
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    helpOutput.addDescription("profile -- View available profiling metrics for GPUs");

    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);

    /* Available subcommands */
    std::vector<TCLAP::Arg *> xors;
    TCLAP::SwitchArg list("l", "list", "List available profiling metrics for a GPU or group of GPUs", false);
    TCLAP::SwitchArg pauseArg(
        "",
        "pause",
        " Pause DCGM profiling in order to run NVIDIA developer tools like nvprof, nsight compute, or nsight systems.",
        false);
    TCLAP::SwitchArg resumeArg("", "resume", " Resume DCGM profiling that was paused previously with --pause.", false);
    xors.push_back(&list);
    xors.push_back(&pauseArg);
    xors.push_back(&resumeArg);
    cmd.xorAdd(xors);

    /* A list of entities or a groupId could be provided. Otherwise, we assume all GPUs are desired */
    TCLAP::ValueArg<std::string> entityIds("i",
                                           "entity-id",
                                           " Comma-separated list of entity IDs to query. "
                                           "Default is supported GPUs on the system. Run dcgmi discovery "
                                           "-l to check list of GPUs available",
                                           false,
                                           "-1",
                                           "entityIds",
                                           cmd);

    TCLAP::ValueArg<std::string> groupId(
        "g", "group-id", " The group of GPUs to query on the specified host.", false, "-1", "groupId", cmd);

    cmd.parse(argc, argv);

    std::string entityIdsStr;

    entityIdsStr = entityIds.getValue();

    if (groupId.isSet() && entityIds.isSet())
    {
        throw TCLAP::CmdLineParseException("Both entity and group IDs specified. Please use only one at a time");
    }

    if (pauseArg.isSet() && resumeArg.isSet())
    {
        throw TCLAP::CmdLineParseException("Both --pause and --resume were specified. Please use only one at a time");
    }

    if (pauseArg.isSet())
    {
        result = ExecuteCommand(DcgmiProfileSetPause(hostAddress.getValue(), true, dcgmOps));
    }
    else if (resumeArg.isSet())
    {
        result = ExecuteCommand(DcgmiProfileSetPause(hostAddress.getValue(), false, dcgmOps));
    }
    else if (list.isSet())
    {
        result = ExecuteCommand(DcgmiProfileList(
            hostAddress.getValue(), std::move(entityIdsStr), groupId.getValue(), json.getValue(), dcgmOps));
    }
    else
    {
        throw TCLAP::CmdLineParseException("No argument provided for the profile subsystem");
    }

    return result;
}

dcgmReturn_t CommandLineParser::ProcessVersionInfoCommandLine(int argc,
                                                              char const *const *argv,
                                                              DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    const std::string myName = "version";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);

    cmd.parse(argc, argv);

    return ExecuteCommand(VersionInfo(hostAddress.getValue(), dcgmOps));
}

dcgmReturn_t CommandLineParser::ProcessSettingsCommandLine(int argc,
                                                           char const *const *argv,
                                                           DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    const std::string myName = "set";
    DCGMOutput helpOutput;
    const char *loggerHelpMsg
        = "Target logger (default = BASE). DCGM ships with multiple loggers for different "
          "subsystems. BASE logger is used for most logging messages and is likely what you want to modify. "
          "Options: BASE, SYSLOG";

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    helpOutput.addDescription("set -- Configure DCGM hostengine settings");

    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);

    TCLAP::ValueArg<std::string> targetSeverity(
        "", "logging-severity", "Set logging severity", false, "", "targetSeverity", cmd);
    TCLAP::ValueArg<std::string> targetLogger("", "target-logger", loggerHelpMsg, false, "BASE", "targetLogger", cmd);

    TCLAP::SwitchArg attachDriver(
        "",
        "attach-driver",
        "Attach driver to the DCGM hostengine, this is useful in some cases like when you want to update driver without "
        "restarting the hostengine",
        cmd,
        false);
    TCLAP::SwitchArg detachDriver(
        "",
        "detach-driver",
        "Detach driver from the DCGM hostengine, this is useful in some cases like when you want to "
        "update driver without restarting the hostengine",
        cmd,
        false);

    cmd.parse(argc, argv);

    if (targetSeverity.isSet())
    {
        return ExecuteCommand(DcgmiSettingsSetLoggingSeverity(
            hostAddress.getValue(), targetLogger.getValue(), targetSeverity.getValue(), json.getValue(), dcgmOps));
    }

    if (attachDriver.isSet() && detachDriver.isSet())
    {
        throw TCLAP::CmdLineParseException(
            "Both --attach-driver and --detach-driver were specified. Please use only one at a time");
    }

    if (attachDriver.isSet() || detachDriver.isSet())
    {
        return ExecuteCommand(DcgmiSettingsAttachDetachDriver(hostAddress.getValue(), attachDriver.isSet(), dcgmOps));
    }

    throw TCLAP::CmdLineParseException(
        "Invalid argument provided for configuring hostengine, please refer to the help (dcgmi set --help)");
}

dcgmReturn_t CommandLineParser::ProcessModuleCommandLine(int argc,
                                                         char const *const *argv,
                                                         DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    const std::string myName = "modules";
    dcgmReturn_t result      = DCGM_ST_OK;
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    helpOutput.addDescription("modules -- Control and list DCGM modules");

    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);
    TCLAP::SwitchArg json("j", "json", "Print the output in a json format", cmd, false);
    TCLAP::SwitchArg list("l", "list", "List modules on hostengine", false);
    TCLAP::ValueArg<std::string> denylist("", "denylist", "Denylist provided module", false, "", "Name");

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&list);
    xors.push_back(&denylist);
    cmd.xorAdd(xors);

    cmd.parse(argc, argv);

    if (list.isSet())
    {
        result = ExecuteCommand(ListModule { hostAddress.getValue(), json.getValue(), dcgmOps });
    }
    else if (denylist.isSet())
    {
        result
            = ExecuteCommand(DenylistModule { hostAddress.getValue(), denylist.getValue(), json.getValue(), dcgmOps });
    }
    // No else clause since xors ensures one of list or denylist is always set

    return result;
}

dcgmReturn_t CommandLineParser::ProcessAdminCommandLine(int argc,
                                                        char const *const *argv,
                                                        DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    dcgmReturn_t result = DCGM_ST_OK;
    std::string myName  = "test";
    DCGMOutput helpOutput;

    DCGMSubsystemCmdLine cmd(
        std::move(myName), _DCGMI_FORMAL_NAME, ' ', std::string(DcgmNs::DcgmBuildInfo().GetVersion()));
    cmd.setOutput(&helpOutput);

    TCLAP::ValueArg<int> gpuId(
        "", "gpuid", "The GPU/GPU-I/GPU-CI ID to query on the specified host.", false, 1, "gpuId", cmd);
    TCLAP::ValueArg<int> groupId(
        "g", "group", "The group to query on the specified host.", false, DCGM_GROUP_ALL_GPUS, "groupId", cmd);
    TCLAP::ValueArg<std::string> fieldId("f", "field", "Field identifier to view/inject.", false, "1", "fieldId", cmd);
    TCLAP::ValueArg<std::string> injectValue("v", "value", "Value to inject.", false, "0", "value", cmd);
    TCLAP::ValueArg<int> timeVal(
        "", "offset", "Number of seconds into the future in which to inject the data.", false, 1, "sec", cmd);
    TCLAP::SwitchArg introspect("", "introspect", "View values (injected and non injected) in cache.", false);
    TCLAP::SwitchArg inject("", "inject", "Inject values into cache.", false);
    TCLAP::ValueArg<std::string> hostAddress("", "host", g_hostnameHelpText, false, GetDefaultHost(), "IP/FQDN", cmd);


    TCLAP::SwitchArg pause("",
                           "pause",
                           "Pause all metrics collection. All active watchers will start getting N/A "
                           "values.",
                           false);
    TCLAP::SwitchArg resume("", "resume", "Resume metrics collection previously paused with --pause", false);

    std::vector<TCLAP::Arg *> xors;
    xors.push_back(&introspect);
    xors.push_back(&inject);
    xors.push_back(&pause);
    xors.push_back(&resume);
    cmd.xorAdd(xors);

    helpOutput.addToGroup("1", &hostAddress);
    helpOutput.addToGroup("1", &introspect);
    helpOutput.addToGroup("1", &gpuId);
    helpOutput.addToGroup("1", &fieldId);

    helpOutput.addToGroup("2", &hostAddress);
    helpOutput.addToGroup("2", &inject);
    helpOutput.addToGroup("2", &gpuId);
    helpOutput.addToGroup("2", &fieldId);
    helpOutput.addToGroup("2", &injectValue);

    helpOutput.addToGroup("3", &pause);
    helpOutput.addToGroup("4", &resume);

    // add an option here if there is anything other than DCGM_STATS_FILE_TYPE_JSON possible
    cmd.parse(argc, argv);

    // Check for negative (invalid) inputs
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(groupId, "group");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(gpuId, "gpuid");
    CHECK_TCLAP_ARG_NEGATIVE_VALUE(timeVal, "offset");

    if (pause.isSet() && resume.isSet())
    {
        throw TCLAP::CmdLineParseException(
            "Both pause and resume are specified. Only one of the options must be present");
    }

    if (pause.isSet())
    {
        return ExecuteCommand(ModulesPauseResume(hostAddress.getValue(), true, dcgmOps));
    }
    if (resume.isSet())
    {
        return ExecuteCommand(ModulesPauseResume(hostAddress.getValue(), false, dcgmOps));
    }

    if (gpuId.isSet() && groupId.isSet())
    {
        throw TCLAP::CmdLineParseException("Both group and GPU ID set. Please use only one at a time");
    }

    if (!fieldId.isSet())
    {
        throw TCLAP::CmdLineParseException("The --field argument is required for --inject and --introspect");
    }

    if (introspect.isSet())
    {
        unsigned int gId = groupId.isSet() ? groupId.getValue() : gpuId.getValue();
        result           = ExecuteCommand(
            IntrospectCache(hostAddress.getValue(), gId, fieldId.getValue(), groupId.isSet(), dcgmOps));
    }
    else if (inject.isSet())
    {
        if (groupId.isSet())
        {
            throw TCLAP::CmdLineParseException("Injection can only be specified for a single GPU");
        }

        if (!injectValue.isSet())
        {
            throw TCLAP::CmdLineParseException("The -v/--value argument is required for --inject");
        }

        result = ExecuteCommand(InjectCache(hostAddress.getValue(),
                                            gpuId.getValue(),
                                            fieldId.getValue(),
                                            timeVal.getValue(),
                                            injectValue.getValue(),
                                            dcgmOps));
    }

    return result;
}

void CommandLineParser::ValidateEnvironmentInfo(int argc,
                                                char const *const *argv,
                                                std::string const &envVarName,
                                                DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    std::string host = GetDefaultHost();

    try
    {
        TCLAP::CmdLine cmd("", ' ', "");
        TCLAP::ValueArg<std::string> hostArg("", "host", "Host address", false, GetDefaultHost(), "IP/FQDN");
        TCLAP::SwitchArg helpArg("h", "help", "Help", false);
        cmd.add(&hostArg);
        cmd.add(&helpArg);

        cmd.ignoreUnmatched(true);
        cmd.parse(argc, argv);

        // Skip validation if this is a help request
        if (helpArg.getValue())
        {
            return;
        }

        host = hostArg.getValue();
    }
    catch (TCLAP::ArgException const &e)
    {
        log_error("Failed to parse host argument. Using default host: {}", host);
    }
    EnvironmentInfo envInfo = EnvironmentInfo(host, envVarName, dcgmOps);
    envInfo.ValidateEnvVarValue();
}
