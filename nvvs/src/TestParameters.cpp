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
#include "TestParameters.h"

#include "NvvsCommon.h"
#include "float.h"
#include <DcgmStringHelpers.h>
#include <fmt/format.h>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace
{
double ParseDouble(std::string_view value)
{
    if (value.starts_with('+'))
    {
        value.remove_prefix(1);
        if (value.starts_with('-'))
        {
            throw std::invalid_argument("Invalid numeric test parameter");
        }
    }

    double parsedValue      = 0.0;
    auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsedValue);
    if (error == std::errc::invalid_argument || end != value.data() + value.size() || !std::isfinite(parsedValue))
    {
        throw std::invalid_argument("Invalid numeric test parameter");
    }
    if (error == std::errc::result_out_of_range)
    {
        throw std::out_of_range("Numeric test parameter is outside the double range");
    }
    return parsedValue;
}
} // namespace

/*****************************************************************************/
TestParameterValue::TestParameterValue(std::string const &defaultValue)
    : m_valueType(TP_T_STRING)
    , m_stringValue(defaultValue)
    , m_doubleValue(0.0)
{}

/*****************************************************************************/
TestParameterValue::TestParameterValue(double defaultValue)
    : m_valueType(TP_T_DOUBLE)
    , m_stringValue("")
    , m_doubleValue(defaultValue)
{}

/*****************************************************************************/
TestParameterValue::TestParameterValue(const TestParameterValue &copyMe)
    : m_valueType(copyMe.m_valueType)
    , m_stringValue(copyMe.m_stringValue)
    , m_doubleValue(copyMe.m_doubleValue)
{}

/*****************************************************************************/
int TestParameterValue::GetValueType()
{
    return m_valueType;
}

/*****************************************************************************/
TestParameterValue::~TestParameterValue()
{
    m_stringValue = "";
}

/*****************************************************************************/
int TestParameterValue::Set(std::string const &value)
{
    /* Possibly coerce the value into the other type */
    if (m_valueType == TP_T_STRING)
    {
        m_stringValue = value;
        return 0;
    }

    m_doubleValue = ParseDouble(value);
    return 0;
}

/*****************************************************************************/
int TestParameterValue::Set(double value)
{
    /* Possibly coerce the value into the other type */
    if (m_valueType == TP_T_DOUBLE)
    {
        m_doubleValue = value;
        return 0;
    }

    m_stringValue = fmt::format("{:.{}g}", value, std::numeric_limits<double>::max_digits10);
    return 0;
}

/*****************************************************************************/
double TestParameterValue::GetDouble(void)
{
    /* Possibly coerce the value into the other type */
    if (m_valueType == TP_T_DOUBLE)
    {
        return m_doubleValue;
    }

    return ParseDouble(m_stringValue);
}

/*****************************************************************************/
std::string TestParameterValue::GetString(void) const
{
    /* Possibly coerce the value into the other type */
    if (m_valueType == TP_T_STRING)
    {
        return m_stringValue;
    }

    return fmt::format("{:.{}g}", m_doubleValue, std::numeric_limits<double>::max_digits10);
}

/*****************************************************************************/
/*****************************************************************************/
TestParameters::TestParameters()
{
    m_globalParameters.clear();
    m_subTestParameters.clear();
}

/*****************************************************************************/
TestParameters::TestParameters(TestParameters const &copyMe)
{
    /* do a deep copy of the source object */
    for (auto it = copyMe.m_globalParameters.begin(); it != copyMe.m_globalParameters.end(); it++)
    {
        std::string const key(it->first);
        m_globalParameters[key] = std::make_unique<TestParameterValue>(*it->second);
    }

    for (auto outerIt = copyMe.m_subTestParameters.begin(); outerIt != copyMe.m_subTestParameters.end(); outerIt++)
    {
        for (auto it = outerIt->second.begin(); it != outerIt->second.end(); it++)
        {
            std::string const &subtest         = outerIt->first;
            std::string const &name            = it->first;
            m_subTestParameters[subtest][name] = std::make_unique<TestParameterValue>(*it->second);
        }
    }
}

TestParameters &TestParameters::operator=(const TestParameters &other)
{
    if (this == &other)
    {
        return *this;
    }

    for (auto &[name, value] : other.m_globalParameters)
    {
        m_globalParameters[name] = std::make_unique<TestParameterValue>(*value);
    }

    for (auto &[subtest, parameters] : other.m_subTestParameters)
    {
        for (auto &[name, value] : parameters)
        {
            m_subTestParameters[subtest][name] = std::make_unique<TestParameterValue>(*value);
        }
    }

    return *this;
}

/*****************************************************************************/
int TestParameters::AddString(std::string key, std::string const &value)
{
    if (m_globalParameters.find(key) != m_globalParameters.end())
    {
        log_warning("Tried to add parameter {} => {}, but it already exists", key.c_str(), value.c_str());
        return TP_ST_ALREADYEXISTS;
    }

    m_globalParameters[key] = std::make_unique<TestParameterValue>((std::string)value);
    return TP_ST_OK;
}

/*****************************************************************************/
int TestParameters::AddDouble(std::string key, double value)
{
    if (m_globalParameters.find(key) != m_globalParameters.end())
    {
        DCGM_LOG_WARNING << "Tried to add parameter " << key << " => " << value << ", but it already exists";
        return TP_ST_ALREADYEXISTS;
    }

    m_globalParameters[key] = std::make_unique<TestParameterValue>((double)value);
    return TP_ST_OK;
}

/*****************************************************************************/
int TestParameters::AddSubTestString(std::string const &subTest, std::string const &key, std::string const &value)
{
    std::map<std::string, std::map<std::string, std::unique_ptr<TestParameterValue>>>::iterator outerIt;
    std::map<std::string, std::unique_ptr<TestParameterValue>>::iterator it;

    outerIt = m_subTestParameters.find(subTest);
    if (outerIt != m_subTestParameters.end())
    {
        it = outerIt->second.find(key);
        if (it != outerIt->second.end())
        {
            log_warning("Tried to add subtest {} parameter {} => {}, but it already exists",
                        subTest.c_str(),
                        key.c_str(),
                        value.c_str());
            return TP_ST_ALREADYEXISTS;
        }
    }

    m_subTestParameters[subTest][key] = std::make_unique<TestParameterValue>((std::string)value);
    return TP_ST_OK;
}

/*****************************************************************************/
int TestParameters::AddSubTestDouble(std::string const &subTest, std::string const &key, double value)
{
    std::map<std::string, std::map<std::string, std::unique_ptr<TestParameterValue>>>::iterator outerIt;
    std::map<std::string, std::unique_ptr<TestParameterValue>>::iterator it;

    outerIt = m_subTestParameters.find(subTest);
    if (outerIt != m_subTestParameters.end())
    {
        it = outerIt->second.find(key);
        if (it != outerIt->second.end())
        {
            log_warning("Tried to add subtest {} parameter {} => {}, but it already exists",
                        subTest.c_str(),
                        key.c_str(),
                        value);
            return TP_ST_ALREADYEXISTS;
        }
    }

    m_subTestParameters[subTest][key] = std::make_unique<TestParameterValue>((double)value);
    return TP_ST_OK;
}

/*****************************************************************************/
int TestParameters::SetString(std::string const &key, std::string const &value, bool silent)
{
    if (m_globalParameters.find(key) == m_globalParameters.end())
    {
        if (silent == false)
        {
            log_warning("Tried to set unknown parameter {} to {}", key.c_str(), value.c_str());
        }
        return TP_ST_NOTFOUND;
    }

    int st = m_globalParameters[key]->Set((std::string)value);
    DCGM_LOG_DEBUG << "Set global parameter " << key << " -> " << value << ". st " << st;
    return st;
}

/*****************************************************************************/
int TestParameters::SetDouble(std::string const &key, double value)
{
    if (m_globalParameters.find(key) == m_globalParameters.end())
    {
        log_warning("Tried to set unknown parameter {} to {}", key.c_str(), value);
        return TP_ST_NOTFOUND;
    }

    int st = m_globalParameters[key]->Set(value);
    DCGM_LOG_DEBUG << "Set global parameter " << key << " -> " << value << ". st " << st;
    return st;
}

/*****************************************************************************/
int TestParameters::SetSubTestString(std::string const &subTest,
                                     std::string const &key,
                                     std::string const &value,
                                     bool create)
{
    std::map<std::string, std::map<std::string, std::unique_ptr<TestParameterValue>>>::iterator outerIt;

    outerIt = m_subTestParameters.find(subTest);
    if (outerIt == m_subTestParameters.end())
    {
        if (create)
        {
            return AddSubTestString(subTest, key, value);
        }
        else
        {
            DCGM_LOG_WARNING << "Tried to set unknown subtest " << subTest << "'s parameter " << key << " to " << value;
            return TP_ST_NOTFOUND;
        }
    }
    else if (outerIt->second.find(key) == outerIt->second.end())
    {
        if (create)
        {
            return AddSubTestString(subTest, key, value);
        }
        else
        {
            DCGM_LOG_WARNING << "Tried to set subtest " << subTest << "'s unknown parameter " << key << " to " << value;
            return TP_ST_NOTFOUND;
        }
    }

    return m_subTestParameters[subTest][key]->Set((std::string)value);
}

/*****************************************************************************/
int TestParameters::SetSubTestDouble(std::string const &subTest, std::string const &key, double value)
{
    std::map<std::string, std::map<std::string, std::unique_ptr<TestParameterValue>>>::iterator outerIt;

    outerIt = m_subTestParameters.find(subTest);
    if (outerIt == m_subTestParameters.end())
    {
        log_warning("Tried to set unknown subtest {}'s parameter {} to {}", subTest.c_str(), key.c_str(), value);
        return TP_ST_NOTFOUND;
    }

    auto innerIt = outerIt->second.find(key);
    if (innerIt == outerIt->second.end())
    {
        log_warning("Tried to set subtest {}'s unknown parameter {} to {}", subTest.c_str(), key.c_str(), value);
        return TP_ST_NOTFOUND;
    }

    innerIt->second->Set((double)value);
    return TP_ST_OK;
}

/*****************************************************************************/
std::string TestParameters::GetString(std::string_view key) const
{
    auto it = m_globalParameters.find(key);
    if (it == m_globalParameters.end())
    {
        log_warning("Tried to get unknown parameter {}", key);
        return "";
    }
    return it->second->GetString();
}

/*****************************************************************************/
bool TestParameters::bool_string_to_bool(std::string const &str)
{
    const char *cStr = str.c_str();
    char firstChar   = *cStr;

    if (str.size() < 1)
        return 0; /* Empty string is false */

    if (firstChar == 't' || firstChar == 'T' || firstChar == '1' || firstChar == 'Y' || firstChar == 'y')
        return 1;
    else
        return 0; /* Everything else is false */
}

/*****************************************************************************/
int TestParameters::GetBoolFromString(std::string const &key) const
{
    if (auto it = m_globalParameters.find(key); it != m_globalParameters.end())
    {
        std::string str = (*it).second->GetString();
        return bool_string_to_bool(str);
    }

    return 0;
}

/*****************************************************************************/
double TestParameters::GetDouble(std::string_view key) const
{
    auto it = m_globalParameters.find(key);
    if (it == m_globalParameters.end())
    {
        return 0.0;
    }
    return it->second->GetDouble();
}

/*****************************************************************************/
std::string TestParameters::GetSubTestString(std::string const &subTest, std::string const &key)
{
    return m_subTestParameters[subTest][key]->GetString();
}

/*****************************************************************************/
bool TestParameters::HasKey(const std::string &key) const
{
    return m_globalParameters.find(key) != m_globalParameters.end();
}

/*****************************************************************************/
double TestParameters::GetSubTestDouble(std::string const &subTest, std::string const &key)
{
    return m_subTestParameters[subTest][key]->GetDouble();
}

/*****************************************************************************/
int TestParameters::GetBoolFromSubTestString(std::string const &subTest, std::string const &key)
{
    std::string str = m_subTestParameters[subTest][key]->GetString();
    return bool_string_to_bool(str);
}

/*****************************************************************************/
int TestParameters::OverrideFrom(TestParameters *sourceTp)
{
    std::map<std::string, std::unique_ptr<TestParameterValue>>::iterator destIt;

    if (sourceTp == nullptr)
    {
        DCGM_LOG_ERROR << "Cannot override my test parameters with a null object";
        return TP_ST_BADPARAM;
    }

    /* Global parameters */
    for (auto &[name, value] : sourceTp->m_globalParameters)
    {
        destIt = m_globalParameters.find(name);
        if (destIt == m_globalParameters.end())
        {
            m_globalParameters[name] = std::make_unique<TestParameterValue>(*value);
            DCGM_LOG_DEBUG << "Added parameter " << name << "=" << value->GetString();
        }
        else
        {
            std::string const prev   = destIt->second->GetString();
            m_globalParameters[name] = std::make_unique<TestParameterValue>(*value);
            DCGM_LOG_DEBUG << "Overrode parameter " << name << " with value " << value->GetString() << " (previously "
                           << prev << ")";
        }
    }

    /* Subtest parameters */
    std::map<std::string, std::map<std::string, std::unique_ptr<TestParameterValue>>>::iterator outerDestIt;

    for (auto &[subtestName, paramMap] : sourceTp->m_subTestParameters)
    {
        for (auto &[name, value] : paramMap)
        {
            outerDestIt = m_subTestParameters.find(subtestName);
            if (outerDestIt != m_subTestParameters.end())
            {
                destIt = outerDestIt->second.find(name);
                if (destIt != outerDestIt->second.end())
                {
                    std::string const prev                 = m_subTestParameters[subtestName][name]->GetString();
                    m_subTestParameters[subtestName][name] = std::make_unique<TestParameterValue>(*value);
                    DCGM_LOG_DEBUG << "Overrode subtest " << subtestName << " parameter " << name << " with value "
                                   << value->GetString() << " (previously " << prev << ")";
                }
                else
                {
                    m_subTestParameters[subtestName][name] = std::make_unique<TestParameterValue>(*value);
                    DCGM_LOG_DEBUG << "Added subtest " << subtestName << " parameter " << name << "="
                                   << value->GetString();
                }
            }
            else
            {
                m_subTestParameters[subtestName][name] = std::make_unique<TestParameterValue>(*value);
                DCGM_LOG_DEBUG << "Added subtest " << subtestName << " parameter " << name << "=" << value->GetString();
            }
        }
    }

    return TP_ST_OK;
}

/*****************************************************************************/
int TestParameters::OverrideFromString(const std::string &name, const std::string &value)
{
    int rc = this->SetString(name, value, true);

    if (rc == TP_ST_NOTFOUND)
    {
        // If name has a '.' this could be a subtest parameter
        size_t dot = name.find('.');
        if (dot != std::string::npos)
        {
            std::string subtestName(name.substr(0, dot));
            std::string key(name.substr(dot + 1));

            rc = this->SetSubTestString(subtestName, key, value, true);
        }
        else
        {
            rc = AddString(name, value);
        }
    }

    return rc;
}

/*****************************************************************************/
int TestParameters::SetFromStruct(unsigned int numParameters, const dcgmDiagPluginTestParameter_t *tpStruct)
{
    int rc = TP_ST_OK;
    for (unsigned int i = 0; i < numParameters; i++)
    {
        switch (tpStruct[i].type)
        {
            case DcgmPluginParamInt:
            case DcgmPluginParamFloat:
            case DcgmPluginParamString:
            case DcgmPluginParamBool:
            {
                int tmpRc = this->OverrideFromString(tpStruct[i].parameterName, tpStruct[i].parameterValue);
                if (rc == TP_ST_OK)
                {
                    rc = tmpRc;
                }
                break;
            }
            default:
            {
                rc = TP_ST_BADPARAM;
                DCGM_LOG_ERROR << "Cannot set parameter " << tpStruct[i].parameterName << "="
                               << tpStruct[i].parameterValue << " due to unknown type " << tpStruct[i].type;
            }
        }
    }

    return rc;
}

/*****************************************************************************/
int TestParameters::SetStructValue(TestParameterValue *tpv, dcgmDiagPluginTestParameter_t &param) const
{
    if (tpv == nullptr)
    {
        DCGM_LOG_DEBUG << "Null parameter sent to " << __func__ << ", cannot process it!";
        return TP_ST_BADPARAM;
    }

    int type = tpv->GetValueType();

    switch (type)
    {
        case TP_T_STRING:
        {
            param.type = DcgmPluginParamString;
            snprintf(param.parameterValue, sizeof(param.parameterValue), "%s", tpv->GetString().c_str());
            break;
        }
        case TP_T_DOUBLE:
        {
            param.type = DcgmPluginParamFloat;
            SafeCopyTo(param.parameterValue, tpv->GetString().c_str());
            break;
        }

        default:
        {
            // Should never get here
            DCGM_LOG_DEBUG << "Cannot process parameter type '" << type << "' for sending to the plugin.";
            return TP_ST_BADPARAM;
        }
    }

    return TP_ST_OK;
}

/*****************************************************************************/
std::vector<dcgmDiagPluginTestParameter_t> TestParameters::GetParametersAsStruct() const
{
    std::vector<dcgmDiagPluginTestParameter_t> params;

    for (auto &[name, value] : m_globalParameters)
    {
        dcgmDiagPluginTestParameter_t param = {};
        snprintf(param.parameterName, sizeof(param.parameterName), "%s", name.c_str());
        if (SetStructValue(value.get(), param) != TP_ST_OK)
        {
            DCGM_LOG_ERROR << "Unable to send parameter '" << name << "' to the plugin.";
            continue;
        }

        params.push_back(param);
    }

    for (auto &[name, subtestMap] : m_subTestParameters)
    {
        for (auto &[subtestName, value] : subtestMap)
        {
            dcgmDiagPluginTestParameter_t param = {};
            snprintf(param.parameterName, sizeof(param.parameterName), "%s.%s", name.c_str(), subtestName.c_str());

            if (SetStructValue(value.get(), param) != TP_ST_OK)
            {
                DCGM_LOG_ERROR << "Unable to send parameter '" << name << "' to the plugin.";
                continue;
            }

            params.push_back(param);
        }
    }

    return params;
}

void OverwriteTestParamtersIfAny(TestParameters *tp,
                                 std::string const &testName,
                                 std::map<std::string, std::map<std::string, std::string>> const &userParams)
{
    auto it = userParams.find(testName);
    if (it == userParams.end())
    {
        return;
    }

    std::map<std::string, std::string> const &paramsForThisTest = it->second;
    for (std::map<std::string, std::string>::const_iterator paramsIt = paramsForThisTest.cbegin();
         paramsIt != paramsForThisTest.cend();
         paramsIt++)
    {
        tp->OverrideFromString(paramsIt->first, paramsIt->second);
    }
}
