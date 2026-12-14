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

#![allow(
    dead_code,
    reason = "testing code"
)]

/// C logging callback that receives a borrowed [`Record`] valid only for the duration of the call.
pub type LoggerCallbackFp = unsafe extern "C" fn(arg1: *const Record);
/// Optional host-engine appender callback passed to the plugin at initialization.
#[allow(non_camel_case_types, reason = "mimicking nvvs plugin code")]
pub type hostEngineAppenderCallbackFp_t = ::std::option::Option<LoggerCallbackFp>;

#[repr(C)]
#[derive(Debug, Copy, Clone, Hash)]
/// C-layout log record passed to the host callback.
pub struct Record {
    /// NUL-terminated log message.
    pub message: *const ::std::os::raw::c_char,
    /// NUL-terminated name of the emitting function or module.
    pub func: *const ::std::os::raw::c_char,
    /// NUL-terminated source file path.
    pub file: *const ::std::os::raw::c_char,
    /// Optional associated object pointer (unused here, null).
    pub object: *const ::std::os::raw::c_void,
    /// Source line number.
    pub line: usize,
    /// Id of the emitting thread.
    pub tid: ::std::os::raw::c_uint,
    /// Severity value derived from the record level.
    pub severity: u32,
    /// Timestamp in milliseconds since the Unix epoch.
    pub time: usize,
}
