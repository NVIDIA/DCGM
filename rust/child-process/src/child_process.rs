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

//! Child process spawning, supervision, and FD3/FD4 protocol handling.

use std::collections::BTreeMap;
use std::ffi::{CString, NulError, OsString};
use std::fmt;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::time::Duration;

use dcgm_logging::{debug, error};
use tokio::io::AsyncRead;
use tokio::net::unix::pipe::Receiver as PipeReceiver;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::codec::{FramedRead, LengthDelimitedCodec};

use crate::child_waiter::ChildWaiter;
use crate::framed_stream;

/// File descriptor number on which the child writes framed data messages (FD3).
const CHILD_DATA_FD: i32 = 3;
/// File descriptor number on which the child writes framed heartbeats (FD4).
const CHILD_HEARTBEAT_FD: i32 = 4;
/// `PATH` value used when the child environment is cleared.
const DEFAULT_PATH_ENV: &str = "/usr/bin:/bin:/usr/sbin:/sbin";
/// Default capacity of the bounded queue carrying FD3 messages to the receiver.
const DEFAULT_FD3_MESSAGE_QUEUE_CAPACITY: usize = 64;
/// Default interval between checks of the stop-requested callback.
const DEFAULT_STOP_CHECK_INTERVAL: Duration = Duration::from_millis(100);
// Matches C++ ChildProcess::Kill(sigTermTimeoutSec=10) and the post-SIGKILL Wait(1s)
// in common/ChildProcess/ChildProcess.cpp.
/// Default time to wait for the child to exit after `SIGTERM` before sending `SIGKILL`.
const DEFAULT_SIGTERM_GRACE: Duration = Duration::from_secs(10);
/// Default time to wait for the child to exit after `SIGKILL`.
const DEFAULT_SIGKILL_GRACE: Duration = Duration::from_secs(1);

/// Errors produced while launching or supervising a child process.
#[derive(Debug)]
pub enum ChildProcessError {
    /// Tokio runtime creation failed.
    RuntimeCreationFailed(std::io::Error),
    /// The child binary could not be spawned.
    SpawnFailed(std::io::Error),
    /// The dedicated child-wait thread could not be started.
    WaiterSpawnFailed(std::io::Error),
    /// A Unix pipe for FD3 or FD4 could not be created.
    PipeCreationFailed(std::io::Error),
    /// A pipe file descriptor could not be registered with Tokio.
    PipeRegistrationFailed(std::io::Error),
    /// The checked binary file descriptor could not be duplicated for `fexecve`.
    BinaryFdDuplicationFailed(std::io::Error),
    /// A configuration string contained an interior NUL byte.
    InvalidCString {
        /// Name of the string field that was invalid.
        which: &'static str,
        /// Underlying [`NulError`].
        source: NulError,
    },
    /// A stdout or stderr log file could not be opened.
    LogFileOpenFailed {
        /// Which log stream failed (`"stdout"` or `"stderr"`).
        which: &'static str,
        /// Path that could not be opened.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
}

impl fmt::Display for ChildProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RuntimeCreationFailed(err) => {
                write!(f, "failed to create child process runtime: {err}")
            }
            Self::SpawnFailed(err) => write!(f, "failed to spawn process: {err}"),
            Self::WaiterSpawnFailed(err) => write!(f, "failed to spawn child wait thread: {err}"),
            Self::PipeCreationFailed(err) => write!(f, "failed to create pipe: {err}"),
            Self::PipeRegistrationFailed(err) => write!(f, "failed to register pipe with runtime: {err}"),
            Self::BinaryFdDuplicationFailed(err) => {
                write!(f, "failed to duplicate binary file descriptor: {err}")
            }
            Self::InvalidCString { which, source } => write!(f, "invalid {which}: {source}"),
            Self::LogFileOpenFailed { which, path, source } => {
                write!(f, "failed to open {which} log file {}: {source}", path.display())
            }
        }
    }
}

/// Destination files for the child's stdout and stderr.
#[derive(Debug, Clone)]
pub struct LogPaths {
    /// Path written to the child's stdout.
    pub stdout: PathBuf,
    /// Path written to the child's stderr.
    pub stderr: PathBuf,
    /// When `true`, append to existing files instead of truncating them.
    pub append: bool,
}

impl LogPaths {
    /// Creates log paths that truncate existing files.
    #[must_use]
    pub const fn create(stdout: PathBuf, stderr: PathBuf) -> Self {
        Self {
            stdout,
            stderr,
            append: false,
        }
    }

    /// Creates log paths that append to existing files.
    #[must_use]
    pub const fn append(stdout: PathBuf, stderr: PathBuf) -> Self {
        Self {
            stdout,
            stderr,
            append: true,
        }
    }
}

/// Configuration for spawning and supervising a child process.
pub struct ChildProcessConfig {
    /// Binary to execute, either by path or pre-opened file descriptor.
    pub binary: ChildProcessBinary,
    /// Command-line arguments passed to the child.
    pub args: Vec<String>,
    /// stdout/stderr redirection targets.
    pub log_paths: LogPaths,
    /// When `true`, clear the environment before applying [`Self::environment`].
    pub clear_environment: bool,
    /// Extra environment variables applied after optional clearing.
    pub environment: Vec<(OsString, OsString)>,
    /// Maximum interval between FD4 heartbeats before the child is killed.
    pub heartbeat_timeout: Duration,
    /// When `true`, ignore missing heartbeats.
    pub heartbeat_disabled: bool,
    /// Capacity of the bounded FD3 message queue.
    pub fd3_message_queue_capacity: usize,
    /// Optional callback polled to request early termination.
    pub stop_requested: Option<Box<dyn Fn() -> bool + Send + Sync>>,
    /// Interval between [`Self::stop_requested`] polls.
    pub stop_check_interval: Duration,
    /// Grace period between SIGTERM and SIGKILL when terminating the child.
    /// `None` skips SIGTERM entirely and goes straight to SIGKILL.
    pub sigterm_grace: Option<Duration>,
    /// Time to wait for the child to exit after SIGKILL before giving up.
    pub sigkill_grace: Duration,
}

/// Binary source for spawning a child process.
#[derive(Debug)]
pub enum ChildProcessBinary {
    /// Execute the binary at this filesystem path.
    Path(PathBuf),
    /// Execute using a pre-validated `O_PATH` descriptor and its canonical path.
    Fd {
        /// Open file descriptor passed to `fexecve`.
        fd: OwnedFd,
        /// Canonical path used only for error reporting and argv[0].
        binary_path: PathBuf,
    },
}

impl ChildProcessConfig {
    /// Builds a configuration that executes `binary_path` on disk.
    #[must_use]
    pub fn new(binary_path: impl Into<PathBuf>, args: impl Into<Vec<String>>, log_paths: LogPaths) -> Self {
        Self {
            binary: ChildProcessBinary::Path(binary_path.into()),
            args: args.into(),
            log_paths,
            clear_environment: true,
            environment: Vec::new(),
            heartbeat_timeout: Duration::from_mins(1),
            heartbeat_disabled: false,
            fd3_message_queue_capacity: DEFAULT_FD3_MESSAGE_QUEUE_CAPACITY,
            stop_requested: None,
            stop_check_interval: DEFAULT_STOP_CHECK_INTERVAL,
            sigterm_grace: Some(DEFAULT_SIGTERM_GRACE),
            sigkill_grace: DEFAULT_SIGKILL_GRACE,
        }
    }

    /// Builds a configuration that executes a pre-opened binary descriptor.
    #[must_use]
    pub fn new_from_fd(
        binary_path: impl Into<PathBuf>,
        binary_fd: OwnedFd,
        args: impl Into<Vec<String>>,
        log_paths: LogPaths,
    ) -> Self {
        Self {
            binary: ChildProcessBinary::Fd {
                fd: binary_fd,
                binary_path: binary_path.into(),
            },
            args: args.into(),
            log_paths,
            clear_environment: true,
            environment: Vec::new(),
            heartbeat_timeout: Duration::from_mins(1),
            heartbeat_disabled: false,
            fd3_message_queue_capacity: DEFAULT_FD3_MESSAGE_QUEUE_CAPACITY,
            stop_requested: None,
            stop_check_interval: DEFAULT_STOP_CHECK_INTERVAL,
            sigterm_grace: Some(DEFAULT_SIGTERM_GRACE),
            sigkill_grace: DEFAULT_SIGKILL_GRACE,
        }
    }
}

/// Receives FD3 messages while a child process is running.
pub trait Fd3MessageHandler {
    /// Handles one length-delimited FD3 payload.
    fn handle_fd3_message(&mut self, message: Vec<u8>);
}

impl<F> Fd3MessageHandler for F
where
    F: FnMut(Vec<u8>),
{
    fn handle_fd3_message(&mut self, message: Vec<u8>) {
        self(message);
    }
}

/// Interface for code that launches and supervises child processes.
#[cfg_attr(feature = "mock", mockall::automock)]
pub trait ChildProcessRunner {
    /// Runs the child process described by `config` to completion.
    ///
    /// FD3 messages are delivered to `fd3_message_handler` as they arrive.
    ///
    /// # Errors
    ///
    /// Returns any error produced while setting up, spawning, or supervising the
    /// child process.
    ///
    /// # Panics
    ///
    /// The production implementation creates and blocks on a Tokio runtime, so
    /// it panics if called from within an existing Tokio runtime. Async callers
    /// should use [`run_child`] directly.
    fn run_child_blocking(
        &self,
        config: ChildProcessConfig,
        fd3_message_handler: &mut dyn Fd3MessageHandler,
    ) -> Result<ChildExitStatus, ChildProcessError>;
}

/// Production child process runner.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealChildProcessRunner;

impl ChildProcessRunner for RealChildProcessRunner {
    fn run_child_blocking(
        &self,
        config: ChildProcessConfig,
        fd3_message_handler: &mut dyn Fd3MessageHandler,
    ) -> Result<ChildExitStatus, ChildProcessError> {
        run_child_blocking(config, fd3_message_handler)
    }
}

/// Running child process output.
#[derive(Debug)]
pub struct ChildOutput {
    /// Bounded queue of framed messages read from the child's FD3.
    fd3_messages: mpsc::Receiver<Vec<u8>>,
    /// Supervisor task that resolves to the child's final status.
    completion: JoinHandle<ChildExitStatus>,
}

impl ChildOutput {
    /// Receives the next FD3 message, or `None` after the process supervisor has finished.
    pub async fn next_fd3_message(&mut self) -> Option<Vec<u8>> {
        self.fd3_messages.recv().await
    }

    /// Waits for the child process to finish.
    ///
    /// Any unread FD3 messages are drained and discarded so the bounded queue
    /// cannot block process completion. If process completion is already
    /// available, unread FD3 messages are left for the receiver drop path.
    pub async fn wait(self) -> ChildExitStatus {
        let Self {
            mut fd3_messages,
            mut completion,
        } = self;

        if let Some(status) = Self::drain_fd3_messages(&mut fd3_messages, &mut completion).await {
            return status;
        }

        Self::join_completion(completion).await
    }

    /// Discards FD3 messages until the supervisor task completes, returning its status.
    /// Returns `None` if the message channel closes first.
    async fn drain_fd3_messages(
        fd3_messages: &mut mpsc::Receiver<Vec<u8>>,
        completion: &mut JoinHandle<ChildExitStatus>,
    ) -> Option<ChildExitStatus> {
        loop {
            tokio::select! {
                biased;

                status = &mut *completion => return Some(Self::status_from_completion(status)),

                message = fd3_messages.recv() => {
                    message?;
                }
            }
        }
    }

    /// Awaits the supervisor task and converts its result into a status.
    async fn join_completion(completion: JoinHandle<ChildExitStatus>) -> ChildExitStatus {
        Self::status_from_completion(completion.await)
    }

    /// Maps the supervisor task's join result to a status, recording a protocol
    /// error if the task panicked or was cancelled.
    fn status_from_completion(result: Result<ChildExitStatus, tokio::task::JoinError>) -> ChildExitStatus {
        match result {
            Ok(status) => status,
            Err(err) => ChildExitStatus {
                protocol_error: Some(format!("child supervisor task failed: {err}")),
                ..ChildExitStatus::default()
            },
        }
    }
}

/// Final status from a completed supervised process.
#[derive(Debug, Default)]
pub struct ChildExitStatus {
    /// Process exit code, if the child exited normally.
    pub exit_code: Option<i32>,
    /// Number of FD4 heartbeats observed before completion.
    pub heartbeat_count: u32,
    /// `true` when the child was killed for missing heartbeats.
    pub timed_out: bool,
    /// `true` when [`ChildProcessConfig::stop_requested`] triggered termination.
    pub stop_requested: bool,
    /// Non-fatal protocol or supervisor error, if any.
    pub protocol_error: Option<String>,
}

/// Spawns a child binary with FD3/FD4 pipes and starts supervising it.
///
/// stdout and stderr are sent directly to the files in [`LogPaths`]. FD3 is
/// interpreted as a length-delimited data stream delivered through a bounded
/// queue. FD4 is interpreted as a length-delimited heartbeat stream.
///
/// This function must be called from within a Tokio runtime.
///
/// # Errors
///
/// Returns [`ChildProcessError::LogFileOpenFailed`] if either log file cannot
/// be opened, [`ChildProcessError::PipeCreationFailed`] if pipe creation fails,
/// [`ChildProcessError::PipeRegistrationFailed`] if the pipe cannot be registered
/// with Tokio, or [`ChildProcessError::SpawnFailed`] if the binary cannot be spawned.
pub fn run_child(config: ChildProcessConfig) -> Result<ChildOutput, ChildProcessError> {
    // Best-effort: re-assert subreaper status before each spawn. The result is
    // intentionally dropped — the spawn itself proceeds either way.
    #[cfg(feature = "subreaper")]
    let _ = crate::subreaper::ensure_child_subreaper();

    let stdout_file = open_log_file(&config.log_paths.stdout, config.log_paths.append).map_err(|source| {
        ChildProcessError::LogFileOpenFailed {
            which: "stdout",
            path: config.log_paths.stdout.clone(),
            source,
        }
    })?;
    let stderr_file = open_log_file(&config.log_paths.stderr, config.log_paths.append).map_err(|source| {
        ChildProcessError::LogFileOpenFailed {
            which: "stderr",
            path: config.log_paths.stderr.clone(),
            source,
        }
    })?;

    let (fd3_read, fd3_write) = create_pipe().map_err(ChildProcessError::PipeCreationFailed)?;
    let (fd4_read, fd4_write) = create_pipe().map_err(ChildProcessError::PipeCreationFailed)?;

    let fd3_write_raw = fd3_write.as_raw_fd();
    let fd4_write_raw = fd4_write.as_raw_fd();
    let fd3_async = PipeReceiver::from_owned_fd(fd3_read).map_err(ChildProcessError::PipeRegistrationFailed)?;
    let fd4_async = PipeReceiver::from_owned_fd(fd4_read).map_err(ChildProcessError::PipeRegistrationFailed)?;

    let mut cmd = match &config.binary {
        ChildProcessBinary::Path(path) => Command::new(path.as_path()),
        ChildProcessBinary::Fd { binary_path, .. } => Command::new(binary_path.as_path()),
    };
    cmd.args(&config.args);
    if config.clear_environment {
        cmd.env_clear();
        cmd.env("PATH", DEFAULT_PATH_ENV);
    }
    for (name, value) in &config.environment {
        cmd.env(name, value);
    }
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::from(stdout_file));
    cmd.stderr(std::process::Stdio::from(stderr_file));

    let child = spawn_command(cmd, &config, fd3_write_raw, fd4_write_raw)?;

    drop(fd3_write);
    drop(fd4_write);

    // Observe the child's exit off tokio's process reaper so that supervision
    // works even when another runtime in this process owns SIGCHLD (see
    // `child_waiter`).
    let mut waiter = ChildWaiter::spawn(child).map_err(ChildProcessError::WaiterSpawnFailed)?;

    let (fd3_messages_sender, fd3_messages) = mpsc::channel(config.fd3_message_queue_capacity.max(10));
    let completion = tokio::spawn(async move {
        let mut fd3_framed = framed_stream::framed_reader(fd3_async);
        let mut fd4_framed = framed_stream::framed_reader(fd4_async);
        let mut status = ChildExitStatus::default();

        supervise_loop(
            &mut waiter,
            &mut fd3_framed,
            &mut fd4_framed,
            fd3_messages_sender,
            &config,
            &mut status,
        )
        .await;

        status
    });

    Ok(ChildOutput {
        fd3_messages,
        completion,
    })
}

/// Runs [`run_child`] on a current-thread Tokio runtime.
///
/// FD3 messages are delivered to `fd3_message_handler` as they arrive.
///
/// # Errors
///
/// Returns [`ChildProcessError::RuntimeCreationFailed`] if the runtime cannot be
/// created, or any error returned by [`run_child`].
///
/// # Panics
///
/// Panics if called from within an existing Tokio runtime. Async callers should
/// use [`run_child`] directly.
pub fn run_child_blocking(
    config: ChildProcessConfig,
    fd3_message_handler: &mut dyn Fd3MessageHandler,
) -> Result<ChildExitStatus, ChildProcessError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(ChildProcessError::RuntimeCreationFailed)?;
    runtime.block_on(async {
        let mut child_output = run_child(config)?;
        while let Some(message) = child_output.next_fd3_message().await {
            fd3_message_handler.handle_fd3_message(message);
        }
        Ok(child_output.wait().await)
    })
}

/// Permissions for log files: the owner (service account) may read and write,
/// its group may read, others get nothing. Applied to new files and the most
/// permissive mode accepted for existing ones.
const LOG_FILE_MODE: u32 = 0o640;

/// Opens (creating if needed) a log file for use as the child's stdout/stderr.
///
/// Refuses symlinks and non-regular files, validates permissions against
/// [`LOG_FILE_MODE`], and truncates the file unless `append` is set.
fn open_log_file(path: &Path, append: bool) -> Result<std::fs::File, std::io::Error> {
    // O_NOFOLLOW refuses a symlink in the final path component, so a less
    // privileged owner of the log directory cannot redirect a privileged
    // create/truncate to an arbitrary file. O_NONBLOCK keeps a planted FIFO
    // from blocking the open. Truncation is deferred until the opened file is
    // known to be a regular file, so O_TRUNC never acts on an unvalidated
    // target.
    let mut flags = nix::fcntl::OFlag::O_WRONLY
        | nix::fcntl::OFlag::O_CREAT
        | nix::fcntl::OFlag::O_NOFOLLOW
        | nix::fcntl::OFlag::O_NONBLOCK
        | nix::fcntl::OFlag::O_CLOEXEC;
    if append {
        flags |= nix::fcntl::OFlag::O_APPEND;
    }
    let fd = nix::fcntl::open(
        path,
        flags,
        nix::sys::stat::Mode::from_bits_truncate(LOG_FILE_MODE),
    )
    .map_err(std::io::Error::from)?;
    let file = std::fs::File::from(fd);

    dcgm_utils::file_permission::validate_file_permission(&file, LOG_FILE_MODE)?;

    // The file is inherited as the child's stdout/stderr, which must be blocking.
    let flags = nix::fcntl::fcntl(&file, nix::fcntl::FcntlArg::F_GETFL).map_err(std::io::Error::from)?;
    let flags = nix::fcntl::OFlag::from_bits_retain(flags) & !nix::fcntl::OFlag::O_NONBLOCK;
    nix::fcntl::fcntl(&file, nix::fcntl::FcntlArg::F_SETFL(flags)).map_err(std::io::Error::from)?;

    if !append {
        file.set_len(0)?;
    }
    Ok(file)
}

/// Creates a close-on-exec pipe, returning the `(read, write)` ends.
fn create_pipe() -> Result<(OwnedFd, OwnedFd), std::io::Error> {
    // Create pipes with O_CLOEXEC so unrelated children spawned concurrently
    // by the same parent do not inherit these FDs. The intended child of this
    // spawn picks them up via the `dup2` in `setup_child_fds` (which clears
    // FD_CLOEXEC on FD3/FD4), so the receiving binary still sees them open.
    nix::unistd::pipe2(nix::fcntl::OFlag::O_CLOEXEC).map_err(std::io::Error::from)
}

/// Spawns `cmd`, installing a `pre_exec` hook that maps the pipe write ends to
/// FD3/FD4 and, for fd-backed binaries, runs the binary with `fexecve`.
fn spawn_command(
    cmd: Command,
    config: &ChildProcessConfig,
    fd3_write_raw: i32,
    fd4_write_raw: i32,
) -> Result<std::process::Child, ChildProcessError> {
    match &config.binary {
        ChildProcessBinary::Path(_) => spawn_with_pre_exec(cmd, move || setup_child_fds(fd3_write_raw, fd4_write_raw)),
        ChildProcessBinary::Fd { fd, binary_path } => {
            let fexecve = FexecveCommand::new(fd.as_fd(), binary_path, config)?;
            spawn_with_pre_exec(cmd, move || {
                setup_child_fds(fd3_write_raw, fd4_write_raw)?;
                fexecve.exec()
            })
        }
    }
}

/// Spawns `cmd` with `pre_exec` registered to run in the child between fork and exec.
fn spawn_with_pre_exec<F>(mut cmd: Command, pre_exec: F) -> Result<std::process::Child, ChildProcessError>
where
    F: FnMut() -> std::io::Result<()> + Send + Sync + 'static,
{
    // SAFETY: `pre_exec` runs after fork and before exec in the child process.
    // The installed closure calls only async-signal-safe fd operations and, for
    // fd-backed binaries, `fexecve`, which replaces the process on success.
    unsafe { cmd.pre_exec(pre_exec) };
    cmd.spawn().map_err(ChildProcessError::SpawnFailed)
}

/// Arguments for `fexecve`, fully prepared before fork so the post-fork path
/// performs no allocation.
struct FexecveCommand {
    /// Duplicate of the executable's file descriptor.
    fd: OwnedFd,
    /// Owns the argument strings referenced by `argv_ptrs`.
    _argv: Vec<CString>,
    /// Null-terminated `argv` pointer array.
    argv_ptrs: Vec<*const libc::c_char>,
    /// Owns the `NAME=value` strings referenced by `env_ptrs`.
    _env: Vec<CString>,
    /// Null-terminated `envp` pointer array.
    env_ptrs: Vec<*const libc::c_char>,
}

// SAFETY: Pointer fields refer to immutable buffers owned by `_argv` and `_env`.
// The buffers are built before fork and are not mutated while the pre_exec
// closure uses them.
unsafe impl Send for FexecveCommand {}
// SAFETY: See the `Send` impl; all pointed-to data is immutable for the
// lifetime of the command.
unsafe impl Sync for FexecveCommand {}

impl FexecveCommand {
    /// Prepares an `fexecve` invocation of `binary_fd` using the arguments and
    /// environment from `config`.
    fn new(
        binary_fd: BorrowedFd<'_>,
        binary_path: &Path,
        config: &ChildProcessConfig,
    ) -> Result<Self, ChildProcessError> {
        let fd = duplicate_binary_fd_for_exec(binary_fd)?;
        let argv = build_fexecve_argv(binary_path, &config.args)?;
        let argv_ptrs = cstring_ptrs(&argv);
        let env = build_fexecve_env(config)?;
        let env_ptrs = cstring_ptrs(&env);

        Ok(Self {
            fd,
            _argv: argv,
            argv_ptrs,
            _env: env,
            env_ptrs,
        })
    }

    /// Replaces the current process image via `fexecve`; only returns on failure.
    fn exec(&self) -> std::io::Result<()> {
        // Runs in the child after fork (via `pre_exec`); this fd is a post-fork duplicate,
        // so clearing FD_CLOEXEC here does not affect the parent's copy. Required so
        // `fexecve` can keep the executable fd open through exec, which in turn is needed
        // to execute shebang scripts from an fd-backed binary.
        // SAFETY: `fcntl(F_SETFD)` only modifies flags on a valid fd in the child.
        if unsafe { libc::fcntl(self.fd.as_raw_fd(), libc::F_SETFD, 0) } == -1 {
            return Err(std::io::Error::last_os_error());
        }

        // SAFETY: `fd` is a valid executable fd, and argv/env pointer arrays
        // are null-terminated and point to live `CString` buffers owned by self.
        let result = unsafe { libc::fexecve(self.fd.as_raw_fd(), self.argv_ptrs.as_ptr(), self.env_ptrs.as_ptr()) };
        if result == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
}

/// Builds `argv` as C strings: `binary_path` followed by `args`.
fn build_fexecve_argv(binary_path: &Path, args: &[String]) -> Result<Vec<CString>, ChildProcessError> {
    let mut arguments = Vec::with_capacity(args.len() + 1);
    arguments.push(cstring_from_bytes(binary_path.as_os_str().as_bytes(), "argv[0]")?);
    for arg in args {
        arguments.push(cstring_from_bytes(arg.as_bytes(), "argument")?);
    }
    Ok(arguments)
}

/// Builds `envp` as `NAME=value` C strings, applying `config.environment` on top
/// of either the inherited environment or a minimal one if it is cleared.
fn build_fexecve_env(config: &ChildProcessConfig) -> Result<Vec<CString>, ChildProcessError> {
    let mut env = BTreeMap::new();
    if config.clear_environment {
        env.insert(OsString::from("PATH"), OsString::from(DEFAULT_PATH_ENV));
    } else {
        env.extend(std::env::vars_os());
    }
    for (name, value) in &config.environment {
        env.insert(name.clone(), value.clone());
    }

    env.into_iter()
        .map(|(name, value)| {
            let mut item = Vec::new();
            item.extend_from_slice(name.as_os_str().as_bytes());
            item.push(b'=');
            item.extend_from_slice(value.as_os_str().as_bytes());
            cstring_from_bytes(&item, "environment variable")
        })
        .collect()
}

/// Converts `bytes` to a [`CString`], reporting `which` on an interior NUL.
fn cstring_from_bytes(bytes: &[u8], which: &'static str) -> Result<CString, ChildProcessError> {
    CString::new(bytes).map_err(|source| ChildProcessError::InvalidCString { which, source })
}

/// Returns a null-terminated pointer array into `values`.
fn cstring_ptrs(values: &[CString]) -> Vec<*const libc::c_char> {
    let mut ptrs: Vec<_> = values.iter().map(|value| value.as_ptr()).collect();
    ptrs.push(ptr::null());
    ptrs
}

/// Duplicates `fd` to a close-on-exec descriptor above the reserved FD3/FD4 slots.
fn duplicate_binary_fd_for_exec(fd: BorrowedFd<'_>) -> Result<OwnedFd, ChildProcessError> {
    // Keep the executable fd away from FD3/FD4, which are reserved for child
    // protocol streams and are reassigned in `pre_exec`.
    // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` only reads the valid borrowed fd and
    // returns a new descriptor on success.
    let duplicated_fd = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, CHILD_HEARTBEAT_FD + 1) };
    if duplicated_fd == -1 {
        return Err(ChildProcessError::BinaryFdDuplicationFailed(
            std::io::Error::last_os_error(),
        ));
    }

    // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` returned a new fd owned by this process.
    // FD_CLOEXEC is cleared in the child immediately before `fexecve`.
    Ok(unsafe { OwnedFd::from_raw_fd(duplicated_fd) })
}

/// Runs in the child before exec: places the pipe write ends on FD3 and FD4 and
/// closes the original descriptors.
fn setup_child_fds(fd3_write_raw: i32, fd4_write_raw: i32) -> std::io::Result<()> {
    // Move source fds out of the way if they collide with target slots.
    let fd3_write_raw = move_if_reserved_child_fd(fd3_write_raw)?;
    let fd4_write_raw = move_if_reserved_child_fd(fd4_write_raw)?;

    // SAFETY: `dup2` is async-signal-safe and `fd3_write_raw` is a valid pipe fd.
    if unsafe { libc::dup2(fd3_write_raw, CHILD_DATA_FD) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `dup2` is async-signal-safe and `fd4_write_raw` is a valid pipe fd.
    if unsafe { libc::dup2(fd4_write_raw, CHILD_HEARTBEAT_FD) } == -1 {
        return Err(std::io::Error::last_os_error());
    }

    close_original_fd(fd3_write_raw);
    close_original_fd(fd4_write_raw);

    Ok(())
}

/// Moves `fd` above the reserved FD3/FD4 slots if it occupies one of them,
/// returning the (possibly new) descriptor.
fn move_if_reserved_child_fd(fd: i32) -> std::io::Result<i32> {
    if fd != CHILD_DATA_FD && fd != CHILD_HEARTBEAT_FD {
        return Ok(fd);
    }

    // SAFETY: `fcntl(F_DUPFD)` is async-signal-safe. The returned descriptor is
    // above the reserved child fd slots.
    let moved_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD, CHILD_HEARTBEAT_FD + 1) };
    if moved_fd == -1 {
        return Err(std::io::Error::last_os_error());
    }

    // SAFETY: `close` is async-signal-safe and `moved_fd` now owns the stream
    // that previously used `fd`.
    unsafe { libc::close(fd) };
    Ok(moved_fd)
}

/// Closes `original_fd` unless it is itself FD3 or FD4.
fn close_original_fd(original_fd: i32) {
    if original_fd != CHILD_DATA_FD && original_fd != CHILD_HEARTBEAT_FD {
        // SAFETY: `close` is async-signal-safe and the duplicated fd owns the
        // child-side stream.
        unsafe { libc::close(original_fd) };
    }
}

/// Reads the next frame from `framed` as an owned buffer.
async fn next_frame<R: AsyncRead + Unpin>(
    framed: &mut FramedRead<R, LengthDelimitedCodec>,
) -> Option<Result<Vec<u8>, std::io::Error>> {
    use futures::StreamExt;
    StreamExt::next(framed)
        .await
        .map(|result| result.map(|frame| frame.to_vec()))
}

/// Terminate the supervised child: SIGTERM with a grace window, then SIGKILL
/// with a second grace window. Mirrors `ChildProcess::Kill` in
/// `common/ChildProcess/ChildProcess.cpp`. The SIGTERM phase is skipped
/// when [`ChildProcessConfig::sigterm_grace`] is `None`.
async fn graceful_kill(waiter: &mut ChildWaiter, config: &ChildProcessConfig, output: &mut ChildExitStatus) {
    let pid = waiter.pid();

    if let Some(grace) = config.sigterm_grace {
        // Skip signalling if the child already exited: its PID may have been
        // reaped (and possibly recycled) by the wait thread.
        if let Some(exit) = waiter.try_exited() {
            output.exit_code = exit.code;
            return;
        }
        send_signal(pid, libc::SIGTERM);
        if let Ok(exit) = tokio::time::timeout(grace, waiter.wait()).await {
            output.exit_code = exit.code;
            return;
        }
    }

    if let Some(exit) = waiter.try_exited() {
        output.exit_code = exit.code;
        return;
    }
    send_signal(pid, libc::SIGKILL);
    if let Ok(exit) = tokio::time::timeout(config.sigkill_grace, waiter.wait()).await {
        output.exit_code = exit.code;
        return;
    }

    let msg = "child did not exit after SIGKILL";
    output.protocol_error = Some(
        output
            .protocol_error
            .take()
            .map_or_else(|| msg.to_string(), |prev| format!("{prev}; {msg}")),
    );
}

/// Sends `sig` to `pid`, ignoring errors.
fn send_signal(pid: libc::pid_t, sig: libc::c_int) {
    // SAFETY: `kill(2)` reads the two scalar arguments; no memory access.
    // ESRCH (child already exited) is benign and ignored; the wait thread
    // reaps whatever status the kernel has.
    unsafe { libc::kill(pid, sig) };
}

/// Supervises the child until it exits or is killed.
///
/// Forwards FD3 messages to `fd3_messages`, counts FD4 heartbeats, and kills the
/// child on a heartbeat timeout, framing error, closed receiver, or stop
/// request, recording the outcome in `output`.
async fn supervise_loop<R1, R2>(
    waiter: &mut ChildWaiter,
    fd3_framed: &mut FramedRead<R1, LengthDelimitedCodec>,
    fd4_framed: &mut FramedRead<R2, LengthDelimitedCodec>,
    fd3_messages: mpsc::Sender<Vec<u8>>,
    config: &ChildProcessConfig,
    output: &mut ChildExitStatus,
) where
    R1: AsyncRead + Send + Unpin,
    R2: AsyncRead + Send + Unpin,
{
    use tokio::time::{Instant, sleep_until};

    let mut fd3_done = false;
    let mut fd4_done = false;
    let mut pending_fd3_message = None;

    let mut heartbeat_deadline = Instant::now() + config.heartbeat_timeout;
    let mut stop_check_deadline = Instant::now() + config.stop_check_interval;

    loop {
        let all_streams_done = fd3_done && fd4_done && pending_fd3_message.is_none();

        tokio::select! {
            biased;

            exit = waiter.wait(), if all_streams_done => {
                output.exit_code = exit.code;
                break;
            }

            () = sleep_until(stop_check_deadline), if config.stop_requested.is_some() => {
                if config.stop_requested.as_ref().is_some_and(|check| check()) {
                    debug!("child_process: stop requested; killing supervised child (pid={})", waiter.pid());
                    output.stop_requested = true;
                    graceful_kill(waiter, config, output).await;
                    break;
                }
                stop_check_deadline = Instant::now() + config.stop_check_interval;
            }

            permit = fd3_messages.reserve(), if pending_fd3_message.is_some() => {
                if let Ok(permit) = permit {
                    if let Some(message) = pending_fd3_message.take() {
                        permit.send(message);
                    }
                } else {
                    const MESSAGE: &str =
                        "FD3 message receiver closed while supervisor had a pending message";
                    error!(
                        "child_process: {MESSAGE}; killing supervised child (pid={})",
                        waiter.pid()
                    );
                    output.protocol_error = Some(MESSAGE.into());
                    graceful_kill(waiter, config, output).await;
                    break;
                }
            }

            frame = next_frame(fd3_framed), if !fd3_done && pending_fd3_message.is_none() => {
                match frame {
                    Some(Ok(data)) => {
                        pending_fd3_message = Some(data);
                        heartbeat_deadline = Instant::now() + config.heartbeat_timeout;
                    },
                    Some(Err(err)) => {
                        output.protocol_error = Some(format!("FD3 framing error: {err}"));
                        graceful_kill(waiter, config, output).await;
                        break;
                    }
                    None => fd3_done = true,
                }
            }

            frame = next_frame(fd4_framed), if !fd4_done => {
                match frame {
                    Some(Ok(_)) => {
                        heartbeat_deadline = Instant::now() + config.heartbeat_timeout;
                        output.heartbeat_count = output.heartbeat_count.saturating_add(1);
                    }
                    Some(Err(err)) => {
                        output.protocol_error = Some(format!("FD4 framing error: {err}"));
                        graceful_kill(waiter, config, output).await;
                        break;
                    }
                    None => fd4_done = true,
                }
            }

            () = sleep_until(heartbeat_deadline), if !config.heartbeat_disabled => {
                output.timed_out = true;
                graceful_kill(waiter, config, output).await;
                break;
            }
        }
    }
}

#[cfg(all(test, not(miri)))]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::cast_possible_wrap)]
mod tests {
    use super::*;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn child_exit_status_default_has_sensible_values() {
        let output = ChildExitStatus::default();
        assert!(output.exit_code.is_none());
        assert_eq!(output.heartbeat_count, 0);
        assert!(!output.timed_out);
        assert!(!output.stop_requested);
        assert!(output.protocol_error.is_none());
    }

    #[test]
    fn process_error_display() {
        let err = ChildProcessError::PipeCreationFailed(std::io::Error::from_raw_os_error(libc::EMFILE));
        let msg = format!("{err}");
        assert!(msg.contains("pipe"));

        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "not found");
        let err2 = ChildProcessError::SpawnFailed(io_err);
        let msg2 = format!("{err2}");
        assert!(msg2.contains("spawn"));
    }

    #[test]
    fn log_file_open_failed_display_mentions_stream_and_path() {
        let err = ChildProcessError::LogFileOpenFailed {
            which: "stdout",
            path: PathBuf::from("/no/such/dir/out.txt"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
        };
        let msg = format!("{err}");
        assert!(msg.contains("stdout"), "got {msg}");
        assert!(msg.contains("/no/such/dir/out.txt"), "got {msg}");
    }

    #[test]
    fn log_file_open_failure_is_reported() {
        let log_root = tempfile::tempdir().unwrap();
        let log_root_path = log_root.path();
        let bad = LogPaths::create(log_root_path.to_path_buf(), log_root_path.join("stderr.txt"));
        let config = ChildProcessConfig::new(Path::new("/bin/true"), Vec::<String>::new(), bad);
        let mut ignore_fd3_message = |_| {};
        let err = run_child_blocking(config, &mut ignore_fd3_message).unwrap_err();
        assert!(matches!(
            err,
            ChildProcessError::LogFileOpenFailed { which: "stdout", .. }
        ));
    }

    #[cfg(feature = "mock")]
    #[test]
    fn child_process_runner_can_be_mocked() {
        let args = Vec::new();
        let log_paths = LogPaths::create(PathBuf::from("/tmp/stdout.log"), PathBuf::from("/tmp/stderr.log"));
        let config = ChildProcessConfig::new(Path::new("/bin/true"), args, log_paths);

        let mut runner = MockChildProcessRunner::new();
        runner
            .expect_run_child_blocking()
            .withf(|config, _| {
                matches!(&config.binary, ChildProcessBinary::Path(path) if path.as_path() == Path::new("/bin/true"))
            })
            .returning(|_, _| {
                Ok(ChildExitStatus {
                    exit_code: Some(7),
                    ..ChildExitStatus::default()
                })
            });

        let mut ignore_fd3_message = |_| {};
        let output = runner.run_child_blocking(config, &mut ignore_fd3_message).unwrap();
        assert_eq!(output.exit_code, Some(7));
    }

    #[test]
    fn fexecve_argv_uses_binary_path_for_argv0() {
        let args = vec![String::from("--flag")];
        let cstring_arguments = build_fexecve_argv(Path::new("/custom/binary"), &args).unwrap();

        assert_eq!(cstring_arguments[0].as_bytes(), b"/custom/binary");
        assert_eq!(cstring_arguments[1].as_bytes(), b"--flag");
    }

    #[test]
    fn run_child_can_execute_binary_from_fd() {
        let log_root = tempfile::tempdir().unwrap();
        let log_root_path = log_root.path();
        let stdout = log_root_path.join("stdout");
        let stderr = log_root_path.join("stderr");
        let log_paths = LogPaths::create(stdout, stderr);

        let binary = std::fs::File::open("/bin/sh").unwrap();
        let args = vec![
            String::from("-c"),
            String::from(
                "test \"$0\" = /bin/sh && test \"$CHILD_PROCESS_FEXECVE_TEST\" = expected && exit 7 || exit 3",
            ),
        ];
        let environment = vec![(OsString::from("CHILD_PROCESS_FEXECVE_TEST"), OsString::from("expected"))];
        let mut config = ChildProcessConfig::new_from_fd(Path::new("/bin/sh"), binary.into(), args, log_paths);
        config.clear_environment = true;
        config.environment = environment;
        config.heartbeat_disabled = true;

        let mut ignore_fd3_message = |_| {};
        let output = run_child_blocking(config, &mut ignore_fd3_message).unwrap();

        assert_eq!(output.exit_code, Some(7));
    }

    #[test]
    fn run_child_can_execute_shebang_script_from_fd() {
        use std::io::Write;

        let log_root = tempfile::tempdir().unwrap();
        let log_root_path = log_root.path();
        let stdout = log_root_path.join("stdout");
        let stderr = log_root_path.join("stderr");
        let script = log_root_path.join("script.sh");
        let log_paths = LogPaths::create(stdout, stderr);

        {
            let mut file = std::fs::File::create(&script).unwrap();
            writeln!(file, "#!/bin/sh").unwrap();
            writeln!(file, "exit 8").unwrap();
        }
        #[cfg(unix)]
        {
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let binary = std::fs::File::open(&script).unwrap();
        std::fs::remove_file(&script).unwrap();
        let mut config = ChildProcessConfig::new_from_fd(script, binary.into(), Vec::<String>::new(), log_paths);
        config.heartbeat_disabled = true;

        let mut ignore_fd3_message = |_| {};
        let output = run_child_blocking(config, &mut ignore_fd3_message).unwrap();

        assert_eq!(output.exit_code, Some(8));
    }

    #[tokio::test]
    async fn run_child_streams_fd3_messages_before_exit() {
        let log_root = tempfile::tempdir().unwrap();
        let log_root_path = log_root.path();
        let stdout = log_root_path.join("stdout");
        let stderr = log_root_path.join("stderr");
        let log_paths = LogPaths::create(stdout, stderr);

        let args = vec![
            String::from("-c"),
            String::from("printf '\\005\\000\\000\\000hello' >&3; sleep 1; exit 7"),
        ];
        let mut config = ChildProcessConfig::new(Path::new("/bin/sh"), args, log_paths);
        config.heartbeat_disabled = true;

        let mut output = run_child(config).unwrap();
        let message = tokio::time::timeout(Duration::from_millis(500), output.next_fd3_message())
            .await
            .expect("fd3 message should arrive before child exits")
            .expect("fd3 message stream should be open");
        assert_eq!(message, b"hello");

        let status = output.wait().await;

        assert_eq!(status.exit_code, Some(7));
    }

    #[tokio::test]
    async fn wait_returns_completion_without_draining_fd3_when_completion_is_ready() {
        let (sender, fd3_messages) = mpsc::channel(1);
        sender.send(b"unread".to_vec()).await.unwrap();

        let completion = tokio::spawn(async {
            ChildExitStatus {
                exit_code: Some(17),
                ..ChildExitStatus::default()
            }
        });

        while !completion.is_finished() {
            tokio::task::yield_now().await;
        }

        let output = ChildOutput {
            fd3_messages,
            completion,
        };
        let status = tokio::time::timeout(Duration::from_millis(500), output.wait())
            .await
            .expect("wait should use the ready completion instead of waiting for fd3 closure");

        drop(sender);

        assert_eq!(status.exit_code, Some(17));
    }

    #[tokio::test]
    async fn wait_drains_fd3_messages_to_unblock_completion() {
        let (sender, fd3_messages) = mpsc::channel(1);
        sender.send(b"queued".to_vec()).await.unwrap();

        let completion = tokio::spawn(async move {
            sender.send(b"blocked until wait drains".to_vec()).await.unwrap();
            ChildExitStatus {
                exit_code: Some(23),
                ..ChildExitStatus::default()
            }
        });

        let output = ChildOutput {
            fd3_messages,
            completion,
        };
        let status = tokio::time::timeout(Duration::from_millis(500), output.wait())
            .await
            .expect("wait should drain fd3 messages while completion is blocked");

        assert_eq!(status.exit_code, Some(23));
    }

    #[test]
    fn open_log_file_rejects_symlink_without_touching_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        std::fs::write(&target, "keep").unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        assert!(open_log_file(&link, false).is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep");
    }

    #[test]
    fn open_log_file_does_not_block_on_fifo_without_reader() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("fifo");
        nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::from_bits_truncate(0o600)).unwrap();

        // Without O_NONBLOCK this open would hang forever.
        let err = open_log_file(&fifo, false).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::ENXIO));
    }

    #[test]
    fn open_log_file_rejects_fifo_with_reader() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("fifo");
        nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::from_bits_truncate(0o600)).unwrap();
        let _reader = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&fifo)
            .unwrap();

        let err = open_log_file(&fifo, false).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn open_log_file_creates_private_blocking_file_and_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log");

        let file = open_log_file(&path, false).unwrap();
        let mode = file.metadata().unwrap().permissions().mode() & 0o777;
        assert_eq!(mode & 0o007, 0, "log must not be world accessible");
        let flags = nix::fcntl::fcntl(&file, nix::fcntl::FcntlArg::F_GETFL).unwrap();
        assert_eq!(flags & libc::O_NONBLOCK, 0);
        drop(file);

        std::fs::write(&path, "old").unwrap();
        open_log_file(&path, false).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);

        std::fs::write(&path, "old").unwrap();
        open_log_file(&path, true).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "old");
    }

    #[test]
    fn open_log_file_rejects_hardlinked_file() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        std::fs::write(&target, "keep").unwrap();
        let link = dir.path().join("link");
        std::fs::hard_link(&target, &link).unwrap();

        assert!(open_log_file(&link, false).is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep");
    }

    #[test]
    fn open_log_file_works_in_unreadable_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log");
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o300)).unwrap();

        let result = open_log_file(&path, false);

        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn open_log_file_rejects_overly_permissive_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log");
        std::fs::write(&path, "old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o666)).unwrap();

        let err = open_log_file(&path, true).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o666);
    }

    fn log_paths_in_tempdir() -> (LogPaths, tempfile::TempDir) {
        let log_root = tempfile::tempdir().unwrap();
        let log_root_path = log_root.path();
        let paths = LogPaths::create(log_root_path.join("stdout"), log_root_path.join("stderr"));
        (paths, log_root)
    }

    // The graceful-kill tests below use python3 instead of /bin/sh so the
    // child is a single process. Shell-based children that background a long
    // sleep leak the FD3/FD4 write ends to that grandchild, which keeps the
    // parent's pipe read end open after the child exits. tokio's blocking
    // reads on those pipes then hold the runtime open until the grandchild
    // exits naturally — wallclock-confusing for tests, even though
    // `graceful_kill` itself behaves correctly.
    //
    // Each script installs its SIGTERM disposition, then creates
    // `$CHILD_PROCESS_READY_PATH` before waiting on `signal.pause()`. The test
    // thread waits for that file before requesting stop, so a slow python3
    // startup under parallel load cannot race ahead of handler installation.
    const PY_SIGTERM_TRAP: &str = "import os,signal,sys\n\
         def h(*a): sys.exit(42)\n\
         signal.signal(signal.SIGTERM, h)\n\
         open(os.environ['CHILD_PROCESS_READY_PATH'], 'w').close()\n\
         signal.pause()";
    const PY_SIGTERM_IGN: &str = "import os,signal\n\
         signal.signal(signal.SIGTERM, signal.SIG_IGN)\n\
         open(os.environ['CHILD_PROCESS_READY_PATH'], 'w').close()\n\
         signal.pause()";

    const CHILD_READY_TIMEOUT: Duration = Duration::from_secs(2);
    const TEST_SIGKILL_GRACE: Duration = Duration::from_millis(1_500);

    fn configure_python_stop(config: &mut ChildProcessConfig, ready_root: &Path) -> (PathBuf, Arc<AtomicBool>) {
        let ready_path = ready_root.join("ready");
        config.environment.push((
            OsString::from("CHILD_PROCESS_READY_PATH"),
            ready_path.clone().into_os_string(),
        ));
        let stop_requested = Arc::new(AtomicBool::new(false));
        let stop_requested_for_cb = Arc::clone(&stop_requested);
        config.stop_requested = Some(Box::new(move || stop_requested_for_cb.load(Ordering::SeqCst)));
        config.stop_check_interval = Duration::from_millis(50);
        (ready_path, stop_requested)
    }

    /// Starts the child, waits for its signal disposition to be installed, and
    /// then requests termination. A readiness failure still requests stop and
    /// joins the worker before failing so the test cannot leak a child process.
    fn run_python_and_stop_after_ready(
        mut config: ChildProcessConfig,
        ready_root: &Path,
    ) -> (ChildExitStatus, Duration) {
        let (ready_path, stop_requested) = configure_python_stop(&mut config, ready_root);
        let worker = std::thread::spawn(move || {
            let mut ignore_fd3_message = |_| {};
            run_child_blocking(config, &mut ignore_fd3_message)
        });

        let ready_deadline = std::time::Instant::now() + CHILD_READY_TIMEOUT;
        let child_ready = loop {
            if ready_path.exists() {
                break true;
            }
            if std::time::Instant::now() >= ready_deadline {
                break false;
            }
            std::thread::sleep(Duration::from_millis(10));
        };

        let stop_started = std::time::Instant::now();
        stop_requested.store(true, Ordering::SeqCst);
        let output = worker.join().unwrap().unwrap();
        let stop_elapsed = stop_started.elapsed();

        assert!(
            child_ready,
            "child never became ready before stop; signal disposition may not have been installed: {output:?}"
        );
        (output, stop_elapsed)
    }

    #[test]
    fn graceful_kill_lets_sigterm_handler_exit_cleanly() {
        let (log_paths, log_root) = log_paths_in_tempdir();
        let args = vec![String::from("-c"), String::from(PY_SIGTERM_TRAP)];
        let mut config = ChildProcessConfig::new(Path::new("/usr/bin/python3"), &*args, log_paths);
        config.heartbeat_disabled = true;
        config.sigterm_grace = Some(Duration::from_secs(1));
        config.sigkill_grace = TEST_SIGKILL_GRACE;

        let (output, _) = run_python_and_stop_after_ready(config, log_root.path());

        assert!(output.stop_requested);
        assert_eq!(
            output.exit_code,
            Some(42),
            "expected SIGTERM handler to run; output: {output:?}"
        );
        assert!(
            output.protocol_error.is_none(),
            "unexpected: {:?}",
            output.protocol_error
        );
    }

    #[test]
    fn graceful_kill_falls_back_to_sigkill_when_sigterm_ignored() {
        let (log_paths, log_root) = log_paths_in_tempdir();
        let args = vec![String::from("-c"), String::from(PY_SIGTERM_IGN)];
        let mut config = ChildProcessConfig::new(Path::new("/usr/bin/python3"), &*args, log_paths);
        config.heartbeat_disabled = true;
        config.sigterm_grace = Some(Duration::from_millis(200));
        config.sigkill_grace = TEST_SIGKILL_GRACE;

        let (output, stop_elapsed) = run_python_and_stop_after_ready(config, log_root.path());

        assert!(output.stop_requested);
        assert!(
            output.exit_code.is_none(),
            "expected signal kill, got {:?}",
            output.exit_code
        );
        assert!(
            output.protocol_error.is_none(),
            "unexpected: {:?}",
            output.protocol_error
        );
        assert!(
            stop_elapsed >= Duration::from_millis(200),
            "expected SIGTERM grace to elapse before SIGKILL after ready, got {stop_elapsed:?}"
        );
    }

    // Subreaper tests. The python script forks a grandchild, writes the
    // grandchild's PID to FD3, then both the immediate child and grandchild
    // close the inherited FD3/FD4 so the parent supervise_loop sees EOF and
    // doesn't hang on the now-orphaned grandchild's still-open pipe FDs.
    #[cfg(feature = "subreaper")]
    const PY_FORK_AND_REPORT_GPID: &str = "import os, struct, signal, sys, time\n\
         gpid = os.fork()\n\
         if gpid == 0:\n\
         \x20   os.close(3); os.close(4)\n\
         \x20   signal.signal(signal.SIGTERM, signal.SIG_DFL)\n\
         \x20   time.sleep(30)\n\
         \x20   sys.exit(0)\n\
         msg = str(gpid).encode()\n\
         os.write(3, struct.pack('<I', len(msg)) + msg)\n\
         os.close(3); os.close(4)\n\
         sys.exit(0)";

    #[cfg(feature = "subreaper")]
    fn read_ppid(pid: libc::pid_t) -> Option<libc::pid_t> {
        let content = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("PPid:") {
                return rest.trim().parse().ok();
            }
        }
        None
    }

    #[cfg(feature = "subreaper")]
    fn run_fork_and_report_gpid() -> (libc::pid_t, ChildExitStatus) {
        let (log_paths, _log_root) = log_paths_in_tempdir();
        let args = vec![String::from("-c"), String::from(PY_FORK_AND_REPORT_GPID)];
        let mut config = ChildProcessConfig::new(Path::new("/usr/bin/python3"), &*args, log_paths);
        config.heartbeat_disabled = true;
        let mut fd3_messages: Vec<Vec<u8>> = Vec::new();
        let mut collect_fd3_message = |message| fd3_messages.push(message);
        let output = run_child_blocking(config, &mut collect_fd3_message).unwrap();
        assert_eq!(fd3_messages.len(), 1, "expected one FD3 frame: {output:?}");
        let gpid_str = std::str::from_utf8(&fd3_messages[0]).unwrap();
        let gpid: libc::pid_t = gpid_str.parse().unwrap_or_else(|_| panic!("bad pid: {gpid_str:?}"));
        (gpid, output)
    }

    #[cfg(feature = "subreaper")]
    fn our_pid() -> libc::pid_t {
        // SAFETY: getpid(2) has no preconditions and cannot fail.
        unsafe { libc::getpid() }
    }

    #[cfg(feature = "subreaper")]
    fn kill_and_reap_if_ours(gpid: libc::pid_t, ppid: libc::pid_t, our_pid: libc::pid_t) {
        // SAFETY: kill(2) reads two scalar args. ESRCH is benign.
        unsafe { libc::kill(gpid, libc::SIGKILL) };
        if ppid == our_pid {
            let mut status: libc::c_int = 0;
            let status_ptr = std::ptr::from_mut(&mut status);
            // SAFETY: waitpid(2) writes through a valid pointer to a c_int we own.
            unsafe { libc::waitpid(gpid, status_ptr, 0) };
        }
    }

    #[cfg(feature = "subreaper")]
    #[test]
    fn subreaper_reparents_orphan_grandchild_to_us() {
        let (gpid, _output) = run_fork_and_report_gpid();
        let our_pid = our_pid();
        let ppid = read_ppid(gpid).unwrap_or_else(|| panic!("could not read PPid for grandchild {gpid}"));

        // Cleanup before asserting, so a failure doesn't leak the grandchild.
        kill_and_reap_if_ours(gpid, ppid, our_pid);

        assert_eq!(
            ppid, our_pid,
            "grandchild {gpid} PPid was {ppid}, expected our pid {our_pid} (subreaper not in effect?)"
        );
    }

    #[cfg(feature = "subreaper")]
    #[test]
    fn subreaper_bit_reasserts_after_external_clear() {
        crate::subreaper::ensure_child_subreaper().unwrap();
        // SAFETY: prctl(PR_SET_CHILD_SUBREAPER, 0) toggles a process-wide flag.
        let rc = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 0u64, 0u64, 0u64, 0u64) };
        assert_eq!(rc, 0, "prctl clear failed: {}", std::io::Error::last_os_error());

        // run_child should re-assert the bit and the grandchild should still
        // reparent to us.
        let (gpid, _) = run_fork_and_report_gpid();
        let our_pid = our_pid();
        let ppid = read_ppid(gpid).unwrap_or_else(|| panic!("could not read PPid for grandchild {gpid}"));

        kill_and_reap_if_ours(gpid, ppid, our_pid);

        assert_eq!(
            ppid, our_pid,
            "grandchild {gpid} PPid was {ppid}, expected our pid {our_pid} after external clear"
        );
    }

    #[test]
    fn graceful_kill_with_no_sigterm_grace_skips_straight_to_sigkill() {
        let (log_paths, log_root) = log_paths_in_tempdir();
        // Use the SIGTERM-trap script: if SIGTERM were sent (it shouldn't be),
        // the process would exit 42. With sigterm_grace = None we expect
        // SIGKILL only and a signal-terminated exit_code (None).
        let args = vec![String::from("-c"), String::from(PY_SIGTERM_TRAP)];
        let mut config = ChildProcessConfig::new(Path::new("/usr/bin/python3"), &*args, log_paths);
        config.heartbeat_disabled = true;
        config.sigterm_grace = None;
        config.sigkill_grace = TEST_SIGKILL_GRACE;

        let (output, _) = run_python_and_stop_after_ready(config, log_root.path());

        assert!(output.stop_requested);
        assert!(
            output.exit_code.is_none(),
            "expected signal kill, got {:?}",
            output.exit_code
        );
        assert!(
            output.protocol_error.is_none(),
            "unexpected: {:?}",
            output.protocol_error
        );
    }
}
