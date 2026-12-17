use std::sync::Arc;

use sub_config::AppConfig;
use sub_server::{build_production_state, build_router, warmup_with_nonfatal_warnings};
use tokio::net::TcpListener;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

#[cfg(windows)]
mod win_job {
    use core::ffi::c_void;
    use tracing::{debug, warn};

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[cfg(target_arch = "x86_64")]
    const _: () = assert!(std::mem::size_of::<JobObjectExtendedLimitInformation>() == 144);

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: i32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub struct JobGuard(*mut c_void);

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = core::ptr::null_mut();
            }
        }
    }

    pub fn create_kill_on_close_job() -> Option<JobGuard> {
        unsafe {
            let job = CreateJobObjectW(core::ptr::null(), core::ptr::null());
            if job.is_null() {
                let err = GetLastError();
                warn!(
                    win32_error = err,
                    "CreateJobObjectW failed; continuing without kernel kill-on-close job object"
                );
                return None;
            }

            let mut info = JobObjectExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            let ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&raw const info).cast::<c_void>(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            );
            if ok == 0 {
                let err = GetLastError();
                CloseHandle(job);
                warn!(
                    win32_error = err,
                    "SetInformationJobObject(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) failed"
                );
                return None;
            }

            if AssignProcessToJobObject(job, GetCurrentProcess()) == 0 {
                let err = GetLastError();
                CloseHandle(job);
                warn!(
                    win32_error = err,
                    "AssignProcessToJobObject failed (possibly restricted nested job); continuing"
                );
                return None;
            }

            debug!(
                "Attached sub-server to Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)"
            );
            Some(JobGuard(job))
        }
    }
}

#[tokio::main]
async fn main() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    #[cfg(windows)]
    let _job_guard = win_job::create_kill_on_close_job();

    let config = match AppConfig::from_cli() {
        Ok(cfg) => Arc::new(cfg),
        Err(err) => {
            error!(error = %err, "Failed to parse configuration");
            std::process::exit(2);
        }
    };

    if let Err(err) = config.ensure_directories() {
        error!(error = %err, "Failed to create data/cache directories");
        std::process::exit(1);
    }

    let (state, workers) = match build_production_state(Arc::clone(&config)) {
        Ok(res) => res,
        Err(err) => {
            error!(error = %err, "Failed to initialize sub-server state");
            std::process::exit(1);
        }
    };

    if config.warmup_on_start {
        info!("Pre-warming VAD, ASR, and translation workers...");
        warmup_with_nonfatal_warnings(&state).await;
    }

    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => l,
        Err(err) => {
            error!(address = %bind_addr, error = %err, "Failed to bind TCP listener");
            state.scheduler.shutdown().await;
            workers.shutdown().await;
            std::process::exit(1);
        }
    };

    let local_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| bind_addr.clone());

    let dev_status = state.device_manager.status();
    info!(
        url = %format!("http://{local_addr}"),
        active_device = ?dev_status.active_device,
        warmed_up = state.device_manager.is_warmed_up(),
        web_ui_dir = %config.web_ui_dir.display(),
        "sub-server listening"
    );

    let router = build_router(state.clone());
    let server = axum::serve(listener, router).with_graceful_shutdown(shutdown_signal());

    if let Err(err) = server.await {
        error!(error = %err, "HTTP server exited with error");
    }

    info!("Shutting down scheduler and persistent worker processes...");
    state.scheduler.shutdown().await;
    workers.shutdown().await;
    info!("sub-server shutdown complete");
}

#[cfg(windows)]
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    let ctrl_break = async {
        match tokio::signal::windows::ctrl_break() {
            Ok(mut sig) => {
                let _ = sig.recv().await;
            }
            Err(err) => {
                warn!(error = %err, "Failed to register Windows CTRL_BREAK handler");
                std::future::pending::<()>().await;
            }
        }
    };

    let ctrl_close = async {
        match tokio::signal::windows::ctrl_close() {
            Ok(mut sig) => {
                let _ = sig.recv().await;
            }
            Err(err) => {
                warn!(error = %err, "Failed to register Windows CTRL_CLOSE handler");
                std::future::pending::<()>().await;
            }
        }
    };

    tokio::select! {
        _ = ctrl_c => {}
        _ = ctrl_break => {}
        _ = ctrl_close => {}
    }
}

#[cfg(not(windows))]
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
