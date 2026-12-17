use std::sync::{Arc, Mutex};

use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobPriority {
    High,
    Background,
}

impl JobPriority {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Background => "background",
        }
    }
}

#[derive(Debug)]
struct GateState {
    in_use: bool,
    high_waiters: usize,
    bg_waiters: usize,
}

/// Priority-aware async single-slot gate ensuring `JobPriority::High` (Tier A)
/// always acquires inference resources ahead of `JobPriority::Background` (Tier B),
/// with full cancellation safety and zero lost wakeups.
pub struct PriorityGate {
    state: Mutex<GateState>,
    wake_tx: watch::Sender<u64>,
}

impl PriorityGate {
    pub fn new() -> Arc<Self> {
        let (wake_tx, _) = watch::channel(0_u64);
        Arc::new(Self {
            state: Mutex::new(GateState {
                in_use: false,
                high_waiters: 0,
                bg_waiters: 0,
            }),
            wake_tx,
        })
    }

    pub fn has_high_waiters(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .high_waiters
            > 0
    }

    pub async fn acquire(
        self: &Arc<Self>,
        priority: JobPriority,
        cancel_token: &CancellationToken,
    ) -> Option<PriorityPermit> {
        if cancel_token.is_cancelled() {
            return None;
        }

        let _waiter = WaiterGuard::new(Arc::clone(self), priority);
        let mut rx = self.wake_tx.subscribe();

        loop {
            if cancel_token.is_cancelled() {
                return None;
            }

            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let _ = rx.borrow_and_update();

                let can_acquire = match priority {
                    JobPriority::High => !guard.in_use,
                    JobPriority::Background => !guard.in_use && guard.high_waiters == 0,
                };

                if can_acquire {
                    guard.in_use = true;
                    return Some(PriorityPermit {
                        gate: Arc::clone(self),
                    });
                }
            }

            tokio::select! {
                biased;
                _ = cancel_token.cancelled() => return None,
                changed = rx.changed() => {
                    if changed.is_err() {
                        return None;
                    }
                }
            }
        }
    }

    fn bump_wake(&self) {
        self.wake_tx.send_modify(|v| *v = v.wrapping_add(1));
    }
}

struct WaiterGuard {
    gate: Arc<PriorityGate>,
    priority: JobPriority,
}

impl WaiterGuard {
    fn new(gate: Arc<PriorityGate>, priority: JobPriority) -> Self {
        {
            let mut guard = gate.state.lock().unwrap_or_else(|e| e.into_inner());
            match priority {
                JobPriority::High => guard.high_waiters += 1,
                JobPriority::Background => guard.bg_waiters += 1,
            }
        }
        Self { gate, priority }
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        let should_wake_bg = {
            let mut guard = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
            match self.priority {
                JobPriority::High => {
                    guard.high_waiters = guard.high_waiters.saturating_sub(1);
                    guard.high_waiters == 0 && !guard.in_use && guard.bg_waiters > 0
                }
                JobPriority::Background => {
                    guard.bg_waiters = guard.bg_waiters.saturating_sub(1);
                    false
                }
            }
        };
        if should_wake_bg {
            self.gate.bump_wake();
        }
    }
}

pub struct PriorityPermit {
    gate: Arc<PriorityGate>,
}

impl Drop for PriorityPermit {
    fn drop(&mut self) {
        {
            let mut guard = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.in_use = false;
        }
        self.gate.bump_wake();
    }
}
