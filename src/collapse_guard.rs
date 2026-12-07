//! Collapse guard for the QAT training loops: decides whether a loss means the run has collapsed, and makes the
//! weight and resume-state writes refuse once it has.
//!
//! The order matters. A step whose loss is NaN / Inf (or above the ceiling after the warm-up) must not reach the
//! FP32 weight cache, and must not become the step a restart resumes from. The writes therefore go through
//! [`commit_flush`] and [`commit_step`], which run the check first and call the writer only when it passes; a
//! collapsed step is recorded in `collapse_state.json` instead, and `resume_state.json` keeps the last good step.
//!
//! One source for the thresholds: the per-flush check (the losses of the samples whose gradients are about to be
//! applied) and the step-level check both call [`loss_collapse`].

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Steps before the loss ceiling applies (early losses are legitimately high).
pub const CEILING_AFTER_STEP: usize = 200;
/// A finite mean loss above this, after [`CEILING_AFTER_STEP`], counts as a collapse.
pub const LOSS_CEILING: f32 = 15.0;

/// The file a restart reads its step from.
pub const RESUME_STATE: &str = "resume_state.json";
/// The file a collapse is recorded in (never read as a resume point).
pub const COLLAPSE_STATE: &str = "collapse_state.json";

/// Why a loss counts as a collapse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Collapse {
    /// The loss is NaN or infinite.
    NonFinite,
    /// The loss is finite but above [`LOSS_CEILING`] after [`CEILING_AFTER_STEP`].
    AboveCeiling,
}

impl Collapse {
    /// Short label for logs and the collapse record.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NonFinite => "NaN/Inf",
            Self::AboveCeiling => "異常Loss上昇",
        }
    }
}

/// `Some(reason)` when a mean loss at `step` means the run has collapsed.
#[must_use]
pub fn loss_collapse(step: usize, loss: f32) -> Option<Collapse> {
    if !loss.is_finite() {
        Some(Collapse::NonFinite)
    } else if step > CEILING_AFTER_STEP && loss > LOSS_CEILING {
        Some(Collapse::AboveCeiling)
    } else {
        None
    }
}

/// Remembers that the run has collapsed; every guarded write refuses from then on.
#[derive(Debug, Default, Clone)]
pub struct Guard {
    tripped: Option<String>,
}

impl Guard {
    /// A guard that has not tripped.
    #[must_use]
    pub const fn new() -> Self {
        Self { tripped: None }
    }

    /// Marks the run as collapsed (the first reason is kept).
    pub fn trip(&mut self, reason: impl Into<String>) {
        if self.tripped.is_none() {
            self.tripped = Some(reason.into());
        }
    }

    /// The reason, when tripped.
    #[must_use]
    pub fn tripped(&self) -> Option<&str> {
        self.tripped.as_deref()
    }

    /// Runs `write` only when the guard has not tripped. `Ok(true)` = written, `Ok(false)` = refused.
    ///
    /// # Errors
    /// Whatever `write` returns.
    pub fn guarded<F: FnOnce() -> io::Result<()>>(&self, write: F) -> io::Result<bool> {
        if self.tripped.is_some() {
            return Ok(false);
        }
        write()?;
        Ok(true)
    }
}

/// Mean of the losses of the samples in one accumulation window; `None` when the window has no tokens (an empty
/// flush has nothing to apply: it writes nothing and is not a collapse).
#[must_use]
pub fn window_mean(loss_sum: f32, tokens: usize) -> Option<f32> {
    if tokens == 0 {
        None
    } else {
        Some(loss_sum / tokens as f32)
    }
}

/// The accumulation flush: checks the window's mean loss at `step` first; on a collapse it trips the guard and
/// returns `Ok(Some(reason))` without calling `apply_and_write` (no SGD, no cache write). An empty window
/// (`None`) writes nothing and does not trip the guard. Otherwise it calls `apply_and_write` and returns `Ok(None)`.
///
/// This check runs on every flush, so the ceiling and NaN / Inf now also stop a flush in the middle of a step,
/// not only the step's mean at its end.
///
/// # Errors
/// Whatever `apply_and_write` returns.
pub fn commit_flush<F: FnOnce() -> io::Result<()>>(
    guard: &mut Guard,
    step: usize,
    window_loss: Option<f32>,
    apply_and_write: F,
) -> io::Result<Option<Collapse>> {
    let Some(window_loss) = window_loss else {
        return Ok(None);
    };
    if let Some(c) = loss_collapse(step, window_loss) {
        guard.trip(format!(
            "step {step}: {} (window loss {window_loss})",
            c.label()
        ));
        return Ok(Some(c));
    }
    guard.guarded(apply_and_write)?;
    Ok(None)
}

/// The end of a step: checks the step's mean loss first; on a collapse (or a guard already tripped by a flush) it
/// records the step in `collapse_state.json`, leaves `resume_state.json` unchanged and returns the reason.
/// Otherwise it writes `resume_state.json` for `step` and returns `None`.
///
/// # Errors
/// I/O errors writing either file.
pub fn commit_step(
    guard: &mut Guard,
    dir: &Path,
    step: usize,
    loss: f32,
    lr: f32,
) -> io::Result<Option<String>> {
    if let Some(c) = loss_collapse(step, loss) {
        guard.trip(format!("step {step}: {} (loss {loss})", c.label()));
    }
    if let Some(reason) = guard.tripped().map(str::to_owned) {
        write_collapse_state(dir, step, loss, lr, &reason)?;
        return Ok(Some(reason));
    }
    write_resume_state(dir, step, loss, lr)?;
    Ok(None)
}

fn json_f32(x: f32) -> String {
    if x.is_finite() {
        format!("{x:.6}")
    } else {
        format!("\"{x}\"")
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Writes `resume_state.json` (`{"step":…,"loss":…,"lr":…}`).
///
/// # Errors
/// I/O errors.
pub fn write_resume_state(dir: &Path, step: usize, loss: f32, lr: f32) -> io::Result<()> {
    let json = format!(
        "{{\"step\":{step},\"loss\":{},\"lr\":{lr:.2e}}}",
        json_f32(loss)
    );
    fs::write(dir.join(RESUME_STATE), json)
}

/// Writes `collapse_state.json` (the collapsed step and the reason; a restart never resumes from it).
///
/// # Errors
/// I/O errors.
pub fn write_collapse_state(
    dir: &Path,
    step: usize,
    loss: f32,
    lr: f32,
    reason: &str,
) -> io::Result<()> {
    let json = format!(
        "{{\"step\":{step},\"loss\":{},\"lr\":{lr:.2e},\"status\":\"COLLAPSED\",\"reason\":{}}}",
        json_f32(loss),
        json_str(reason)
    );
    fs::write(dir.join(COLLAPSE_STATE), json)
}

fn modified(p: &Path) -> Option<SystemTime> {
    fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// The startup notice when `collapse_state.json` is newer than `resume_state.json` (or exists without it): the
/// last run collapsed after the step a restart will resume from. `None` when there is nothing to say.
#[must_use]
pub fn collapse_notice(dir: &Path) -> Option<String> {
    let collapse: PathBuf = dir.join(COLLAPSE_STATE);
    let c = modified(&collapse)?;
    let detail = fs::read_to_string(&collapse).unwrap_or_default();
    match modified(&dir.join(RESUME_STATE)) {
        Some(r) if r >= c => None,
        Some(_) => Some(format!(
            "{} is newer than {}: the last run collapsed after the step it resumes from ({})",
            COLLAPSE_STATE,
            RESUME_STATE,
            detail.trim()
        )),
        None => Some(format!(
            "{} exists without {}: the last run collapsed before any good step was recorded ({})",
            COLLAPSE_STATE,
            RESUME_STATE,
            detail.trim()
        )),
    }
}
