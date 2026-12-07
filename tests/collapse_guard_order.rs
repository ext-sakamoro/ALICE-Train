//! The collapse guard runs before the weight and resume-state writes: a collapsed step writes neither.
//!
//! The writes in `train-qat-qwen35` go through `commit_flush` (the accumulation flush: SGD + FP32 cache write) and
//! `commit_step` (the end-of-step `resume_state.json`); these tests pin their order with a forced NaN, and a source
//! check keeps the binary on those two functions and on the one threshold function.

use alice_train::collapse_guard::{
    collapse_notice, commit_flush, commit_step, loss_collapse, window_mean, Collapse, Guard,
    CEILING_AFTER_STEP, COLLAPSE_STATE, LOSS_CEILING, RESUME_STATE,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "alice-train-collapse-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// a stand-in for one layer's FP32 cache file: the flush's writer overwrites it
fn cache_writer<'a>(
    path: &'a Path,
    bytes: &'static [u8],
) -> impl FnOnce() -> std::io::Result<()> + 'a {
    move || fs::write(path, bytes)
}

#[test]
fn a_nan_window_leaves_the_cache_bytes_unchanged() {
    let d = TempDir::new("flush-nan");
    let cache = d.path().join("layer_0.bin");
    fs::write(&cache, b"before").unwrap();
    let mut g = Guard::new();
    let r = commit_flush(&mut g, 300, Some(f32::NAN), cache_writer(&cache, b"after")).unwrap();
    assert_eq!(r, Some(Collapse::NonFinite));
    assert_eq!(
        fs::read(&cache).unwrap(),
        b"before",
        "a collapsed window reached the cache"
    );
    assert!(g.tripped().is_some());
}

#[test]
fn a_healthy_window_writes_the_cache() {
    let d = TempDir::new("flush-ok");
    let cache = d.path().join("layer_0.bin");
    fs::write(&cache, b"before").unwrap();
    let mut g = Guard::new();
    let r = commit_flush(&mut g, 300, Some(2.5), cache_writer(&cache, b"after")).unwrap();
    assert_eq!(r, None);
    assert_eq!(fs::read(&cache).unwrap(), b"after");
    assert!(g.tripped().is_none());
}

#[test]
fn after_a_trip_a_healthy_window_still_does_not_write() {
    let d = TempDir::new("flush-sticky");
    let cache = d.path().join("layer_0.bin");
    fs::write(&cache, b"before").unwrap();
    let mut g = Guard::new();
    commit_flush(&mut g, 300, Some(f32::INFINITY), cache_writer(&cache, b"x")).unwrap();
    commit_flush(&mut g, 301, Some(2.0), cache_writer(&cache, b"after")).unwrap();
    assert_eq!(fs::read(&cache).unwrap(), b"before");
}

#[test]
fn an_empty_window_writes_nothing_and_is_not_a_collapse() {
    let d = TempDir::new("flush-empty");
    let cache = d.path().join("layer_0.bin");
    fs::write(&cache, b"before").unwrap();
    let mut g = Guard::new();
    assert_eq!(window_mean(0.0, 0), None);
    let r = commit_flush(
        &mut g,
        300,
        window_mean(0.0, 0),
        cache_writer(&cache, b"after"),
    )
    .unwrap();
    assert_eq!(r, None, "an empty window is not a collapse");
    assert!(g.tripped().is_none(), "an empty window tripped the guard");
    assert_eq!(
        fs::read(&cache).unwrap(),
        b"before",
        "an empty window wrote the cache"
    );
    // the guard still lets the next real window through
    commit_flush(&mut g, 301, Some(2.0), cache_writer(&cache, b"after")).unwrap();
    assert_eq!(fs::read(&cache).unwrap(), b"after");
}

#[test]
fn a_nan_step_leaves_resume_state_unchanged_and_records_the_collapse() {
    let d = TempDir::new("step-nan");
    let resume = d.path().join(RESUME_STATE);
    let before = br#"{"step":299,"loss":2.100000,"lr":1.00e-4}"#;
    fs::write(&resume, before).unwrap();
    let mut g = Guard::new();
    let r = commit_step(&mut g, d.path(), 300, f32::NAN, 1e-4).unwrap();
    assert!(r.is_some());
    assert_eq!(
        fs::read(&resume).unwrap(),
        before,
        "the collapsed step became the resume point"
    );
    let rec = fs::read_to_string(d.path().join(COLLAPSE_STATE)).unwrap();
    assert!(
        rec.contains("\"step\":300") && rec.contains("COLLAPSED"),
        "{rec}"
    );
}

#[test]
fn a_step_after_a_tripped_flush_does_not_move_resume_state() {
    let d = TempDir::new("step-after-flush");
    let resume = d.path().join(RESUME_STATE);
    fs::write(&resume, b"good").unwrap();
    let mut g = Guard::new();
    let cache = d.path().join("layer_0.bin");
    commit_flush(&mut g, 300, Some(f32::NAN), cache_writer(&cache, b"x")).unwrap();
    // (the step's mean can look finite when the bad window was cut short)
    let r = commit_step(&mut g, d.path(), 300, 3.0, 1e-4).unwrap();
    assert!(r.is_some());
    assert_eq!(fs::read(&resume).unwrap(), b"good");
    assert!(d.path().join(COLLAPSE_STATE).exists());
}

/// the whole collapsed step at runtime: a forced-NaN window goes through the flush and then the end of the step;
/// the cache bytes and resume_state.json are unchanged, and collapse_state.json records the step
#[test]
fn a_forced_nan_step_writes_neither_cache_nor_resume_state_and_records_the_collapse() {
    let d = TempDir::new("whole-step");
    let cache = d.path().join("layer_0.bin");
    let resume = d.path().join(RESUME_STATE);
    fs::write(&cache, b"weights-before").unwrap();
    let resume_before = br#"{"step":299,"loss":2.100000,"lr":1.00e-4}"#;
    fs::write(&resume, resume_before).unwrap();
    let mut g = Guard::new();
    let window = window_mean(f32::NAN, 2048);
    let step_loss = window.unwrap();
    let flushed =
        commit_flush(&mut g, 300, window, cache_writer(&cache, b"weights-after")).unwrap();
    assert_eq!(flushed, Some(Collapse::NonFinite));
    let stepped = commit_step(&mut g, d.path(), 300, step_loss, 1e-4).unwrap();
    assert!(stepped.is_some());
    assert_eq!(
        fs::read(&cache).unwrap(),
        b"weights-before",
        "the cache bytes changed"
    );
    assert_eq!(
        fs::read(&resume).unwrap(),
        resume_before,
        "resume_state.json changed"
    );
    let rec =
        fs::read_to_string(d.path().join(COLLAPSE_STATE)).expect("collapse_state.json written");
    assert!(
        rec.contains("\"step\":300") && rec.contains("\"status\":\"COLLAPSED\""),
        "{rec}"
    );
}

#[test]
fn a_healthy_step_writes_resume_state() {
    let d = TempDir::new("step-ok");
    let mut g = Guard::new();
    assert_eq!(commit_step(&mut g, d.path(), 7, 3.25, 1e-4).unwrap(), None);
    let s = fs::read_to_string(d.path().join(RESUME_STATE)).unwrap();
    assert!(s.starts_with("{\"step\":7,"), "{s}");
    assert!(!d.path().join(COLLAPSE_STATE).exists());
}

#[test]
fn the_thresholds_are_unchanged() {
    assert_eq!((CEILING_AFTER_STEP, LOSS_CEILING), (200, 15.0));
    assert_eq!(
        loss_collapse(200, 16.0),
        None,
        "the ceiling starts after step 200"
    );
    assert_eq!(loss_collapse(201, 16.0), Some(Collapse::AboveCeiling));
    assert_eq!(loss_collapse(201, 15.0), None, "the ceiling is strict");
    assert_eq!(loss_collapse(0, f32::NAN), Some(Collapse::NonFinite));
    assert_eq!(
        loss_collapse(0, f32::NEG_INFINITY),
        Some(Collapse::NonFinite)
    );
    assert_eq!(loss_collapse(0, 1000.0), None);
}

fn set_mtime(p: &Path, t: SystemTime) {
    fs::File::options()
        .write(true)
        .open(p)
        .unwrap()
        .set_modified(t)
        .unwrap();
}

#[test]
fn startup_says_so_when_the_collapse_is_newer_than_the_resume_point() {
    let d = TempDir::new("notice");
    assert_eq!(collapse_notice(d.path()), None);
    let resume = d.path().join(RESUME_STATE);
    let collapse = d.path().join(COLLAPSE_STATE);
    fs::write(&collapse, br#"{"step":300}"#).unwrap();
    let only = collapse_notice(d.path()).expect("a collapse with no resume point must be reported");
    assert!(only.contains("without"), "{only}");
    fs::write(&resume, br#"{"step":299}"#).unwrap();
    let t0 = SystemTime::now() - Duration::from_secs(60);
    set_mtime(&resume, t0);
    set_mtime(&collapse, t0 + Duration::from_secs(10));
    let newer = collapse_notice(d.path()).expect("a newer collapse must be reported");
    assert!(
        newer.contains("newer") && newer.contains("\"step\":300"),
        "{newer}"
    );
    set_mtime(&resume, t0 + Duration::from_secs(20));
    assert_eq!(
        collapse_notice(d.path()),
        None,
        "a later resume point supersedes the collapse"
    );
}

/// the binary keeps every collapse decision and both guarded writes on collapse_guard (no copied thresholds,
/// no direct resume_state.json write in the training loop)
#[test]
fn the_binary_writes_through_the_guard() {
    let src = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/bin/train_qat_qwen35.rs"
    ))
    .unwrap();
    let flushes = src.matches("collapse_guard::commit_flush(").count();
    assert_eq!(
        flushes, 2,
        "both accumulation flushes (preload and cache) go through commit_flush"
    );
    assert_eq!(src.matches("collapse_guard::commit_step(").count(), 1);
    assert!(src.contains("collapse_guard::loss_collapse(global_step, avg_loss)"));
    assert!(
        !src.contains("avg_loss > 15.0") && !src.contains("global_step > 200 &&"),
        "a copied threshold"
    );
    // the preload path's 2.5 h checkpoint and its end-of-run cache write refuse once the guard has tripped. Today
    // both collapse branches exit(1) right after tripping it, so these writes are not reachable after a collapse
    // and cannot be driven without a model; the source check keeps the refusal in place if that exit ever moves.
    assert!(
        src.contains("&& guard.tripped().is_none()\n                && last_ckpt_time.elapsed()"),
        "the checkpoint write must refuse after a collapse"
    );
    let final_write = src
        .find("FP32キャッシュ最終書き戻し")
        .expect("the end-of-run cache write");
    assert!(
        src[final_write..]
            .lines()
            .take(3)
            .any(|l| l.trim() == "if guard.tripped().is_none() {"),
        "the end-of-run cache write must refuse after a collapse"
    );
    let direct: Vec<&str> = src
        .match_indices("fs::write(")
        .map(|(at, _)| {
            let mut end = (at + 160).min(src.len());
            while !src.is_char_boundary(end) {
                end -= 1;
            }
            &src[at..end]
        })
        .filter(|w| {
            (w.contains("resume_state.json") || w.contains("resume_path"))
                && !w.contains("best_dir")
        })
        .collect();
    assert!(
        direct.is_empty(),
        "resume_state.json written outside the guard: {direct:?}"
    );
}
