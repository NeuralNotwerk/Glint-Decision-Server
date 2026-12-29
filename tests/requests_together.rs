//! How the engine runs requests together (`Engine::batch`, and the queue behind `Engine::decide_while`), on a model
//! made up here: its answers are a function of the request alone, and it records every call. No model file and no
//! device work; the CPU backend is built and opened only because an engine holds a device.
//!
//! - a batch with a refused request in it: the others share one pass, in order, the refused one has its error;
//! - requests that wait for the device are taken along by the one whose turn comes, within the token limit;
//! - one whose caller left while it waited is not taken along, and is told so;
//! - a pass that fails leaves every request to run alone, with the same answers;
//! - `Join::rows == 0` runs every request alone;
//! - a request that a shared pass would make longer by more than `Join::repeat` rows runs alone.

mod common;

use glint::backend::{Device, Quant, Weight};
use glint::contract::{Question, Refusal};
use glint::d1q::Manifest;
use glint::engine::{Engine, Join};
use glint::family::{Loaded, Prepared, Text};
use glint::model::{Cancelled, Level, LinearRef, Trace};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

fn device() -> Device {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    let lib = BUILT.get_or_init(|| {
        let root = common::root();
        let out = root.join("target/backends-test-together");
        let status = std::process::Command::new("make").arg("-C").arg(root.join("kernels/cpu")).arg(format!("OUT={}", out.display())).status().expect("running make");
        assert!(status.success(), "building the CPU backend failed");
        out.join(format!("libglint_cpu{}", std::env::consts::DLL_SUFFIX))
    });
    Device::open(lib, "threads=1").unwrap()
}

/// `{"n": tokens}`, and `{"bad": true}` is refused.
struct Words;

impl Text for Words {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        if body["bad"].as_bool() == Some(true) {
            return Err(Refusal::Invalid("made to be refused".into()));
        }
        Ok(Prepared {
            questions: vec![("q".into(), Question::Noul { instructions: "?".into(), criteria: None })],
            sequences: Vec::new(),
            readouts: vec![Vec::new()],
            slot_readouts: Vec::new(),
            temperatures: vec![1.0],
            input_tokens: body["n"].as_u64().unwrap_or(1) as usize,
            visuals: Vec::new(),
        })
    }
    fn max_tokens(&self) -> usize {
        1 << 20
    }
    fn limit_tokens(&mut self, _n: usize) {}
    /// Made up: a shared pass repeats as many rows as the token count has below its thousands.
    fn repeated(&self, prep: &Prepared) -> usize {
        prep.input_tokens % 1000
    }
}

/// What the made-up model answers a request of `n` tokens.
fn yes(n: usize) -> f64 {
    1.0 / (1.0 + n as f64)
}

#[derive(Default)]
struct Calls {
    /// The token counts of every call: one for a request alone, several for a pass.
    made: Mutex<Vec<Vec<usize>>>,
}

struct Made {
    dev: Device,
    calls: Arc<Calls>,
    /// How long a call holds the device.
    takes: Duration,
    /// Passes of several fail.
    fails: bool,
}

impl Loaded for Made {
    fn level(&self) -> Level {
        Level::Stages
    }
    fn device(&self) -> &Device {
        &self.dev
    }
    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, _trace: Option<Trace>) -> anyhow::Result<Vec<Vec<f64>>> {
        self.calls.made.lock().unwrap().push(vec![prep.input_tokens]);
        std::thread::sleep(self.takes);
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(Cancelled.into());
        }
        Ok(vec![vec![yes(prep.input_tokens), 1.0 - yes(prep.input_tokens)]])
    }
    fn linear(&self, _name: &str) -> Option<(&Weight, LinearRef, &Quant)> {
        None
    }
    fn linear_names(&self) -> Vec<String> {
        Vec::new()
    }
    fn runs_together(&self) -> bool {
        true
    }
    fn together(&self, requests: &[&Prepared], rows: usize, _cancel: Option<&AtomicBool>) -> Option<anyhow::Result<Vec<Vec<Vec<f64>>>>> {
        assert!(rows > 0, "asked for a pass of no rows");
        self.calls.made.lock().unwrap().push(requests.iter().map(|r| r.input_tokens).collect());
        std::thread::sleep(self.takes);
        if self.fails {
            return Some(Err(anyhow::anyhow!("made to fail")));
        }
        Some(Ok(requests.iter().map(|r| vec![vec![yes(r.input_tokens), 1.0 - yes(r.input_tokens)]]).collect()))
    }
}

fn engine(join: Join, takes_ms: u64, fails: bool) -> (Arc<Engine>, Arc<Calls>) {
    let calls = Arc::new(Calls::default());
    let dev = device();
    let manifest: Manifest = serde_json::from_str(r#"{"format": "d1q-1", "groups": {}, "linears": {}}"#).unwrap();
    let model = Made { dev: dev.clone(), calls: calls.clone(), takes: Duration::from_millis(takes_ms), fails };
    let family = glint::family::find("intern").unwrap(); // only its name is read
    (Arc::new(Engine::of(family, Box::new(Words), Box::new(model), manifest, PathBuf::new(), "made".into(), dev, join)), calls)
}

fn noul(v: &Value) -> f64 {
    v["answers"]["q"]["noul"].as_f64().unwrap_or_else(|| panic!("no answer in {v}"))
}

#[test]
fn a_batch_shares_a_pass_around_a_refused_request() {
    let (e, calls) = engine(Join::default(), 0, false);
    let body = json!({"requests": [{"n": 3}, {"bad": true}, {"n": 5}, {"n": 2}]});
    let out = e.batch(&body, None).unwrap();
    let r = out["responses"].as_array().unwrap();
    assert_eq!(r.len(), 4);
    assert_eq!((noul(&r[0]), noul(&r[2]), noul(&r[3])), (yes(3), yes(5), yes(2)));
    assert_eq!(r[1]["error"]["code"], 400);
    assert_eq!((out["usage"]["refused"].as_u64(), out["usage"]["requests"].as_u64(), out["usage"]["input_tokens"].as_u64()), (Some(1), Some(4), Some(10)));
    assert_eq!((e.capabilities()["together"]["runs"].as_u64(), e.capabilities()["together"]["requests"].as_u64()), (Some(1), Some(3)));
    // one pass for the three that are valid, in their order
    assert_eq!(*calls.made.lock().unwrap(), [vec![3, 5, 2]]);
    // one valid request is no pass
    let out = e.batch(&json!({"requests": [{"bad": true}, {"n": 7}]}), None).unwrap();
    assert_eq!(noul(&out["responses"][1]), yes(7));
    assert_eq!(calls.made.lock().unwrap().last(), Some(&vec![7]));
}

#[test]
fn a_request_that_a_shared_pass_would_make_much_longer_runs_alone() {
    let (e, calls) = engine(Join { repeat: 100, ..Join::default() }, 0, false);
    // 3000 and 7100 repeat nothing and 100 rows; 5101 would repeat 101
    let out = e.batch(&json!({"requests": [{"n": 3000}, {"n": 5101}, {"n": 7100}]}), None).unwrap();
    let r = out["responses"].as_array().unwrap();
    assert_eq!((noul(&r[0]), noul(&r[1]), noul(&r[2])), (yes(3000), yes(5101), yes(7100)));
    assert_eq!(*calls.made.lock().unwrap(), [vec![3000, 7100], vec![5101]]);
}

#[test]
fn a_pass_that_fails_leaves_each_request_to_run_alone() {
    let (e, calls) = engine(Join::default(), 0, true);
    let out = e.batch(&json!({"requests": [{"n": 3}, {"n": 5}]}), None).unwrap();
    assert_eq!((noul(&out["responses"][0]), noul(&out["responses"][1])), (yes(3), yes(5)));
    assert_eq!(*calls.made.lock().unwrap(), [vec![3, 5], vec![3], vec![5]]);
}

#[test]
fn no_rows_for_a_pass_means_every_request_alone() {
    let (e, calls) = engine(Join { rows: 0, ..Join::default() }, 0, false);
    let out = e.batch(&json!({"requests": [{"n": 3}, {"n": 5}]}), None).unwrap();
    assert_eq!((noul(&out["responses"][0]), noul(&out["responses"][1])), (yes(3), yes(5)));
    assert_eq!(*calls.made.lock().unwrap(), [vec![3], vec![5]]);
}

/// A request sent from a thread of its own, and the flag that says its caller left.
fn send(e: &Arc<Engine>, n: usize) -> (std::thread::JoinHandle<Result<Value, Refusal>>, Arc<AtomicBool>) {
    let gone = Arc::new(AtomicBool::new(false));
    let (e, g) = (e.clone(), gone.clone());
    (std::thread::spawn(move || e.decide_while(&json!({"n": n}), &g)), gone)
}

#[test]
fn waiting_requests_are_taken_along_but_not_one_whose_caller_left() {
    let (e, calls) = engine(Join { tokens: 100, repeat: 1000, ..Join::default() }, 300, false);
    // the first finds nobody waiting and runs alone, holding the device
    let (first, _) = send(&e, 1000);
    std::thread::sleep(Duration::from_millis(100));
    // these wait behind it: one leaves, one is over the token limit with the others
    let (a, _) = send(&e, 10);
    let (b, _) = send(&e, 20);
    let (left, gone) = send(&e, 30);
    std::thread::sleep(Duration::from_millis(50));
    let (big, _) = send(&e, 95);
    std::thread::sleep(Duration::from_millis(50));
    gone.store(true, Ordering::Relaxed);
    assert_eq!(noul(&first.join().unwrap().unwrap()), yes(1000));
    assert_eq!(noul(&a.join().unwrap().unwrap()), yes(10));
    assert_eq!(noul(&b.join().unwrap().unwrap()), yes(20));
    assert_eq!(noul(&big.join().unwrap().unwrap()), yes(95));
    assert!(matches!(left.join().unwrap(), Err(Refusal::Cancelled)), "the one whose caller left");
    let made = calls.made.lock().unwrap().clone();
    assert_eq!(made[0], [1000]);
    // nobody ran the request that was left, alone or in a pass
    assert!(made.iter().all(|c| !c.contains(&30)), "{made:?}");
    // a pass is the one whose turn came, then others of at most 100 tokens together
    for c in &made {
        assert!(c.iter().skip(1).sum::<usize>() <= 100, "{made:?}");
    }
    assert!(made.len() <= 4, "at least one pass was shared: {made:?}");
}
