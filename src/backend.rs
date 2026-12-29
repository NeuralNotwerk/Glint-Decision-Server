//! The device backend: a shared library implementing `kernels/glint_backend.h`,
//! loaded at run time. Nothing in this file (or anywhere in the host) knows
//! which device or vendor is behind it.

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const ABI_VERSION: u32 = 1;
/// The feature level of the header this host was written against.
pub const FEATURE_LEVEL: u32 = 2;

type Dev = *mut c_void;
type H = *mut c_void;

pub const DTYPE_F32: u32 = 1;
pub const DTYPE_BF16: u32 = 2;
pub const DTYPE_F16: u32 = 3;

pub const CAP_ASYNC: u32 = 1 << 0;
pub const CAP_WHOLE_FORWARD: u32 = 1 << 1;
pub const CAP_STAGES: u32 = 1 << 2;
pub const CAP_REFERENCE: u32 = 1 << 3;
pub const CAP_BLOCKS: u32 = 1 << 4;
pub const CAP_GRAPH_FILE: u32 = 1 << 5;

pub const BLOCK_CONV: u32 = 1;
pub const BLOCK_ATTENTION: u32 = 2;
pub const BLOCK_FFN: u32 = 3;

pub const BLOCK_GDN: u32 = 4;
pub const BLOCK_GATED_ATTENTION: u32 = 5;
/// Attention without Q/K norms or a gate, its rotary frequencies given as a table.
pub const BLOCK_PLAIN_ATTENTION: u32 = 7;

pub const MASK_SET: u32 = 1;
pub const MASK_WINDOW: u32 = 2;
pub const MASK_BRANCH: u32 = 3;
// the encoder section
pub const BLOCK_ENCODER_ATTENTION: u32 = 8;
pub const BLOCK_ENCODER_FFN: u32 = 9;
pub const MASK_NEAR: u32 = 4;
pub const OP_ACTIVATE: u64 = 1 << 16;
pub const OP_MASK_NEAR: u64 = 1 << 17;
pub const OP_ROPE_NO_NORM: u64 = 1 << 18;
pub const FEATURE_GRAPH_SCORER: u64 = 1 << 9;
// audio encoders: two operations looked up together, and three existing ones on float32 buffers
pub const OP_CONV2D_DEPTHWISE: u64 = 1 << 19;
pub const OP_SILU: u64 = 1 << 20;
pub const FEATURE_CAUSAL_F32: u64 = 1 << 10;
// vision-language trunks with multi-axis positions: two operations looked up together
pub const OP_GELU_TANH: u64 = 1 << 21;
pub const OP_ATTENTION_AXES: u64 = 1 << 22;
// the float codes section
pub const FEATURE_FLOAT_CODES: u64 = 1 << 11;
/// E4M3 activation codes, where the integer ones pass their bits.
pub const CODES_E4M3: u32 = 0x108;
/// NVFP4 activation codes: E2M1 with an E4M3 scale per 16 inputs.
pub const CODES_NVFP4: u32 = 0x204;
pub const ELEMENT_E4M3: u32 = 1;
pub const ELEMENT_E5M2: u32 = 2;
pub const ELEMENT_E2M1: u32 = 3;
pub const SCALE_NONE: u32 = 0;
pub const SCALE_E8M0: u32 = 1;
pub const SCALE_E4M3: u32 = 2;

pub const OP_ADD: u64 = 1 << 0;
pub const OP_LINEAR_BIAS: u64 = 1 << 1;
pub const OP_ATTENTION_ROPE: u64 = 1 << 2;
pub const OP_GATE: u64 = 1 << 3;
pub const OP_GDN: u64 = 1 << 4;
pub const OP_POINTER_HEAD: u64 = 1 << 5;
pub const OP_MASK_BRANCH: u64 = 1 << 6;
pub const OP_GDN_BRANCH: u64 = 1 << 7;
// feature level 3: the vision path
pub const OP_SCATTER: u64 = 1 << 8;
pub const OP_LAYERNORM: u64 = 1 << 9;
pub const OP_GELU: u64 = 1 << 10;
pub const OP_MERGE_ROWS: u64 = 1 << 11;
pub const OP_CONV2D_GATE: u64 = 1 << 12;
pub const OP_ATTENTION_AXIAL: u64 = 1 << 13;
/// Optional, looked up on its own: `glint_attention_prepare_table`.
pub const OP_ATTENTION_TABLE: u64 = 1 << 15;

/// The convolution block over a branched sequence.
pub const BLOCK_CONV_BRANCH: u32 = 6;
/// `glint_conv_gate_branch`, looked up on its own.
pub const OP_CONV_BRANCH: u64 = 1 << 14;
/// `GLINT_BLOCK_GATED_ATTENTION` without a gate (`w_gate == NULL`).
pub const FEATURE_UNGATED: u64 = 1 << 8;

pub const FEATURE_PRENORM: u64 = 1 << 0;
pub const FEATURE_BRANCH: u64 = 1 << 1;
pub const FEATURE_GRAPH_POINTER: u64 = 1 << 2;
pub const FEATURE_GRAPH_FEATURES: u64 = 1 << 3;
/// Level 3, optional: float32 buffers on a backend whose working precision is narrower (`glint_buffer_alloc_f32`).
pub const FEATURE_BUFFER_F32: u64 = 1 << 4;
/// Gated-attention blocks accept `GLINT_MASK_SET` with an empty state and one
/// group, which is full (non-causal) attention over the complete sequence.
pub const FEATURE_FULL_ATTENTION: u64 = 1 << 5;
/// Level 3, optional: a pointer graph with a layer norm in front of its head (`glint_graph_create_pointer_layernorm`).
pub const FEATURE_GRAPH_POINTER_LAYERNORM: u64 = 1 << 6;
/// Level 3, optional: a whole forward that also returns hidden states from between the blocks (`glint_graph_run_taps`).
pub const FEATURE_GRAPH_TAPS: u64 = 1 << 7;

/// `glint_grid`: one frame's patch grid, rows in merge-block order.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub height: u32,
    pub width: u32,
    pub merge: u32,
    pub reserved: u32,
}

impl Grid {
    /// Each row's patch position, down and across: the patches of a merge
    /// block are consecutive rows.
    pub fn positions(&self) -> (Vec<i32>, Vec<i32>) {
        let (h, w, m) = (self.height as usize, self.width as usize, self.merge as usize);
        let (mut ys, mut xs) = (vec![0i32; h * w], vec![0i32; h * w]);
        for y in 0..h {
            for x in 0..w {
                let row = ((y / m) * (w / m) + x / m) * m * m + (y % m) * m + x % m;
                ys[row] = y as i32;
                xs[row] = x as i32;
            }
        }
        (ys, xs)
    }
}

/// `glint_features`
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawFeatures {
    struct_size: u32,
    feature_level: u32,
    ops: u64,
    block_kinds: u64,
    flags: u64,
}

/// What a backend implements beyond feature level 1 (`glint_get_features`).
/// A library without that symbol is a level 1 backend: the three first block
/// kinds, none of the later operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub level: u32,
    pub ops: u64,
    pub block_kinds: u64,
    pub flags: u64,
}

impl Features {
    pub const LEVEL_1: Features =
        Features { level: 1, ops: 0, block_kinds: (1 << BLOCK_CONV) | (1 << BLOCK_ATTENTION) | (1 << BLOCK_FFN), flags: 0 };

    /// The first thing in `needs` this backend lacks, by its header name.
    pub fn missing(&self, needs: &Features) -> Option<String> {
        const OPS: [(u64, &str); 23] = [
            (OP_GELU_TANH, "the tanh GELU activation (glint_gelu_tanh)"),
            (OP_ATTENTION_AXES, "the multi-axis rotary embedding (glint_attention_prepare_axes)"),
            (OP_CONV2D_DEPTHWISE, "the strided depthwise 2-D convolution (glint_conv2d_depthwise)"),
            (OP_SILU, "the SiLU activation (glint_silu)"),
            (OP_CONV_BRANCH, "the gated convolution over a branched sequence (glint_conv_gate_branch)"),
            (OP_ATTENTION_TABLE, "the rotary embedding by frequency table (glint_attention_prepare_table)"),
            (OP_ACTIVATE, "the activation with bias (glint_activate)"),
            (OP_MASK_NEAR, "the near mask (GLINT_MASK_NEAR)"),
            (OP_ROPE_NO_NORM, "the rotary embedding without normalisation (GLINT_OP_ROPE_NO_NORM)"),
            (OP_SCATTER, "the row scatter (glint_scatter)"),
            (OP_LAYERNORM, "layer normalisation (glint_layernorm)"),
            (OP_GELU, "the GELU activation (glint_gelu)"),
            (OP_MERGE_ROWS, "the row merge (glint_merge_rows)"),
            (OP_CONV2D_GATE, "the gated 2-D convolution (glint_conv2d_gate)"),
            (OP_ATTENTION_AXIAL, "the per-axis rotary embedding (glint_attention_prepare_axial)"),
            (OP_ADD, "the residual add (glint_add)"),
            (OP_LINEAR_BIAS, "a linear with bias (glint_linear_bias)"),
            (OP_ATTENTION_ROPE, "the partial rotary embedding (glint_attention_prepare_rope)"),
            (OP_GATE, "the element-wise gate (glint_gate)"),
            (OP_GDN, "the gated-delta-net stage (glint_gdn)"),
            (OP_POINTER_HEAD, "the pointer read (glint_pointer_head)"),
            (OP_MASK_BRANCH, "the branch mask (GLINT_MASK_BRANCH)"),
            (OP_GDN_BRANCH, "the gated-delta-net stage over a branched sequence (GLINT_OP_GDN_BRANCH)"),
        ];
        const KINDS: [(u32, &str); 9] = [
            (BLOCK_CONV_BRANCH, "the convolution block over a branched sequence (GLINT_BLOCK_CONV_BRANCH)"),
            (BLOCK_PLAIN_ATTENTION, "the ungated attention block (GLINT_BLOCK_PLAIN_ATTENTION)"),
            (BLOCK_ENCODER_ATTENTION, "the encoder attention block (GLINT_BLOCK_ENCODER_ATTENTION)"),
            (BLOCK_ENCODER_FFN, "the encoder feed-forward block (GLINT_BLOCK_ENCODER_FFN)"),
            (BLOCK_CONV, "the convolution block (GLINT_BLOCK_CONV)"),
            (BLOCK_ATTENTION, "the attention block (GLINT_BLOCK_ATTENTION)"),
            (BLOCK_FFN, "the feed-forward block (GLINT_BLOCK_FFN)"),
            (BLOCK_GDN, "the gated-delta-net block (GLINT_BLOCK_GDN)"),
            (BLOCK_GATED_ATTENTION, "the gated attention block (GLINT_BLOCK_GATED_ATTENTION)"),
        ];
        const FLAGS: [(u64, &str); 12] = [
            (FEATURE_FLOAT_CODES, "weights and activations in small floats (GLINT_FEATURE_FLOAT_CODES)"),
            (FEATURE_CAUSAL_F32, "causal convolution and windowed attention in float32 buffers (GLINT_FEATURE_CAUSAL_F32)"),
            (FEATURE_GRAPH_TAPS, "the whole forward with hidden states read between blocks (GLINT_FEATURE_GRAPH_TAPS)"),
            (FEATURE_GRAPH_POINTER_LAYERNORM, "a layer norm in front of a graph's pointer head (GLINT_FEATURE_GRAPH_POINTER_LAYERNORM)"),
            (FEATURE_UNGATED, "the attention block without a gate (GLINT_FEATURE_UNGATED)"),
            (FEATURE_GRAPH_SCORER, "the whole forward with a scorer (GLINT_FEATURE_GRAPH_SCORER)"),
            (FEATURE_BUFFER_F32, "float32 buffers (GLINT_FEATURE_BUFFER_F32)"),
            (FEATURE_GRAPH_FEATURES, "the whole forward with vision features (GLINT_FEATURE_GRAPH_FEATURES)"),
            (FEATURE_PRENORM, "pre-norm blocks (GLINT_FEATURE_PRENORM)"),
            (FEATURE_BRANCH, "branched sequences in blocks (GLINT_FEATURE_BRANCH)"),
            (FEATURE_GRAPH_POINTER, "the whole forward with a pointer head (GLINT_FEATURE_GRAPH_POINTER)"),
            (FEATURE_FULL_ATTENTION, "full attention in gated-attention blocks (GLINT_FEATURE_FULL_ATTENTION)"),
        ];
        let lacks = |have: u64, need: u64, bit: u64| need & bit != 0 && have & bit == 0;
        OPS.iter()
            .find(|(b, _)| lacks(self.ops, needs.ops, *b))
            .map(|(_, n)| *n)
            .or_else(|| KINDS.iter().find(|(k, _)| lacks(self.block_kinds, needs.block_kinds, 1 << k)).map(|(_, n)| *n))
            .or_else(|| FLAGS.iter().find(|(b, _)| lacks(self.flags, needs.flags, *b)).map(|(_, n)| *n))
            .map(str::to_string)
    }
}

/// `glint_gdn_shape`
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GdnShape {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
}

/// `glint_pointer`
#[repr(C)]
struct RawPointer {
    wq: H,
    bq: H,
    wk: H,
    bk: H,
    scale: f32,
    reserved: u32,
}

/// `glint_gdn_block`
#[repr(C)]
struct RawGdn {
    norm_in: H,
    q_in: H,
    w_qkv: H,
    w_z: H,
    ab: H,
    kernel: H,
    a_log: H,
    dt_bias: H,
    norm: H,
    q_out: H,
    w_out: H,
    norm_out: H,
    eps: f32,
    shape: GdnShape,
}

/// `glint_gated_attention_block`
#[repr(C)]
struct RawGatedAttn {
    norm_in: H,
    q_in: H,
    w_qkv: H,
    w_gate: H,
    q_norm: H,
    k_norm: H,
    q_out: H,
    w_o: H,
    norm_out: H,
    eps: f32,
    shape: AttnShape,
    rope_theta: f64,
    rope_dim: u32,
    mask_kind: u32,
    window: u32,
    reserved: u32,
}

/// `glint_rope_table`
#[repr(C)]
#[derive(Clone, Copy)]
struct RawRope {
    inv_freq: *const f32,
    pairs: u32,
    scale_span: u32,
    scale_beta: f64,
}

/// A rotary embedding given as its frequencies, one per pair of a head, and
/// a query scale `1 + scale_beta * ln(1 + floor(position / scale_span))`
/// (`scale_span` 0: none).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTable {
    pub inv_freq: Vec<f32>,
    pub scale_span: u32,
    pub scale_beta: f64,
}

impl RopeTable {
    fn raw(&self) -> RawRope {
        RawRope { inv_freq: self.inv_freq.as_ptr(), pairs: self.inv_freq.len() as u32, scale_span: self.scale_span, scale_beta: self.scale_beta }
    }
}

/// `glint_plain_attention_block`
#[repr(C)]
struct RawPlainAttn {
    norm_in: H,
    q_in: H,
    w_qkv: H,
    q_out: H,
    w_o: H,
    norm_out: H,
    eps: f32,
    shape: AttnShape,
    rope: RawRope,
    mask_kind: u32,
    reserved: u32,
}

/// `glint_pointer_request`
#[repr(C)]
struct RawPointerRequest {
    ids: *const i32,
    n_tokens: u64,
    state_len: u64,
    group: *const i32,
    rows: *const i32,
    counts: *const u32,
    n_questions: u64,
}

/// `glint_encoder_attention_block`
#[repr(C)]
struct RawEncoderAttn {
    norm: H,
    norm_bias: H,
    q_in: H,
    w_qkv: H,
    b_qkv: H,
    q_out: H,
    w_o: H,
    b_o: H,
    shape: AttnShape,
    rope_theta: f64,
    rope_dim: u32,
    window: u32,
    eps: f32,
    reserved: u32,
}

/// `glint_encoder_ffn_block`
#[repr(C)]
struct RawEncoderFfn {
    norm: H,
    norm_bias: H,
    q_in: H,
    w_in: H,
    b_in: H,
    q_mid: H,
    w_out: H,
    b_out: H,
    eps: f32,
    activation: u32,
}

/// `glint_scorer`
#[repr(C)]
struct RawScorer {
    embed: H,
    embed_norm: H,
    embed_bias: H,
    trunk_blocks: u64,
    final_norm: H,
    final_bias: H,
    types: H,
    score_norm: H,
    score_bias: H,
    w1: H,
    b1: H,
    w2: H,
    b2: f32,
    eps: f32,
}

/// `glint_scorer_request`
#[repr(C)]
struct RawScorerRequest {
    ids: *const i32,
    types: *const i32,
    n_tokens: u64,
    state_len: u64,
    group: *const i32,
    rows: *const i32,
    n_rows: u64,
}

/// `GLINT_ACT_*`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Activation {
    None = 0,
    Relu = 1,
    Gelu = 2,
    /// `[T, 2n]` to `[T, n]`: gelu of the first half times the second.
    Geglu = 3,
}

/// A scorer graph's tensors around its blocks (`glint_scorer`).
pub struct Scorer<'a> {
    pub embed: &'a Tensor,
    pub embed_norm: &'a Tensor,
    /// Blocks before the final norm and the type vectors.
    pub trunk_blocks: usize,
    pub final_norm: &'a Tensor,
    pub types: &'a Tensor,
    pub score_norm: &'a Tensor,
    pub score_bias: &'a Tensor,
    pub w1: &'a Tensor,
    pub b1: &'a Tensor,
    pub w2: &'a Tensor,
    pub b2: f32,
    pub eps: f32,
}

/// A pointer head's tensors on the device (`glint_pointer`).
pub struct Pointer<'a> {
    pub wq: &'a Tensor,
    pub bq: &'a Tensor,
    pub wk: &'a Tensor,
    pub bk: &'a Tensor,
    pub scale: f32,
}

/// A layer norm's constants: over the rows a pointer head reads, before its linears.
#[derive(Clone, Copy)]
pub struct HeadNorm<'a> {
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
    pub eps: f32,
}

impl Pointer<'_> {
    fn raw(&self) -> RawPointer {
        RawPointer { wq: self.wq.h, bq: self.bq.h, wk: self.wk.h, bk: self.bk.h, scale: self.scale, reserved: 0 }
    }
}

/// A branched sequence (`glint_run_context`): the state, then branches that
/// each continue from its end. `Chain` is one row after another.
#[derive(Clone, Copy, Debug)]
pub enum Rows<'a> {
    Chain,
    Branched { state_len: usize, group: &'a [i32] },
}

/// `glint_float_format`: a float weight's element grid and the layout of its block scales.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct FloatFormat {
    pub element: u32,
    pub scale_type: u32,
    pub block: u32,
    pub reserved: u32,
}

impl FloatFormat {
    /// Bytes of one row of codes.
    pub fn stride(&self, cols: usize) -> usize {
        if self.element == ELEMENT_E2M1 { cols.div_ceil(2) } else { cols }
    }
    /// Block scales of one row.
    pub fn blocks(&self, cols: usize) -> usize {
        if self.block == 0 { 0 } else { cols.div_ceil(self.block as usize) }
    }
    /// The usual name, where the pair of choices has one.
    pub fn name(&self) -> String {
        match (self.element, self.scale_type, self.block) {
            (ELEMENT_E4M3, SCALE_NONE, 0) => "fp8".into(),
            (ELEMENT_E2M1, SCALE_NONE, 0) => "fp4".into(),
            (ELEMENT_E4M3, SCALE_E8M0, 32) => "mxfp8".into(),
            (ELEMENT_E2M1, SCALE_E8M0, 32) => "mxfp4".into(),
            (ELEMENT_E2M1, SCALE_E4M3, 16) => "nvfp4".into(),
            (e, s, b) => {
                let element = ["?", "e4m3", "e5m2", "e2m1"][e.min(3) as usize];
                if b == 0 { element.into() } else { format!("{element}/{}x{b}", ["none", "e8m0", "e4m3"][s.min(2) as usize]) }
            }
        }
    }
}

/// `glint_float_support`: a weight format the backend loads, and how it runs it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FloatSupport {
    pub format: FloatFormat,
    pub activation: u32,
    pub weight_bits: u32,
    pub native: u32,
    pub relative_rate: f32,
}

impl FloatSupport {
    /// The pair's name: the weight format, and the activations where they are not E4M3 ("nvfp4 x nvfp4").
    pub fn name(&self) -> String {
        match self.activation {
            CODES_E4M3 => self.format.name(),
            a => format!("{} x {}", self.format.name(), codes_name(a)),
        }
    }
}

/// The name of an activation code type, as a manifest's `act_kind` gives it.
pub fn codes_name(bits: u32) -> &'static str {
    match bits {
        CODES_E4M3 => "e4m3",
        CODES_NVFP4 => "nvfp4",
        _ => "integer",
    }
}

/// Bytes of one row of activation codes as `Codes::read` and `write` have them: NVFP4's block scales follow the codes.
pub fn codes_width(cols: usize, bits: u32) -> usize {
    if bits == CODES_NVFP4 { cols + cols.div_ceil(16) } else { cols }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Precision {
    pub weight_bits: u8,
    pub activation_bits: u8,
    pub reserved: u16,
    pub relative_rate: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawCaps {
    pub struct_size: u32,
    pub abi_version: u32,
    pub flags: u32,
    pub float_bits: u32,
    pub n_precisions: u32,
    pub precisions: [Precision; 16],
    pub preferred_level: u32,
    pub attention_query_rows: u32,
    pub max_rows: u32,
    pub request_mb: u32,
    pub preferred_build: [c_char; 32],
    pub memory_total: u64,
    pub memory_free: u64,
    pub device_name: [c_char; 128],
}

/// What a device reports about itself.
#[derive(Clone, Debug)]
pub struct Caps {
    pub flags: u32,
    pub float_bits: u32,
    /// Fastest first.
    pub precisions: Vec<Precision>,
    /// The float weight formats it loads (`GLINT_FEATURE_FLOAT_CODES`); empty without them.
    pub floats: Vec<FloatSupport>,
    /// 1 stages, 2 blocks, 3 whole forward.
    pub preferred_level: u32,
    /// The build (bit-width mix) the backend says is fastest on its hardware; may be empty.
    pub preferred_build: String,
    pub attention_query_rows: u32,
    pub max_rows: u32,
    /// The request memory, in MiB, that a pass should fit to run at the backend's speed; 0: no such limit known.
    pub request_mb: u32,
    pub memory_total: u64,
    pub memory_free: u64,
    pub device_name: String,
}

impl Caps {
    /// Whether the device multiplies this weight x activation width natively.
    pub fn runs(&self, weight_bits: u32, activation_bits: u32) -> bool {
        self.precisions
            .iter()
            .any(|p| p.weight_bits as u32 == weight_bits && p.activation_bits as u32 == activation_bits)
    }
    /// Relative rate of a pair (1.0 when the backend has not measured it).
    pub fn rate(&self, weight_bits: u32, activation_bits: u32) -> Option<f64> {
        self.precisions
            .iter()
            .find(|p| p.weight_bits as u32 == weight_bits && p.activation_bits as u32 == activation_bits)
            .map(|p| if p.relative_rate > 0.0 { p.relative_rate as f64 } else { 1.0 })
    }
    /// Relative rate of a float weight format with activations of code type `activation` (`CODES_*`); None when the
    /// device does not multiply the two.
    /// One that nobody has measured on the card counts as slow: a build with a known rate is served before it.
    pub fn float_rate(&self, format: &FloatFormat, activation: u32) -> Option<f64> {
        self.floats
            .iter()
            .find(|f| f.format == *format && f.activation == activation)
            .map(|f| if f.relative_rate > 0.0 { f.relative_rate as f64 } else { 0.01 })
    }
    pub fn precision_list(&self) -> String {
        let v: Vec<String> = self
            .precisions
            .iter()
            .map(|p| format!("w{}a{}", p.weight_bits, p.activation_bits))
            .chain(self.floats.iter().map(FloatSupport::name))
            .collect();
        v.join(", ")
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub reserved: u32,
}

/// `glint_conv_block`
#[repr(C)]
struct RawConv {
    norm_in: H,
    q_in: H,
    w_in: H,
    kernel: H,
    q_out: H,
    w_out: H,
    norm_out: H,
    eps: f32,
}

/// `glint_attention_block`
#[repr(C)]
struct RawAttn {
    norm_in: H,
    q_in: H,
    w_qkv: H,
    gate: H,
    q_norm: H,
    k_norm: H,
    q_out: H,
    w_o: H,
    norm_out: H,
    eps: f32,
    shape: AttnShape,
    rope_theta: f64,
    rope_angles: u32,
    mask_kind: u32,
    window: u32,
    reserved: u32,
}

/// `glint_ffn_block`
#[repr(C)]
struct RawFfn {
    norm_in: H,
    q_in: H,
    w_ab: H,
    q_mid: H,
    w_out: H,
    norm_out: H,
    eps: f32,
}

#[repr(C)]
struct RawContext {
    pos0: u64,
    state_len: u64,
    group: *const i32,
}

#[repr(C)]
struct RawTaps {
    after: *const u32,
    n_after: u64,
    rows: *const i32,
    n_rows: u64,
    out: *mut f32,
}

#[repr(C)]
struct RawRequest {
    ids: *const i32,
    n_tokens: u64,
    state_len: u64,
    group: *const i32,
    slot_rows: *const i32,
    n_slots: u64,
    token_ids: *const i32,
    n_head_tokens: u64,
}

/// What one block computes, in handles already on the device.
pub enum BlockDesc<'a> {
    /// `norm_out: None` is a pre-norm block (feature level 2). `branch`: the
    /// convolution follows the run context's branched sequence
    /// (`GLINT_BLOCK_CONV_BRANCH`), else it runs straight down the rows.
    Conv {
        norm_in: &'a Tensor,
        q_in: &'a Quant,
        w_in: &'a Weight,
        kernel: &'a Tensor,
        q_out: &'a Quant,
        w_out: &'a Weight,
        norm_out: Option<&'a Tensor>,
        eps: f32,
        branch: bool,
    },
    Attention {
        norm_in: &'a Tensor,
        q_in: &'a Quant,
        w_qkv: &'a Weight,
        gate: &'a Tensor,
        q_norm: &'a Tensor,
        k_norm: &'a Tensor,
        q_out: &'a Quant,
        w_o: &'a Weight,
        norm_out: &'a Tensor,
        eps: f32,
        shape: AttnShape,
        rope_theta: f64,
        rope_angles: u32,
        /// `Some(window)` for a sliding layer, `None` for the set mask.
        window: Option<u32>,
    },
    /// `norm_out: None` is a pre-norm block (feature level 2).
    Ffn { norm_in: &'a Tensor, q_in: &'a Quant, w_ab: &'a Weight, q_mid: &'a Quant, w_out: &'a Weight, norm_out: Option<&'a Tensor>, eps: f32 },
    /// A pre-norm gated-delta-net block (feature level 2).
    Gdn {
        norm_in: &'a Tensor,
        q_in: &'a Quant,
        w_qkv: &'a Weight,
        w_z: &'a Weight,
        ab: &'a Tensor,
        kernel: &'a Tensor,
        a_log: &'a Tensor,
        dt_bias: &'a Tensor,
        norm: &'a Tensor,
        q_out: &'a Quant,
        w_out: &'a Weight,
        eps: f32,
        shape: GdnShape,
    },
    /// A pre-norm attention block with a per-element gate (feature level 2),
    /// or without one (`w_gate: None`, `FEATURE_UNGATED`).
    GatedAttention {
        norm_in: &'a Tensor,
        q_in: &'a Quant,
        w_qkv: &'a Weight,
        w_gate: Option<&'a Weight>,
        q_norm: &'a Tensor,
        k_norm: &'a Tensor,
        q_out: &'a Quant,
        w_o: &'a Weight,
        eps: f32,
        shape: AttnShape,
        rope_theta: f64,
        rope_dim: u32,
        /// Branch mask (the run context says where the branches are), else plain causal.
        branch: bool,
        /// Full attention: the set mask with an empty state and one group.
        full: bool,
    },
    /// A pre-norm attention block without Q/K norms or a gate, every row
    /// seeing every row (`BLOCK_PLAIN_ATTENTION`). It runs over one chain:
    /// `state_len` == rows and one group id.
    PlainAttention { norm_in: &'a Tensor, q_in: &'a Quant, w_qkv: &'a Weight, q_out: &'a Quant, w_o: &'a Weight, eps: f32, shape: AttnShape, rope: &'a RopeTable },
    /// A pre-norm encoder attention block (the encoder section).
    EncoderAttention {
        norm: Option<&'a Tensor>,
        norm_bias: Option<&'a Tensor>,
        q_in: &'a Quant,
        w_qkv: &'a Weight,
        b_qkv: Option<&'a Tensor>,
        q_out: &'a Quant,
        w_o: &'a Weight,
        b_o: Option<&'a Tensor>,
        eps: f32,
        shape: AttnShape,
        /// (theta, width), or no rotary embedding.
        rope: Option<(f64, u32)>,
        /// Rows seen each way; `u32::MAX` for the whole sequence.
        window: u32,
    },
    /// A pre-norm encoder feed-forward block (the encoder section).
    EncoderFfn {
        norm: Option<&'a Tensor>,
        norm_bias: Option<&'a Tensor>,
        q_in: &'a Quant,
        w_in: &'a Weight,
        b_in: Option<&'a Tensor>,
        q_mid: &'a Quant,
        w_out: &'a Weight,
        b_out: Option<&'a Tensor>,
        eps: f32,
        activation: Activation,
    },
}

/// A handle that may be absent.
fn or_null(t: Option<&Tensor>) -> H {
    t.map_or(std::ptr::null_mut(), |t| t.h)
}

#[repr(C)]
struct RawMask {
    kind: u32,
    window: u32,
    state_len: u64,
    group: *const i32,
}

/// Which keys a query row may attend to.
#[derive(Clone, Copy, Debug)]
pub enum Mask<'a> {
    /// Query i sees key j iff i < state_len or j < state_len or group[i] == group[j].
    Set { state_len: usize, group: &'a [i32] },
    /// Query i sees key j iff i - window < j <= i.
    Window(u32),
    /// Query i sees key j iff j <= i and (j < state_len or group[j] == group[i]).
    Branch { state_len: usize, group: &'a [i32] },
    /// Query i sees key j iff |i - j| <= window and group[i] == group[j]; `None` is one sequence.
    Near { window: u32, group: Option<&'a [i32]> },
}

struct Fns {
    abi_version: unsafe extern "C" fn() -> u32,
    backend_name: unsafe extern "C" fn() -> *const c_char,
    open: unsafe extern "C" fn(*const c_char, *mut Dev) -> i32,
    close: unsafe extern "C" fn(Dev),
    last_error: unsafe extern "C" fn(Dev) -> *const c_char,
    get_caps: unsafe extern "C" fn(Dev, *mut RawCaps) -> i32,
    sync: unsafe extern "C" fn(Dev) -> i32,
    tensor_upload: unsafe extern "C" fn(Dev, u32, *const c_void, u64, u64, *mut H) -> i32,
    tensor_free: unsafe extern "C" fn(Dev, H),
    weight_upload: unsafe extern "C" fn(Dev, u32, *const c_void, u64, u64, *const f32, *mut H) -> i32,
    weight_free: unsafe extern "C" fn(Dev, H),
    quant_upload: unsafe extern "C" fn(Dev, *const i8, u64, f32, u32, *mut H) -> i32,
    quant_free: unsafe extern "C" fn(Dev, H),
    buffer_alloc: unsafe extern "C" fn(Dev, u64, u64, *mut H) -> i32,
    buffer_free: unsafe extern "C" fn(Dev, H),
    codes_alloc: unsafe extern "C" fn(Dev, u64, u64, u32, *mut H) -> i32,
    codes_free: unsafe extern "C" fn(Dev, H),
    buffer_read: unsafe extern "C" fn(Dev, H, u64, u64, *mut f32) -> i32,
    buffer_write: unsafe extern "C" fn(Dev, H, *const f32) -> i32,
    codes_read: unsafe extern "C" fn(Dev, H, *mut i8, *mut f32) -> i32,
    codes_write: unsafe extern "C" fn(Dev, H, *const i8, *const f32) -> i32,
    embed: unsafe extern "C" fn(Dev, H, *const i32, u64, H) -> i32,
    rmsnorm: unsafe extern "C" fn(Dev, H, H, f32, H, H) -> i32,
    quantize: unsafe extern "C" fn(Dev, H, H, H) -> i32,
    gemm: unsafe extern "C" fn(Dev, H, H, H) -> i32,
    gemm_i32: unsafe extern "C" fn(Dev, H, H, *mut i32) -> i32,
    linear: unsafe extern "C" fn(Dev, H, H, H) -> i32,
    swiglu: unsafe extern "C" fn(Dev, H, H) -> i32,
    conv_gate: unsafe extern "C" fn(Dev, H, H, H) -> i32,
    attention_prepare: unsafe extern "C" fn(Dev, H, *const AttnShape, H, H, f32, f64, u32, u64) -> i32,
    attention: unsafe extern "C" fn(Dev, H, H, *const AttnShape, *const RawMask, u64, u64, H) -> i32,
    gather: unsafe extern "C" fn(Dev, H, *const i32, u64, H) -> i32,
    head: unsafe extern "C" fn(Dev, H, H, *const i32, u64, *mut f32) -> i32,
    block_create: unsafe extern "C" fn(Dev, u32, *const c_void, *mut H) -> i32,
    block_free: unsafe extern "C" fn(Dev, H),
    block_run: unsafe extern "C" fn(Dev, H, *const RawContext, H) -> i32,
    graph_create: unsafe extern "C" fn(Dev, *const H, u64, H, H, f32, *mut H) -> i32,
    graph_free: unsafe extern "C" fn(Dev, H),
    graph_run: unsafe extern "C" fn(Dev, H, *const RawRequest, *mut f32) -> i32,
}

/// The functions feature level 2 adds; present together or not at all.
struct Fns2 {
    get_features: unsafe extern "C" fn(Dev, *mut RawFeatures) -> i32,
    add: unsafe extern "C" fn(Dev, H, H, H) -> i32,
    linear_bias: unsafe extern "C" fn(Dev, H, H, H, H) -> i32,
    attention_prepare_rope: unsafe extern "C" fn(Dev, H, *const AttnShape, H, H, f32, f64, u32, *const i32) -> i32,
    gate: unsafe extern "C" fn(Dev, H, H, H) -> i32,
    gdn: unsafe extern "C" fn(Dev, H, H, H, *const GdnShape, H, H, H, H, f32, *const RawContext, H) -> i32,
    pointer_head: unsafe extern "C" fn(Dev, H, *const RawPointer, *const u32, u64, *mut f32) -> i32,
    graph_create_pointer: unsafe extern "C" fn(Dev, *const H, u64, H, H, f32, *const RawPointer, *mut H) -> i32,
    graph_run_pointer: unsafe extern "C" fn(Dev, H, *const RawPointerRequest, *mut f32) -> i32,
}

/// The functions feature level 3 adds (the vision path); present together or not at all.
struct Fns3 {
    scatter: unsafe extern "C" fn(Dev, H, *const i32, u64, H) -> i32,
    layernorm: unsafe extern "C" fn(Dev, H, H, H, f32, H) -> i32,
    gelu: unsafe extern "C" fn(Dev, H, H) -> i32,
    merge_rows: unsafe extern "C" fn(Dev, H, u32, H) -> i32,
    conv2d_gate: unsafe extern "C" fn(Dev, H, H, *const Grid, H) -> i32,
    attention_prepare_axial: unsafe extern "C" fn(Dev, H, *const AttnShape, H, H, f32, f64, *const i32, *const i32) -> i32,
    graph_run_features: unsafe extern "C" fn(Dev, H, *const RawRequest, H, *const i32, u64, *mut f32) -> i32,
    /// Optional, looked up on its own: buffers held in float32 whatever the working precision.
    buffer_alloc_f32: Option<unsafe extern "C" fn(Dev, u64, u64, *mut H) -> i32>,
    /// Optional, looked up on its own: a pointer graph whose head has a layer norm in front.
    graph_create_pointer_layernorm: Option<GraphCreatePointerLayernorm>,
    /// Optional, looked up on its own: a whole forward that also returns hidden states.
    graph_run_taps: Option<GraphRunTaps>,
}

type GraphCreatePointerLayernorm = unsafe extern "C" fn(Dev, *const H, u64, H, H, f32, H, H, f32, *const RawPointer, *mut H) -> i32;
type GraphRunTaps = unsafe extern "C" fn(Dev, H, *const RawRequest, *const RawTaps, *mut f32) -> i32;
type ConvGateBranch = unsafe extern "C" fn(Dev, H, H, *const RawContext, H) -> i32;
type PrepareTable = unsafe extern "C" fn(Dev, H, *const AttnShape, *const RawRope, *const i32) -> i32;
/// The functions of the encoder section; present together or not at all.
struct FnsAudio {
    conv2d_depthwise: unsafe extern "C" fn(Dev, H, H, H, u32, u32, u32, H) -> i32,
    silu: unsafe extern "C" fn(Dev, H, H) -> i32,
}

/// What a vision-language trunk adds to the vision path; present together or not at all.
struct FnsAxes {
    gelu_tanh: unsafe extern "C" fn(Dev, H, H) -> i32,
    #[allow(clippy::type_complexity)]
    attention_prepare_axes: unsafe extern "C" fn(Dev, H, *const AttnShape, H, H, f32, f64, u32, u32, *const u32, *const i32) -> i32,
}

/// The float codes section; present together or not at all.
struct FnsFloat {
    weight_upload_float: unsafe extern "C" fn(Dev, *const FloatFormat, *const c_void, *const c_void, u64, u64, *const f32, *mut H) -> i32,
    get_float_formats: unsafe extern "C" fn(Dev, *mut FloatSupport, u32, *mut u32) -> i32,
}

struct FnsEncoder {
    activate: unsafe extern "C" fn(Dev, H, u32, H, H) -> i32,
    graph_create_scorer: unsafe extern "C" fn(Dev, *const H, u64, *const RawScorer, *mut H) -> i32,
    graph_run_scorer: unsafe extern "C" fn(Dev, H, *const RawScorerRequest, *mut f32) -> i32,
}

struct Inner {
    fns: Fns,
    fns2: Option<Fns2>,
    fns3: Option<Fns3>,
    /// Optional, looked up on its own (`GLINT_OP_CONV_BRANCH`).
    conv_gate_branch: Option<ConvGateBranch>,
    prepare_table: Option<PrepareTable>,
    encoder: Option<FnsEncoder>,
    audio: Option<FnsAudio>,
    axes: Option<FnsAxes>,
    float: Option<FnsFloat>,
    dev: Dev,
    name: String,
    // Never unloaded: device runtimes (OpenMP here, SYCL / CUDA / HIP elsewhere)
    // keep worker threads that would be left running unmapped code.
    _lib: std::mem::ManuallyDrop<Library>,
}

// The ABI allows one thread at a time per device; the host serialises every
// use behind a mutex (`engine::Engine`), so the handle may move between threads.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe { (self.fns.close)(self.dev) }
    }
}

/// An opened device. Cloning shares it.
#[derive(Clone)]
pub struct Device(Arc<Inner>);

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        *$lib
            .get(concat!($name, "\0").as_bytes())
            .with_context(|| format!("backend library has no `{}`", $name))?
    };
}

/// Where a backend name resolves to: a path as given, else
/// `libglint_<name>.so` (`.dylib` on macOS) in `dir`, in `$GLINT_BACKEND_DIR`, or beside the
/// executable (and its `backends/` folder).
pub fn resolve(backend: &str, dir: Option<&Path>) -> Result<PathBuf> {
    if backend.contains('/') || backend.ends_with(".so") || backend.ends_with(".dylib") {
        return Ok(PathBuf::from(backend));
    }
    let file = format!("{}glint_{backend}{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    let mut tried = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = dir {
        dirs.push(d.to_path_buf());
    }
    if let Some(d) = std::env::var_os("GLINT_BACKEND_DIR") {
        dirs.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            dirs.push(d.join("backends"));
            if let Some(up) = d.parent() {
                dirs.push(up.join("backends"));
            }
        }
    }
    for d in dirs {
        let p = d.join(&file);
        if p.is_file() {
            return Ok(p);
        }
        tried.push(p.display().to_string());
    }
    bail!("backend `{backend}`: {file} not found (looked in: {}); pass --backend-dir or a path", tried.join(", "))
}

impl Device {
    /// Load a backend library and open a device with its option string.
    pub fn open(library: &Path, options: &str) -> Result<Device> {
        unsafe {
            let lib = Library::new(library).with_context(|| format!("loading backend {}", library.display()))?;
            let fns = Fns {
                abi_version: sym!(lib, "glint_abi_version"),
                backend_name: sym!(lib, "glint_backend_name"),
                open: sym!(lib, "glint_open"),
                close: sym!(lib, "glint_close"),
                last_error: sym!(lib, "glint_last_error"),
                get_caps: sym!(lib, "glint_get_caps"),
                sync: sym!(lib, "glint_sync"),
                tensor_upload: sym!(lib, "glint_tensor_upload"),
                tensor_free: sym!(lib, "glint_tensor_free"),
                weight_upload: sym!(lib, "glint_weight_upload"),
                weight_free: sym!(lib, "glint_weight_free"),
                quant_upload: sym!(lib, "glint_quant_upload"),
                quant_free: sym!(lib, "glint_quant_free"),
                buffer_alloc: sym!(lib, "glint_buffer_alloc"),
                buffer_free: sym!(lib, "glint_buffer_free"),
                codes_alloc: sym!(lib, "glint_codes_alloc"),
                codes_free: sym!(lib, "glint_codes_free"),
                buffer_read: sym!(lib, "glint_buffer_read"),
                buffer_write: sym!(lib, "glint_buffer_write"),
                codes_read: sym!(lib, "glint_codes_read"),
                codes_write: sym!(lib, "glint_codes_write"),
                embed: sym!(lib, "glint_embed"),
                rmsnorm: sym!(lib, "glint_rmsnorm"),
                quantize: sym!(lib, "glint_quantize"),
                gemm: sym!(lib, "glint_gemm"),
                gemm_i32: sym!(lib, "glint_gemm_i32"),
                linear: sym!(lib, "glint_linear"),
                swiglu: sym!(lib, "glint_swiglu"),
                conv_gate: sym!(lib, "glint_conv_gate"),
                attention_prepare: sym!(lib, "glint_attention_prepare"),
                attention: sym!(lib, "glint_attention"),
                gather: sym!(lib, "glint_gather"),
                head: sym!(lib, "glint_head"),
                block_create: sym!(lib, "glint_block_create"),
                block_free: sym!(lib, "glint_block_free"),
                block_run: sym!(lib, "glint_block_run"),
                graph_create: sym!(lib, "glint_graph_create"),
                graph_free: sym!(lib, "glint_graph_free"),
                graph_run: sym!(lib, "glint_graph_run"),
            };
            // Feature level 2: a library either has none of it (a level 1
            // backend, used as before) or exports all of its symbols.
            let fns2 = if lib.get::<unsafe extern "C" fn()>(b"glint_get_features\0").is_ok() {
                Some(Fns2 {
                    get_features: sym!(lib, "glint_get_features"),
                    add: sym!(lib, "glint_add"),
                    linear_bias: sym!(lib, "glint_linear_bias"),
                    attention_prepare_rope: sym!(lib, "glint_attention_prepare_rope"),
                    gate: sym!(lib, "glint_gate"),
                    gdn: sym!(lib, "glint_gdn"),
                    pointer_head: sym!(lib, "glint_pointer_head"),
                    graph_create_pointer: sym!(lib, "glint_graph_create_pointer"),
                    graph_run_pointer: sym!(lib, "glint_graph_run_pointer"),
                })
            } else {
                None
            };
            // Feature level 3, the vision path: told by its first symbol.
            let fns3 = if lib.get::<unsafe extern "C" fn()>(b"glint_scatter\0").is_ok() {
                Some(Fns3 {
                    scatter: sym!(lib, "glint_scatter"),
                    layernorm: sym!(lib, "glint_layernorm"),
                    gelu: sym!(lib, "glint_gelu"),
                    merge_rows: sym!(lib, "glint_merge_rows"),
                    conv2d_gate: sym!(lib, "glint_conv2d_gate"),
                    attention_prepare_axial: sym!(lib, "glint_attention_prepare_axial"),
                    graph_run_features: sym!(lib, "glint_graph_run_features"),
                    buffer_alloc_f32: lib.get::<unsafe extern "C" fn(Dev, u64, u64, *mut H) -> i32>(b"glint_buffer_alloc_f32\0").ok().map(|f| *f),
                    graph_create_pointer_layernorm: lib.get::<GraphCreatePointerLayernorm>(b"glint_graph_create_pointer_layernorm\0").ok().map(|f| *f),
                    graph_run_taps: lib.get::<GraphRunTaps>(b"glint_graph_run_taps\0").ok().map(|f| *f),
                })
            } else {
                None
            };
            let conv_gate_branch = lib.get::<ConvGateBranch>(b"glint_conv_gate_branch\0").ok().map(|f| *f);
            let prepare_table = lib.get::<PrepareTable>(b"glint_attention_prepare_table\0").ok().map(|f| *f);
            // The encoder section: told by its first symbol.
            let encoder = if lib.get::<unsafe extern "C" fn()>(b"glint_activate\0").is_ok() {
                Some(FnsEncoder {
                    activate: sym!(lib, "glint_activate"),
                    graph_create_scorer: sym!(lib, "glint_graph_create_scorer"),
                    graph_run_scorer: sym!(lib, "glint_graph_run_scorer"),
                })
            } else {
                None
            };
            // The audio encoders' operations: told by the first.
            let audio = if lib.get::<unsafe extern "C" fn()>(b"glint_conv2d_depthwise\0").is_ok() {
                Some(FnsAudio { conv2d_depthwise: sym!(lib, "glint_conv2d_depthwise"), silu: sym!(lib, "glint_silu") })
            } else {
                None
            };
            let axes = if lib.get::<unsafe extern "C" fn()>(b"glint_gelu_tanh\0").is_ok() {
                Some(FnsAxes { gelu_tanh: sym!(lib, "glint_gelu_tanh"), attention_prepare_axes: sym!(lib, "glint_attention_prepare_axes") })
            } else {
                None
            };
            // The float codes section: told by its first symbol.
            let float = if lib.get::<unsafe extern "C" fn()>(b"glint_weight_upload_float\0").is_ok() {
                Some(FnsFloat { weight_upload_float: sym!(lib, "glint_weight_upload_float"), get_float_formats: sym!(lib, "glint_get_float_formats") })
            } else {
                None
            };
            let abi = (fns.abi_version)();
            if abi != ABI_VERSION {
                bail!("backend {} speaks ABI {abi}, this gds speaks {ABI_VERSION}", library.display());
            }
            let name = CStr::from_ptr((fns.backend_name)()).to_string_lossy().into_owned();
            let opts = CString::new(options).context("backend options contain a NUL byte")?;
            let mut dev: Dev = std::ptr::null_mut();
            if (fns.open)(opts.as_ptr(), &mut dev) != 0 || dev.is_null() {
                let why = CStr::from_ptr((fns.last_error)(std::ptr::null_mut())).to_string_lossy().into_owned();
                bail!("backend `{name}` could not open a device: {why}");
            }
            Ok(Device(Arc::new(Inner { fns, fns2, fns3, conv_gate_branch, prepare_table, encoder, audio, axes, float, dev, name, _lib: std::mem::ManuallyDrop::new(lib) })))
        }
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    fn check(&self, what: &str, rc: i32) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        let why = unsafe { CStr::from_ptr((self.0.fns.last_error)(self.0.dev)).to_string_lossy().into_owned() };
        Err(anyhow!("{} backend: {what}: {why}", self.0.name))
    }

    pub fn caps(&self) -> Result<Caps> {
        let mut raw: RawCaps = unsafe { std::mem::zeroed() };
        raw.struct_size = std::mem::size_of::<RawCaps>() as u32;
        self.check("get_caps", unsafe { (self.0.fns.get_caps)(self.0.dev, &mut raw) })?;
        let n = (raw.n_precisions as usize).min(16);
        let name = unsafe { CStr::from_ptr(raw.device_name.as_ptr()) }.to_string_lossy().into_owned();
        Ok(Caps {
            flags: raw.flags,
            float_bits: raw.float_bits,
            precisions: raw.precisions[..n].to_vec(),
            floats: self.float_formats()?,
            preferred_level: raw.preferred_level,
            preferred_build: unsafe { CStr::from_ptr(raw.preferred_build.as_ptr()) }.to_string_lossy().into_owned(),
            attention_query_rows: raw.attention_query_rows,
            max_rows: raw.max_rows,
            request_mb: raw.request_mb,
            memory_total: raw.memory_total,
            memory_free: raw.memory_free,
            device_name: name,
        })
    }

    fn float_formats(&self) -> Result<Vec<FloatSupport>> {
        let Some(f) = &self.0.float else { return Ok(Vec::new()) };
        if self.features()?.flags & FEATURE_FLOAT_CODES == 0 {
            return Ok(Vec::new());
        }
        let mut n = 0u32;
        let mut list = [FloatSupport::default(); 32];
        self.check("get_float_formats", unsafe { (f.get_float_formats)(self.0.dev, list.as_mut_ptr(), list.len() as u32, &mut n) })?;
        Ok(list[..(n as usize).min(list.len())].to_vec())
    }

    /// What the backend implements beyond feature level 1.
    pub fn features(&self) -> Result<Features> {
        let Some(f) = &self.0.fns2 else {
            return Ok(Features::LEVEL_1);
        };
        let mut raw = RawFeatures { struct_size: std::mem::size_of::<RawFeatures>() as u32, ..Default::default() };
        self.check("get_features", unsafe { (f.get_features)(self.0.dev, &mut raw) })?;
        const ENCODER_OPS: u64 = OP_ACTIVATE | OP_MASK_NEAR | OP_ROPE_NO_NORM;
        if self.0.encoder.is_none() {
            // nor of the encoder section without its symbols
            raw.ops &= !ENCODER_OPS;
            raw.block_kinds &= !((1 << BLOCK_ENCODER_ATTENTION) | (1 << BLOCK_ENCODER_FFN));
            raw.flags &= !FEATURE_GRAPH_SCORER;
        }
        const AUDIO_OPS: u64 = OP_CONV2D_DEPTHWISE | OP_SILU;
        if self.0.audio.is_none() {
            raw.ops &= !AUDIO_OPS;
        }
        const AXES_OPS: u64 = OP_GELU_TANH | OP_ATTENTION_AXES;
        if self.0.axes.is_none() {
            raw.ops &= !AXES_OPS;
        }
        if self.0.fns3.is_none() {
            // a library without the level 3 symbols has none of level 3, whatever it reports
            raw.ops &= ((1 << 8) - 1) | OP_CONV_BRANCH | OP_ATTENTION_TABLE | ENCODER_OPS | AUDIO_OPS | AXES_OPS;
            raw.flags &= !FEATURE_GRAPH_FEATURES;
        }
        if !self.0.fns3.as_ref().is_some_and(|f| f.buffer_alloc_f32.is_some()) {
            raw.flags &= !FEATURE_BUFFER_F32;
        }
        if !self.0.fns3.as_ref().is_some_and(|f| f.graph_create_pointer_layernorm.is_some()) {
            raw.flags &= !FEATURE_GRAPH_POINTER_LAYERNORM;
        }
        if !self.0.fns3.as_ref().is_some_and(|f| f.graph_run_taps.is_some()) {
            raw.flags &= !FEATURE_GRAPH_TAPS;
        }
        if self.0.float.is_none() {
            raw.flags &= !FEATURE_FLOAT_CODES;
        }
        if self.0.conv_gate_branch.is_none() {
            raw.ops &= !OP_CONV_BRANCH;
        }
        if self.0.prepare_table.is_none() {
            raw.ops &= !OP_ATTENTION_TABLE;
        }
        Ok(Features { level: raw.feature_level, ops: raw.ops, block_kinds: raw.block_kinds, flags: raw.flags })
    }

    /// Refuse, by name, when the backend lacks something `needs` lists.
    pub fn require(&self, needs: &Features, who: &str) -> Result<()> {
        let have = self.features()?;
        match have.missing(needs) {
            None => Ok(()),
            Some(what) => bail!(
                "backend `{}` (ABI feature level {}) does not implement {what}, which {who} needs; it cannot run this model",
                self.0.name,
                have.level
            ),
        }
    }

    fn fns2(&self) -> Result<&Fns2> {
        self.0.fns2.as_ref().ok_or_else(|| anyhow!("backend `{}` is a feature level 1 backend: it has no level 2 operations", self.0.name))
    }

    fn fns3(&self) -> Result<&Fns3> {
        self.0.fns3.as_ref().ok_or_else(|| anyhow!("backend `{}` has no feature level 3 operations (the vision path)", self.0.name))
    }

    fn encoder(&self) -> Result<&FnsEncoder> {
        self.0.encoder.as_ref().ok_or_else(|| anyhow!("backend `{}` has no encoder operations (glint_activate)", self.0.name))
    }

    pub fn sync(&self) -> Result<()> {
        self.check("sync", unsafe { (self.0.fns.sync)(self.0.dev) })
    }

    // ------------------------------------------------------------ uploads

    /// A float constant [rows, cols] from raw bytes of `dtype`.
    pub fn tensor(&self, dtype: u32, data: &[u8], rows: usize, cols: usize) -> Result<Tensor> {
        let width = if dtype == DTYPE_F32 { 4 } else { 2 };
        if data.len() != rows * cols * width {
            bail!("tensor upload: {} bytes for [{rows}, {cols}] of width {width}", data.len());
        }
        let mut h: H = std::ptr::null_mut();
        self.check("tensor_upload", unsafe {
            (self.0.fns.tensor_upload)(self.0.dev, dtype, data.as_ptr().cast(), rows as u64, cols as u64, &mut h)
        })?;
        Ok(Tensor { dev: self.clone(), h, rows, cols })
    }

    pub fn tensor_f32(&self, data: &[f32], rows: usize, cols: usize) -> Result<Tensor> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.tensor(DTYPE_F32, bytes, rows, cols)
    }

    /// An integer GEMM weight [rows, cols]: int8 codes, or packed nibbles for 4 bits.
    pub fn weight(&self, bits: u32, codes: &[u8], rows: usize, cols: usize, scale: &[f32]) -> Result<Weight> {
        let expect = if bits == 4 { rows * cols.div_ceil(2) } else { rows * cols };
        if codes.len() != expect || scale.len() != rows {
            bail!("weight upload: {} code bytes and {} scales for [{rows}, {cols}] at {bits} bits", codes.len(), scale.len());
        }
        let mut h: H = std::ptr::null_mut();
        self.check("weight_upload", unsafe {
            (self.0.fns.weight_upload)(self.0.dev, bits, codes.as_ptr().cast(), rows as u64, cols as u64, scale.as_ptr(), &mut h)
        })?;
        Ok(Weight { dev: self.clone(), h, rows, cols, bits })
    }

    pub fn quant(&self, signs: &[i8], alpha: f32, bits: u32) -> Result<Quant> {
        let mut h: H = std::ptr::null_mut();
        self.check("quant_upload", unsafe {
            (self.0.fns.quant_upload)(self.0.dev, signs.as_ptr(), signs.len() as u64, alpha, bits, &mut h)
        })?;
        Ok(Quant { dev: self.clone(), h, cols: signs.len(), bits })
    }

    /// A float GEMM weight [rows, cols]: `codes` in the format's own packing, `block_scales` empty without any.
    pub fn weight_float(&self, format: &FloatFormat, codes: &[u8], block_scales: &[u8], rows: usize, cols: usize, scale: &[f32]) -> Result<Weight> {
        let Some(f) = &self.0.float else {
            bail!("backend `{}` has no float weights (glint_weight_upload_float)", self.0.name);
        };
        if codes.len() != rows * format.stride(cols) || block_scales.len() != rows * format.blocks(cols) || scale.len() != rows {
            bail!("weight upload: {} code bytes, {} block scales and {} scales for [{rows}, {cols}] in {}", codes.len(), block_scales.len(), scale.len(), format.name());
        }
        let blocks = if block_scales.is_empty() { std::ptr::null() } else { block_scales.as_ptr() };
        let mut h: H = std::ptr::null_mut();
        self.check("weight_upload_float", unsafe {
            (f.weight_upload_float)(self.0.dev, format, codes.as_ptr().cast(), blocks.cast(), rows as u64, cols as u64, scale.as_ptr(), &mut h)
        })?;
        Ok(Weight { dev: self.clone(), h, rows, cols, bits: CODES_E4M3 })
    }

    /// The quantizer to float codes (`CODES_E4M3`, `CODES_NVFP4`): no rotation, no signs, nothing calibrated.
    pub fn quant_float(&self, cols: usize, codes: u32) -> Result<Quant> {
        if self.0.float.is_none() {
            bail!("backend `{}` has no float codes", self.0.name);
        }
        let mut h: H = std::ptr::null_mut();
        self.check("quant_upload", unsafe { (self.0.fns.quant_upload)(self.0.dev, std::ptr::null(), cols as u64, 0.0, codes, &mut h) })?;
        Ok(Quant { dev: self.clone(), h, cols, bits: codes })
    }

    // ------------------------------------------------------------ buffers

    pub fn buffer(&self, rows: usize, cols: usize) -> Result<Buffer> {
        let mut h: H = std::ptr::null_mut();
        self.check("buffer_alloc", unsafe { (self.0.fns.buffer_alloc)(self.0.dev, rows as u64, cols as u64, &mut h) })?;
        Ok(Buffer { dev: self.clone(), h, rows, cols })
    }

    /// A buffer held in float32 whatever the backend's working precision
    /// (`GLINT_FEATURE_BUFFER_F32`): what a vision tower runs in.
    pub fn buffer_f32(&self, rows: usize, cols: usize) -> Result<Buffer> {
        let Some(alloc) = self.0.fns3.as_ref().and_then(|f| f.buffer_alloc_f32) else {
            bail!("backend `{}` has no float32 buffers (glint_buffer_alloc_f32)", self.0.name);
        };
        let mut h: H = std::ptr::null_mut();
        self.check("buffer_alloc_f32", unsafe { alloc(self.0.dev, rows as u64, cols as u64, &mut h) })?;
        Ok(Buffer { dev: self.clone(), h, rows, cols })
    }

    pub fn codes(&self, rows: usize, cols: usize, bits: u32) -> Result<Codes> {
        let mut h: H = std::ptr::null_mut();
        self.check("codes_alloc", unsafe { (self.0.fns.codes_alloc)(self.0.dev, rows as u64, cols as u64, bits, &mut h) })?;
        Ok(Codes { dev: self.clone(), h, rows, cols, bits })
    }

    // --------------------------------------------------------- operations

    pub fn embed(&self, table: &Tensor, ids: &[i32], out: &Buffer) -> Result<()> {
        self.check("embed", unsafe { (self.0.fns.embed)(self.0.dev, table.h, ids.as_ptr(), ids.len() as u64, out.h) })
    }

    /// out = weight * x / rms(x) (+ residual). `out` may be `x` or `residual`.
    pub fn rmsnorm(&self, x: &Buffer, weight: &Tensor, eps: f32, residual: Option<&Buffer>, out: &Buffer) -> Result<()> {
        let r = residual.map_or(std::ptr::null_mut(), |b| b.h);
        self.check("rmsnorm", unsafe { (self.0.fns.rmsnorm)(self.0.dev, x.h, weight.h, eps, r, out.h) })
    }

    pub fn quantize(&self, x: &Buffer, q: &Quant, out: &Codes) -> Result<()> {
        self.check("quantize", unsafe { (self.0.fns.quantize)(self.0.dev, x.h, q.h, out.h) })
    }

    pub fn gemm(&self, a: &Codes, w: &Weight, out: &Buffer) -> Result<()> {
        self.check("gemm", unsafe { (self.0.fns.gemm)(self.0.dev, a.h, w.h, out.h) })
    }

    /// The exact integer sums [a.rows, w.rows], on the host.
    pub fn gemm_i32(&self, a: &Codes, w: &Weight) -> Result<Vec<i32>> {
        let mut out = vec![0i32; a.rows * w.rows];
        self.check("gemm_i32", unsafe { (self.0.fns.gemm_i32)(self.0.dev, a.h, w.h, out.as_mut_ptr()) })?;
        Ok(out)
    }

    pub fn linear(&self, x: &Buffer, w: &Tensor, out: &Buffer) -> Result<()> {
        self.check("linear", unsafe { (self.0.fns.linear)(self.0.dev, x.h, w.h, out.h) })
    }

    pub fn swiglu(&self, ab: &Buffer, out: &Buffer) -> Result<()> {
        self.check("swiglu", unsafe { (self.0.fns.swiglu)(self.0.dev, ab.h, out.h) })
    }

    pub fn conv_gate(&self, bcx: &Buffer, kernel: &Tensor, out: &Buffer) -> Result<()> {
        self.check("conv_gate", unsafe { (self.0.fns.conv_gate)(self.0.dev, bcx.h, kernel.h, out.h) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_prepare(
        &self,
        qkv: &Buffer,
        shape: &AttnShape,
        q_norm: &Tensor,
        k_norm: &Tensor,
        eps: f32,
        rope_theta: f64,
        rope_angles: u32,
        pos0: u64,
    ) -> Result<()> {
        self.check("attention_prepare", unsafe {
            (self.0.fns.attention_prepare)(self.0.dev, qkv.h, shape, q_norm.h, k_norm.h, eps, rope_theta, rope_angles, pos0)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        qkv: &Buffer,
        gate: Option<&Buffer>,
        shape: &AttnShape,
        mask: &Mask,
        q0: usize,
        nq: usize,
        out: &Buffer,
    ) -> Result<()> {
        let raw = match *mask {
            Mask::Set { state_len, group } => {
                if group.len() != qkv.rows {
                    bail!("attention: {} group ids for {} rows", group.len(), qkv.rows);
                }
                RawMask { kind: MASK_SET, window: 0, state_len: state_len as u64, group: group.as_ptr() }
            }
            Mask::Window(w) => RawMask { kind: MASK_WINDOW, window: w, state_len: 0, group: std::ptr::null() },
            Mask::Branch { state_len, group } => {
                if group.len() != qkv.rows {
                    bail!("attention: {} group ids for {} rows", group.len(), qkv.rows);
                }
                RawMask { kind: MASK_BRANCH, window: 0, state_len: state_len as u64, group: group.as_ptr() }
            }
            Mask::Near { window, group } => {
                if group.is_some_and(|g| g.len() != qkv.rows) {
                    bail!("attention: group ids for {} rows expected", qkv.rows);
                }
                RawMask { kind: MASK_NEAR, window, state_len: 0, group: group.map_or(std::ptr::null(), |g| g.as_ptr()) }
            }
        };
        let g = gate.map_or(std::ptr::null_mut(), |b| b.h);
        self.check("attention", unsafe {
            (self.0.fns.attention)(self.0.dev, qkv.h, g, shape, &raw, q0 as u64, nq as u64, out.h)
        })
    }

    pub fn gather(&self, x: &Buffer, rows: &[i32], out: &Buffer) -> Result<()> {
        self.check("gather", unsafe { (self.0.fns.gather)(self.0.dev, x.h, rows.as_ptr(), rows.len() as u64, out.h) })
    }

    /// Logits [x.rows * tokens.len()] of the chosen vocabulary rows.
    pub fn head(&self, x: &Buffer, table: &Tensor, tokens: &[i32]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; x.rows * tokens.len()];
        self.check("head", unsafe {
            (self.0.fns.head)(self.0.dev, x.h, table.h, tokens.as_ptr(), tokens.len() as u64, out.as_mut_ptr())
        })?;
        Ok(out)
    }

    // ------------------------------------------- feature level 2 stages

    /// out = a + b. `out` may be either.
    pub fn add(&self, a: &Buffer, b: &Buffer, out: &Buffer) -> Result<()> {
        let f = self.fns2()?;
        self.check("add", unsafe { (f.add)(self.0.dev, a.h, b.h, out.h) })
    }

    pub fn linear_bias(&self, x: &Buffer, w: &Tensor, bias: &Tensor, out: &Buffer) -> Result<()> {
        let f = self.fns2()?;
        self.check("linear_bias", unsafe { (f.linear_bias)(self.0.dev, x.h, w.h, bias.h, out.h) })
    }

    /// Normalise Q and K heads and rotate their first `rope_dim` elements by `positions` (row index when `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prepare_rope(
        &self,
        qkv: &Buffer,
        shape: &AttnShape,
        q_norm: &Tensor,
        k_norm: &Tensor,
        eps: f32,
        rope_theta: f64,
        rope_dim: u32,
        positions: Option<&[i32]>,
    ) -> Result<()> {
        let f = self.fns2()?;
        if positions.is_some_and(|p| p.len() != qkv.rows) {
            bail!("attention_prepare_rope: positions for {} rows expected", qkv.rows);
        }
        let p = positions.map_or(std::ptr::null(), |p| p.as_ptr());
        self.check("attention_prepare_rope", unsafe {
            (f.attention_prepare_rope)(self.0.dev, qkv.h, shape, q_norm.h, k_norm.h, eps, rope_theta, rope_dim, p)
        })
    }

    /// `attention_prepare_rope` where a row has a position on each of several axes (`positions`: one axis after another)
    /// and pair `i` of a head turns by the one `axis_of[i]` names.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prepare_axes(
        &self,
        qkv: &Buffer,
        shape: &AttnShape,
        norms: Option<(&Tensor, &Tensor)>,
        eps: f32,
        rope_theta: f64,
        rope_dim: u32,
        axis_of: &[u32],
        positions: &[i32],
    ) -> Result<()> {
        let f = self.0.axes.as_ref().ok_or_else(|| anyhow!("backend `{}` has no glint_attention_prepare_axes", self.0.name))?;
        if qkv.rows == 0 || !positions.len().is_multiple_of(qkv.rows) || axis_of.len() != rope_dim as usize / 2 {
            bail!("attention_prepare_axes: {} positions for {} rows, {} pairs of {}", positions.len(), qkv.rows, axis_of.len(), rope_dim / 2);
        }
        let none = std::ptr::null_mut();
        let (q, k) = norms.map_or((none, none), |(q, k)| (q.h, k.h));
        let axes = (positions.len() / qkv.rows) as u32;
        self.check("attention_prepare_axes", unsafe {
            (f.attention_prepare_axes)(self.0.dev, qkv.h, shape, q, k, eps, rope_theta, rope_dim, axes, axis_of.as_ptr(), positions.as_ptr())
        })
    }

    /// The tanh form of the GELU. `out` may be `x`.
    pub fn gelu_tanh(&self, x: &Buffer, out: &Buffer) -> Result<()> {
        let f = self.0.axes.as_ref().ok_or_else(|| anyhow!("backend `{}` has no glint_gelu_tanh", self.0.name))?;
        self.check("gelu_tanh", unsafe { (f.gelu_tanh)(self.0.dev, x.h, out.h) })
    }

    /// Rotate Q and K heads by a frequency table and scale the queries by position; nothing is normalised.
    pub fn attention_prepare_table(&self, qkv: &Buffer, shape: &AttnShape, rope: &RopeTable, positions: Option<&[i32]>) -> Result<()> {
        let f = self.0.prepare_table.ok_or_else(|| anyhow!("backend `{}` has no glint_attention_prepare_table", self.0.name))?;
        if positions.is_some_and(|p| p.len() != qkv.rows) {
            bail!("attention_prepare_table: positions for {} rows expected", qkv.rows);
        }
        let p = positions.map_or(std::ptr::null(), |p| p.as_ptr());
        self.check("attention_prepare_table", unsafe { f(self.0.dev, qkv.h, shape, &rope.raw(), p) })
    }

    /// out = x * sigmoid(gate), element by element. `out` may be `x`.
    pub fn gate(&self, x: &Buffer, gate: &Buffer, out: &Buffer) -> Result<()> {
        let f = self.fns2()?;
        self.check("gate", unsafe { (f.gate)(self.0.dev, x.h, gate.h, out.h) })
    }

    /// The gated-delta-net stage over a chain or a branched sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn(
        &self,
        qkv: &Buffer,
        z: &Buffer,
        ab: &Buffer,
        shape: &GdnShape,
        kernel: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        norm: &Tensor,
        eps: f32,
        rows: Rows,
        out: &Buffer,
    ) -> Result<()> {
        let f = self.fns2()?;
        let ctx = self.context(rows, qkv.rows)?;
        self.check("gdn", unsafe {
            (f.gdn)(self.0.dev, qkv.h, z.h, ab.h, shape, kernel.h, a_log.h, dt_bias.h, norm.h, eps, &ctx, out.h)
        })
    }

    /// The gated convolution over a chain or a branched sequence: every
    /// branch continues from the state's last rows (`GLINT_OP_CONV_BRANCH`).
    pub fn conv_gate_branch(&self, bcx: &Buffer, kernel: &Tensor, rows: Rows, out: &Buffer) -> Result<()> {
        let Some(f) = self.0.conv_gate_branch else {
            bail!("backend `{}` has no convolution over a branched sequence (glint_conv_gate_branch)", self.0.name);
        };
        let ctx = self.context(rows, bcx.rows)?;
        self.check("conv_gate_branch", unsafe { f(self.0.dev, bcx.h, kernel.h, &ctx, out.h) })
    }

    /// The pointer read: per question, logits of its options. `x` holds each
    /// question's decide row then its option rows; `counts[i]` = 1 + options.
    pub fn pointer_head(&self, x: &Buffer, head: &Pointer, counts: &[u32]) -> Result<Vec<f32>> {
        let f = self.fns2()?;
        let n: usize = counts.iter().map(|c| *c as usize).sum();
        if n != x.rows || counts.contains(&0) {
            bail!("pointer_head: {} rows for counts summing to {n}", x.rows);
        }
        let mut out = vec![0f32; n - counts.len()];
        let raw = head.raw();
        self.check("pointer_head", unsafe { (f.pointer_head)(self.0.dev, x.h, &raw, counts.as_ptr(), counts.len() as u64, out.as_mut_ptr()) })?;
        Ok(out)
    }

    fn context(&self, rows: Rows, t: usize) -> Result<RawContext> {
        Ok(match rows {
            Rows::Chain => RawContext { pos0: 0, state_len: t as u64, group: std::ptr::null() },
            Rows::Branched { state_len, group } => {
                if group.len() != t || state_len > t {
                    bail!("branched sequence: {} group ids and a state of {state_len} for {t} rows", group.len());
                }
                RawContext { pos0: 0, state_len: state_len as u64, group: group.as_ptr() }
            }
        })
    }

    // --------------------------------------------------- encoder section

    /// out = activation(x + bias).
    pub fn activate(&self, x: &Buffer, activation: Activation, bias: Option<&Tensor>, out: &Buffer) -> Result<()> {
        let f = self.encoder()?;
        self.check("activate", unsafe { (f.activate)(self.0.dev, x.h, activation as u32, or_null(bias), out.h) })
    }

    /// `attention_prepare_rope` without normalising Q and K (`GLINT_OP_ROPE_NO_NORM`).
    pub fn attention_rope(&self, qkv: &Buffer, shape: &AttnShape, rope_theta: f64, rope_dim: u32, positions: Option<&[i32]>) -> Result<()> {
        let f = self.fns2()?;
        if positions.is_some_and(|p| p.len() != qkv.rows) {
            bail!("attention_rope: positions for {} rows expected", qkv.rows);
        }
        let (none, p) = (std::ptr::null_mut(), positions.map_or(std::ptr::null(), |p| p.as_ptr()));
        self.check("attention_prepare_rope", unsafe { (f.attention_prepare_rope)(self.0.dev, qkv.h, shape, none, none, 0.0, rope_theta, rope_dim, p) })
    }

    /// Level 3 with a scorer. Blocks and tensors must outlive it.
    pub fn graph_scorer(&self, blocks: &[Block], s: &Scorer) -> Result<Graph> {
        let f = self.encoder()?;
        let none = std::ptr::null_mut();
        let raw: Vec<H> = blocks.iter().map(|b| b.h).collect();
        let head = RawScorer {
            embed: s.embed.h,
            embed_norm: s.embed_norm.h,
            embed_bias: none,
            trunk_blocks: s.trunk_blocks as u64,
            final_norm: s.final_norm.h,
            final_bias: none,
            types: s.types.h,
            score_norm: s.score_norm.h,
            score_bias: s.score_bias.h,
            w1: s.w1.h,
            b1: s.b1.h,
            w2: s.w2.h,
            b2: s.b2,
            eps: s.eps,
        };
        let mut h: H = none;
        self.check("graph_create_scorer", unsafe { (f.graph_create_scorer)(self.0.dev, raw.as_ptr(), raw.len() as u64, &head, &mut h) })?;
        Ok(Graph { dev: self.clone(), h, width: s.embed.cols })
    }

    /// Packed sequences through a scorer graph: one logit per row of `rows`.
    pub fn graph_run_scorer(&self, graph: &Graph, ids: &[i32], types: &[i32], seq: Rows, rows: &[i32]) -> Result<Vec<f32>> {
        let f = self.encoder()?;
        if types.len() != ids.len() {
            bail!("graph_run_scorer: {} types for {} tokens", types.len(), ids.len());
        }
        let ctx = self.context(seq, ids.len())?;
        let req = RawScorerRequest {
            ids: ids.as_ptr(),
            types: types.as_ptr(),
            n_tokens: ids.len() as u64,
            state_len: ctx.state_len,
            group: ctx.group,
            rows: rows.as_ptr(),
            n_rows: rows.len() as u64,
        };
        let mut out = vec![0f32; rows.len()];
        self.check("graph_run_scorer", unsafe { (f.graph_run_scorer)(self.0.dev, graph.h, &req, out.as_mut_ptr()) })?;
        Ok(out)
    }

    // ----------------------------------------------------- blocks, graph

    /// Level 2: one residual half of a layer. The handles in `desc` must outlive it.
    pub fn block(&self, desc: &BlockDesc) -> Result<Block> {
        let mut h: H = std::ptr::null_mut();
        let rc = unsafe {
            match *desc {
                BlockDesc::Conv { norm_in, q_in, w_in, kernel, q_out, w_out, norm_out, eps, branch } => {
                    let norm_out = norm_out.map_or(std::ptr::null_mut(), |t| t.h);
                    let raw = RawConv { norm_in: norm_in.h, q_in: q_in.h, w_in: w_in.h, kernel: kernel.h, q_out: q_out.h, w_out: w_out.h, norm_out, eps };
                    let kind = if branch { BLOCK_CONV_BRANCH } else { BLOCK_CONV };
                    (self.0.fns.block_create)(self.0.dev, kind, (&raw as *const RawConv).cast(), &mut h)
                }
                BlockDesc::Attention { norm_in, q_in, w_qkv, gate, q_norm, k_norm, q_out, w_o, norm_out, eps, shape, rope_theta, rope_angles, window } => {
                    let raw = RawAttn {
                        norm_in: norm_in.h,
                        q_in: q_in.h,
                        w_qkv: w_qkv.h,
                        gate: gate.h,
                        q_norm: q_norm.h,
                        k_norm: k_norm.h,
                        q_out: q_out.h,
                        w_o: w_o.h,
                        norm_out: norm_out.h,
                        eps,
                        shape,
                        rope_theta,
                        rope_angles,
                        mask_kind: if window.is_some() { MASK_WINDOW } else { MASK_SET },
                        window: window.unwrap_or(0),
                        reserved: 0,
                    };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_ATTENTION, (&raw as *const RawAttn).cast(), &mut h)
                }
                BlockDesc::Ffn { norm_in, q_in, w_ab, q_mid, w_out, norm_out, eps } => {
                    let norm_out = norm_out.map_or(std::ptr::null_mut(), |t| t.h);
                    let raw = RawFfn { norm_in: norm_in.h, q_in: q_in.h, w_ab: w_ab.h, q_mid: q_mid.h, w_out: w_out.h, norm_out, eps };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_FFN, (&raw as *const RawFfn).cast(), &mut h)
                }
                BlockDesc::Gdn { norm_in, q_in, w_qkv, w_z, ab, kernel, a_log, dt_bias, norm, q_out, w_out, eps, shape } => {
                    let raw = RawGdn {
                        norm_in: norm_in.h,
                        q_in: q_in.h,
                        w_qkv: w_qkv.h,
                        w_z: w_z.h,
                        ab: ab.h,
                        kernel: kernel.h,
                        a_log: a_log.h,
                        dt_bias: dt_bias.h,
                        norm: norm.h,
                        q_out: q_out.h,
                        w_out: w_out.h,
                        norm_out: std::ptr::null_mut(),
                        eps,
                        shape,
                    };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_GDN, (&raw as *const RawGdn).cast(), &mut h)
                }
                BlockDesc::GatedAttention { norm_in, q_in, w_qkv, w_gate, q_norm, k_norm, q_out, w_o, eps, shape, rope_theta, rope_dim, branch, full } => {
                    let raw = RawGatedAttn {
                        norm_in: norm_in.h,
                        q_in: q_in.h,
                        w_qkv: w_qkv.h,
                        w_gate: w_gate.map_or(std::ptr::null_mut(), |w| w.h),
                        q_norm: q_norm.h,
                        k_norm: k_norm.h,
                        q_out: q_out.h,
                        w_o: w_o.h,
                        norm_out: std::ptr::null_mut(),
                        eps,
                        shape,
                        rope_theta,
                        rope_dim,
                        mask_kind: if full { MASK_SET } else if branch { MASK_BRANCH } else { MASK_WINDOW },
                        window: u32::MAX,
                        reserved: 0,
                    };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_GATED_ATTENTION, (&raw as *const RawGatedAttn).cast(), &mut h)
                }
                BlockDesc::PlainAttention { norm_in, q_in, w_qkv, q_out, w_o, eps, shape, rope } => {
                    let raw = RawPlainAttn {
                        norm_in: norm_in.h,
                        q_in: q_in.h,
                        w_qkv: w_qkv.h,
                        q_out: q_out.h,
                        w_o: w_o.h,
                        norm_out: std::ptr::null_mut(),
                        eps,
                        shape,
                        rope: rope.raw(),
                        mask_kind: MASK_SET,
                        reserved: 0,
                    };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_PLAIN_ATTENTION, (&raw as *const RawPlainAttn).cast(), &mut h)
                }
                BlockDesc::EncoderAttention { norm, norm_bias, q_in, w_qkv, b_qkv, q_out, w_o, b_o, eps, shape, rope, window } => {
                    let (rope_theta, rope_dim) = rope.unwrap_or((1.0, 0));
                    let raw = RawEncoderAttn {
                        norm: or_null(norm),
                        norm_bias: or_null(norm_bias),
                        q_in: q_in.h,
                        w_qkv: w_qkv.h,
                        b_qkv: or_null(b_qkv),
                        q_out: q_out.h,
                        w_o: w_o.h,
                        b_o: or_null(b_o),
                        shape,
                        rope_theta,
                        rope_dim,
                        window,
                        eps,
                        reserved: 0,
                    };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_ENCODER_ATTENTION, (&raw as *const RawEncoderAttn).cast(), &mut h)
                }
                BlockDesc::EncoderFfn { norm, norm_bias, q_in, w_in, b_in, q_mid, w_out, b_out, eps, activation } => {
                    let raw = RawEncoderFfn {
                        norm: or_null(norm),
                        norm_bias: or_null(norm_bias),
                        q_in: q_in.h,
                        w_in: w_in.h,
                        b_in: or_null(b_in),
                        q_mid: q_mid.h,
                        w_out: w_out.h,
                        b_out: or_null(b_out),
                        eps,
                        activation: activation as u32,
                    };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_ENCODER_FFN, (&raw as *const RawEncoderFfn).cast(), &mut h)
                }
            }
        };
        self.check("block_create", rc)?;
        Ok(Block { dev: self.clone(), h })
    }

    /// Run a block in place on the hidden state.
    pub fn block_run(&self, block: &Block, state_len: usize, group: &[i32], h: &Buffer) -> Result<()> {
        if group.len() != h.rows {
            bail!("block_run: {} group ids for {} rows", group.len(), h.rows);
        }
        let ctx = RawContext { pos0: 0, state_len: state_len as u64, group: group.as_ptr() };
        self.check("block_run", unsafe { (self.0.fns.block_run)(self.0.dev, block.h, &ctx, h.h) })
    }

    /// Run a block in place on the hidden state of a chain or a branched sequence (feature level 2 kinds).
    pub fn block_run_rows(&self, block: &Block, rows: Rows, h: &Buffer) -> Result<()> {
        let ctx = self.context(rows, h.rows)?;
        self.check("block_run", unsafe { (self.0.fns.block_run)(self.0.dev, block.h, &ctx, h.h) })
    }

    /// Level 3 with a pointer head, and with `norm` a layer norm in front of
    /// it. Blocks and tensors must outlive it.
    pub fn graph_pointer(&self, blocks: &[Block], embed: &Tensor, final_norm: &Tensor, eps: f32, norm: Option<HeadNorm>, head: &Pointer) -> Result<Graph> {
        let f = self.fns2()?;
        let raw: Vec<H> = blocks.iter().map(|b| b.h).collect();
        let mut h: H = std::ptr::null_mut();
        let head = head.raw();
        if let Some(n) = norm {
            let Some(create) = self.fns3()?.graph_create_pointer_layernorm else {
                bail!("backend `{}` has no glint_graph_create_pointer_layernorm", self.0.name);
            };
            self.check("graph_create_pointer_layernorm", unsafe {
                create(self.0.dev, raw.as_ptr(), raw.len() as u64, embed.h, final_norm.h, eps, n.weight.h, n.bias.h, n.eps, &head, &mut h)
            })?;
            return Ok(Graph { dev: self.clone(), h, width: embed.cols });
        }
        self.check("graph_create_pointer", unsafe {
            (f.graph_create_pointer)(self.0.dev, raw.as_ptr(), raw.len() as u64, embed.h, final_norm.h, eps, &head, &mut h)
        })?;
        Ok(Graph { dev: self.clone(), h, width: embed.cols })
    }

    /// One request through a pointer graph: per question, logits of its
    /// options. `rows` holds each question's decide row then its option rows.
    pub fn graph_run_pointer(&self, graph: &Graph, ids: &[i32], seq: Rows, rows: &[i32], counts: &[u32]) -> Result<Vec<f32>> {
        let f = self.fns2()?;
        let n: usize = counts.iter().map(|c| *c as usize).sum();
        if n != rows.len() || counts.contains(&0) {
            bail!("graph_run_pointer: {} rows for counts summing to {n}", rows.len());
        }
        let ctx = self.context(seq, ids.len())?;
        let req = RawPointerRequest {
            ids: ids.as_ptr(),
            n_tokens: ids.len() as u64,
            state_len: ctx.state_len,
            group: ctx.group,
            rows: rows.as_ptr(),
            counts: counts.as_ptr(),
            n_questions: counts.len() as u64,
        };
        let mut out = vec![0f32; n - counts.len()];
        self.check("graph_run_pointer", unsafe { (f.graph_run_pointer)(self.0.dev, graph.h, &req, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Level 3: the whole model. Blocks and tensors must outlive it.
    pub fn graph(&self, blocks: &[Block], embed: &Tensor, final_norm: &Tensor, eps: f32) -> Result<Graph> {
        let raw: Vec<H> = blocks.iter().map(|b| b.h).collect();
        let mut h: H = std::ptr::null_mut();
        self.check("graph_create", unsafe {
            (self.0.fns.graph_create)(self.0.dev, raw.as_ptr(), raw.len() as u64, embed.h, final_norm.h, eps, &mut h)
        })?;
        Ok(Graph { dev: self.clone(), h, width: embed.cols })
    }

    // ---------------------------------------------------- audio encoders

    fn audio(&self) -> Result<&FnsAudio> {
        self.0.audio.as_ref().ok_or_else(|| anyhow!("backend `{}` has no audio encoder operations (glint_conv2d_depthwise)", self.0.name))
    }

    /// The strided depthwise 2-D convolution with bias over a `height` x `width` grid in raster order.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_depthwise(&self, x: &Buffer, kernel: &Tensor, bias: &Tensor, height: usize, width: usize, stride: usize, out: &Buffer) -> Result<()> {
        let f = self.audio()?;
        self.check("conv2d_depthwise", unsafe { (f.conv2d_depthwise)(self.0.dev, x.h, kernel.h, bias.h, height as u32, width as u32, stride as u32, out.h) })
    }

    /// out = x * sigmoid(x). `out` may be `x`.
    pub fn silu(&self, x: &Buffer, out: &Buffer) -> Result<()> {
        let f = self.audio()?;
        self.check("silu", unsafe { (f.silu)(self.0.dev, x.h, out.h) })
    }

    // ------------------------------------------- feature level 3: vision

    /// dst[rows[r]] = src[r].
    pub fn scatter(&self, src: &Buffer, rows: &[i32], dst: &Buffer) -> Result<()> {
        let f = self.fns3()?;
        if rows.len() != src.rows || src.cols != dst.cols {
            bail!("scatter: {} rows for a [{}, {}] source into width {}", rows.len(), src.rows, src.cols, dst.cols);
        }
        self.check("scatter", unsafe { (f.scatter)(self.0.dev, src.h, rows.as_ptr(), rows.len() as u64, dst.h) })
    }

    /// out = weight * (x - mean) / sqrt(var + eps) + bias, row by row. `out` may be `x`.
    pub fn layernorm(&self, x: &Buffer, weight: &Tensor, bias: &Tensor, eps: f32, out: &Buffer) -> Result<()> {
        let f = self.fns3()?;
        self.check("layernorm", unsafe { (f.layernorm)(self.0.dev, x.h, weight.h, bias.h, eps, out.h) })
    }

    /// The exact GELU. `out` may be `x`.
    pub fn gelu(&self, x: &Buffer, out: &Buffer) -> Result<()> {
        let f = self.fns3()?;
        self.check("gelu", unsafe { (f.gelu)(self.0.dev, x.h, out.h) })
    }

    /// Every `n` consecutive rows of `x` as one row of `out`.
    pub fn merge_rows(&self, x: &Buffer, n: usize, out: &Buffer) -> Result<()> {
        let f = self.fns3()?;
        self.check("merge_rows", unsafe { (f.merge_rows)(self.0.dev, x.h, n as u32, out.h) })
    }

    /// The gated depthwise 2-D convolution over one frame.
    pub fn conv2d_gate(&self, bcx: &Buffer, kernel: &Tensor, grid: &Grid, out: &Buffer) -> Result<()> {
        let f = self.fns3()?;
        self.check("conv2d_gate", unsafe { (f.conv2d_gate)(self.0.dev, bcx.h, kernel.h, grid, out.h) })
    }

    /// Normalise Q and K heads (a `None` norm: not that side) and rotate them by each row's position down and across.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prepare_axial(
        &self,
        qkv: &Buffer,
        shape: &AttnShape,
        q_norm: Option<&Tensor>,
        k_norm: Option<&Tensor>,
        eps: f32,
        rope_theta: f64,
        pos_y: &[i32],
        pos_x: &[i32],
    ) -> Result<()> {
        let f = self.fns3()?;
        if pos_y.len() != qkv.rows || pos_x.len() != qkv.rows {
            bail!("attention_prepare_axial: positions for {} rows expected", qkv.rows);
        }
        let h = |t: Option<&Tensor>| t.map_or(std::ptr::null_mut(), |t| t.h);
        self.check("attention_prepare_axial", unsafe {
            (f.attention_prepare_axial)(self.0.dev, qkv.h, shape, h(q_norm), h(k_norm), eps, rope_theta, pos_y.as_ptr(), pos_x.as_ptr())
        })
    }

    /// `graph_run` with the rows `rows` of the embedded input replaced by `features`.
    #[allow(clippy::too_many_arguments)]
    pub fn graph_run_features(
        &self,
        graph: &Graph,
        ids: &[i32],
        state_len: usize,
        group: &[i32],
        slots: &[i32],
        tokens: &[i32],
        features: &Buffer,
        rows: &[i32],
    ) -> Result<Vec<f32>> {
        let f = self.fns3()?;
        if group.len() != ids.len() || rows.len() != features.rows {
            bail!("graph_run_features: {} group ids for {} tokens, {} rows for {} features", group.len(), ids.len(), rows.len(), features.rows);
        }
        let req = RawRequest {
            ids: ids.as_ptr(),
            n_tokens: ids.len() as u64,
            state_len: state_len as u64,
            group: group.as_ptr(),
            slot_rows: slots.as_ptr(),
            n_slots: slots.len() as u64,
            token_ids: tokens.as_ptr(),
            n_head_tokens: tokens.len() as u64,
        };
        let mut out = vec![0f32; slots.len() * tokens.len()];
        self.check("graph_run_features", unsafe {
            (f.graph_run_features)(self.0.dev, graph.h, &req, features.h, rows.as_ptr(), rows.len() as u64, out.as_mut_ptr())
        })?;
        Ok(out)
    }

    /// One chain through the whole graph, and hidden states from between its
    /// blocks: (logits [slots.len() * tokens.len()], the rows `rows` of h once
    /// the first `after[i]` blocks have run, [after.len(), rows.len(), d]).
    pub fn graph_run_taps(&self, graph: &Graph, ids: &[i32], slots: &[i32], tokens: &[i32], after: &[u32], rows: &[i32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let Some(run) = self.fns3()?.graph_run_taps else {
            bail!("backend `{}` has no glint_graph_run_taps", self.0.name);
        };
        let group = vec![1i32; ids.len()];
        let req = RawRequest {
            ids: ids.as_ptr(),
            n_tokens: ids.len() as u64,
            state_len: ids.len() as u64,
            group: group.as_ptr(),
            slot_rows: slots.as_ptr(),
            n_slots: slots.len() as u64,
            token_ids: tokens.as_ptr(),
            n_head_tokens: tokens.len() as u64,
        };
        let mut out = vec![0f32; slots.len() * tokens.len()];
        let mut tapped = vec![0f32; after.len() * rows.len() * graph.width];
        let taps = RawTaps { after: after.as_ptr(), n_after: after.len() as u64, rows: rows.as_ptr(), n_rows: rows.len() as u64, out: tapped.as_mut_ptr() };
        self.check("graph_run_taps", unsafe { run(self.0.dev, graph.h, &req, &taps, out.as_mut_ptr()) })?;
        Ok((out, tapped))
    }

    /// One request through the whole graph: logits [slots.len() * tokens.len()].
    pub fn graph_run(&self, graph: &Graph, ids: &[i32], state_len: usize, group: &[i32], slots: &[i32], tokens: &[i32]) -> Result<Vec<f32>> {
        if group.len() != ids.len() {
            bail!("graph_run: {} group ids for {} tokens", group.len(), ids.len());
        }
        let req = RawRequest {
            ids: ids.as_ptr(),
            n_tokens: ids.len() as u64,
            state_len: state_len as u64,
            group: group.as_ptr(),
            slot_rows: slots.as_ptr(),
            n_slots: slots.len() as u64,
            token_ids: tokens.as_ptr(),
            n_head_tokens: tokens.len() as u64,
        };
        let mut out = vec![0f32; slots.len() * tokens.len()];
        self.check("graph_run", unsafe { (self.0.fns.graph_run)(self.0.dev, graph.h, &req, out.as_mut_ptr()) })?;
        Ok(out)
    }
}

macro_rules! handle {
    ($(#[$doc:meta])* $name:ident, $free:ident, { $($field:ident : $ty:ty),* }) => {
        $(#[$doc])*
        pub struct $name {
            dev: Device,
            h: H,
            $(pub $field: $ty,)*
        }
        impl Drop for $name {
            fn drop(&mut self) {
                unsafe { (self.dev.0.fns.$free)(self.dev.0.dev, self.h) }
            }
        }
        // See `Inner`: uses are serialised by the host.
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}
    };
}

handle!(
    /// A float constant on the device.
    Tensor, tensor_free, { rows: usize, cols: usize }
);
handle!(
    /// A GEMM weight on the device. `bits` is the code type it multiplies with for a float one (`CODES_E4M3`).
    Weight, weight_free, { rows: usize, cols: usize, bits: u32 }
);
handle!(
    /// One GEMM input's quantizer.
    Quant, quant_free, { cols: usize, bits: u32 }
);
handle!(
    /// A float matrix on the device.
    Buffer, buffer_free, { rows: usize, cols: usize }
);
handle!(
    /// Quantized rows on the device.
    Codes, codes_free, { rows: usize, cols: usize, bits: u32 }
);

handle!(
    /// One residual half of a layer (level 2).
    Block, block_free, {}
);
handle!(
    /// The whole model (level 3).
    Graph, graph_free, { width: usize }
);

impl Buffer {
    /// Debug / check: rows [row0, row0 + n) as float32.
    pub fn read(&self, row0: usize, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; n * self.cols];
        let d = &self.dev;
        d.check("buffer_read", unsafe { (d.0.fns.buffer_read)(d.0.dev, self.h, row0 as u64, n as u64, out.as_mut_ptr()) })?;
        Ok(out)
    }
    pub fn write(&self, data: &[f32]) -> Result<()> {
        if data.len() != self.rows * self.cols {
            bail!("buffer write: {} values for [{}, {}]", data.len(), self.rows, self.cols);
        }
        let d = &self.dev;
        d.check("buffer_write", unsafe { (d.0.fns.buffer_write)(d.0.dev, self.h, data.as_ptr()) })
    }
}

impl Codes {
    /// Debug / check: (codes [rows * codes_width], steps [rows]).
    pub fn read(&self) -> Result<(Vec<i8>, Vec<f32>)> {
        let mut codes = vec![0i8; self.rows * codes_width(self.cols, self.bits)];
        let mut step = vec![0f32; self.rows];
        let d = &self.dev;
        d.check("codes_read", unsafe { (d.0.fns.codes_read)(d.0.dev, self.h, codes.as_mut_ptr(), step.as_mut_ptr()) })?;
        Ok((codes, step))
    }
    pub fn write(&self, codes: &[i8], step: &[f32]) -> Result<()> {
        if codes.len() != self.rows * codes_width(self.cols, self.bits) || step.len() != self.rows {
            bail!("codes write: wrong sizes for [{}, {}]", self.rows, self.cols);
        }
        let d = &self.dev;
        d.check("codes_write", unsafe { (d.0.fns.codes_write)(d.0.dev, self.h, codes.as_ptr(), step.as_ptr()) })
    }
}
