//! The device backend: a shared library implementing `kernels/glint_backend.h`,
//! loaded at run time. Nothing in this file (or anywhere in the host) knows
//! which device or vendor is behind it.

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const ABI_VERSION: u32 = 1;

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

pub const MASK_SET: u32 = 1;
pub const MASK_WINDOW: u32 = 2;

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
    pub reserved: u32,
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
    /// 1 stages, 2 blocks, 3 whole forward.
    pub preferred_level: u32,
    /// The build (bit-width mix) the backend says is fastest on its hardware; may be empty.
    pub preferred_build: String,
    pub attention_query_rows: u32,
    pub max_rows: u32,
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
    pub fn precision_list(&self) -> String {
        let v: Vec<String> = self
            .precisions
            .iter()
            .map(|p| format!("w{}a{}", p.weight_bits, p.activation_bits))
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
    Conv { norm_in: &'a Tensor, q_in: &'a Quant, w_in: &'a Weight, kernel: &'a Tensor, q_out: &'a Quant, w_out: &'a Weight, norm_out: &'a Tensor, eps: f32 },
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
    Ffn { norm_in: &'a Tensor, q_in: &'a Quant, w_ab: &'a Weight, q_mid: &'a Quant, w_out: &'a Weight, norm_out: &'a Tensor, eps: f32 },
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

struct Inner {
    fns: Fns,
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
/// `libglint_<name>.so` in `dir`, in `$GLINT_BACKEND_DIR`, or beside the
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
            Ok(Device(Arc::new(Inner { fns, dev, name, _lib: std::mem::ManuallyDrop::new(lib) })))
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
            preferred_level: raw.preferred_level,
            preferred_build: unsafe { CStr::from_ptr(raw.preferred_build.as_ptr()) }.to_string_lossy().into_owned(),
            attention_query_rows: raw.attention_query_rows,
            max_rows: raw.max_rows,
            memory_total: raw.memory_total,
            memory_free: raw.memory_free,
            device_name: name,
        })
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

    // ------------------------------------------------------------ buffers

    pub fn buffer(&self, rows: usize, cols: usize) -> Result<Buffer> {
        let mut h: H = std::ptr::null_mut();
        self.check("buffer_alloc", unsafe { (self.0.fns.buffer_alloc)(self.0.dev, rows as u64, cols as u64, &mut h) })?;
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

    // ----------------------------------------------------- blocks, graph

    /// Level 2: one residual half of a layer. The handles in `desc` must outlive it.
    pub fn block(&self, desc: &BlockDesc) -> Result<Block> {
        let mut h: H = std::ptr::null_mut();
        let rc = unsafe {
            match *desc {
                BlockDesc::Conv { norm_in, q_in, w_in, kernel, q_out, w_out, norm_out, eps } => {
                    let raw = RawConv { norm_in: norm_in.h, q_in: q_in.h, w_in: w_in.h, kernel: kernel.h, q_out: q_out.h, w_out: w_out.h, norm_out: norm_out.h, eps };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_CONV, (&raw as *const RawConv).cast(), &mut h)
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
                    let raw = RawFfn { norm_in: norm_in.h, q_in: q_in.h, w_ab: w_ab.h, q_mid: q_mid.h, w_out: w_out.h, norm_out: norm_out.h, eps };
                    (self.0.fns.block_create)(self.0.dev, BLOCK_FFN, (&raw as *const RawFfn).cast(), &mut h)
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

    /// Level 3: the whole model. Blocks and tensors must outlive it.
    pub fn graph(&self, blocks: &[Block], embed: &Tensor, final_norm: &Tensor, eps: f32) -> Result<Graph> {
        let raw: Vec<H> = blocks.iter().map(|b| b.h).collect();
        let mut h: H = std::ptr::null_mut();
        self.check("graph_create", unsafe {
            (self.0.fns.graph_create)(self.0.dev, raw.as_ptr(), raw.len() as u64, embed.h, final_norm.h, eps, &mut h)
        })?;
        Ok(Graph { dev: self.clone(), h })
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
    /// An integer GEMM weight on the device.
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
    Graph, graph_free, {}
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
    /// Debug / check: (codes [rows * cols], steps [rows]).
    pub fn read(&self) -> Result<(Vec<i8>, Vec<f32>)> {
        let mut codes = vec![0i8; self.rows * self.cols];
        let mut step = vec![0f32; self.rows];
        let d = &self.dev;
        d.check("codes_read", unsafe { (d.0.fns.codes_read)(d.0.dev, self.h, codes.as_mut_ptr(), step.as_mut_ptr()) })?;
        Ok((codes, step))
    }
    pub fn write(&self, codes: &[i8], step: &[f32]) -> Result<()> {
        if codes.len() != self.rows * self.cols || step.len() != self.rows {
            bail!("codes write: wrong sizes for [{}, {}]", self.rows, self.cols);
        }
        let d = &self.dev;
        d.check("codes_write", unsafe { (d.0.fns.codes_write)(d.0.dev, self.h, codes.as_ptr(), step.as_ptr()) })
    }
}
