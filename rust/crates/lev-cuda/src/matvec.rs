//! `MatvecQ4` runner wrapping `quant_x` and `dp4a_rows_r8` PTX kernels.

use std::ffi::c_void;
use std::fs;
use std::mem;
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::ctx::{CudaContext, CudaEvent, CudaModule, DeviceBuf};
use crate::ffi::{CUdeviceptr, CUfunction, CUstream};
use crate::pack::{
    dp4a_rows_r8_launch_config, packed_weight_bytes, quant_x_launch_config, scale_count,
    validate_shape, KERNEL_DP4A_ROWS_R8, KERNEL_QUANT_X,
};
use crate::CudaError;

/// Q4 weights (`cuda-q4-g32-u4off8-v1`) resident in CUDA device memory.
pub struct Q4WeightsDevice {
    pub(crate) pw: DeviceBuf,
    pub(crate) scales: DeviceBuf,
    rows: usize,
    cols: usize,
    num_groups: usize,
}

impl Q4WeightsDevice {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    /// Total weight footprint in bytes (`packed + scales`), used for effective
    /// memory bandwidth calculation.
    pub fn weight_bytes(&self) -> usize {
        self.pw.len_bytes() + self.scales.len_bytes()
    }
}

/// Output and GPU event timing statistics from [`MatvecQ4::benchmark`].
#[derive(Debug, Clone)]
pub struct MatvecBenchResult {
    pub y: Vec<f32>,
    pub median_us: f64,
    pub samples_us: Vec<f64>,
    pub weight_bytes: usize,
    pub effective_gb_s: f64,
}

struct ActivationScratch {
    capacity_groups: usize,
    qxe: DeviceBuf,
    qxo: DeviceBuf,
    sx: DeviceBuf,
    sumq: DeviceBuf,
}

impl ActivationScratch {
    fn empty(ctx: &Arc<CudaContext>) -> Result<Self, CudaError> {
        Ok(Self {
            capacity_groups: 0,
            qxe: ctx.alloc(0)?,
            qxo: ctx.alloc(0)?,
            sx: ctx.alloc(0)?,
            sumq: ctx.alloc(0)?,
        })
    }

    fn ensure(&mut self, ctx: &Arc<CudaContext>, num_groups: usize) -> Result<(), CudaError> {
        if num_groups <= self.capacity_groups {
            return Ok(());
        }
        let qx_bytes = num_groups
            .checked_mul(4 * mem::size_of::<i32>())
            .ok_or_else(|| CudaError("qxe/qxo scratch size overflow".into()))?;
        let scalar_bytes = num_groups
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| CudaError("sx/sumq scratch size overflow".into()))?;
        self.qxe = ctx.alloc(qx_bytes)?;
        self.qxo = ctx.alloc(qx_bytes)?;
        self.sx = ctx.alloc(scalar_bytes)?;
        self.sumq = ctx.alloc(scalar_bytes)?;
        self.capacity_groups = num_groups;
        Ok(())
    }
}

/// Group-32 Q4 matvec (`y = W * x`) runner backed by PTX `quant_x` and
/// `dp4a_rows_r8` loaded through `libcuda`.
pub struct MatvecQ4 {
    ctx: Arc<CudaContext>,
    _module: CudaModule,
    fn_quant_x: CUfunction,
    fn_dp4a_rows_r8: CUfunction,
    scratch: ActivationScratch,
}

impl MatvecQ4 {
    /// Creates a `MatvecQ4` runner from PTX bytes already compiled for
    /// `dp4a_matvec.cu`.
    pub fn from_ptx(ctx: Arc<CudaContext>, ptx: &[u8]) -> Result<Self, CudaError> {
        if !ctx.info().supports_dp4a() {
            return Err(CudaError(format!(
                "device `{}` (sm_{}) does not support __dp4a (requires sm_61+)",
                ctx.info().name,
                ctx.info().sm_version()
            )));
        }
        let module = ctx.load_ptx(ptx)?;
        let fn_quant_x = module.function(KERNEL_QUANT_X)?;
        let fn_dp4a_rows_r8 = module.function(KERNEL_DP4A_ROWS_R8)?;
        let scratch = ActivationScratch::empty(&ctx)?;
        Ok(Self { ctx, _module: module, fn_quant_x, fn_dp4a_rows_r8, scratch })
    }

    /// Loads PTX from `path` on disk.
    pub fn from_ptx_file(
        ctx: Arc<CudaContext>,
        path: impl AsRef<Path>,
    ) -> Result<Self, CudaError> {
        let ptx = fs::read(path.as_ref())?;
        Self::from_ptx(ctx, &ptx)
    }

    /// Compiles a `.cu` source file to PTX via `nvcc` targeting the active
    /// device's SM architecture, then loads the resulting PTX into `libcuda`.
    pub fn from_cu_via_nvcc(
        ctx: Arc<CudaContext>,
        cu_path: impl AsRef<Path>,
    ) -> Result<Self, CudaError> {
        let arch = ctx.info().nvcc_arch()?;
        let ptx = compile_cu_to_ptx(cu_path.as_ref(), &arch)?;
        Self::from_ptx(ctx, &ptx)
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Uploads packed `cuda-q4-g32-u4off8-v1` weights and per-group fp32 scales
    /// to device memory.
    pub fn upload_weights(
        &self,
        packed: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Q4WeightsDevice, CudaError> {
        let num_groups = validate_shape(rows, cols)?;
        let expected_bytes = packed_weight_bytes(rows, cols)?;
        let expected_scales = scale_count(rows, cols)?;
        if packed.len() != expected_bytes {
            return Err(CudaError(format!(
                "packed weight length {} != expected {expected_bytes} for {rows}x{cols}",
                packed.len()
            )));
        }
        if scales.len() != expected_scales {
            return Err(CudaError(format!(
                "scales length {} != expected {expected_scales} for {rows}x{cols}",
                scales.len()
            )));
        }

        let pw = self.ctx.alloc(expected_bytes)?;
        pw.upload_bytes(packed)?;
        if pw.as_ptr() % 16 != 0 {
            return Err(CudaError(format!(
                "device weight allocation 0x{:x} is not 16-byte aligned for uint4 loads",
                pw.as_ptr()
            )));
        }

        let d_scales = self.ctx.alloc(expected_scales * mem::size_of::<f32>())?;
        d_scales.upload_f32(scales)?;

        Ok(Q4WeightsDevice { pw, scales: d_scales, rows, cols, num_groups })
    }

    /// Launches `quant_x` to quantize `d_x[0..cols]` into internal int8 scratch.
    pub fn quantize_x_device(
        &mut self,
        d_x: &DeviceBuf,
        cols: usize,
        stream: CUstream,
    ) -> Result<(), CudaError> {
        let num_groups = validate_shape(1, cols)?;
        let expected_x_bytes = cols * mem::size_of::<f32>();
        if d_x.len_bytes() != expected_x_bytes {
            return Err(CudaError(format!(
                "d_x byte length {} != expected {expected_x_bytes} for cols={cols}",
                d_x.len_bytes()
            )));
        }

        self.scratch.ensure(&self.ctx, num_groups)?;
        let cfg = quant_x_launch_config(cols)?;
        self.ctx.make_current()?;

        let mut d_x_ptr: CUdeviceptr = d_x.as_ptr();
        let mut d_qxe_ptr: CUdeviceptr = self.scratch.qxe.as_ptr();
        let mut d_qxo_ptr: CUdeviceptr = self.scratch.qxo.as_ptr();
        let mut d_sx_ptr: CUdeviceptr = self.scratch.sx.as_ptr();
        let mut d_sumq_ptr: CUdeviceptr = self.scratch.sumq.as_ptr();
        let mut num_groups_arg: i32 = num_groups as i32;

        let mut params: [*mut c_void; 6] = [
            (&mut d_x_ptr as *mut CUdeviceptr).cast(),
            (&mut d_qxe_ptr as *mut CUdeviceptr).cast(),
            (&mut d_qxo_ptr as *mut CUdeviceptr).cast(),
            (&mut d_sx_ptr as *mut CUdeviceptr).cast(),
            (&mut d_sumq_ptr as *mut CUdeviceptr).cast(),
            (&mut num_groups_arg as *mut i32).cast(),
        ];

        self.ctx.lib.check("cuLaunchKernel(quant_x)", unsafe {
            (self.ctx.lib.cu_launch_kernel)(
                self.fn_quant_x,
                cfg.grid[0],
                cfg.grid[1],
                cfg.grid[2],
                cfg.block[0],
                cfg.block[1],
                cfg.block[2],
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }

    /// Launches `dp4a_rows_r8` using the activation scratch already populated
    /// by [`Self::quantize_x_device`].
    pub fn launch_matvec_device(
        &self,
        weights: &Q4WeightsDevice,
        d_y: &DeviceBuf,
        stream: CUstream,
    ) -> Result<(), CudaError> {
        let expected_y_bytes = weights.rows * mem::size_of::<f32>();
        if d_y.len_bytes() != expected_y_bytes {
            return Err(CudaError(format!(
                "d_y byte length {} != expected {expected_y_bytes} for rows={}",
                d_y.len_bytes(),
                weights.rows
            )));
        }
        if self.scratch.capacity_groups < weights.num_groups {
            return Err(CudaError(format!(
                "activation scratch has capacity for {} groups, need {} (call quantize_x_device first)",
                self.scratch.capacity_groups, weights.num_groups
            )));
        }

        let cfg = dp4a_rows_r8_launch_config(weights.rows, weights.cols)?;
        self.ctx.make_current()?;

        let mut d_pw_ptr: CUdeviceptr = weights.pw.as_ptr();
        let mut d_scales_ptr: CUdeviceptr = weights.scales.as_ptr();
        let mut d_qxe_ptr: CUdeviceptr = self.scratch.qxe.as_ptr();
        let mut d_qxo_ptr: CUdeviceptr = self.scratch.qxo.as_ptr();
        let mut d_sx_ptr: CUdeviceptr = self.scratch.sx.as_ptr();
        let mut d_sumq_ptr: CUdeviceptr = self.scratch.sumq.as_ptr();
        let mut d_y_ptr: CUdeviceptr = d_y.as_ptr();
        let mut m_arg: i32 = weights.rows as i32;
        let mut num_groups_arg: i32 = weights.num_groups as i32;

        let mut params: [*mut c_void; 9] = [
            (&mut d_pw_ptr as *mut CUdeviceptr).cast(),
            (&mut d_scales_ptr as *mut CUdeviceptr).cast(),
            (&mut d_qxe_ptr as *mut CUdeviceptr).cast(),
            (&mut d_qxo_ptr as *mut CUdeviceptr).cast(),
            (&mut d_sx_ptr as *mut CUdeviceptr).cast(),
            (&mut d_sumq_ptr as *mut CUdeviceptr).cast(),
            (&mut d_y_ptr as *mut CUdeviceptr).cast(),
            (&mut m_arg as *mut i32).cast(),
            (&mut num_groups_arg as *mut i32).cast(),
        ];

        self.ctx.lib.check("cuLaunchKernel(dp4a_rows_r8)", unsafe {
            (self.ctx.lib.cu_launch_kernel)(
                self.fn_dp4a_rows_r8,
                cfg.grid[0],
                cfg.grid[1],
                cfg.grid[2],
                cfg.block[0],
                cfg.block[1],
                cfg.block[2],
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }

    /// Runs optional `quant_x` followed by `dp4a_rows_r8` on device buffers.
    pub fn run_device(
        &mut self,
        weights: &Q4WeightsDevice,
        d_x: &DeviceBuf,
        d_y: &DeviceBuf,
        quantize: bool,
        stream: CUstream,
    ) -> Result<(), CudaError> {
        if quantize {
            self.quantize_x_device(d_x, weights.cols, stream)?;
        }
        self.launch_matvec_device(weights, d_y, stream)
    }

    /// One-shot host-to-host convenience wrapper: uploads weights and `x`,
    /// executes `quant_x` + `dp4a_rows_r8`, synchronizes, and returns `y`.
    pub fn run_host(
        &mut self,
        packed: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        let weights = self.upload_weights(packed, scales, rows, cols)?;
        self.run_on_weights(&weights, x)
    }

    /// Executes `quant_x` + `dp4a_rows_r8` against weights already resident on
    /// the GPU, returning the host output vector `y`.
    pub fn run_on_weights(
        &mut self,
        weights: &Q4WeightsDevice,
        x: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        if x.len() != weights.cols {
            return Err(CudaError(format!("x length {} != cols {}", x.len(), weights.cols)));
        }
        let d_x = self.ctx.alloc(weights.cols * mem::size_of::<f32>())?;
        d_x.upload_f32(x)?;
        let d_y = self.ctx.alloc(weights.rows * mem::size_of::<f32>())?;

        self.run_device(weights, &d_x, &d_y, true, ptr::null_mut())?;
        self.ctx.synchronize()?;

        let mut y = vec![0.0f32; weights.rows];
        d_y.download_f32(&mut y)?;
        Ok(y)
    }

    /// Benchmarks `weights * x` on GPU using CUDA events, matching the M1
    /// measurement protocol (`warmups` unmeasured calls, then `repeats` groups
    /// of `timed_iters` back-to-back launches).
    pub fn benchmark(
        &mut self,
        weights: &Q4WeightsDevice,
        x: &[f32],
        warmups: usize,
        timed_iters: usize,
        repeats: usize,
        quantize: bool,
    ) -> Result<MatvecBenchResult, CudaError> {
        if x.len() != weights.cols {
            return Err(CudaError(format!("x length {} != cols {}", x.len(), weights.cols)));
        }
        if timed_iters == 0 || repeats == 0 {
            return Err(CudaError("timed_iters and repeats must both be positive".into()));
        }

        let d_x = self.ctx.alloc(weights.cols * mem::size_of::<f32>())?;
        d_x.upload_f32(x)?;
        let d_y = self.ctx.alloc(weights.rows * mem::size_of::<f32>())?;

        // Populate activation scratch at least once even when timing noquant.
        self.quantize_x_device(&d_x, weights.cols, ptr::null_mut())?;
        for _ in 0..warmups {
            self.run_device(weights, &d_x, &d_y, quantize, ptr::null_mut())?;
        }
        self.ctx.synchronize()?;

        let ev_start = self.ctx.create_event()?;
        let ev_end = self.ctx.create_event()?;
        let mut samples_us = Vec::with_capacity(repeats);

        for _ in 0..repeats {
            ev_start.record(ptr::null_mut())?;
            for _ in 0..timed_iters {
                self.run_device(weights, &d_x, &d_y, quantize, ptr::null_mut())?;
            }
            ev_end.record(ptr::null_mut())?;
            ev_end.synchronize()?;
            let ms = CudaEvent::elapsed_ms(&ev_start, &ev_end)?;
            samples_us.push((ms as f64) * 1000.0 / (timed_iters as f64));
        }

        let mut y = vec![0.0f32; weights.rows];
        d_y.download_f32(&mut y)?;

        let mut sorted = samples_us.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median_us = if sorted.len() % 2 == 1 {
            sorted[sorted.len() / 2]
        } else {
            0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
        };

        let weight_bytes = weights.weight_bytes();
        let effective_gb_s = if median_us > 0.0 {
            (weight_bytes as f64) / median_us / 1e3
        } else {
            0.0
        };

        Ok(MatvecBenchResult { y, median_us, samples_us, weight_bytes, effective_gb_s })
    }
}

/// Shells out to `nvcc -O3 -arch=<arch> --ptx` to compile a `.cu` file to PTX.
pub fn compile_cu_to_ptx(cu_path: &Path, arch: &str) -> Result<Vec<u8>, CudaError> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out_path =
        std::env::temp_dir().join(format!("lev_cuda_{}_{}.ptx", std::process::id(), stamp));

    let output = Command::new("nvcc")
        .arg("-O3")
        .arg(format!("-arch={arch}"))
        .arg("--ptx")
        .arg(cu_path)
        .arg("-o")
        .arg(&out_path)
        .output()
        .map_err(|e| CudaError(format!("failed to invoke nvcc: {e}")))?;

    if !output.status.success() {
        let _ = fs::remove_file(&out_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(CudaError(format!(
            "nvcc exited with status {}:\n{}{}",
            output.status, stdout, stderr
        )));
    }

    let ptx = fs::read(&out_path);
    let _ = fs::remove_file(&out_path);
    Ok(ptx?)
}
