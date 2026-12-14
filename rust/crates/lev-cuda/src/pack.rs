//! Weight layout (`cuda-q4-g32-u4off8-v1`), launch geometry, and CPU reference
//! routines matching `tools/cuda-prototype/dp4a_matvec.cu`.

use crate::CudaError;

/// Elements per Q4 quantization group.
pub const Q4_GROUP_SIZE: usize = 32;
/// Output rows handled per warp in `dp4a_rows_r8`.
pub const DP4A_ROWS_PER_WARP: usize = 8;
/// Warps per thread block in `dp4a_rows_r8`.
pub const DP4A_WARPS_PER_BLOCK: usize = 8;
/// Threads per thread block in `dp4a_rows_r8` (`8 * 32 = 256`).
pub const DP4A_BLOCK_THREADS: u32 = 256;
/// Threads per thread block in `quant_x`.
pub const QUANT_BLOCK_THREADS: u32 = 128;

/// Versioned provider-tiled weight layout identifier matching `dp4a_matvec.cu`.
pub const WEIGHT_LAYOUT_ID: &str = "cuda-q4-g32-u4off8-v1";

/// Kernel entry symbol names exported by `dp4a_matvec.cu`.
pub const KERNEL_QUANT_X: &str = "quant_x";
pub const KERNEL_DP4A_ROWS_R8: &str = "dp4a_rows_r8";

/// 3D CUDA grid/block launch dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

/// Validates matvec dimensions `(rows, cols)` and returns `num_groups = cols / 32`.
pub fn validate_shape(rows: usize, cols: usize) -> Result<usize, CudaError> {
    if rows == 0 {
        return Err(CudaError("matvec rows (m) must be positive".into()));
    }
    if cols == 0 || cols % Q4_GROUP_SIZE != 0 {
        return Err(CudaError(format!(
            "matvec cols (k={cols}) must be a positive multiple of {Q4_GROUP_SIZE}"
        )));
    }
    if rows > i32::MAX as usize || cols > i32::MAX as usize {
        return Err(CudaError(format!(
            "matvec shape ({rows}x{cols}) exceeds i32 kernel parameter range"
        )));
    }
    Ok(cols / Q4_GROUP_SIZE)
}

/// Expected packed weight byte length for `rows x cols` (`rows * cols / 2`).
pub fn packed_weight_bytes(rows: usize, cols: usize) -> Result<usize, CudaError> {
    let _ = validate_shape(rows, cols)?;
    rows.checked_mul(cols / 2)
        .ok_or_else(|| CudaError("packed weight byte size overflow".into()))
}

/// Expected scale count (`f32` elements) for `rows x cols` (`rows * cols / 32`).
pub fn scale_count(rows: usize, cols: usize) -> Result<usize, CudaError> {
    let num_groups = validate_shape(rows, cols)?;
    rows.checked_mul(num_groups)
        .ok_or_else(|| CudaError("scale element count overflow".into()))
}

/// Computes `quant_x` launch geometry for `cols` input elements.
pub fn quant_x_launch_config(cols: usize) -> Result<LaunchConfig, CudaError> {
    let num_groups = validate_shape(1, cols)?;
    let block = QUANT_BLOCK_THREADS;
    let grid_x = (num_groups as u32).div_ceil(block);
    Ok(LaunchConfig { grid: [grid_x, 1, 1], block: [block, 1, 1] })
}

/// Computes `dp4a_rows_r8` launch geometry for `rows x cols`.
pub fn dp4a_rows_r8_launch_config(rows: usize, cols: usize) -> Result<LaunchConfig, CudaError> {
    let _ = validate_shape(rows, cols)?;
    let warps = rows.div_ceil(DP4A_ROWS_PER_WARP);
    let blocks = warps.div_ceil(DP4A_WARPS_PER_BLOCK);
    let grid_x = u32::try_from(blocks)
        .map_err(|_| CudaError(format!("dp4a_rows_r8 grid_x overflow for rows={rows}")))?;
    Ok(LaunchConfig { grid: [grid_x, 1, 1], block: [DP4A_BLOCK_THREADS, 1, 1] })
}

/// Packs signed 4-bit weights `w_int` (`[-8, 7]`, row-major `[rows, cols]`)
/// into `cuda-q4-g32-u4off8-v1` byte layout:
/// byte `j` holds `(w_even + 8)` in bits `0..4` and `(w_odd + 8)` in bits `4..8`.
pub fn pack_q4_weights(w_int: &[i8], rows: usize, cols: usize) -> Result<Vec<u8>, CudaError> {
    let _ = validate_shape(rows, cols)?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError("weight element count overflow".into()))?;
    if w_int.len() != expected {
        return Err(CudaError(format!(
            "w_int length {} does not match shape {}x{} ({expected})",
            w_int.len(),
            rows,
            cols
        )));
    }
    let mut out = Vec::with_capacity(expected / 2);
    for (pair_idx, pair) in w_int.chunks_exact(2).enumerate() {
        let we = pair[0];
        let wo = pair[1];
        if !(-8..=7).contains(&we) {
            return Err(CudaError(format!(
                "weight at index {} is {we}, outside signed 4-bit range [-8, 7]",
                pair_idx * 2
            )));
        }
        if !(-8..=7).contains(&wo) {
            return Err(CudaError(format!(
                "weight at index {} is {wo}, outside signed 4-bit range [-8, 7]",
                pair_idx * 2 + 1
            )));
        }
        let lo = (we + 8) as u8;
        let hi = (wo + 8) as u8;
        out.push(lo | (hi << 4));
    }
    Ok(out)
}

/// Unpacks `cuda-q4-g32-u4off8-v1` bytes back into signed 4-bit integers in `[-8, 7]`.
pub fn unpack_q4_weights(packed: &[u8], rows: usize, cols: usize) -> Result<Vec<i8>, CudaError> {
    let expected_bytes = packed_weight_bytes(rows, cols)?;
    if packed.len() != expected_bytes {
        return Err(CudaError(format!(
            "packed length {} does not match shape {}x{} ({expected_bytes} bytes)",
            packed.len(),
            rows,
            cols
        )));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for &byte in packed {
        let lo = (byte & 0x0F) as i8 - 8;
        let hi = ((byte >> 4) & 0x0F) as i8 - 8;
        out.push(lo);
        out.push(hi);
    }
    Ok(out)
}

/// Exact float64 CPU reference for dequantized Q4 matvec `y = W * x`.
pub fn ref_matvec_q4_f64(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Result<Vec<f32>, CudaError> {
    let num_groups = validate_shape(rows, cols)?;
    let expected_bytes = packed_weight_bytes(rows, cols)?;
    let expected_scales = scale_count(rows, cols)?;
    if packed.len() != expected_bytes {
        return Err(CudaError(format!(
            "packed length {} != expected {expected_bytes}",
            packed.len()
        )));
    }
    if scales.len() != expected_scales {
        return Err(CudaError(format!(
            "scales length {} != expected {expected_scales}",
            scales.len()
        )));
    }
    if x.len() != cols {
        return Err(CudaError(format!("x length {} != cols {cols}", x.len())));
    }

    let row_bytes = cols / 2;
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        let row_packed = &packed[r * row_bytes..(r + 1) * row_bytes];
        let row_scales = &scales[r * num_groups..(r + 1) * num_groups];
        for g in 0..num_groups {
            let s = row_scales[g] as f64;
            let base_byte = g * (Q4_GROUP_SIZE / 2);
            let base_col = g * Q4_GROUP_SIZE;
            for j in 0..(Q4_GROUP_SIZE / 2) {
                let b = row_packed[base_byte + j];
                let we = ((b & 0x0F) as i32 - 8) as f64;
                let wo = (((b >> 4) & 0x0F) as i32 - 8) as f64;
                acc += we * s * (x[base_col + 2 * j] as f64);
                acc += wo * s * (x[base_col + 2 * j + 1] as f64);
            }
        }
        y[r] = acc as f32;
    }
    Ok(y)
}

/// CPU simulation of `quant_x` + `dp4a_rows_r8` using per-group symmetric int8
/// activation quantization and `-8 * sumq[g]` zero-point correction.
pub fn ref_matvec_q4_dp4a_sim(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Result<Vec<f32>, CudaError> {
    let num_groups = validate_shape(rows, cols)?;
    let expected_bytes = packed_weight_bytes(rows, cols)?;
    let expected_scales = scale_count(rows, cols)?;
    if packed.len() != expected_bytes {
        return Err(CudaError(format!(
            "packed length {} != expected {expected_bytes}",
            packed.len()
        )));
    }
    if scales.len() != expected_scales {
        return Err(CudaError(format!(
            "scales length {} != expected {expected_scales}",
            scales.len()
        )));
    }
    if x.len() != cols {
        return Err(CudaError(format!("x length {} != cols {cols}", x.len())));
    }

    let mut qxe = vec![[0i8; 16]; num_groups];
    let mut qxo = vec![[0i8; 16]; num_groups];
    let mut sx = vec![0.0f32; num_groups];
    let mut sumq = vec![0i32; num_groups];

    for g in 0..num_groups {
        let xg = &x[g * Q4_GROUP_SIZE..(g + 1) * Q4_GROUP_SIZE];
        let mut mx = 0.0f32;
        for &v in xg {
            mx = mx.max(v.abs());
        }
        let mut s = mx / 127.0f32;
        if s == 0.0f32 {
            s = 1.0f32;
        }
        sx[g] = s;
        let mut sum = 0i32;
        for j in 0..(Q4_GROUP_SIZE / 2) {
            let qe = (xg[2 * j] / s).round_ties_even().clamp(-127.0, 127.0) as i32;
            let qo = (xg[2 * j + 1] / s).round_ties_even().clamp(-127.0, 127.0) as i32;
            sum += qe + qo;
            qxe[g][j] = qe as i8;
            qxo[g][j] = qo as i8;
        }
        sumq[g] = sum;
    }

    let row_bytes = cols / 2;
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row_packed = &packed[r * row_bytes..(r + 1) * row_bytes];
        let row_scales = &scales[r * num_groups..(r + 1) * num_groups];
        let mut lane_acc = [0.0f32; 32];
        for lane in 0..32 {
            let mut acc = 0.0f32;
            let mut g = lane;
            while g < num_groups {
                let base_byte = g * (Q4_GROUP_SIZE / 2);
                let mut sumi = 0i32;
                for j in 0..(Q4_GROUP_SIZE / 2) {
                    let b = row_packed[base_byte + j];
                    let ue = (b & 0x0F) as i32;
                    let uo = ((b >> 4) & 0x0F) as i32;
                    sumi += ue * (qxe[g][j] as i32);
                    sumi += uo * (qxo[g][j] as i32);
                }
                sumi -= 8 * sumq[g];
                acc += (sumi as f32) * row_scales[g] * sx[g];
                g += 32;
            }
            lane_acc[lane] = acc;
        }
        // Warp shuffle reduction order: o = 16, 8, 4, 2, 1.
        let mut o = 16usize;
        while o > 0 {
            for lane in 0..o {
                lane_acc[lane] += lane_acc[lane + o];
            }
            o >>= 1;
        }
        y[r] = lane_acc[0];
    }
    Ok(y)
}

/// Lightweight sanity check that a PTX text module declares both kernel entries.
pub fn ptx_module_contains_kernels(ptx: &str) -> Result<(), CudaError> {
    let has_quant = ptx.contains(".entry quant_x") || ptx.contains(".entry\tquant_x");
    let has_dp4a = ptx.contains(".entry dp4a_rows_r8") || ptx.contains(".entry\tdp4a_rows_r8");
    if !has_quant {
        return Err(CudaError(format!(
            "PTX image does not appear to define entry `{KERNEL_QUANT_X}`"
        )));
    }
    if !has_dp4a {
        return Err(CudaError(format!(
            "PTX image does not appear to define entry `{KERNEL_DP4A_ROWS_R8}`"
        )));
    }
    Ok(())
}
