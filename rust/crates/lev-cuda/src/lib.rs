//! CUDA compute provider: zero-dependency dynamic `libcuda` FFI, PTX module
//! loading, group-32 dp4a Q4 matvec (`MatvecQ4`), and catalog `ProviderDecl`.
//!
//! This crate builds and runs all unit tests without an installed CUDA SDK or
//! NVIDIA driver; `libcuda.so.1` / `nvcuda.dll` is loaded lazily at runtime.

use std::fmt;

pub mod ctx;
pub mod ffi;
pub mod matvec;
pub mod pack;
pub mod provider;

pub use ctx::{
    select_nvcc_arch, CudaContext, CudaEvent, CudaModule, DeviceBuf, DeviceInfo, DeviceSelector,
};
pub use matvec::{compile_cu_to_ptx, MatvecBenchResult, MatvecQ4, Q4WeightsDevice};
pub use pack::{
    dp4a_rows_r8_launch_config, pack_q4_weights, packed_weight_bytes, ptx_module_contains_kernels,
    quant_x_launch_config, ref_matvec_q4_dp4a_sim, ref_matvec_q4_f64, scale_count,
    unpack_q4_weights, validate_shape, LaunchConfig, DP4A_BLOCK_THREADS, DP4A_ROWS_PER_WARP,
    DP4A_WARPS_PER_BLOCK, KERNEL_DP4A_ROWS_R8, KERNEL_QUANT_X, Q4_GROUP_SIZE, QUANT_BLOCK_THREADS,
    WEIGHT_LAYOUT_ID,
};
pub use provider::{
    check_matvec_node, check_program, provider_decl, provider_decl_for_max_past, ProviderDecl,
    DEFAULT_MAX_PAST, MATVEC_Q4_NUMERICS, PROVIDER_NAME, PROVIDER_VERSION,
};

#[derive(Debug)]
pub struct CudaError(pub String);

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CudaError {}

impl From<std::io::Error> for CudaError {
    fn from(e: std::io::Error) -> Self {
        CudaError(format!("io error: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lev_catalog::{
        BatchLayout, Bucket, Dtype, Node, Numerics, Op, Program, Tolerance, WeightLayout,
        WeightRef,
    };

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state
    }

    fn gen_fixture(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let mut st = seed;
        let mut w_int = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            let v = ((lcg_next(&mut st) >> 32) % 16) as i8 - 8;
            w_int.push(v);
        }
        let packed = pack_q4_weights(&w_int, rows, cols).unwrap();
        let num_groups = cols / Q4_GROUP_SIZE;
        let mut scales = Vec::with_capacity(rows * num_groups);
        for _ in 0..(rows * num_groups) {
            let u = ((lcg_next(&mut st) >> 40) as f32) / ((1u32 << 24) as f32);
            scales.push(0.005 + 0.02 * u);
        }
        let mut x = Vec::with_capacity(cols);
        for _ in 0..cols {
            let u = ((lcg_next(&mut st) >> 40) as f32) / ((1u32 << 24) as f32);
            x.push(u * 2.0 - 1.0);
        }
        (packed, scales, x)
    }

    #[test]
    fn pack_unpack_roundtrip_and_bounds() {
        let mut w = Vec::with_capacity(64);
        for i in 0..64 {
            w.push((i % 16) as i8 - 8);
        }
        let packed = pack_q4_weights(&w, 2, 32).unwrap();
        assert_eq!(packed.len(), 32);
        // First pair: (-8, -7) -> lo=0, hi=1 -> 0x10
        assert_eq!(packed[0], 0x10);
        let unpacked = unpack_q4_weights(&packed, 2, 32).unwrap();
        assert_eq!(unpacked, w);

        let mut bad = w.clone();
        bad[5] = 8;
        assert!(pack_q4_weights(&bad, 2, 32).is_err());
        bad[5] = -9;
        assert!(pack_q4_weights(&bad, 2, 32).is_err());
        assert!(pack_q4_weights(&w[..30], 1, 30).is_err());
        assert!(pack_q4_weights(&[], 0, 32).is_err());
    }

    #[test]
    fn launch_geometry_matches_cuda_kernel() {
        assert_eq!(
            quant_x_launch_config(32).unwrap(),
            LaunchConfig { grid: [1, 1, 1], block: [128, 1, 1] }
        );
        assert_eq!(
            quant_x_launch_config(4096).unwrap(),
            LaunchConfig { grid: [1, 1, 1], block: [128, 1, 1] }
        );
        assert_eq!(
            quant_x_launch_config(4128).unwrap(),
            LaunchConfig { grid: [2, 1, 1], block: [128, 1, 1] }
        );

        // 8 rows/warp * 8 warps/block = 64 rows/block.
        assert_eq!(
            dp4a_rows_r8_launch_config(1, 32).unwrap(),
            LaunchConfig { grid: [1, 1, 1], block: [256, 1, 1] }
        );
        assert_eq!(
            dp4a_rows_r8_launch_config(64, 32).unwrap(),
            LaunchConfig { grid: [1, 1, 1], block: [256, 1, 1] }
        );
        assert_eq!(
            dp4a_rows_r8_launch_config(65, 32).unwrap(),
            LaunchConfig { grid: [2, 1, 1], block: [256, 1, 1] }
        );
        assert_eq!(
            dp4a_rows_r8_launch_config(4096, 4096).unwrap(),
            LaunchConfig { grid: [64, 1, 1], block: [256, 1, 1] }
        );
    }

    #[test]
    fn dp4a_sim_matches_f64_reference_across_edge_shapes() {
        for &(m, k) in &[(1, 32), (7, 64), (8, 128), (9, 1024), (17, 1056), (64, 256)] {
            let (packed, scales, x) = gen_fixture(m, k, (m * 997 + k) as u64);
            let y_ref = ref_matvec_q4_f64(&packed, &scales, m, k, &x).unwrap();
            let y_sim = ref_matvec_q4_dp4a_sim(&packed, &scales, m, k, &x).unwrap();
            let mut diff_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&a, &b) in y_sim.iter().zip(y_ref.iter()) {
                assert!(a.is_finite(), "non-finite output at {m}x{k}");
                let d = (a - b) as f64;
                diff_sq += d * d;
                ref_sq += (b as f64) * (b as f64);
            }
            let rel_l2 = diff_sq.sqrt() / (ref_sq.sqrt() + 1e-12);
            assert!(rel_l2 < 0.02, "rel_l2 {rel_l2:.4e} exceeded tolerance for shape {m}x{k}");
        }
    }

    #[test]
    fn zero_activation_vector_does_not_nan() {
        let (packed, scales, _) = gen_fixture(9, 64, 42);
        let x = vec![0.0f32; 64];
        let y = ref_matvec_q4_dp4a_sim(&packed, &scales, 9, 64, &x).unwrap();
        assert!(y.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn ptx_nul_termination_and_kernel_checks() {
        let c1 = ffi::nul_terminate_ptx(b".version 7.0\n").unwrap();
        let c2 = ffi::nul_terminate_ptx(b".version 7.0\n\0").unwrap();
        assert_eq!(c1, c2);
        assert!(ffi::nul_terminate_ptx(b"").is_err());
        assert!(ffi::nul_terminate_ptx(b"\0").is_err());
        assert!(ffi::nul_terminate_ptx(b"abc\0def").is_err());

        let valid_ptx = ".visible .entry quant_x() {}\n.visible .entry dp4a_rows_r8() {}\n";
        assert!(ptx_module_contains_kernels(valid_ptx).is_ok());
        assert!(ptx_module_contains_kernels(".visible .entry quant_x() {}").is_err());
    }

    #[test]
    fn nvcc_arch_selection_checks_dp4a_floor() {
        assert_eq!(select_nvcc_arch(6, 1).unwrap(), "sm_61");
        assert_eq!(select_nvcc_arch(7, 5).unwrap(), "sm_75");
        assert_eq!(select_nvcc_arch(8, 9).unwrap(), "sm_89");
        assert_eq!(select_nvcc_arch(9, 0).unwrap(), "sm_90");
        assert!(select_nvcc_arch(6, 0).is_err());
        assert!(select_nvcc_arch(5, 2).is_err());
    }

    #[test]
    fn provider_decl_covers_matvec_and_rejects_out_of_scope_programs() {
        let decl = provider_decl();
        assert!(decl.validate().is_ok());
        assert_eq!(decl.name, PROVIDER_NAME);
        assert_eq!(decl.ops, vec![Op::Matvec]);

        let matvec_node = Node {
            op: Op::Matvec,
            numerics: Some(MATVEC_Q4_NUMERICS),
            weights: vec![WeightRef {
                role: "weight".into(),
                name: "blk.0.attn_q".into(),
                layout: WeightLayout::ProviderTiled,
            }],
            inputs: vec!["x".into()],
            output: Some("y".into()),
            layer: Some(0),
        };

        let good = Program {
            bucket: Bucket { columns: 1, layout: BatchLayout::Single, max_past: DEFAULT_MAX_PAST },
            nodes: vec![matvec_node.clone()],
        };
        assert!(decl.covers(&good).is_ok());
        assert!(check_program(&decl, &good).is_ok());

        // Unsupported op is rejected.
        let bad_op = Program {
            bucket: good.bucket,
            nodes: vec![
                matvec_node.clone(),
                Node {
                    op: Op::AttnDecode,
                    numerics: Some(MATVEC_Q4_NUMERICS),
                    weights: vec![],
                    inputs: vec![],
                    output: None,
                    layer: Some(0),
                },
            ],
        };
        assert!(decl.covers(&bad_op).is_err());

        // Undeclared bucket is rejected.
        let bad_bucket = Program {
            bucket: Bucket { columns: 8, layout: BatchLayout::PaddedStatic, max_past: 1024 },
            nodes: vec![matvec_node.clone()],
        };
        assert!(decl.covers(&bad_bucket).is_err());

        // Wrong weight layout (GgufBlocks instead of ProviderTiled) is rejected by check_program.
        let mut wrong_layout_node = matvec_node.clone();
        wrong_layout_node.weights[0].layout = WeightLayout::GgufBlocks;
        let wrong_layout = Program { bucket: good.bucket, nodes: vec![wrong_layout_node] };
        assert!(decl.covers(&wrong_layout).is_ok());
        assert!(check_program(&decl, &wrong_layout).is_err());

        // Wrong numerics (Bf16) is rejected by check_program.
        let mut wrong_num_node = matvec_node;
        wrong_num_node.numerics = Some(Numerics {
            activation: Dtype::Bf16,
            accumulation: Dtype::F32,
            tolerance: Tolerance::OneUlp,
        });
        let wrong_num = Program { bucket: good.bucket, nodes: vec![wrong_num_node] };
        assert!(check_program(&decl, &wrong_num).is_err());
    }

    #[test]
    fn missing_libcuda_returns_clean_error() {
        let err = ffi::CudaLib::load_from_candidates(&["libcuda_nonexistent_test.so".into()])
            .err()
            .expect("nonexistent driver library must return an error");
        assert!(err.0.contains("failed to load CUDA driver library"), "{err}");
    }
}
