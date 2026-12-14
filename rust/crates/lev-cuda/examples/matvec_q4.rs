//! Minimal CLI driver exercising `lev-cuda` (`CudaContext`, `MatvecQ4`,
//! `ProviderDecl`) on a real CUDA GPU from binary fixture files. Invoked by
//! `tools/cuda-prototype/verify_provider.py` when `cargo` is available on the
//! GPU host.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use lev_cuda::{
    provider_decl, CudaContext, DeviceSelector, MatvecQ4, DP4A_ROWS_PER_WARP, Q4_GROUP_SIZE,
    WEIGHT_LAYOUT_ID,
};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn read_f32_le(path: &PathBuf, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() != expected * 4 {
        return Err(format!(
            "{}: expected {} bytes ({expected} f32), got {}",
            path.display(),
            expected * 4,
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(expected);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn write_f32_le(path: &PathBuf, vals: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let ptx_path = PathBuf::from(parse_arg(&args, "--ptx").ok_or("missing required --ptx <path>")?);
    let m: usize = parse_arg(&args, "--m")
        .ok_or("missing required --m <rows>")?
        .parse()
        .map_err(|e| format!("invalid --m: {e}"))?;
    let k: usize = parse_arg(&args, "--k")
        .ok_or("missing required --k <cols>")?
        .parse()
        .map_err(|e| format!("invalid --k: {e}"))?;
    let weights_path = PathBuf::from(
        parse_arg(&args, "--weights-u8").ok_or("missing required --weights-u8 <path>")?,
    );
    let scales_path = PathBuf::from(
        parse_arg(&args, "--scales-f32").ok_or("missing required --scales-f32 <path>")?,
    );
    let x_path =
        PathBuf::from(parse_arg(&args, "--x-f32").ok_or("missing required --x-f32 <path>")?);
    let out_path = parse_arg(&args, "--out-f32").map(PathBuf::from);
    let warmups: usize = parse_arg(&args, "--warmups")
        .unwrap_or_else(|| "20".into())
        .parse()
        .map_err(|e| format!("invalid --warmups: {e}"))?;
    let iters: usize = parse_arg(&args, "--iters")
        .unwrap_or_else(|| "200".into())
        .parse()
        .map_err(|e| format!("invalid --iters: {e}"))?;
    let repeats: usize = parse_arg(&args, "--repeats")
        .unwrap_or_else(|| "5".into())
        .parse()
        .map_err(|e| format!("invalid --repeats: {e}"))?;
    let bench = args.iter().any(|a| a == "--bench");
    let device_idx: Option<usize> = match parse_arg(&args, "--device") {
        Some(s) => Some(s.parse().map_err(|e| format!("invalid --device: {e}"))?),
        None => None,
    };

    let decl = provider_decl();
    decl.validate()?;

    let selector = match device_idx {
        Some(i) => DeviceSelector::Index(i),
        None => DeviceSelector::Auto,
    };
    let ctx = CudaContext::new(selector).map_err(|e| e.to_string())?;
    let mut runner = MatvecQ4::from_ptx_file(ctx.clone(), &ptx_path).map_err(|e| e.to_string())?;

    let packed =
        fs::read(&weights_path).map_err(|e| format!("read {}: {e}", weights_path.display()))?;
    let scales = read_f32_le(&scales_path, m * (k / Q4_GROUP_SIZE))?;
    let x = read_f32_le(&x_path, k)?;

    let d_weights = runner.upload_weights(&packed, &scales, m, k).map_err(|e| e.to_string())?;

    let (y, quant_us, quant_gb_s, noquant_us, noquant_gb_s) = if bench {
        let r_q = runner
            .benchmark(&d_weights, &x, warmups, iters, repeats, true)
            .map_err(|e| e.to_string())?;
        let r_nq = runner
            .benchmark(&d_weights, &x, warmups, iters, repeats, false)
            .map_err(|e| e.to_string())?;
        (
            r_q.y,
            Some(r_q.median_us),
            Some(r_q.effective_gb_s),
            Some(r_nq.median_us),
            Some(r_nq.effective_gb_s),
        )
    } else {
        let y = runner.run_on_weights(&d_weights, &x).map_err(|e| e.to_string())?;
        (y, None, None, None, None)
    };

    if let Some(ref p) = out_path {
        write_f32_le(p, &y)?;
    }

    let info = ctx.info();
    let opt_f64 = |v: Option<f64>| match v {
        Some(x) => format!("{x:.6}"),
        None => "null".into(),
    };
    let escaped_name = info.name.replace('\\', "\\\\").replace('"', "\\\"");
    println!(
        "{{\"provider\":\"{}\",\"version\":\"{}\",\"layout\":\"{}\",\"rows_per_warp\":{},\"device\":\"{}\",\"sm\":{},\"sm_count\":{},\"driver_version\":{},\"m\":{},\"k\":{},\"weight_bytes\":{},\"quant_median_us\":{},\"quant_gb_s\":{},\"noquant_median_us\":{},\"noquant_gb_s\":{}}}",
        decl.name,
        decl.version,
        WEIGHT_LAYOUT_ID,
        DP4A_ROWS_PER_WARP,
        escaped_name,
        info.sm_version(),
        info.sm_count,
        info.driver_version,
        m,
        k,
        d_weights.weight_bytes(),
        opt_f64(quant_us),
        opt_f64(quant_gb_s),
        opt_f64(noquant_us),
        opt_f64(noquant_gb_s),
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("lev-cuda matvec_q4 error: {e}");
        process::exit(1);
    }
}
