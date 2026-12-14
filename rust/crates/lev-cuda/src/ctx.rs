//! Safe wrappers around CUDA Driver API contexts, device memory, PTX modules,
//! and timing events.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::mem;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use crate::ffi::{
    nul_terminate_ptx, CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream,
    CudaLib, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_EVENT_DEFAULT, CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
};
use crate::CudaError;

const MAX_JIT_LOG_BYTES: usize = 64 * 1024;

/// Policy for picking a CUDA device, matching `lev-vulkan`'s selector shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceSelector {
    /// Pick device 0 (or the highest compute capability / SM count device if multiple).
    Auto,
    Index(usize),
    NameContains(String),
}

/// Measured CUDA device capabilities queried from `libcuda`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub driver_version: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub sm_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_shared_mem_per_block: i32,
    pub total_mem_bytes: usize,
    pub memory_clock_khz: i32,
    pub memory_bus_width_bits: i32,
}

impl DeviceInfo {
    /// Packed SM number, e.g. `75` for compute capability 7.5 (Turing / T4).
    pub fn sm_version(&self) -> i32 {
        self.compute_major * 10 + self.compute_minor
    }

    /// `__dp4a` requires compute capability `sm_61` or newer.
    pub fn supports_dp4a(&self) -> bool {
        self.sm_version() >= 61
    }

    /// Theoretical DRAM bandwidth in GB/s (`2 * mem_clock * bus_width / 8`).
    pub fn peak_bandwidth_gb_s(&self) -> f64 {
        let hz = (self.memory_clock_khz.max(0) as f64) * 1_000.0;
        let bytes_per_transfer = (self.memory_bus_width_bits.max(0) as f64) / 8.0;
        2.0 * hz * bytes_per_transfer / 1e9
    }

    /// `nvcc -arch=...` target string suitable for this GPU.
    pub fn nvcc_arch(&self) -> Result<String, CudaError> {
        select_nvcc_arch(self.compute_major, self.compute_minor)
    }
}

/// Maps compute capability `(major, minor)` to an `nvcc -arch=sm_XY` target,
/// rejecting GPUs older than `sm_61` (required by `__dp4a`).
pub fn select_nvcc_arch(major: i32, minor: i32) -> Result<String, CudaError> {
    if major < 0 || minor < 0 || minor >= 10 {
        return Err(CudaError(format!("invalid CUDA compute capability {major}.{minor}")));
    }
    let sm = major * 10 + minor;
    if sm < 61 {
        return Err(CudaError(format!(
            "CUDA compute capability sm_{sm} is below sm_61 required for __dp4a"
        )));
    }
    Ok(format!("sm_{sm}"))
}

fn query_device_info(
    lib: &CudaLib,
    index: usize,
    dev: CUdevice,
    driver_version: i32,
) -> Result<DeviceInfo, CudaError> {
    let mut name_buf = [0u8; 256];
    lib.check(
        "cuDeviceGetName",
        unsafe {
            (lib.cu_device_get_name)(
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
                dev,
            )
        },
    )?;
    let nul_pos = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
    let name = String::from_utf8_lossy(&name_buf[..nul_pos]).into_owned();

    let attr = |a: c_int, label: &str| -> Result<i32, CudaError> {
        let mut val: c_int = 0;
        lib.check(label, unsafe { (lib.cu_device_get_attribute)(&mut val, a, dev) })?;
        Ok(val)
    };

    let mut total_mem_bytes: usize = 0;
    lib.check("cuDeviceTotalMem_v2", unsafe {
        (lib.cu_device_total_mem)(&mut total_mem_bytes, dev)
    })?;

    Ok(DeviceInfo {
        index,
        name,
        driver_version,
        compute_major: attr(
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
        )?,
        compute_minor: attr(
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
        )?,
        sm_count: attr(
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
        )?,
        warp_size: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE, "cuDeviceGetAttribute(WARP_SIZE)")?,
        max_threads_per_block: attr(
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            "cuDeviceGetAttribute(MAX_THREADS_PER_BLOCK)",
        )?,
        max_shared_mem_per_block: attr(
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK)",
        )?,
        total_mem_bytes,
        memory_clock_khz: attr(
            CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
            "cuDeviceGetAttribute(MEMORY_CLOCK_RATE)",
        )?,
        memory_bus_width_bits: attr(
            CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
            "cuDeviceGetAttribute(GLOBAL_MEMORY_BUS_WIDTH)",
        )?,
    })
}

/// Retained primary CUDA context on a selected device.
pub struct CudaContext {
    pub(crate) lib: Arc<CudaLib>,
    device: CUdevice,
    ctx: CUcontext,
    info: DeviceInfo,
}

// Driver contexts can be moved across threads; every method re-binds via
// `cuCtxSetCurrent` before calling into the driver.
unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    /// Enumerates all visible CUDA devices without creating a context.
    pub fn enumerate_devices() -> Result<Vec<DeviceInfo>, CudaError> {
        let lib = CudaLib::load()?;
        lib.check("cuInit", unsafe { (lib.cu_init)(0) })?;
        let mut driver_version: c_int = 0;
        lib.check("cuDriverGetVersion", unsafe {
            (lib.cu_driver_get_version)(&mut driver_version)
        })?;
        let mut count: c_int = 0;
        lib.check("cuDeviceGetCount", unsafe { (lib.cu_device_get_count)(&mut count) })?;
        let mut infos = Vec::with_capacity(count.max(0) as usize);
        for i in 0..count.max(0) {
            let mut dev: CUdevice = 0;
            lib.check("cuDeviceGet", unsafe { (lib.cu_device_get)(&mut dev, i) })?;
            infos.push(query_device_info(&lib, i as usize, dev, driver_version)?);
        }
        Ok(infos)
    }

    /// Initializes the CUDA driver, selects a device, and retains its primary context.
    pub fn new(selector: DeviceSelector) -> Result<Arc<Self>, CudaError> {
        let lib = Arc::new(CudaLib::load()?);
        lib.check("cuInit", unsafe { (lib.cu_init)(0) })?;

        let mut driver_version: c_int = 0;
        lib.check("cuDriverGetVersion", unsafe {
            (lib.cu_driver_get_version)(&mut driver_version)
        })?;

        let mut count: c_int = 0;
        lib.check("cuDeviceGetCount", unsafe { (lib.cu_device_get_count)(&mut count) })?;
        if count <= 0 {
            return Err(CudaError("no CUDA devices found".into()));
        }

        let mut devs = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut dev: CUdevice = 0;
            lib.check("cuDeviceGet", unsafe { (lib.cu_device_get)(&mut dev, i) })?;
            let info = query_device_info(&lib, i as usize, dev, driver_version)?;
            devs.push((dev, info));
        }

        let chosen = match &selector {
            DeviceSelector::Auto => devs
                .iter()
                .max_by_key(|(_, info)| (info.supports_dp4a(), info.sm_version(), info.sm_count))
                .cloned(),
            DeviceSelector::Index(idx) => devs.get(*idx).cloned(),
            DeviceSelector::NameContains(needle) => {
                let low = needle.to_ascii_lowercase();
                devs.iter()
                    .find(|(_, info)| info.name.to_ascii_lowercase().contains(&low))
                    .cloned()
            }
        }
        .ok_or_else(|| CudaError(format!("no CUDA device matched selector {selector:?}")))?;

        let (device, info) = chosen;
        let mut ctx: CUcontext = ptr::null_mut();
        lib.check("cuDevicePrimaryCtxRetain", unsafe {
            (lib.cu_device_primary_ctx_retain)(&mut ctx, device)
        })?;
        if let Err(e) = lib.check("cuCtxSetCurrent", unsafe { (lib.cu_ctx_set_current)(ctx) }) {
            let _ = unsafe { (lib.cu_device_primary_ctx_release)(device) };
            return Err(e);
        }

        Ok(Arc::new(Self { lib, device, ctx, info }))
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn library_name(&self) -> &str {
        &self.lib.library_name
    }

    /// Binds this device's primary context as current on the calling thread.
    pub fn make_current(&self) -> Result<(), CudaError> {
        self.lib.check("cuCtxSetCurrent", unsafe { (self.lib.cu_ctx_set_current)(self.ctx) })
    }

    /// Blocks until all work submitted to this context has completed.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.make_current()?;
        self.lib.check("cuCtxSynchronize", unsafe { (self.lib.cu_ctx_synchronize)() })
    }

    /// Allocates `len_bytes` of device memory.
    pub fn alloc(self: &Arc<Self>, len_bytes: usize) -> Result<DeviceBuf, CudaError> {
        DeviceBuf::alloc(Arc::clone(self), len_bytes)
    }

    /// Loads a PTX image via `cuModuleLoadDataEx`, capturing JIT info/error logs.
    pub fn load_ptx(self: &Arc<Self>, ptx: &[u8]) -> Result<CudaModule, CudaError> {
        CudaModule::from_ptx(Arc::clone(self), ptx)
    }

    /// Reads and loads a PTX file from disk.
    pub fn load_ptx_file(
        self: &Arc<Self>,
        path: impl AsRef<Path>,
    ) -> Result<CudaModule, CudaError> {
        let bytes = fs::read(path.as_ref())?;
        self.load_ptx(&bytes)
    }

    /// Creates a timing-capable CUDA event.
    pub fn create_event(self: &Arc<Self>) -> Result<CudaEvent, CudaError> {
        CudaEvent::new(Arc::clone(self))
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        let _ = unsafe { (self.lib.cu_device_primary_ctx_release)(self.device) };
    }
}

/// RAII handle to a loaded CUDA PTX module.
pub struct CudaModule {
    ctx: Arc<CudaContext>,
    module: CUmodule,
    info_log: String,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    /// Loads NUL-terminated PTX source using `cuModuleLoadDataEx` and surfaces
    /// any JIT compiler error log on failure.
    pub fn from_ptx(ctx: Arc<CudaContext>, ptx: &[u8]) -> Result<Self, CudaError> {
        let c_ptx = nul_terminate_ptx(ptx)?;
        ctx.make_current()?;

        let mut info_buf = vec![0u8; MAX_JIT_LOG_BYTES];
        let mut err_buf = vec![0u8; MAX_JIT_LOG_BYTES];

        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut values: [*mut c_void; 4] = [
            info_buf.as_mut_ptr().cast(),
            info_buf.len() as *mut c_void,
            err_buf.as_mut_ptr().cast(),
            err_buf.len() as *mut c_void,
        ];

        let mut module: CUmodule = ptr::null_mut();
        let rc = unsafe {
            (ctx.lib.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr().cast(),
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };

        if rc != crate::ffi::CUDA_SUCCESS {
            let err_log = extract_c_log(&err_buf);
            let base = ctx.lib.check("cuModuleLoadDataEx", rc).unwrap_err();
            return if err_log.is_empty() {
                Err(base)
            } else {
                Err(CudaError(format!("{base}\nJIT error log:\n{err_log}")))
            };
        }

        let info_log = extract_c_log(&info_buf);
        Ok(Self { ctx, module, info_log })
    }

    pub fn info_log(&self) -> &str {
        &self.info_log
    }

    /// Resolves a `.visible .entry` kernel function from this module.
    pub fn function(&self, name: &str) -> Result<CUfunction, CudaError> {
        self.ctx.make_current()?;
        let cname = CString::new(name)
            .map_err(|_| CudaError(format!("invalid CUDA kernel name: {name}")))?;
        let mut func: CUfunction = ptr::null_mut();
        self.ctx.lib.check(&format!("cuModuleGetFunction({name})"), unsafe {
            (self.ctx.lib.cu_module_get_function)(&mut func, self.module, cname.as_ptr())
        })?;
        Ok(func)
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.lib.cu_module_unload)(self.module) };
            self.module = ptr::null_mut();
        }
    }
}

fn extract_c_log(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_owned()
}

/// RAII device memory buffer allocated via `cuMemAlloc_v2`.
pub struct DeviceBuf {
    ctx: Arc<CudaContext>,
    ptr: CUdeviceptr,
    len_bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(ctx: Arc<CudaContext>, len_bytes: usize) -> Result<Self, CudaError> {
        if len_bytes == 0 {
            return Ok(Self { ctx, ptr: 0, len_bytes: 0 });
        }
        ctx.make_current()?;
        let mut ptr: CUdeviceptr = 0;
        ctx.lib.check("cuMemAlloc_v2", unsafe { (ctx.lib.cu_mem_alloc)(&mut ptr, len_bytes) })?;
        Ok(Self { ctx, ptr, len_bytes })
    }

    pub fn as_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    pub fn upload_bytes(&self, src: &[u8]) -> Result<(), CudaError> {
        if src.len() != self.len_bytes {
            return Err(CudaError(format!(
                "upload_bytes length mismatch: src {} bytes != device buffer {} bytes",
                src.len(),
                self.len_bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.lib.check("cuMemcpyHtoD_v2", unsafe {
            (self.ctx.lib.cu_memcpy_htod)(self.ptr, src.as_ptr().cast(), src.len())
        })
    }

    pub fn download_bytes(&self, dst: &mut [u8]) -> Result<(), CudaError> {
        if dst.len() != self.len_bytes {
            return Err(CudaError(format!(
                "download_bytes length mismatch: dst {} bytes != device buffer {} bytes",
                dst.len(),
                self.len_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.lib.check("cuMemcpyDtoH_v2", unsafe {
            (self.ctx.lib.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), self.ptr, dst.len())
        })
    }

    pub fn upload_f32(&self, src: &[f32]) -> Result<(), CudaError> {
        let byte_len = src
            .len()
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| CudaError("f32 upload byte length overflow".into()))?;
        if byte_len != self.len_bytes {
            return Err(CudaError(format!(
                "upload_f32 length mismatch: {} bytes != device buffer {} bytes",
                byte_len, self.len_bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.lib.check("cuMemcpyHtoD_v2", unsafe {
            (self.ctx.lib.cu_memcpy_htod)(self.ptr, src.as_ptr().cast(), byte_len)
        })
    }

    pub fn download_f32(&self, dst: &mut [f32]) -> Result<(), CudaError> {
        let byte_len = dst
            .len()
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| CudaError("f32 download byte length overflow".into()))?;
        if byte_len != self.len_bytes {
            return Err(CudaError(format!(
                "download_f32 length mismatch: {} bytes != device buffer {} bytes",
                byte_len, self.len_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        self.ctx.lib.check("cuMemcpyDtoH_v2", unsafe {
            (self.ctx.lib.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), self.ptr, byte_len)
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.lib.cu_mem_free)(self.ptr) };
            self.ptr = 0;
        }
    }
}

/// RAII CUDA event for GPU-side kernel timing.
pub struct CudaEvent {
    ctx: Arc<CudaContext>,
    event: CUevent,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self, CudaError> {
        ctx.make_current()?;
        let mut event: CUevent = ptr::null_mut();
        ctx.lib.check("cuEventCreate", unsafe {
            (ctx.lib.cu_event_create)(&mut event, CU_EVENT_DEFAULT)
        })?;
        Ok(Self { ctx, event })
    }

    pub fn record(&self, stream: CUstream) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        self.ctx.lib.check("cuEventRecord", unsafe {
            (self.ctx.lib.cu_event_record)(self.event, stream)
        })
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        self.ctx.lib.check("cuEventSynchronize", unsafe {
            (self.ctx.lib.cu_event_synchronize)(self.event)
        })
    }

    pub fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f32, CudaError> {
        start.ctx.make_current()?;
        let mut ms: f32 = 0.0;
        start.ctx.lib.check("cuEventElapsedTime", unsafe {
            (start.ctx.lib.cu_event_elapsed_time)(&mut ms, start.event, end.event)
        })?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.event.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.lib.cu_event_destroy)(self.event) };
            self.event = ptr::null_mut();
        }
    }
}
