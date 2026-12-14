//! Dynamic `libcuda` Driver API loader and minimal FFI declarations.
//!
//! Loads `libcuda.so.1` (Linux), `libcuda.dylib` (macOS), or `nvcuda.dll`
//! (Windows) at run time using platform dynamic-linker primitives with no
//! third-party dependencies and no link-time CUDA SDK requirement.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::mem;
use std::ptr;

use crate::CudaError;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = usize;

pub enum CUctxSt {}
pub enum CUmodSt {}
pub enum CUfuncSt {}
pub enum CUstreamSt {}
pub enum CUeventSt {}

pub type CUcontext = *mut CUctxSt;
pub type CUmodule = *mut CUmodSt;
pub type CUfunction = *mut CUfuncSt;
pub type CUstream = *mut CUstreamSt;
pub type CUevent = *mut CUeventSt;

pub const CUDA_SUCCESS: CUresult = 0;

// CUdevice_attribute values from cuda.h
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

// CUjit_option values from cuda.h
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

// CUevent_flags
pub const CU_EVENT_DEFAULT: c_uint = 0x0;

// --- Platform dynamic library handle (zero third-party deps) ---

struct DynLib {
    handle: *mut c_void,
}

// OS dynamic library handles are thread-safe to retain and query.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    #[cfg(target_os = "macos")]
    const RTLD_FLAGS: c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL
    #[cfg(not(target_os = "macos"))]
    const RTLD_FLAGS: c_int = 0x2; // RTLD_NOW (RTLD_LOCAL == 0 on Linux)

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub unsafe fn open(name: &str) -> Result<*mut c_void, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid library name: {name}"))?;
        let handle = dlopen(cname.as_ptr(), RTLD_FLAGS);
        if handle.is_null() {
            let msg = last_error().unwrap_or_else(|| "unknown dlopen failure".into());
            Err(format!("{name}: {msg}"))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid symbol name: {name}"))?;
        let _ = dlerror(); // clear any stale error
        let ptr = dlsym(handle, cname.as_ptr());
        if ptr.is_null() {
            let msg = last_error().unwrap_or_else(|| "symbol not found".into());
            Err(format!("{name}: {msg}"))
        } else {
            Ok(ptr)
        }
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            let _ = dlclose(handle);
        }
    }

    unsafe fn last_error() -> Option<String> {
        let p = dlerror();
        if p.is_null() {
            None
        } else {
            Some(CStr::from_ptr(p).to_string_lossy().into_owned())
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::{c_char, c_int, c_void, CString};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_module: *mut c_void) -> c_int;
        fn GetLastError() -> u32;
    }

    pub unsafe fn open(name: &str) -> Result<*mut c_void, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid library name: {name}"))?;
        let handle = LoadLibraryA(cname.as_ptr());
        if handle.is_null() {
            Err(format!("{name}: LoadLibraryA failed (code {})", GetLastError()))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid symbol name: {name}"))?;
        let ptr = GetProcAddress(handle, cname.as_ptr());
        if ptr.is_null() {
            Err(format!("{name}: GetProcAddress failed (code {})", GetLastError()))
        } else {
            Ok(ptr)
        }
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            let _ = FreeLibrary(handle);
        }
    }
}

impl DynLib {
    fn open_first(candidates: &[String]) -> Result<(Self, String), CudaError> {
        let mut errors = Vec::with_capacity(candidates.len());
        for cand in candidates {
            match unsafe { sys::open(cand) } {
                Ok(handle) => return Ok((Self { handle }, cand.clone())),
                Err(e) => errors.push(e),
            }
        }
        Err(CudaError(format!(
            "failed to load CUDA driver library (tried {}): {}",
            candidates.join(", "),
            errors.join("; ")
        )))
    }

    unsafe fn sym<T>(&self, name: &str) -> Result<T, CudaError> {
        debug_assert_eq!(mem::size_of::<T>(), mem::size_of::<*mut c_void>());
        let ptr = sys::symbol(self.handle, name)
            .map_err(|e| CudaError(format!("missing CUDA driver symbol {e}")))?;
        Ok(mem::transmute_copy::<*mut c_void, T>(&ptr))
    }

    unsafe fn sym_fallback<T>(&self, primary: &str, fallback: &str) -> Result<T, CudaError> {
        self.sym(primary).or_else(|_| self.sym(fallback))
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        unsafe { sys::close(self.handle) };
        self.handle = ptr::null_mut();
    }
}

fn default_libcuda_candidates() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(custom) = std::env::var("LEV_CUDA_LIB") {
        if !custom.is_empty() {
            out.push(custom);
        }
    }
    #[cfg(target_os = "linux")]
    {
        out.push("libcuda.so.1".into());
        out.push("libcuda.so".into());
    }
    #[cfg(target_os = "macos")]
    {
        out.push("libcuda.dylib".into());
        out.push("/usr/local/cuda/lib/libcuda.dylib".into());
    }
    #[cfg(windows)]
    {
        out.push("nvcuda.dll".into());
    }
    out
}

/// Loaded `libcuda` driver function table.
pub struct CudaLib {
    _lib: DynLib,
    pub library_name: String,
    pub cu_init: unsafe extern "system" fn(c_uint) -> CUresult,
    pub cu_driver_get_version: unsafe extern "system" fn(*mut c_int) -> CUresult,
    pub cu_get_error_name: unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult,
    pub cu_get_error_string: unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult,
    pub cu_device_get_count: unsafe extern "system" fn(*mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_name: unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_device_total_mem: unsafe extern "system" fn(*mut usize, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_retain:
        unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cu_device_primary_ctx_release: unsafe extern "system" fn(CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "system" fn(CUcontext) -> CUresult,
    pub cu_ctx_synchronize: unsafe extern "system" fn() -> CUresult,
    pub cu_module_load_data: unsafe extern "system" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cu_module_load_data_ex: unsafe extern "system" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_module_unload: unsafe extern "system" fn(CUmodule) -> CUresult,
    pub cu_module_get_function:
        unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_mem_alloc: unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
    pub cu_memcpy_htod: unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cu_memcpy_dtoh: unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cu_launch_kernel: unsafe extern "system" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_event_create: unsafe extern "system" fn(*mut CUevent, c_uint) -> CUresult,
    pub cu_event_destroy: unsafe extern "system" fn(CUevent) -> CUresult,
    pub cu_event_record: unsafe extern "system" fn(CUevent, CUstream) -> CUresult,
    pub cu_event_synchronize: unsafe extern "system" fn(CUevent) -> CUresult,
    pub cu_event_elapsed_time: unsafe extern "system" fn(*mut f32, CUevent, CUevent) -> CUresult,
}

impl CudaLib {
    /// Dynamically opens `libcuda` and resolves all Driver API symbols used by
    /// `lev-cuda`.
    pub fn load() -> Result<Self, CudaError> {
        let candidates = default_libcuda_candidates();
        Self::load_from_candidates(&candidates)
    }

    pub fn load_from_candidates(candidates: &[String]) -> Result<Self, CudaError> {
        let (lib, library_name) = DynLib::open_first(candidates)?;
        unsafe {
            Ok(Self {
                cu_init: lib.sym("cuInit")?,
                cu_driver_get_version: lib.sym("cuDriverGetVersion")?,
                cu_get_error_name: lib.sym("cuGetErrorName")?,
                cu_get_error_string: lib.sym("cuGetErrorString")?,
                cu_device_get_count: lib.sym("cuDeviceGetCount")?,
                cu_device_get: lib.sym("cuDeviceGet")?,
                cu_device_get_name: lib.sym("cuDeviceGetName")?,
                cu_device_get_attribute: lib.sym("cuDeviceGetAttribute")?,
                cu_device_total_mem: lib.sym("cuDeviceTotalMem_v2")?,
                cu_device_primary_ctx_retain: lib.sym("cuDevicePrimaryCtxRetain")?,
                cu_device_primary_ctx_release: lib.sym_fallback(
                    "cuDevicePrimaryCtxRelease_v2",
                    "cuDevicePrimaryCtxRelease",
                )?,
                cu_ctx_set_current: lib.sym("cuCtxSetCurrent")?,
                cu_ctx_synchronize: lib.sym("cuCtxSynchronize")?,
                cu_module_load_data: lib.sym("cuModuleLoadData")?,
                cu_module_load_data_ex: lib.sym("cuModuleLoadDataEx")?,
                cu_module_unload: lib.sym("cuModuleUnload")?,
                cu_module_get_function: lib.sym("cuModuleGetFunction")?,
                cu_mem_alloc: lib.sym("cuMemAlloc_v2")?,
                cu_mem_free: lib.sym("cuMemFree_v2")?,
                cu_memcpy_htod: lib.sym("cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: lib.sym("cuMemcpyDtoH_v2")?,
                cu_launch_kernel: lib.sym("cuLaunchKernel")?,
                cu_event_create: lib.sym("cuEventCreate")?,
                cu_event_destroy: lib.sym_fallback("cuEventDestroy_v2", "cuEventDestroy")?,
                cu_event_record: lib.sym("cuEventRecord")?,
                cu_event_synchronize: lib.sym("cuEventSynchronize")?,
                cu_event_elapsed_time: lib.sym("cuEventElapsedTime")?,
                _lib: lib,
                library_name,
            })
        }
    }

    pub fn check(&self, op: &str, code: CUresult) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let name = self.error_name(code);
        let desc = self.error_string(code);
        Err(CudaError(format!("{op} failed: {name} ({code}): {desc}")))
    }

    fn error_name(&self, code: CUresult) -> String {
        let mut p: *const c_char = ptr::null();
        let r = unsafe { (self.cu_get_error_name)(code, &mut p) };
        if r == CUDA_SUCCESS && !p.is_null() {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        } else {
            "CUDA_ERROR_UNKNOWN".into()
        }
    }

    fn error_string(&self, code: CUresult) -> String {
        let mut p: *const c_char = ptr::null();
        let r = unsafe { (self.cu_get_error_string)(code, &mut p) };
        if r == CUDA_SUCCESS && !p.is_null() {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        } else {
            "unknown CUDA driver error".into()
        }
    }
}

/// Ensures PTX text passed to `cuModuleLoadData*` is strictly NUL-terminated
/// without interior NUL bytes.
pub(crate) fn nul_terminate_ptx(ptx: &[u8]) -> Result<CString, CudaError> {
    if ptx.is_empty() {
        return Err(CudaError("PTX image is empty".into()));
    }
    let trimmed = match ptx.last() {
        Some(0) => &ptx[..ptx.len() - 1],
        _ => ptx,
    };
    if trimmed.is_empty() {
        return Err(CudaError("PTX image contains only a NUL byte".into()));
    }
    CString::new(trimmed).map_err(|e| {
        CudaError(format!("PTX image contains interior NUL byte at offset {}", e.nul_position()))
    })
}
