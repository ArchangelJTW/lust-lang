#![cfg(feature = "std")]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use tempfile::tempdir;

fn lust_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_lust"))
}

#[test]
fn test_rust_aot_all_import_forms_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let sub_dir = dir.path().join("sub");
    fs::create_dir_all(&sub_dir).expect("create sub dir");

    fs::write(
        dir.path().join("helper.lust"),
        r#"
pub function add(a: int, b: int): int
    return a + b
end

pub function sub(a: int, b: int): int
    return a - b
end

pub function mul(a: int, b: int): int
    return a * b
end
"#,
    )
    .expect("write helper.lust");

    fs::write(
        dir.path().join("geom.lust"),
        r#"
pub struct Point
    x: int,
    y: int,
end

pub function manhattan(p: Point): int
    return p.x + p.y
end
"#,
    )
    .expect("write geom.lust");

    fs::write(
        sub_dir.join("math.lust"),
        r#"
pub function square(n: int): int
    return n * n
end
"#,
    )
    .expect("write sub/math.lust");

    let entry = dir.path().join("main.lust");
    fs::write(
        &entry,
        r#"
use helper
use helper as h
use helper.mul
use helper.mul as times
use helper.{sub as minus}
use geom.*
use sub.math as sm

function main()
    local a = helper.add(10, 5)
    local b = h.add(20, 22)
    local c = mul(3, 4)
    local d = times(6, 7)
    local e = minus(30, 12)
    local p = Point { x = 4, y = 9 }
    local f = manhattan(p)
    local g = sm.square(9)
    println(a)
    println(b)
    println(c)
    println(d)
    println(e)
    println(f)
    println(g)
end
"#,
    )
    .expect("write main.lust");

    let out_bin = dir.path().join("imports_app");
    let build = Command::new(lust_bin())
        .args([
            "build",
            entry.to_str().unwrap(),
            "--backend",
            "rust",
            "-o",
            out_bin.to_str().unwrap(),
        ])
        .output()
        .expect("run lust build");

    assert!(
        build.status.success(),
        "lust build --backend rust failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&out_bin).output().expect("run compiled binary");
    assert!(
        run.status.success(),
        "compiled binary failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["15", "42", "12", "42", "18", "13", "81"]);
}

#[test]
fn test_rust_aot_binary_extension_c_abi_end_to_end() {
    let dir = tempdir().expect("tempdir");

    // 1. Compile a real binary Rust cdylib extension exporting `lust_ext_manifest_v1`.
    let ext_rs = dir.path().join("demo_ext.rs");
    fs::write(
        &ext_rs,
        r#"
use core::ffi::{c_char, c_void, CStr};

#[repr(C)]
#[derive(Clone, Copy)]
pub enum LustExtValTag {
    Nil = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    String = 4,
    Handle = 5,
    ValueHandle = 6,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union LustExtValPayload {
    pub bool_val: bool,
    pub int_val: i64,
    pub float_val: f64,
    pub str_val: *const c_char,
    pub handle_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LustExtVal {
    pub tag: LustExtValTag,
    pub payload: LustExtValPayload,
}

pub type LustExtCleanFn = unsafe extern "C" fn(*mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LustExtHostV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub vm_or_runtime_ptr: *mut c_void,
    pub charge_gas: unsafe extern "C" fn(*mut c_void, u64) -> i32,
    pub check_interrupt: unsafe extern "C" fn(*mut c_void, *mut u32) -> i32,
    pub try_reserve_memory: unsafe extern "C" fn(*mut c_void, usize, *mut u64) -> i32,
    pub commit_memory: unsafe extern "C" fn(*mut c_void, u64, usize) -> i32,
    pub rollback_memory: unsafe extern "C" fn(*mut c_void, u64) -> i32,
    pub acquire_resource: unsafe extern "C" fn(*mut c_void, u64, *mut c_void, LustExtCleanFn, *mut u64) -> i32,
    pub release_resource: unsafe extern "C" fn(*mut c_void, u64) -> i32,
    pub host_alloc_value_bytes: unsafe extern "C" fn(*mut c_void, usize, *mut *mut u8) -> i32,
    pub host_free_value_bytes: unsafe extern "C" fn(*mut c_void, *mut u8, usize),
}

pub type LustExtNativeFn = unsafe extern "C" fn(
    host: *const LustExtHostV1,
    args: *const LustExtVal,
    args_len: usize,
    out_val: *mut LustExtVal,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LustExtExportMeta {
    pub name: *const c_char,
    pub params: *const *const c_char,
    pub params_len: usize,
    pub return_type: *const c_char,
    pub doc: *const c_char,
    pub purity: u8,
    pub required_capability: *const c_char,
    pub deterministic: bool,
    pub fn_ptr: Option<LustExtNativeFn>,
}
unsafe impl Sync for LustExtExportMeta {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LustExtManifestV1 {
    pub abi_version: u32,
    pub module_name: *const c_char,
    pub exports: *const LustExtExportMeta,
    pub exports_len: usize,
}
unsafe impl Sync for LustExtManifestV1 {}

unsafe extern "C" fn ext_add(
    _host: *const LustExtHostV1,
    args: *const LustExtVal,
    args_len: usize,
    out_val: *mut LustExtVal,
) -> i32 {
    if args_len != 2 || args.is_null() || out_val.is_null() {
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(args, args_len) };
    let a = unsafe { slice[0].payload.int_val };
    let b = unsafe { slice[1].payload.int_val };
    unsafe {
        *out_val = LustExtVal {
            tag: LustExtValTag::Int,
            payload: LustExtValPayload { int_val: a + b },
        };
    }
    0
}

unsafe extern "C" fn ext_scale(
    _host: *const LustExtHostV1,
    args: *const LustExtVal,
    args_len: usize,
    out_val: *mut LustExtVal,
) -> i32 {
    if args_len != 2 || args.is_null() || out_val.is_null() {
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(args, args_len) };
    let a = unsafe { slice[0].payload.float_val };
    let b = unsafe { slice[1].payload.float_val };
    unsafe {
        *out_val = LustExtVal {
            tag: LustExtValTag::Float,
            payload: LustExtValPayload { float_val: a * b },
        };
    }
    0
}

unsafe extern "C" fn ext_is_even(
    _host: *const LustExtHostV1,
    args: *const LustExtVal,
    args_len: usize,
    out_val: *mut LustExtVal,
) -> i32 {
    if args_len != 1 || args.is_null() || out_val.is_null() {
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(args, args_len) };
    let v = unsafe { slice[0].payload.int_val };
    unsafe {
        *out_val = LustExtVal {
            tag: LustExtValTag::Bool,
            payload: LustExtValPayload { bool_val: v % 2 == 0 },
        };
    }
    0
}

unsafe extern "C" fn ext_greet(
    host: *const LustExtHostV1,
    args: *const LustExtVal,
    args_len: usize,
    out_val: *mut LustExtVal,
) -> i32 {
    if args_len != 1 || args.is_null() || out_val.is_null() || host.is_null() {
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(args, args_len) };
    let s_ptr = unsafe { slice[0].payload.str_val };
    let name = if s_ptr.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(s_ptr) }.to_str().unwrap_or("")
    };
    let msg = format!("Hello, {name}!\0");
    let host_ref = unsafe { &*host };
    let mut buf: *mut u8 = core::ptr::null_mut();
    let st = unsafe { (host_ref.host_alloc_value_bytes)(host_ref.vm_or_runtime_ptr, msg.len(), &mut buf) };
    if st != 0 || buf.is_null() {
        return 3;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(msg.as_ptr(), buf, msg.len());
        *out_val = LustExtVal {
            tag: LustExtValTag::String,
            payload: LustExtValPayload { str_val: buf as *const c_char },
        };
    }
    0
}

struct SyncParams(&'static [*const c_char]);
unsafe impl Sync for SyncParams {}

static PARAMS_INT_INT: SyncParams = SyncParams(&[b"int\0".as_ptr() as *const c_char, b"int\0".as_ptr() as *const c_char]);
static PARAMS_FLOAT_FLOAT: SyncParams = SyncParams(&[b"float\0".as_ptr() as *const c_char, b"float\0".as_ptr() as *const c_char]);
static PARAMS_INT: SyncParams = SyncParams(&[b"int\0".as_ptr() as *const c_char]);
static PARAMS_STR: SyncParams = SyncParams(&[b"string\0".as_ptr() as *const c_char]);

static EXPORTS: [LustExtExportMeta; 4] = [
    LustExtExportMeta {
        name: b"add\0".as_ptr() as *const c_char,
        params: PARAMS_INT_INT.0.as_ptr(),
        params_len: 2,
        return_type: b"int\0".as_ptr() as *const c_char,
        doc: b"add two ints\0".as_ptr() as *const c_char,
        purity: 0,
        required_capability: core::ptr::null(),
        deterministic: true,
        fn_ptr: Some(ext_add),
    },
    LustExtExportMeta {
        name: b"scale\0".as_ptr() as *const c_char,
        params: PARAMS_FLOAT_FLOAT.0.as_ptr(),
        params_len: 2,
        return_type: b"float\0".as_ptr() as *const c_char,
        doc: b"multiply two floats\0".as_ptr() as *const c_char,
        purity: 0,
        required_capability: core::ptr::null(),
        deterministic: true,
        fn_ptr: Some(ext_scale),
    },
    LustExtExportMeta {
        name: b"is_even\0".as_ptr() as *const c_char,
        params: PARAMS_INT.0.as_ptr(),
        params_len: 1,
        return_type: b"bool\0".as_ptr() as *const c_char,
        doc: b"check even\0".as_ptr() as *const c_char,
        purity: 0,
        required_capability: core::ptr::null(),
        deterministic: true,
        fn_ptr: Some(ext_is_even),
    },
    LustExtExportMeta {
        name: b"greet\0".as_ptr() as *const c_char,
        params: PARAMS_STR.0.as_ptr(),
        params_len: 1,
        return_type: b"string\0".as_ptr() as *const c_char,
        doc: b"greet user\0".as_ptr() as *const c_char,
        purity: 0,
        required_capability: core::ptr::null(),
        deterministic: true,
        fn_ptr: Some(ext_greet),
    },
];

static MANIFEST: LustExtManifestV1 = LustExtManifestV1 {
    abi_version: 1,
    module_name: b"demo_ext\0".as_ptr() as *const c_char,
    exports: EXPORTS.as_ptr(),
    exports_len: EXPORTS.len(),
};

#[unsafe(no_mangle)]
pub extern "C" fn lust_ext_manifest_v1() -> *const LustExtManifestV1 {
    &MANIFEST
}
"#,
    )
    .expect("write demo_ext.rs");

    let ext_lib_name = if cfg!(target_os = "macos") {
        "libdemo_ext.dylib"
    } else if cfg!(target_os = "windows") {
        "demo_ext.dll"
    } else {
        "libdemo_ext.so"
    };
    let ext_lib_path = dir.path().join(ext_lib_name);

    let rustc = Command::new("rustc")
        .args([
            "--edition=2024",
            "--crate-type=cdylib",
            ext_rs.to_str().unwrap(),
            "-o",
            ext_lib_path.to_str().unwrap(),
        ])
        .output()
        .expect("compile demo_ext cdylib");
    assert!(
        rustc.status.success(),
        "rustc cdylib failed:\n{}",
        String::from_utf8_lossy(&rustc.stderr)
    );

    // 2. Write a Lust program using multiple import forms for `demo_ext`.
    let entry = dir.path().join("app.lust");
    fs::write(
        &entry,
        r#"
use demo_ext
use demo_ext as ext
use demo_ext.add
use demo_ext.{greet as say_hi}

function main()
    println(demo_ext.add(10, 32))
    println(ext.scale(2.5, 4.0))
    println(add(100, 23))
    println(ext.is_even(42))
    println(say_hi("Lust AOT"))
end
"#,
    )
    .expect("write app.lust");

    // 3. Build natively with `lust build --backend rust --link <cdylib>`.
    let out_bin = dir.path().join("ext_app");
    let build = Command::new(lust_bin())
        .args([
            "build",
            entry.to_str().unwrap(),
            "--backend",
            "rust",
            "--link",
            ext_lib_path.to_str().unwrap(),
            "-o",
            out_bin.to_str().unwrap(),
        ])
        .output()
        .expect("run lust build with binary extension");

    assert!(
        build.status.success(),
        "lust build --backend rust --link failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    // 4. Run the native compiled binary and verify output!
    let run = Command::new(&out_bin).output().expect("run ext_app");
    assert!(
        run.status.success(),
        "ext_app failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["42", "10", "123", "true", "Hello, Lust AOT!"]);
}
