use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=asm/neon_kernels.s");
    println!("cargo:rustc-check-cfg=cfg(has_neon_asm)");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch != "aarch64" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("neon_kernels.o");
    let lib_path = out_dir.join("libineqrif_neon.a");

    let cc = env::var("CC").unwrap_or_else(|_| "clang".to_string());
    let status = Command::new(&cc)
        .args(["-c", "-O3", "asm/neon_kernels.s", "-o"])
        .arg(&obj_path)
        .status();

    let ok = match status {
        Ok(s) if s.success() => true,
        _ => false,
    };

    if !ok {
        return;
    }

    let ar_status = Command::new("ar")
        .args(["crus"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status();

    if let Ok(s) = ar_status
        && s.success()
    {
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=ineqrif_neon");
        println!("cargo:rustc-cfg=has_neon_asm");
    }
}
