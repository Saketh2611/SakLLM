use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=../cpp_core/include/llm_c_api.h");
    println!("cargo:rerun-if-changed=../cpp_core/src/llm_c_api.cpp");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_dir = manifest_dir.parent().unwrap();
    let cuda_debug_dir = workspace_dir.join("build-cuda-vs/Debug");
    println!("cargo:rustc-link-search=native={}", cuda_debug_dir.display());
    println!("cargo:rustc-link-search=native={}", workspace_dir.join("build").display());
    println!("cargo:rustc-link-search=native={}", workspace_dir.join("build/Debug").display());
    println!("cargo:rustc-link-search=native={}", workspace_dir.join("build/Release").display());
    println!("cargo:rustc-link-lib=dylib=llm_core");

    println!(
        "cargo:rustc-env=LLM_CORE_INCLUDE_DIR={}",
        workspace_dir.join("cpp_core/include").display()
    );

    let cuda_dll = cuda_debug_dir.join("llm_core.dll");
    let cpu_dll = workspace_dir.join("build/Debug/llm_core.dll");
    println!("cargo:rerun-if-changed={}", cuda_dll.display());
    println!("cargo:rerun-if-changed={}", cpu_dll.display());
    let dll = if cuda_dll.exists() { cuda_dll } else { cpu_dll };
    if dll.exists() {
        let target_dir = manifest_dir.join("target/debug");
        std::fs::create_dir_all(&target_dir)
            .expect("failed to create Rust debug output directory");
        std::fs::copy(&dll, target_dir.join("llm_core.dll"))
            .unwrap_or_else(|error| panic!("failed to copy {}: {error}", dll.display()));
    }
}
