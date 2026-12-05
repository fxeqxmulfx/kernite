//! Whether the build asks that ThreadSanitizer be told what orders the threads, by `KERNITE_SANITIZE=thread`.

fn main() {
    println!("cargo::rerun-if-env-changed=KERNITE_SANITIZE");
    println!("cargo::rustc-check-cfg=cfg(thread_sanitized)");
    if std::env::var_os("KERNITE_SANITIZE").is_some_and(|value| value == "thread") {
        println!("cargo::rustc-cfg=thread_sanitized");
    }
}
