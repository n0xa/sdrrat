fn main() {
    #[cfg(target_os = "openbsd")]
    {
        println!("cargo:rustc-link-lib=sndio");
        println!("cargo:rustc-link-lib=rtlsdr");
    }
}
