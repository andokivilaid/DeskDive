fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let file = "src/desktop/macos/screenshot.m";
        let vpio = "src/audio/macos_vpio.c";
        println!("cargo:rerun-if-changed={file}");
        println!("cargo:rerun-if-changed={vpio}");
        // cc otherwise targets the SDK version and Clang can fold away
        // @available(macOS 14, *), bypassing Quartz on older systems.
        const TARGET: &str = "MACOSX_DEPLOYMENT_TARGET";
        println!("cargo:rerun-if-env-changed={TARGET}");
        let mut build = cc::Build::new();
        if std::env::var_os(TARGET).is_none() {
            build.env(TARGET, "11.0");
        }
        build.flag("-fobjc-arc").flag("-fblocks");
        // Cargo runs the same build script for tests and normal builds. Only
        // the Rust unit tests link this second copy of the bridge.
        let fixture = "tests/fixtures/screencapturekit.m";
        println!("cargo:rerun-if-changed={fixture}");
        build
            .clone()
            .file(fixture)
            .cargo_metadata(false)
            .compile("deskdive_capture_fixture");
        build.file(file).compile("deskdive_capture");
        let mut vpio_build = cc::Build::new();
        if std::env::var_os(TARGET).is_none() {
            vpio_build.env(TARGET, "11.0");
        }
        vpio_build.file(vpio).compile("deskdive_vpio");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=AudioToolbox");
        println!("cargo:rustc-link-lib=framework=CoreAudio");
        println!("cargo:rustc-link-arg=-fapple-link-rtlib");
        println!("cargo:rustc-link-arg=-Wl,-weak_framework,ScreenCaptureKit");
    }
}
