//! Integration test that links the desktop library outside the Tauri runtime.
//!
//! It also gives the package an explicit test target, which Cargo requires
//! before it accepts the `rustc-link-arg-tests` instruction that embeds the
//! Common-Controls v6 manifest into test binaries (see build.rs).

#[test]
fn data_dir_honors_explicit_override() {
    let dir = std::env::temp_dir().join(format!("llm-maker-data-dir-{}", std::process::id()));
    std::env::set_var("LLMMAKER_DATA_DIR", &dir);

    assert_eq!(llm_maker_lib::data_dir(), dir);
    assert!(dir.is_dir(), "data_dir() should create the configured directory");

    std::fs::remove_dir_all(&dir).ok();
}