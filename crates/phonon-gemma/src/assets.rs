//! The pinned files Gemma needs on the Mac: the llama.cpp runtime and the Gemma 4 E2B model.
//!
//! Both are `phonon_fetch::Component`s under the Phonon data root. The runtime directory is the one
//! the cleanup runtime already uses, so the two share a single download.

use std::path::Path;

pub use phonon_fetch::{Asset, Component, Unpack};

use crate::server::ServerPaths;

/// llama.cpp b12132 for Apple Silicon: `llama-server` and its dylibs.
pub const LLAMA_RUNTIME_MAC_ARM64: Component = Component {
    dir: "runtime/llama-b12132-macos-arm64",
    label: "meeting runtime",
    assets: &[Asset {
        name: "llama-b12132-bin-macos-arm64.tar.gz",
        url: "https://github.com/ggml-org/llama.cpp/releases/download/b12132/llama-b12132-bin-macos-arm64.tar.gz",
        sha256: "0f7b107b860d3e9b7066ddc2b90e2f417641a4fd5f37355a603a1e52a98dc461",
        bytes: 16_671_755,
    }],
    unpack: Unpack::Archive {
        strip_to: "llama-b12132",
    },
    sentinel: "llama-server",
};

/// Gemma 4 E2B instruct, Q4_0, with its audio projector, pinned to one Hugging Face commit.
pub const GEMMA_MODEL: Component = Component {
    dir: "models/gemma-4-e2b-it-q4_0",
    label: "meeting model",
    assets: &[
        Asset {
            name: "gemma-4-E2B-it-Q4_0.gguf",
            url: "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/2a8538c2e2d4687953a86c422c7c623cfd022880/gemma-4-E2B-it-Q4_0.gguf",
            sha256: "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52",
            bytes: 2_841_481_184,
        },
        Asset {
            name: "mmproj-gemma-4-E2B-it-Q8_0.gguf",
            url: "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/2a8538c2e2d4687953a86c422c7c623cfd022880/mmproj-gemma-4-E2B-it-Q8_0.gguf",
            sha256: "042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429",
            bytes: 557_368_096,
        },
    ],
    unpack: Unpack::None,
    sentinel: "gemma-4-E2B-it-Q4_0.gguf",
};

/// Where the server, model and projector are, and where the server logs, under the data root
/// `root`. None unless all three files exist.
pub fn installed_paths(root: &Path) -> Option<ServerPaths> {
    let server = root
        .join(LLAMA_RUNTIME_MAC_ARM64.dir)
        .join(LLAMA_RUNTIME_MAC_ARM64.sentinel);
    let model_dir = root.join(GEMMA_MODEL.dir);
    let model = model_dir.join(GEMMA_MODEL.assets[0].name);
    let mmproj = model_dir.join(GEMMA_MODEL.assets[1].name);
    if !(server.is_file() && model.is_file() && mmproj.is_file()) {
        return None;
    }
    Some(ServerPaths {
        server,
        model,
        mmproj,
        log: root.join("logs").join("gemma-server.log"),
    })
}

/// Bytes a first install downloads: the runtime is shared with cleanup, so this counts the model only.
pub fn total_download_bytes() -> u64 {
    GEMMA_MODEL.download_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    fn touch(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"x").unwrap();
    }

    fn fresh_root(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn gemma_manifest_pins_the_spec_values() {
        let runtime = &LLAMA_RUNTIME_MAC_ARM64;
        assert_eq!(runtime.dir, "runtime/llama-b12132-macos-arm64");
        assert_eq!(runtime.sentinel, "llama-server");
        assert_eq!(
            runtime.unpack,
            Unpack::Archive {
                strip_to: "llama-b12132"
            }
        );
        let archive = &runtime.assets[0];
        assert_eq!(archive.name, "llama-b12132-bin-macos-arm64.tar.gz");
        assert_eq!(
            archive.url,
            "https://github.com/ggml-org/llama.cpp/releases/download/b12132/llama-b12132-bin-macos-arm64.tar.gz"
        );
        assert_eq!(
            archive.sha256,
            "0f7b107b860d3e9b7066ddc2b90e2f417641a4fd5f37355a603a1e52a98dc461"
        );
        assert_eq!(archive.bytes, 16_671_755);

        let model = &GEMMA_MODEL;
        assert_eq!(model.dir, "models/gemma-4-e2b-it-q4_0");
        assert_eq!(model.sentinel, "gemma-4-E2B-it-Q4_0.gguf");
        assert_eq!(model.unpack, Unpack::None);
        assert_eq!(model.assets.len(), 2);
        let gguf = &model.assets[0];
        assert_eq!(gguf.name, "gemma-4-E2B-it-Q4_0.gguf");
        assert_eq!(
            gguf.url,
            "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/2a8538c2e2d4687953a86c422c7c623cfd022880/gemma-4-E2B-it-Q4_0.gguf"
        );
        assert_eq!(
            gguf.sha256,
            "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52"
        );
        assert_eq!(gguf.bytes, 2_841_481_184);
        let mmproj = &model.assets[1];
        assert_eq!(mmproj.name, "mmproj-gemma-4-E2B-it-Q8_0.gguf");
        assert_eq!(
            mmproj.url,
            "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/2a8538c2e2d4687953a86c422c7c623cfd022880/mmproj-gemma-4-E2B-it-Q8_0.gguf"
        );
        assert_eq!(
            mmproj.sha256,
            "042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429"
        );
        assert_eq!(mmproj.bytes, 557_368_096);
    }

    #[test]
    fn installed_paths_is_none_when_one_file_is_missing() {
        let root = fresh_root("phonon-gemma-assets-missing");
        assert!(installed_paths(&root).is_none());
        let server = root.join(LLAMA_RUNTIME_MAC_ARM64.dir).join("llama-server");
        let model_dir = root.join(GEMMA_MODEL.dir);
        touch(&server);
        touch(&model_dir.join("gemma-4-E2B-it-Q4_0.gguf"));
        // The projector is still missing.
        assert!(installed_paths(&root).is_none());
        touch(&model_dir.join("mmproj-gemma-4-E2B-it-Q8_0.gguf"));
        let paths = installed_paths(&root).expect("all three files exist");
        assert_eq!(paths.server, server);
        assert_eq!(paths.model, model_dir.join("gemma-4-E2B-it-Q4_0.gguf"));
        assert_eq!(
            paths.mmproj,
            model_dir.join("mmproj-gemma-4-E2B-it-Q8_0.gguf")
        );
        assert_eq!(paths.log, root.join("logs/gemma-server.log"));
        fs::remove_file(&server).unwrap();
        assert!(installed_paths(&root).is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn total_download_bytes_is_3_398_849_280() {
        assert_eq!(2_841_481_184u64 + 557_368_096, 3_398_849_280);
        assert_eq!(total_download_bytes(), 3_398_849_280);
    }
}
