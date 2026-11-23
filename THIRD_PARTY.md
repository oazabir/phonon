# Third-party models and runtimes

Phonon does not commit model weights to this repository. The public release
downloads Parakeet and Phonon's public refiner from Hugging Face, each pinned
by repository and revision.

## uv

- Source: <https://github.com/astral-sh/uv>
- License: Apache-2.0 OR MIT

The signed DMG bundles the arm64 `uv` executable so a clean Mac can create the
local Python environment used by the sidecars. Model weights and Python
packages are still downloaded into the user's normal caches on first launch.

## Parakeet TDT 0.6B v3

- Source: <https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3>
- Upstream model: NVIDIA Parakeet TDT 0.6B v3,
  <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>
- License: CC-BY-4.0. Converted to MLX by mlx-community; Phonon downloads it
  unchanged from that repository.
- Primary weight: `model.safetensors`
- Size: 2,508,288,736 bytes
- SHA-256: `b958c37a6baa6874a279108755c8f2818e27bf647d72d54800a234a421341dfe`

## Phonon ASR: Parakeet TDT 0.6B v2 + N8avg, int8 ONNX (Windows, Linux, Android)

- Source: <https://huggingface.co/Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx>,
  revision `76fbda42bfcf7be26cca2488f8fe38ea4328f755`
- Upstream model: NVIDIA Parakeet TDT 0.6B v2 (CC-BY-4.0), with Phonon's N8avg
  LoRA merged; exported in the layout of
  <https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8>
  (CC-BY-4.0). Trained on GLOBE (CC0), LibriSpeech (CC-BY-4.0), YODAS2 and
  CC BY YouTube clips, and EdAcc (CC-BY-SA-4.0).
- License: CC-BY-SA-4.0.
- Files and SHA-256: `crates/phonon-win/src/manifest.rs` (`ASR_MODEL`) and
  `android/.../Models.kt`; the encoder's weights are `encoder.int8.onnx.data`
  (609,820,416 bytes).

## Phonon refiner 1.7B

- Source: <https://huggingface.co/Infatoshi/phonon-refiner-1.7b>
- Base model: LiquidAI LFM3-1.7B, <https://huggingface.co/LiquidAI/LFM3-1.7B>
- License: LFM Open License v1.0 (the repository carries the full text). It
  permits redistribution of fine-tuned weights. Commercial use is licensed
  only to organizations under 10 million US dollars in annual revenue; a
  larger organization's commercial use of these weights is not licensed by it.
- Training data: public YouTube technical audio and programming livestreams
  transcribed by Parakeet, and synthetic dictation-style transcripts, labeled by
  DeepSeek-V4.1-Flash-1017 (MIT), run locally for the 0.2.3 rows and through
  DeepSeek's hosted API for the writing-mode rows, plus synthetic term-repair
  rows. No personal dictations. The audio is not redistributed.
- Files: the engine's GGUF target and DFlash2 drafter, and the MLX weights
  used when the engine cannot run. The model card lists sizes and checksums.

## llama.cpp and ggml

- Source: <https://github.com/ggml-org/llama.cpp>, commit
  `39febd2adb947b70da35e95f9351b3bf58ad170a`
- License: MIT (`third_party/llama.cpp/LICENSE`)
- Changes: `third_party/llama.cpp/phonon-engine.patch`

The native refiner engine (`engine/`, bundled as `Contents/Helpers/pe`)
statically links llama.cpp's tokenizer, prompt prefill and drafter code. The
app carries the license at `Contents/Resources/licenses/llama.cpp/`, together
with the license of nlohmann/json (MIT, `LICENSE-jsonhpp`), which llama.cpp
vendors.

Meeting transcript cleanup on macOS runs the unmodified llama.cpp release
`b12132` (`llama-b12132-bin-macos-arm64.tar.gz`, 16,671,755 bytes, SHA-256
`0f7b107b860d3e9b7066ddc2b90e2f417641a4fd5f37355a603a1e52a98dc461`, MIT; the
archive carries its own `LICENSE`). It is not bundled: the app downloads it on
first use into `Application Support/Phonon/runtime/llama-b12132-macos-arm64/`.
The same unmodified release runs Gemma 4 E2B for meeting transcription in other
languages, cleanup and action items (`llama-server`, on 127.0.0.1 only).

## Gemma 4 E2B (meeting languages and action items, macOS)

- Source: <https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF>, revision
  `2a8538c2e2d4687953a86c422c7c623cfd022880`
- Upstream model: Google Gemma 4 E2B instruction-tuned,
  <https://huggingface.co/google/gemma-4-E2B-it>; the GGUF files are ggml-org's
  conversion.
- License: Apache-2.0, as stated by `license: apache-2.0` in the model card at
  that revision (checked 2026-11-23). Phonon downloads the files unchanged.
- Files: `gemma-4-E2B-it-Q4_0.gguf`, 2,841,481,184 bytes, SHA-256
  `8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52`;
  `mmproj-gemma-4-E2B-it-Q8_0.gguf` (audio part), 557,368,096 bytes, SHA-256
  `042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429`
  (`crates/phonon-gemma/src/assets.rs`).

Not bundled: the app downloads them on first use, after the user presses
Download, into `Application Support/Phonon/models/gemma-4-e2b-it-q4_0/`. They
run locally; no audio or text is sent anywhere.

## mlx-lm LFM3 model definition

- Source: <https://github.com/ml-explore/mlx-lm/pull/2016>, commit `9027ac5b0`
- License: MIT (Copyright Apple Inc.)
- File: `sidecar/models/lfm3.py`, unchanged apart from a provenance comment

The pinned mlx-lm release cannot load LFM3. The sidecar registers this file only
when the installed mlx-lm has no `lfm3` module, so it drops out on its own once a
pinned release includes it.

## Training-time tools (not shipped)

- SpecForge, <https://github.com/sgl-project/SpecForge>, MIT: the drafter's
  training objective and optimizer.
- DFlash, <https://github.com/z-lab/dflash>, MIT: the block drafter design the
  DFlash2 drafter extends.
- DeepSeek-V4.1-Flash-1017,
  <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017>, MIT: the
  labeling model, run locally. DeepSeek's hosted API was not used.
- ShareGPT_V3_unfiltered_cleaned_split, from
  <https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered>
  (listed as Apache-2.0): input text for the drafter only, labeled with the
  refiner's own outputs.

## Fluid-1 (developer comparison only)

- Source: <https://huggingface.co/ALTICDEV/FLUID-1>
- License: AGPL-3.0

FluidVoice itself is GPL-3.0, but its release-only `fluid-intelligence-mlx`
provider is not present in the public FluidVoice source. Phonon does not
redistribute that helper or download Fluid-1; `phonon bench --baseline` uses a
local FluidVoice install when one exists.
