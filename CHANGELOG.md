# Changelog

All notable changes to **ComfyUI-StudioLight** are documented in this file.

## [1.5.0] — 2026-11-16 — Krea 2 Raw & Krea 2 Turbo Release

### Added
- **Four Native Krea 2 Workflows (`workflows_krea2/`):**
  - `workflows_krea2/StudioLight_Create_Krea2.json` & `workflows_krea2/StudioLight_Relight_Krea2.json`: `Comfy-Org/Krea-2` native stack (`krea2_raw_int8_convrot.safetensors`, `qwen3vl_4b_fp8_scaled.safetensors`, `qwen_image_vae.safetensors`) with `krea2_turbo_lora_rank_64_bf16.safetensors` enabled by default (~6x–10x faster vs. Pure Raw, `Ctrl+B` bypassable back to Pure Raw `52` steps @ `CFG 3.2–3.5`).
  - `workflows_krea2/StudioLight_Create_Krea2_Turbo.json` & `workflows_krea2/StudioLight_Relight_Krea2_Turbo.json`: standalone distilled Krea 2 Turbo workflows (`krea2_turbo_int8_convrot.safetensors` / `krea2_turbo_fp8`), calibrated at `10` steps, `CFG 1.0`, `euler / beta` Pass 2 (`denoise=0.50`) with no duplicate Turbo LoRA stacking.
- **`StudioLightPass2Prompt` & Engine-Scoped Qwen3-VL Conditioning (`target_engine: "Krea 2"`):**
  - Added `target_engine` support across `StudioLightSceneContract`, `StudioLightRig`, `SemanticSceneParser`, and `prompt_synthesizer.py`, preserving exact `v1.0` `FLUX.1` / `SDXL` prompt & regex parity while adapting Pass 1 open-shade daylight wording, split Pass 1 / Pass 2 negative conditioning, and hardware-free Qwen3-VL optical light + surface texture synthesis for Krea 2.
- **Verification Coverage (`104 / 104` tests passing):**
  - Added `tests/test_krea2_v02.py` covering `FLUX.1` parity, zero-light preservation, `Dark` ambient preservation, custom override isolation, and acyclic graph / widget parity across all 4 `workflows_krea2/` JSONs.

## [1.0] — 2026-11-04 — Initial Public Release

### Added
- **`StudioLightRig` (3-Point Photographic Console):**
  - Camera-space 3-point lighting rig (`Key`, `Fill`, `Rim`) with azimuth, elevation, stand distance in assumed scene meters ($r_{\text{ref}} = 1.8\text{m}$), Planckian locus Kelvin approximation ($2000\text{K}\text{–}10000\text{K}$), and 6 photographic studio modifiers (`Octabox (Soft)`, `Beauty Dish (Silver)`, `Stripbox`, `Fresnel Spotlight`, `Hard Snoot`, `Direct On-Camera Flash`).
  - **Depth-Reconstructed 3D Camera-Space Shadow Raymarching (`nodes/metric_shadow.py`):** Perspective-projected raymarching over depth-reconstructed 2.5D geometry with P0 front-of-ray occlusion gating ($D_{\text{scene}} \le D_{\text{ray}} - \epsilon$), Interleaved Gradient Noise (IGN) sub-step dither, and Turk (1990) uniform fan-triangle sampling across polygonal area apertures.
  - **3-Zone 3D Light Pointer (`Upper`, `Center`, `Lower`):** Curvature-guided subject auto-aim with multi-resolution $128\times128$ canonical finite differences and order-preserving depth relief compression (`depth_relief_scale`).
  - **Dual-Sphere VFX Probe & Studio Radar HUD:** Real-time 18% Matte Grey sphere, Mirror Chrome sphere with geometric modifier aperture reflections, and top-down 2D studio radar.
  - **Server-Side & Frontend Preset Synchronization:** 5 studio lighting presets (`Rembrandt Classic`, `High-Fashion Beauty`, `Direct On-Camera Flash`, `Cinematic Film Noir`, `Golden Hour Window`) resolved both server-side and in the ComfyUI browser UI.
- **`StudioLightConsistentComposite` (Schema 1 Scene-Linear Compositor):**
  - Dual relighting modes: **Add studio light** (preserves source plate radiance, practicals, and background ambient while adding direct diffuse, specular, and optional room fill) and **Replace subject light** (relights masked subject over estimated intrinsic albedo with controllable `source_preservation`).
  - Direct cached lighting proxy preview output alongside labeled diagnostic contact sheets.
- **Bundled Intrinsic & Geometry Adapters:**
  - **`StudioLightMarigoldNormals` (`nodes/marigold_normals.py`):** Native float surface normal estimation (`prs-eth/marigold-normals-v1-1`) with automatic first-run Hugging Face caching.
  - **`StudioLightMarigoldDeLight` & `StudioLightDeLightStrength`:** Linear intrinsic albedo/shading/residual decomposition (`prs-eth/marigold-iid-lighting-v1-1`) and linear diffuse base blending.
  - **`StudioLightSubjectBackgroundBase` (`nodes/subject_background_base.py`):** Foreground subject mask integration (`BiRefNet-general`) with edge feathering.
- **`StudioLightSceneContract` & `SemanticSceneParser`:**
  - Deterministic clause-level semantic prompt parser preserving emotional markers, physiological details, and practical emitters while neutralizing conflicting directional lighting directives during Pass 2 refinement.
- **Production Workflows & Verification Suite:**
  - Two official production workflows: `workflows/StudioLight_Create.json` (draft-to-relight generative pipeline) and `workflows/StudioLight_Relight.json` (fixed-image relighting pipeline).
  - Automated unit, photometric contract, and workflow verification suite (`python3 -m unittest discover -s tests`).
