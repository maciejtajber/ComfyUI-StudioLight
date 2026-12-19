# Changelog

All notable changes to **ComfyUI-StudioLight** are documented in this file.

## [1.5.0] — 2026-12-19 — Unified Krea 2 Studio, Interactive Mode Switch & Identity Lock

### Added
- **Unified Dual-Mode Krea 2 Workflows (`workflows_krea2/`):**
  - Consolidated 4 separate Krea 2 graphs into two clean, 9-group dual-mode studios while keeping `workflows/` (`FLUX.1` / `FLUX.1 Krea [dev]`) 100% intact:
    - `workflows_krea2/StudioLight_Krea2_Turbo.json` (**Hero / Fast:** standalone `krea2_turbo_int8_convrot`, 14/14 steps, `CFG 1.0`, `euler / simple`, Pass 2 `denoise = 0.65`, default `Add studio light`, `Cinematic Film Noir`, `detail_style = None (Neutral / Product)`).
    - `workflows_krea2/StudioLight_Krea2_Raw.json` (**Pro / Pure Raw:** `krea2_raw_int8_convrot` with Pass 2 Turbo LoRA active and optional `Ctrl+B` bypass on `Turbo LoRA — Pass 1` for undistilled Pass 1 at `50–52` steps @ `CFG 3.5`).
- **One-Click Canvas Mode Switch (`StudioLightModeSwitch` + `StudioLightSourceSelect`):**
  - Top-left **`💡 RELIGHT IMAGE | ✨ CREATE FROM PROMPT`** canvas toggle (`nodes/source_select.py`, `web/source_select.js`) dynamically routes the active source plate and auto-mutes (`mode = 2`) the unused upstream branch in `0s`, respecting manual `Ctrl+B` bypasses.
- **Identity-Locked Relighting (`ComfyUI-Krea2Edit` Integration):**
  - Integrated `Krea2EditGroundedEncode` (`Qwen3-VL`) + `Krea2EditModelPatch` (`krea2_identity_edit_v1_2_r128.safetensors`, `ref_boost = 1.15`, `fit_mode = 'fit'`) to preserve facial geometry, texture, and wardrobe across heavy lighting shifts (dial `0.65–0.95` when aggressive Film Noir shifts need extra freedom).
- **Engine-Scoped Prompt Synthesis (`StudioLightPass2Prompt` + `target_engine: "Krea 2"`):**
  - Added `target_engine` support across `StudioLightSceneContract`, `StudioLightRig`, `SemanticSceneParser`, and `prompt_synthesizer.py`, preserving exact `v1.0` `FLUX.1` / `SDXL` parity; removed forced `micro-freckles` and defaulted `#110 detail_style` to `None (Neutral / Product)`.
- **In-Canvas Documentation & Clean Assets:**
  - Embedded clickable Hugging Face / GitHub links inside `#41 INFO`, `Krea 2 ONLY` compatibility notice, optional `lighttaew2_1.safetensors` TAESD live preview setup, color-matched collapsible bottom notes, and metadata-stripped `assets/studiolight_demo_portrait.jpg`.

### Fixed & Calibrated
- **`Replace subject light` Environment Ambient Floor (`nodes/consistent_relighting.py`):**
  - Anchors replaced-subject ambient bounce to the unmasked non-sky scene floor (`25th`-percentile luminance, capped at `0.35` normally or `0.04` when `ambient_intent == 'Dark'`), preventing bright subjects in sunlit rooms from collapsing dark while leaving `Add studio light` and low-key Noir scenes untouched.
- **Krea 2 Conditioning, Denoise & Seed Calibration:**
  - Calibrated Pass 2 at `denoise = 0.65` (working range `0.64–0.70`, `euler / simple`) to eliminate low-denoise plastic/comic over-smoothing below `0.60` while holding identity with `ComfyUI-Krea2Edit`.
  - Documented Pure Raw Pass 1 (`Ctrl+B` bypass) requiring `50–52` steps @ `CFG 3.5` (Turbo's `CFG 1.0` leaves undistilled `krea2_raw` under-guided).
  - Locked distinct default seeds (`424242` Pass 1 / `42` Pass 2) after confirming same-seed feedback resonance under `Krea2Edit` creates bright speckles on dark garments and over-sharpened pores.
  - Noted `--use-pytorch-cross-attention` for `krea2_*_int8_convrot` weights when SageAttention produces `NaN` Pass 1 decoded frames.
- **Verification Coverage (`107 / 107` tests passing):**
  - `python3 -m unittest discover -s tests` verifies `FLUX.1` parity, lazy `StudioLightSourceSelect` routing, `StudioLightModeSwitch` contracts, zero-light preservation, `Dark` ambient capping, `StudioLightRig` 31-widget schema stability, and graph parity across both `StudioLight_Krea2_Turbo.json` and `StudioLight_Krea2_Raw.json`.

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
