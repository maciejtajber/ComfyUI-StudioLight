<div align="center">

<img src="assets/studiolight_banner_v15.jpg" alt="StudioLight v1.5 by METAMATERIAL" width="100%" />

<br>
<br>

# StudioLight — Design the Light.

**Camera-space key, fill, and rim lights, photographic modifiers, and Kelvin control for existing photographs, finished renders, and generative drafts in ComfyUI.**

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.5-1f2328?style=flat&labelColor=555555" alt="Release v1.5" /></a>
  <a href="#6-quick-start--workflows"><img src="https://img.shields.io/badge/ComfyUI-Custom_Node-1f2328?style=flat&labelColor=555555" alt="ComfyUI Custom Node" /></a>
  <a href="#4-ready-to-run-workflows"><img src="https://img.shields.io/badge/FLUX.1_%C2%B7_Krea_2_Raw_%2F_Turbo-1f2328?style=flat&labelColor=555555" alt="FLUX.1 & Krea 2 Raw / Turbo" /></a>
  <a href="#1-installation"><img src="https://img.shields.io/badge/PyTorch-2.0%2B_CUDA_%2F_MPS-1f2328?style=flat&logo=pytorch&logoColor=white&labelColor=555555" alt="PyTorch 2.0+ CUDA / MPS" /></a>
  <a href="#1-installation"><img src="https://img.shields.io/badge/python-3.10%2B-1f2328?style=flat&logo=python&logoColor=white&labelColor=555555" alt="Python 3.10+" /></a>
  <a href="#3-verification-suite"><img src="https://img.shields.io/badge/tests-107_%2F_107_passing-2ea44f?style=flat&labelColor=555555" alt="Tests 107/107 Passing" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-99080a?style=flat&labelColor=555555" alt="License MIT" /></a>
</p>

<br>

<sub>
<a href="#same-subject-same-prompt-different-light">1. SHOWCASE</a> &nbsp;·&nbsp;
<a href="#2-one-image-multiple-lighting-decisions">2. DECISIONS</a> &nbsp;·&nbsp;
<a href="#3-the-photographers-console-physical-c-stands">3. RIG CONSOLE</a> &nbsp;·&nbsp;
<a href="#4-analyze-once-adjust-preview">4. LIGHTING PREVIEW</a> &nbsp;·&nbsp;
<a href="#5-add-to-the-scene--or-relight-the-subject">5. DUAL CONTRACT</a> &nbsp;·&nbsp;
<a href="#6-quick-start--workflows">6. QUICK START</a> &nbsp;·&nbsp;
<a href="#7-the-engineering-behind-the-image">7. ENGINEERING</a> &nbsp;·&nbsp;
<a href="#8-status-honest-limitations--roadmap">8. ROADMAP</a>
</sub>

</div>

<br>

---

## Same Subject. Same Prompt. Different Light.

Stop prompt gambling. StudioLight brings real, three-dimensional studio lighting control directly into ComfyUI. 

Instead of typing descriptive text and hoping the diffusion model understands your intent, you position physical lights on C-stands in 3D camera space, choose real photographic modifiers, and shape the shot with calibrated blackbody color temperatures.

StudioLight is a multi-engine lighting system for ComfyUI. It ships dedicated native workflows for **FLUX.1 (including FLUX.1 Krea [dev])** (`workflows/`) and **Krea 2 Raw / Krea 2 Turbo** (`workflows_krea2/`), alongside engine-agnostic custom nodes (`target_engine`: `Flux.1 / SDXL` and `Krea 2`). Additional DiT/VLM model families require explicit conditioning and schedule validation.

https://github.com/user-attachments/assets/9e572da7-fef2-448d-8743-c4b13ead3663




---

## 2. One Image, Multiple Lighting Decisions

The core creative problem in generative AI is that changing a lighting prompt mutates the entire scene—facial features shift, clothes change cut, and geometry warps. 

StudioLight locks the image and relights the **exact same source plate** with physical precision:

<div align="center">
  <a href="assets/studiolight_portrait_triptych_v15.webp">
    <img src="assets/studiolight_portrait_triptych_v15.webp" alt="Same portrait relit under three lighting moods: low-key noir, cool dusk, and warm golden hour" width="100%" />
  </a>
  <br>
  <sub>Left to right: low-key noir · cool dusk · warm golden hour. StudioLight v1.5 lighting with Krea 2 + Identity Lock.</sub>
</div>

### Prompt Lottery vs. Spatial Control

```text
┌───────────────────────────────────┬────────────────────────────────────────────────────────┐
│ PROMPT LOTTERY (TEXT ONLY)        │ STUDIOLIGHT SPATIAL CONTROL (VFX ENGINE)               │
├───────────────────────────────────┼────────────────────────────────────────────────────────┤
│ • Subject Mutation                │ • Pure Lighting Isolation                              │
│   Prompting light changes facial  │   Relights fixed 2D photographs or frozen drafts       │
│   anatomy, clothing, and shapes.  │   without altering subject geometry or identity.       │
│                                   │                                                        │
│ • Chromatic Bleed                 │ • Directional Lobe Isolation                           │
│   Color words tint skin, hair,    │   Key, fill, and rim colors remain strictly            │
│   and entire background.          │   confined to illuminated surfaces (N · L > 0).        │
│                                   │                                                        │
│ • Uncalibrated Falloff            │ • Inverse-Square & Enclosure Bounce                    │
│   Lights ignore depth & context,  │   Models true (r_ref / r)² falloff with enclosure-     │
│   treating scene as a flat plane. │   aware ambient bounce & nocturnal black-level anchor. │
│                                   │                                                        │
│ • Diffusion Bottleneck            │ • Lighting Preview Without Refinement                  │
│   Requires 30–50 full diffusion   │   Shader computes an inspectable lighting              │
│   steps to test moving a light.   │   proxy without rerunning generative refinement.       │
└───────────────────────────────────┴────────────────────────────────────────────────────────┘
```

---

## 3. The Photographer's Console (Physical C-Stands)

StudioLight equips you with a professional photographer's gaffer console. You control three independent physical lights—**Key, Fill, and Rim**—in assumed 3D camera space:

* **3D C-Stand Coordinates:** Set true spherical coordinates—**Azimuth** (\(-180^\circ\) to \(+180^\circ\)), **Elevation** (\(-90^\circ\) to \(+90^\circ\)), and **Distance** in meters.
* **3-Zone 3D Aim Pointer:** Direct lights at the subject's **Upper** (face), **Center** (torso), or **Lower** zones with automatic curvature-guided aiming.
* **Blackbody Kelvin Control:** Seamlessly dial color temperatures from warm candlelight (**2000K**) to overcast daylight (**10000K**) using photographic Planckian locus chromaticity.
* **Live VFX Probes & Studio Radar:** Real-time 3D dual spheres (**18% Neutral Grey + Mirror Chrome**) and a top-down studio radar give instant visual telemetry of light vectors, fixture angles, and catchlight shapes.

<div align="center">
  <a href="assets/studiolight_probe_and_render.webp">
    <img src="assets/studiolight_probe_and_render.webp" alt="Eight synchronized StudioLight console and final-render comparisons" width="100%" />
  </a>
  <br>
  <sub><b>Camera-Space Lighting Rig:</b> Eight lighting setups, each paired with its matching grey/chrome probes, studio radar, and final FLUX.1 Krea render.</sub>
</div>

### Physically Motivated Modifier Apertures

Each modifier is modeled as a 3D virtual emitter with oriented tangent-space frames, uniform aperture sampling ($W, H, R$), cosine-weighted emission, and analytical catchlight reflections:

<div align="center">
  <img src="assets/01_emitter_architecture.svg" alt="StudioLight Geometric Area Emitter Architecture" width="735" />
</div>

```text
┌──────────────────────┬──────────────┬──────┬───────────────────────────┬───────────────────┐
│ MODIFIER             │ APERTURE     │ BEAM │ OPTICAL BEHAVIOR          │ CATCHLIGHT        │
├──────────────────────┼──────────────┼──────┼───────────────────────────┼───────────────────┤
│ Direct Flash         │ 0.08 × 0.05m │ 70°  │ Near-point strobe emitter │ Crisp pinpoint    │
│ Hard Snoot           │ R = 0.05m    │ 18°  │ Collimated beam cone      │ Tight spot        │
│ Fresnel Spotlight    │ R = 0.15m    │ 35°  │ Optical lens edge cutoff  │ Concentric disc   │
│ Stripbox             │ 0.30 × 1.20m │ 65°  │ 1:4 Asymmetric rectangle  │ Vertical slit     │
│ Beauty Dish (Silver) │ R = 0.275m   │ 85°  │ Parabolic dish+deflector  │ Sculpted ring     │
│ Octabox (Soft)       │ R = 0.70m    │ 130° │ Broad Lambertian octagon  │ Soft octagon wrap │
└──────────────────────┴──────────────┴──────┴───────────────────────────┴───────────────────┘
```

---

## 4. Analyze Once. Adjust. Preview.

StudioLight separates scene geometry analysis from lighting adjustments:

1. **Analyze Once:** StudioLight estimates surface orientation, relative depth, and intrinsic albedo from the source image. These results can be reused while the source and analysis settings remain unchanged.
2. **Adjust & Preview:** Move lights, swap modifiers, and adjust Kelvin temperatures, then inspect the direct relit proxy without rerunning generation. Queue only the preview output branch when exploring lighting.
3. **Refine When Ready:** The supplied workflows also include a separate FLUX.1 refinement pass. Run it when you want a generative finish; it adds sampling time and may change image details.

### RTX 3090 Performance Benchmarks (Shader Parameter Study)

These measurements cover the shadow pass only, not scene analysis, image previews, model loading, or generative refinement. They are not complete-workflow timings or total VRAM requirements.

```text
┌─────────────┬────────────────────┬─────────┬───────┬────────────┬───────────┬──────────────┐
│ RESOLUTION  │ CONFIGURATION TIER │ SAMPLES │ STEPS │ LATENCY    │ PEAK VRAM │ THROUGHPUT   │
├─────────────┼────────────────────┼─────────┼───────┼────────────┼───────────┼──────────────┤
│ 512 × 512   │ Fast Preview       │ 4       │ 12    │ 12.0 ms    │ 113 MB    │ 1,047 M/s    │
│ 512 × 512   │ Balanced (Default) │ 8       │ 16    │ 29.6 ms    │ 118 MB    │ 1,135 M/s    │
│ 1024 × 1024 │ Fast Preview       │ 4       │ 12    │ 32.0 ms    │ 450 MB    │ 1,571 M/s    │
│ 1024 × 1024 │ Balanced (Default) │ 8       │ 16    │ 83.0 ms    │ 469 MB    │ 1,617 M/s    │
│ 1024 × 1024 │ High-End Quality   │ 16      │ 24    │ 245.3 ms   │ 469 MB    │ 1,642 M/s    │
│ 2048 × 2048 │ Balanced (Default) │ 8       │ 16    │ 311.5 ms   │ 1.87 GB   │ 1,724 M/s    │
└─────────────┴────────────────────┴─────────┴───────┴────────────┴───────────┴──────────────┘
```

**Performance note:** Removing unnecessary diagnostic previews, intermediate output branches, and extra decodes can reduce workflow execution time. Hiding a preview alone does not stop its computation. Compatible quantized models can reduce memory use and offloading; speed gains depend on the GPU, format, and loader.

---

## 5. Add to the Scene — Or Relight the Subject

StudioLight features an explicit **Schema 1 Compositing Contract**, allowing you to choose how the new light integrates with the existing image:

```text
┌────────────────────────────────────────────────────────────────────────────────────────────┐
│                         BATTLE-TESTED SCENE & AMBIENT INTELLIGENCE                         │
├───────────────────────┬────────────────────────────────────────────────────────────────────┤
│ NIGHT & NOCTURNAL     │ 60th-percentile background luminance metering anchors dark         │
│ (Clubs, Caves, Noir)  │ floors so studio strobes don't wash out scenes into grey fog.      │
├───────────────────────┼────────────────────────────────────────────────────────────────────┤
│ OPEN SKY & EXTERIOR   │ Multi-factor gate (depth + brightness + saturation) protects       │
│ (Daylight, Horizons)  │ daylight horizons and clouds from artificial strobe spill.         │
├───────────────────────┼────────────────────────────────────────────────────────────────────┤
│ ENCLOSED INTERIOR     │ Models ambient boundary bounce for rooms, studios, and stages,     │
│ (Rooms, Soundstages)  │ supplementing direct key lighting with natural fill.               │
├───────────────────────┼────────────────────────────────────────────────────────────────────┤
│ SPATIALLY-VARYING     │ Samples perimeter background colors (e.g. left neon sign,          │
│ CHROMATICITY WRAP     │ right tungsten lamp) to wrap contextual ambient light.             │
└───────────────────────┴────────────────────────────────────────────────────────────────────┘
```
<p align="center"><sub><b>Battle-Tested Scene Intelligence:</b> Refined through weeks of pod stress-testing across dark clubs, exterior daylight, enclosed interior sets, and multi-color practicals.</sub></p>

| Fresnel Spotlight Left (-85°) | Fresnel Spotlight Right (+85°) |
| :---: | :---: |
| [![Fresnel Spotlight Left (-85°)](assets/showcase_night_fresnel_left.webp)](assets/showcase_night_fresnel_left.webp) | [![Fresnel Spotlight Right (+85°)](assets/showcase_night_fresnel_right.webp)](assets/showcase_night_fresnel_right.webp) |
| <sub><b>Hard Side-Key (Left):</b> `az=-85°`, `int=1.5`. Extreme dimensional relief sculpting cheekbones and coat weave.</sub> | <sub><b>Hard Side-Key (Right):</b> `az=+85°`, `int=1.5`. Symmetrical spatial steering illuminating the opposite shoulder and street.</sub> |
| **Angled Fresnel Key (+75°)** | **Soft Studio Octabox (-60°)** |
| [![Angled Fresnel Key (+75°)](assets/showcase_night_fresnel_75.webp)](assets/showcase_night_fresnel_75.webp) | [![Soft Studio Octabox (-60°)](assets/showcase_night_octabox_soft.webp)](assets/showcase_night_octabox_soft.webp) |
| <sub><b>Focused Spotlight:</b> `az=+75°`, `int=1.5`, `amb=0.01`. Focused beam sculpting the right cheek with subtle ambient retention.</sub> | <sub><b>Soft Parabolic Wrap:</b> `az=-60°`, `int=1.3`, `amb=0.04`. Diffused studio wrap across wool coat and Paris street.</sub> |

### Operation A: Add Studio Light (Default)
$$\text{HDR} = \text{Source} \cdot 2^{\text{exposure}} + \text{Diffuse} + \text{Specular} + \text{Ambient}$$
* **Preserves Native Environment:** The original scene is retained as an independent underlying base layer. Existing practical lamps, candles, neon signs, daylight skies, and ambient reflections survive natively.
* **Zero False Emission Guessing:** Does not guess emitters from bright highlights, preventing skin highlights or light spill from turning into artificial light sources.

### Operation B: Replace Subject Light (Explicit Mode)
$$S_{\text{retained}} = \text{Source} \cdot 2^{\text{exposure}} \cdot \left((1 - M) + p \cdot M\right)$$
* **Targeted Portrait Relighting:** Isolates the subject with a high-precision mask ($M$) and applies new studio illumination over pure albedo.
* **Controlled Source Preservation ($p$):** Dial the `source_preservation` slider ($0.0$ to $1.0$) to choose how much original subject texture and existing reflected illumination to retain.

> [!WARNING]
> **Troubleshooting Persistent Shadow Artifacts (Chin, Neck & Crevices):**
> * **Why shadows stay in "Add Studio Light":** `Add studio light` keeps the original input plate as an immutable base layer. If the input image already has a harsh baked shadow under the chin, collar, or cheek, setting DeLight to 100% will never erase it in this mode because the original dark pixels remain underneath.
> * **The Solution:** If you see stubborn remaining shadows you are unable to remove by rotating light azimuth, switch the operation to `Replace subject light` and set `source_preservation: 0.00 – 0.05`. This completely wipes the original photo's baked shadows from the subject and rebuilds their lighting 100% from clean, de-lighted albedo.
> * **3D Chin Occlusion:** Light elevation $>30^\circ$ causes the physical chin geometry in the depth map to cast a real 3D raymarched shadow down onto the neck. To illuminate the throat, add a clamshell fill from below (`fill_elevation: -10° to 0°`), lower key elevation to eye level ($10^\circ\text{–}15^\circ$), or reduce `ao_anchoring` to `0.20 – 0.30`.

---

## 6. Quick Start & Workflows

### 1. Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/maciejtajber/ComfyUI-StudioLight.git
pip install -r ComfyUI-StudioLight/requirements.txt
```
*(PyTorch `torch>=2.0.0` is treated as a host ComfyUI dependency so your local CUDA / MPS environment is preserved).*

### 2. Analysis Dependencies & Models
* **Normals & Depth:** `Marigold Normals` (`prs-eth/marigold-normals-v1-1`, bundled) and `comfyui_controlnet_aux` (`DepthAnythingV2Preprocessor`, `depth_anything_v2_vits.pth`).
* **Intrinsic Albedo:** `Marigold De-Light` (`prs-eth/marigold-iid-lighting-v1-1`, bundled).
* **Subject Masking:** Install `comfyui-rmbg` (`BiRefNet-general`).
* **Optional Diffusion Refinement (FLUX.1):** `flux1-dev.safetensors` or `flux1-krea-dev.safetensors` (`models/diffusion_models/`), plus `ae.safetensors` (`models/vae/`), `t5xxl_fp16.safetensors` & `clip_l.safetensors` (`models/clip/`).
* **Optional Diffusion Refinement (Krea 2 Turbo & Raw — requires ComfyUI `>= v0.26.0` with native `CLIPLoader type=krea2`):**
  * **Checkpoints & Encoders (`Comfy-Org/Krea-2` on Hugging Face):**
    * Turbo UNET (`models/diffusion_models/`): `krea2_turbo_int8_convrot.safetensors`
    * Raw UNET (`models/diffusion_models/`): `krea2_raw_int8_convrot.safetensors` *(plus `krea2_turbo_lora_rank_64_bf16.safetensors` in `models/loras/` for Pass 2 & optional Pass 1 acceleration)*
    * Text Encoder (`models/text_encoders/`): `qwen3vl_4b_fp8_scaled.safetensors` (`type=krea2`)
    * VAE (`models/vae/`): `qwen_image_vae.safetensors`
  * **Identity Lock (Required for `workflows_krea2/`):**
    * Custom Node: [`ComfyUI-Krea2Edit`](https://github.com/lbouaraba/comfyui-krea2edit) (`Krea2EditGroundedEncode` + `Krea2EditModelPatch`)
    * LoRA (`models/loras/`): `krea2_identity_edit_v1_2_r128.safetensors`
  * **Optional TAESD Live Previews:** `lighttaew2_1.safetensors` inside `ComfyUI/models/vae_approx/` (launch with `--preview-method taesd`; clickable install snippet included inside `#41 INFO`).
  * **Krea 2 Operating Rules:**
    * **Pass 2 Uses Turbo + Identity Lock:** Both `StudioLight_Krea2_Turbo.json` and `StudioLight_Krea2_Raw.json` run Pass 2 at `14` steps, `CFG 1.0`, `euler / simple`, `denoise = 0.65`, `ref_boost = 1.15`. Bump to `16` steps if you want a slight extra touch of detail at longer render time.
    * **Distinct Seeds Required:** Keep Pass 1 (`424242`) and Pass 2 (`42`) on different seeds in `CREATE FROM PROMPT` — sharing the same seed triggers speckle resonance under `Krea2Edit`.
    * **`INT8 ConvRot` Stability:** If SageAttention returns `NaN` Pass 1 decoded frames, launch ComfyUI with `--use-pytorch-cross-attention`.
    * **`StudioLightPass2Prompt` (`#110`) → `detail_style`** defaults to **`None (Neutral / Product)`** across both workflows (switch to `Portrait (Natural Skin & Film)` only when you want subtle skin texture & film grain).

### 3. Verification Suite
```bash
python3 -m unittest discover -s tests
```
*(107 / 107 automated unit, photometric, and workflow contract tests passing).*

### 4. Ready-to-Run Workflows

#### Which Workflow Do I Open? (One Engine · Two Model Tracks)

Upgrading **ComfyUI-StudioLight** to `v1.5.0` is **100% backward-compatible** — custom nodes still default to `target_engine: "Flux.1"` and all `workflows/` graphs remain untouched. Because **FLUX.1 / Krea 1** (`T5-XXL + CLIP-L`) and **Krea 2** (`Qwen3-VL + qwen_image_vae`) are incompatible diffusion architectures, each model family has its own workflow folder:

```text
┌──────────────────────┬─────────────────────────────────┬───────────────────────────────────┐
│ CHECKPOINT           │ WORKFLOW                        │ KEY STACK & DEFAULTS              │
├──────────────────────┼─────────────────────────────────┼───────────────────────────────────┤
│ Krea 2 Turbo         │ workflows_krea2/                │ Unified Relight / Create switch.  │
│ (Recommended)        │ StudioLight_Krea2_Turbo.json    │ 14/14 steps, CFG 1.0, denoise     │
│                      │                                 │ 0.65, Krea2Edit (ref_boost 1.15). │
├──────────────────────┼─────────────────────────────────┼───────────────────────────────────┤
│ Krea 2 Raw           │ workflows_krea2/                │ Same studio + Pass 2 Turbo LoRA.  │
│                      │ StudioLight_Krea2_Raw.json      │ Optional Ctrl+B bypass on Pass 1  │
│                      │                                 │ LoRA (50–52 steps @ CFG 3.5).     │
├──────────────────────┼─────────────────────────────────┼───────────────────────────────────┤
│ FLUX.1 [dev] /       │ workflows/                      │ T5-XXL + CLIP-L, ae.safetensors.  │
│ FLUX.1 Krea [dev]    │ StudioLight_Create.json         │ target_engine: Flux.1, Pass 2     │
│                      │ StudioLight_Relight.json        │ denoise 0.35–0.55.                │
└──────────────────────┴─────────────────────────────────┴───────────────────────────────────┘
```

```text
┌────────────────────────────────────────────────────────────────────────────────────────────┐
│                               STUDIOLIGHT WORKFLOW TOPOLOGY                                │
├────────────────────────┬─────────────────────────────┬─────────────────────────────────────┤
│ 1. MODE & SOURCE       │ 2. PHYSICAL 3D RIG          │ 3. COMPOSITOR & IDENTITY-LOCKED P2  │
├────────────────────────┼─────────────────────────────┼─────────────────────────────────────┤
│ • Mode Switch (0s)     │ • Key / Fill / Rim Stands   │ • Direct Relit Proxy Preview        │
│   Relight ↔ Create     │ • 6 Area Emitter Apertures  │ • Add (Default) / Replace (Floor)   │
│ • Normals / Depth /    │ • Kelvin Blackbody (CCT)    │ • FLUX.1 (Denoise 0.35–0.55)        │
│   DeLight / BiRefNet   │ • 3D Shadow Raymarching     │ • Krea 2 + Krea2Edit (0.64–0.70)    │
└────────────────────────┴─────────────────────────────┴─────────────────────────────────────┘
```

#### StudioLight Create (`workflows/StudioLight_Create.json`)
Generative workflow with scene-contract prompt architecture, 3D C-stands, area shadow raymarching, an inspectable direct lighting preview, and a separate Pass 2 FLUX.1 Krea refinement stage.

<div align="center">
  <a href="assets/workflow_studiolight_create.webp">
    <img src="assets/workflow_studiolight_create.webp" alt="StudioLight Create Master Canvas" width="100%" />
  </a>
  <br>
  <sub><b>StudioLight Create Master Canvas (5K):</b> Scene Contract ➔ Pass 1 Draft ➔ 3D Geometry ➔ StudioLight Rig ➔ Schema 1 Compositor (Direct Proxy) ➔ Pass 2 FLUX Polish. <i>(Click image to inspect in full 5120×2280 resolution)</i>.</sub>
</div>

<br>

#### StudioLight Relight (`workflows/StudioLight_Relight.json`)
Fixed-image relighting pipeline. Start from a photograph or render, estimate surface geometry and intrinsic albedo, then adjust lights and inspect the direct relit proxy (`Node 19`). The supplied workflow includes a separate Pass 2 FLUX refinement stage (`denoise 0.50`, `Node 25`); queue only the direct-preview branch when refinement is not needed.

<div align="center">
  <a href="assets/workflow_studiolight_relight.webp">
    <img src="assets/workflow_studiolight_relight.webp" alt="StudioLight Relight Production Canvas" width="100%" />
  </a>
  <br>
  <sub><b>StudioLight Relight Canvas (5K):</b> Fixed-image photometric relighting with a Direct Lit Proxy preview and optional Pass 2 FLUX refinement. <i>(Click image to inspect in full 5120×2280 resolution)</i>.</sub>
</div>

<br>

#### Unified Krea 2 Turbo & Raw Studios (`workflows_krea2/`)
Two unified, 9-group dual-mode graphs (`target_engine: "Krea 2"`, `qwen3vl_4b_fp8_scaled.safetensors`, `qwen_image_vae.safetensors`, `ComfyUI-Krea2Edit`). Flip the top-left **`STUDIO MODE SWITCH`** (`💡 RELIGHT IMAGE | ✨ CREATE FROM PROMPT`) to auto-mute the unused upstream branch in `0s`:

```text
┌──────────────────────────────┬──────────────────────────┬──────────────────────────────────┐
│ WORKFLOW & BACKBONE          │ DEFAULT RECIPE           │ NOTES & DEFAULTS                 │
├──────────────────────────────┼──────────────────────────┼──────────────────────────────────┤
│ StudioLight_Krea2_Turbo.json │ P1 14st + P2 14st        │ Hero fast dual-mode studio.      │
│ krea2_turbo_int8_convrot     │ CFG 1.0 · euler/simple   │ Op: Add studio light.            │
│                              │ denoise 0.65             │ Rig: Cinematic Film Noir.        │
│                              │ ref_boost 1.15           │ Style: None (Neutral / Product). │
├──────────────────────────────┼──────────────────────────┼──────────────────────────────────┤
│ StudioLight_Krea2_Raw.json   │ P1 14st + P2 14st        │ Same defaults as Turbo.          │
│ krea2_raw_int8_convrot       │ CFG 1.0 · euler/simple   │ Bypass Turbo LoRA — Pass 1       │
│ + Turbo LoRA                 │ denoise 0.65             │ (Ctrl+B) + 50–52 steps @ CFG 3.5 │
│                              │ ref_boost 1.15           │ for pure undistilled Pass 1.     │
└──────────────────────────────┴──────────────────────────┴──────────────────────────────────┘
```

<div align="center">
  <a href="assets/workflow_krea2_turbo_v15.webp">
    <img src="assets/workflow_krea2_turbo_v15.webp" alt="StudioLight v1.5 Unified Krea 2 Turbo Workflow Canvas" width="100%" />
  </a>
  <br>
  <sub><b>StudioLight v1.5 — Krea 2 Turbo Unified Canvas (5K):</b> Mode Switch (`💡 RELIGHT IMAGE | ✨ CREATE FROM PROMPT`) ➔ De-Light / Normals / Depth / BiRefNet ➔ StudioLight Rig & VFX Probes ➔ Identity-Locked Pass 2. <i>(Click image to inspect in full 5120×2363 resolution)</i>.</sub>
</div>

<br>

<div align="center">
  <a href="assets/workflow_krea2_raw_v15.webp">
    <img src="assets/workflow_krea2_raw_v15.webp" alt="StudioLight v1.5 Unified Krea 2 Raw Workflow Canvas" width="100%" />
  </a>
  <br>
  <sub><b>StudioLight v1.5 — Krea 2 Raw Unified Canvas (5K):</b> Adds optional `Turbo LoRA — Pass 1` (`Ctrl+B` bypass for pure undistilled `CFG 3.5` Pass 1) and mandatory `Turbo LoRA — Pass 2 Relight`. <i>(Click image to inspect in full 5120×2363 resolution)</i>.</sub>
</div>

<br>

> [!IMPORTANT]
> **Engineering Notes: Adapting StudioLight from FLUX.1 / Krea 1 (`v1.0`) to Krea 2 (`v1.5`)**
> * **Solving the Denoise Smoothing-vs-Drift Tradeoff:** `FLUX.1` refines our 3D lit proxy gently at `denoise 0.35–0.50` without drifting identity. `Krea 2` distributes shape and detail differently across steps: below `0.60`, outputs turn **plastic, comic-like, and over-contrasted**. Pushing into **`denoise 0.64–0.70` (`euler / simple`)** recovers photoreal micro-detail—but shifts identity during heavy relights. Integrating **`ComfyUI-Krea2Edit`** (`Krea2EditGroundedEncode` + `Krea2EditModelPatch`, **`ref_boost = 1.15`**, dial `0.65–0.95` for extreme Noir swings) locks identity while keeping natural skin and fabric texture.
> * **Narrow Denoise Window & Runtime:** Unlike `FLUX.1`, `Krea 2` is sensitive to small denoise shifts—dark and bright plates react differently, so small tweaks between `0.65` and `0.70` matter. Default is **`14` steps** (`14/14`) for balanced speed; bump to `16` for slightly finer detail, while pure Raw Pass 1 (`Ctrl+B`) takes longer.
> * **Seeds, Ambient Floor & Attention:** Keep Pass 1 (`424242`) and Pass 2 (`42`) on **different seeds** (same-seed correlation with `Krea2Edit` causes bright speckles on dark fabrics). `Replace subject light` anchors subject fill to the `25th`-percentile unmasked non-sky luminance (`0.35` bright / `0.04` Dark Noir). If `krea2_*_int8_convrot` yields `NaN` Pass 1 frames under SageAttention, launch with `--use-pytorch-cross-attention`.

---

## 7. The Engineering Behind the Image

StudioLight represents an extensive engineering effort to bring physically motivated VFX techniques into diffusion pipelines.

### Dual-Input Architecture

<div align="center">
  <img src="assets/02_studiolight_relighting_pipeline.svg" alt="StudioLight Dual-Input Pipeline" width="735" />
</div>

### 9-Stage Technical Layer Dissection

<div align="center">
  <a href="assets/studiolight_master_00002_process_clean.webp">
    <img src="assets/studiolight_master_00002_process_clean.webp" alt="StudioLight 9-Stage Technical Layer Dissection Grid" width="100%" />
  </a>
  <br>
  <sub><b>Nine-Stage Technical Layer Dissection (3072×3072):</b> Row 1: Source Plate ➔ Estimated Depth Map ➔ 3D Surface Normals. Row 2: Intrinsic Albedo ➔ Extracted Shading ➔ Foreground Subject Mask. Row 3: Pure 3D Relighting Field ➔ Direct Lit Proxy ➔ Final FLUX Synthesis. <i>(Click image to inspect in full 3K resolution)</i>.</sub>
</div>

### 3D Camera-Space Shadow Raymarching
* **P0 Front-of-Ray Occlusion Gate ($D_{\text{scene}} \le D_{\text{ray}} - \epsilon$):** Evaluates depth strictly in front of the ray sample, paired with a $0.45\text{m}$ finite-thickness boundary and bilateral depth-guided filtering to eliminate false behind-ray occlusions and self-shadow acne.
* **Interleaved Gradient Noise (IGN) Dither:** Smooths discrete step transitions across expanding depth gaps without artificial blur passes.

<div align="center">
  <img src="assets/stress_02_slit_banding_vs_dither.png" width="95%" alt="3D Camera-Space Shadow Raymarching: Banding vs IGN Dither" />
  <br>
  <sub>Slit Aperture Penumbra Stress Test (Row 1: S=4 no dither, S=8 no dither, S=4 dither. Row 2: S=8 dither [Balanced Default], S=16 dither [High-End], S=64 Reference).</sub>
</div>

### Core Engine Components (Clean Names)

* **StudioLight Rig:** 3-point C-stand console calculating area diffuse, analytical specular, and 3D shadow raymarching.
* **Consistent Compositor:** Physical layer engine executing Schema 1 Additive and Replacement modes, producing the direct lighting preview.
* **DeLight Controller:** Blends source appearance with estimated Marigold albedo to eliminate harsh baked-shadow doubling.
* **Subject Mask Isolator:** Automatic BiRefNet foreground segmentation for clean subject isolation.
* **Prompt Sanitizer:** Strips conflicting lighting tokens to eliminate prompt clashing during optional Pass 2 diffusion.
* **Photometric Environment Meter & Sky Gate:** Evaluates 60th-percentile background luminance, estimates spatially-varying ambient chromaticity fields, and gates sky spill using depth, luminance, and saturation thresholds.

### Core Working Rules for Production
1. **Choose Your Relighting Mode First (Erase vs Splash):** Use **Add Studio Light** to splash key/rim strobes across an entire room while preserving practical lamps and ambient mood. Use **Replace Subject Light** (with `source_preservation: 0.00 – 0.05`) whenever you need to completely erase harsh existing shadows (such as baked chin/neck shadows or hard directional sunlight) and rebuild portrait lighting from scratch.
2. **Keep Source Plate & Diffuse Base Independent:** The source carrier preserves environmental background radiance; the DeLight Controller supplies pure diffuse reflectance.
3. **Inspect Upstream Geometry Before Tuning Intensities:** Verify surface normals and relative depth maps before over-amplifying rig power.
4. **Trust the Direct Proxy:** Inspect the direct compositor output before running refinement. If light vectors or shadows look misplaced in the proxy, generative diffusion will not correct them.
5. **Diffusion is an Optional Material Synthesizer:** Use Pass 2 FLUX Krea Dev at gentle denoise (`0.35 – 0.45`) to add dielectric micro-textures and pore-level skin scattering.
6. **Keep Analytical Specular at Default (`0.0 – 0.05`):** Analytical `specular_strength` defaults to `0.0`. Testing confirms values $\ge 0.10$ can introduce synthetic specular streaks on dark, low-albedo matte textiles (wool, cotton, velvet). Keeping it at `0.0` (or $\le 0.05$) leaves matte fabrics pristine while FLUX Pass 2 naturally synthesizes material-correct micro-sheen from the 3D directional diffuse field ($N \cdot L$). Increase above $0.1$ only when specifically relighting wet surfaces, polished metals, or synthetic gloss.

---

## 8. Status, Honest Limitations & Roadmap

### Honest Engineering Boundaries
* **Single-View 2.5D Frustum:** Geometry and shadow raymarching operate on surfaces visible to the camera. Surfaces completely occluded in the depth map cannot cast shadows.
* **Uniform Specular Roughness (V1):** Analytical specular evaluates a global modifier reflection profile without per-pixel roughness or material classification. Because it can overpower low diffuse albedo on dark fabrics, its compositor contribution defaults to `0.0` (safe range `0.0–0.05`).
* **Estimated Intrinsic Albedo:** Single-image albedo decomposition via Marigold IID is an estimate. Extreme specular glare or deep baked shadows may leave subtle residual tones in challenging plates.
* **Additive Layer Retention:** Additive mode retains existing ambient lighting and practical lamps natively. It does not erase old light sources or rotate existing baked shadows.
* **Diffusion Interpretation:** Higher Pass 2 denoise levels ($\ge 0.60$) give diffusion greater freedom to repaint textures, whereas lower values ($0.35–0.45$) strictly preserve subject identity and proxy lighting vectors.

### Development Roadmap

V1 includes fixed-image relighting, additive and subject-replacement modes, Marigold albedo control, a direct lighting preview, and FLUX.1 Krea refinement in the supplied workflows.

```text
┌──────────────────────────────┬────────────────────┬────────────────────────────────────────┐
│ CAPABILITY / MILESTONE       │ STATUS             │ ARCHITECTURAL SCOPE                    │
├──────────────────────────────┼────────────────────┼────────────────────────────────────────┤
│ Fixed-Image 2D Relighting    │ Shipped in v1.0    │ Relight photographs and renders using  │
│                              │                    │ a direct lighting proxy.               │
│ Pure Additive Layering       │ Shipped in v1.0    │ Practical & room-ambient preservation. │
│ Controlled Subject Replace   │ Shipped in v1.0    │ Source preservation + BiRefNet mask.   │
│ Intrinsic Albedo Pipeline    │ Shipped in v1.0    │ Full-surface Marigold IID DeLight.     │
│ Direct Proxy / VAE Parity    │ Shipped in v1.0    │ Linear HDR parity between preview and  │
│                              │                    │ VAE input.                             │
│ Optional FLUX Krea Polish    │ Shipped in v1.0    │ Decoupled Pass 2 micro-texture polish. │
├──────────────────────────────┼────────────────────┼────────────────────────────────────────┤
│ Krea 2 Raw & Turbo Studio    │ Shipped in v1.5    │ Mode Switch, Krea2Edit Identity Lock,  │
│                              │                    │ Qwen3-VL cues, 2 unified workflows.    │
│ FLUX.2 & Qwen-Image 2.1      │ Next Engine Target │ Per-engine denoise, CFG & VLM pass     │
│                              │                    │ calibration before workflow release.   │
├──────────────────────────────┼────────────────────┼────────────────────────────────────────┤
│ Temporal Light Keyframing    │ Research Horizon   │ C-stand interpolation for video.       │
│ Video Attention Integration  │ Research Horizon   │ 32-bit linear plates into Wan / LTX.   │
│ Temporal Geometry Deflicker  │ Research Horizon   │ Multi-frame depth & normal filtering.  │
│ Material-Aware PBR Roughness │ Research Horizon   │ Automatic material-region and          │
│                              │                    │ surface-property estimation; per-pixel │
│                              │                    │ roughness and GGX for improved         │
│                              │                    │ diffuse/specular response.             │
│ Multi-View Coherent Rigging  │ Research Horizon   │ Shared 3D rigs across multi-camera.    │
│ Reference-Driven Pose        │ Long-Term Research │ Estimate poses from reference images   │
│ Control                      │                    │ and fit an editable 3D mannequin for   │
│                              │                    │ lighting and composition.              │
│ Full 3D Relighting           │ Long-Term Research │ Extend single-view depth and normals   │
│                              │                    │ toward reconstructed 3D geometry,      │
│                              │                    │ including estimated unseen surfaces.   │
│ Integrated Three.js Rig      │ Explicitly Retired │ Replaced by 2.5D depth raymarching.    │
└──────────────────────────────┴────────────────────┴────────────────────────────────────────┘
```

These are development directions, not scheduled release commitments.

---

## License & Credits

* **Code & Shaders:** [MIT License](LICENSE). Created by **Maciej Tajber** // **METAMATERIAL** Applied VFX Systems.
* **Upstream Model Licenses (Downloaded Separately on First Use):** Marigold Normals v1-1 & IID Lighting v1-1 weights (`CreativeML Open RAIL++-M`), Depth Anything V2 Small `ViT-S` (`Apache-2.0`), BiRefNet-general (`MIT`), FLUX.1 [dev] / FLUX.1 Krea [dev] (`FLUX.1-dev Non-Commercial License`; commercial use of generated outputs permitted under BFL license terms), `Comfy-Org/Krea-2` weights, and `ComfyUI-Krea2Edit` / `krea2_identity_edit_v1_2_r128`.
* **Ecosystem Credits:** Built on the open research of the ComfyUI, Depth Anything V2, Marigold, BiRefNet, FLUX, Krea 2, and ComfyUI-Krea2Edit communities.
