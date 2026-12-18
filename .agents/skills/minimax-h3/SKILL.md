---
name: minimax-h3
description: |
  Generate MiniMax H3 (Hailuo 3.0) video through the official MiniMax v2 API, fal.ai, Runway, ComfyUI Partner Nodes, or local open weights in ComfyUI. Use for 4-15 second 2K clips, first/last-frame animation, and image/video/audio reference-conditioned video.
---

# MiniMax H3

MiniMax H3 is the Hailuo 3.0 family. The first-party API identifier is
`MiniMax-H3`; fal.ai exposes the family as `hailuo-03`, and Runway uses
`hailuo3`. Do not substitute one provider's identifier into another API.

## Choose a route

| Route | Tool call | Execution |
|-------|-----------|-----------|
| MiniMax direct | `minimax_video`, `model: "MiniMax-H3"` | Hosted first-party v2 API; global or mainland-China region |
| fal.ai | `minimax_fal_video` | Hosted gateway; T2V, I2V, reference-to-video |
| Runway | `runway_video`, `model: "hailuo3"` | Hosted; 768P or 2K, 5–15 seconds |
| ComfyUI Partner Node | `comfyui_video`, `model_family: "minimax_h3_api"` | Hosted and billed in Comfy credits |
| ComfyUI open weights | `comfyui_video`, `model_family: "minimax_h3_local"` | Local GPU; OpenMontage builds the official H3-Base graph |

`minimax_h3_local` builds the workflow itself: it selects `fl2va` (text,
first frame, first+last frame) or `ref2va` (reference-conditioned) from the
task, picks the highest installed quant that fits the GPU, and keeps both VAEs
connected for the joint stereo audio track. A caller-supplied
`workflow_json`/`workflow_path` plus `output_node` is still accepted, and is
validated for CFG, steps and checkpoint/node mismatch; its prompt node is
rewritten to the official format unless prompt text is baked elsewhere.
OpenMontage reports required models with download URLs; it never downloads
large weights silently. `minimax_h3_prompt` builds or validates the prompt
standalone.

## Official H3-Base prompt format (local weights)

The open weights are trained on the three-field prompt from MiniMax's
`VIDEO_PROMPT_WRITING_GUIDE_base_en.md`. The hosted API adds H3-Context-IR
(non-public), which is why a vague prompt or the viral `[0s-2s]` template can
look fine online and fail locally. Local prompts MUST be:

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, ...
[Shot 2] At 00:03.500, the camera cuts to ...
overall_soundscape: ... (1-4 sentences; N/A only for explicit silence)
non_diegetic_music: ... (1-3 sentences; N/A when there is no score)
```

- `[Shot 1]` has NO timestamp. Later shots start with a strictly increasing
  `At MM:SS.mmm, the camera cuts to ...` inside the video duration.
- Camera motion is prose (type + amplitude + speed), e.g. "The camera pushes
  in with small amplitude at slow speed toward ...".
- Speakers get stable IDs `(S1)`, `(S2)`; first mention describes age/gender/
  timbre/accent. Spoken text goes only inside `<d>[Language] exact text</d>`;
  IDs, actions and delivery stay outside. Voiceover uses the exact phrase
  `says in an off-screen voiceover` and states that lips stay closed.
- Soundscape is ambience/foley/non-verbal sound only; music that only the
  audience hears goes in `non_diegetic_music` with instrumentation, tempo,
  rhythm and dynamics (no mood words). Do not repeat dialogue or music in
  soundscape.
- Audio is generated jointly with picture: describe sound explicitly or the
  model invents room tone/voice-like noise. Keep dialogue to 1-2 sentences per
  5 seconds and tie effects to visible actions ("as...", "when...", "then...").
- No negative-prompt lists exist in H3. Describe what should happen instead.
- I2VA/FL2VA/L2VA prepend the guide's reference-picture alignment instruction
  as the first line, before `integrated_multimodal_description`. `ref2va`
  references use `<Picture 1>`, `<Video 1>`, `<Audio 1>` labels instead.

`minimax_h3_prompt` (`mode: build`) turns an idea, an OpenMontage script
artifact (`sections[]`) or a `scene_plan` (+ script) into this format; it also
converts legacy `[0s-1s]` outlines into `[Shot N]` blocks. `comfyui_video`
calls the same builder automatically for `minimax_h3_local`.

## Local H3 settings (ComfyUI)

- **CFG / guidance: 1.0 only.** H3 is distilled and CFG-free; values above 1.0
  abort the base model. The official graph uses `BasicGuider` (no CFG).
- **Steps: at least 20.** Default 20. The 4/8-step recipe only works with the
  turbo LoRA; the built-in graph does not load it, so 8 steps is rejected.
- **Sampler/scheduler:** `res_multistep` + `simple`, denoise 1.0.
- **Frames:** 24 fps on the 17k+5 grid: 5 s = 124, 10 s = 243, 15 s = 362.
- **Canvas:** 32-px grid, native 768 px short edge, max 768x1344. Built-in
  default is 0.4 MP 864x480; 960x544 / 1344x768 are valid.
- **Checkpoints:** `fl2va` handles text, first frame and first+last frame;
  `ref2va` handles reference images (the built-in builder wires up to 9
  images; reference video/audio clips need a custom `workflow_json`). They are
  different checkpoints; the wrong one fails silently in ComfyUI.
  `comfyui_video` picks the right one from the operation and rejects a
  mismatch in custom workflows.
- **Audio VAE:** `minimax_h3_audio_vae_fp32.safetensors` must be loaded and
  wired through `VAEDecodeAudio` -> `CreateVideo`; otherwise the clip is silent.
- **Quantization:** built-in selection takes the highest installed rung
  (GGUF Q8_0 > Q6_K > Q5_0 > Q4_K > Q3_K > Q2_K per `Unsloth/MiniMax-H3-GGUF`,
  or Comfy-Org safetensors BF16/INT8) whose denoiser + Qwen3-VL text encoder +
  video/audio VAEs fit the GPU VRAM. Q2_K class is the minimum; on a 128 GB
  GPU Q8_0 (~20 GiB) + Q4_K_M text encoder (~17 GiB) run without offload.
  Pair the Q2_K_M text encoder only with the two smallest denoisers.
- **ComfyUI:** >= 0.30.0 for the `MiniMaxH3*` nodes; `UnetLoaderGGUF` /
  `CLIPLoaderGGUF` come from the ComfyUI-GGUF custom node. VAEs are the
  Comfy-Org safetensors files.

## Limitations

- Open weights cap at a 768 px short edge; 2K (H3-Regenerate-2K) and the
  Context-IR prompt preprocessor are hosted-only and not open source.
- The curated 8/4-step turbo LoRAs and hosted Prompt Optimizer are separate
  recipes; OpenMontage's built-in job is the 20-step base graph.
- MiniMax H3 Community License: the open weights exclude the EU, UK, South
  Korea and the US from the applicable territory. Commercial use in Spain
  needs a separate license via MiniMax's form. This is product documentation,
  not legal advice.

## Operations and routing

- Text-to-video: concrete ratio; do not use `adaptive` without visual input.
- Image-to-video: provide a first frame (I2VA alignment instruction).
- First/last-frame: provide both images and describe the motion between them.
- Reference-to-video: images, videos, and audio can be combined. Audio needs at
  least one visual reference.

## Provider differences

The direct MiniMax v2 route currently outputs 2K and supports 4–15 seconds.
Runway's Hailuo 3.0 route supports 768P/2K and documents 5–15 seconds. Partner
Nodes require network access and credits. Only the open-weight ComfyUI route is
local/offline after all models are installed.
