"""Shared metadata helpers for ComfyUI provider tools."""

from __future__ import annotations

import hashlib
import json
from typing import Any


COMFYUI_SETUP_OFFER: dict[str, Any] = {
    "kind": "local_server",
    "fix_complexity": "1-minute env-var if ComfyUI is already running; otherwise local install",
    "env_var": "COMFYUI_SERVER_URL",
    "default_url": "http://localhost:8188",
    "health_check": "GET /system_stats",
    "what_it_unlocks": [
        "free local image generation through ComfyUI workflows",
        "free local video generation through ComfyUI workflows",
        "community workflow_json/workflow_path execution",
    ],
    # Optional: point image/video generation at separate ComfyUI instances
    # (e.g. different GPUs). Each overrides COMFYUI_SERVER_URL for its own
    # tool only; single-server setups can ignore this entirely.
    "per_capability_env_var_overrides": {
        "comfyui_image": "COMFYUI_IMAGE_SERVER_URL",
        "comfyui_video": "COMFYUI_VIDEO_SERVER_URL",
        "comfyui_music": "COMFYUI_MUSIC_SERVER_URL",
    },
}


BUNDLED_MODEL_STACKS: dict[str, list[dict[str, Any]]] = {
    "minimax-h3-local": [
        {
            "role": "diffusion_model",
            "name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "quantization": "INT8 ConvRot",
            "destination_hint": "ComfyUI/models/diffusion_models/",
            "download_url": "https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models",
        },
        {
            "role": "text_encoder",
            "name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "quantization": "NVFP4 AWQ",
            "destination_hint": "ComfyUI/models/text_encoders/",
            "download_url": "https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/text_encoders",
        },
        {
            "role": "video_vae",
            "name": "minimax_h3_video_vae_fp16.safetensors",
            "destination_hint": "ComfyUI/models/vae/",
            "download_url": "https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae",
        },
        {
            "role": "audio_vae",
            "name": "minimax_h3_audio_vae_fp32.safetensors",
            "destination_hint": "ComfyUI/models/vae/",
            "download_url": "https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae",
        },
    ],
    "flux2-txt2img": [
        {
            "role": "diffusion_model",
            "name": "flux2-dev-nvfp4.safetensors",
            "quantization": "NVFP4",
            "destination_hint": "ComfyUI/models/diffusion_models/",
            "download_url": (
                "https://huggingface.co/black-forest-labs/FLUX.2-dev-NVFP4"
            ),
        },
        {
            "role": "text_encoder",
            "name": "mistral_3_small_flux2_fp4_mixed.safetensors",
            "quantization": "FP4 mixed",
            "destination_hint": "ComfyUI/models/text_encoders/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/flux2-dev/tree/main/"
                "split_files/text_encoders"
            ),
        },
        {
            "role": "vae",
            "name": "flux2-vae.safetensors",
            "destination_hint": "ComfyUI/models/vae/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/flux2-dev/blob/main/"
                "split_files/vae/flux2-vae.safetensors"
            ),
        },
    ],
    "wan22-t2v-4step": [
        {
            "role": "text_encoder",
            "name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "quantization": "FP8",
            "destination_hint": "ComfyUI/models/text_encoders/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/text_encoders"
            ),
        },
        {
            "role": "diffusion_model_high_noise",
            "name": "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
            "quantization": "FP8",
            "destination_hint": "ComfyUI/models/diffusion_models/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "blob/main/split_files/diffusion_models/"
                "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors"
            ),
        },
        {
            "role": "diffusion_model_low_noise",
            "name": "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
            "quantization": "FP8",
            "destination_hint": "ComfyUI/models/diffusion_models/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/diffusion_models"
            ),
        },
        {
            "role": "vae",
            "name": "wan_2.1_vae.safetensors",
            "destination_hint": "ComfyUI/models/vae/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/"
                "tree/main/split_files/vae"
            ),
        },
        {
            "role": "lora",
            "name": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
            "strength_model": 1.0,
            "destination_hint": "ComfyUI/models/loras/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/loras"
            ),
        },
        {
            "role": "lora",
            "name": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
            "strength_model": 1.0,
            "destination_hint": "ComfyUI/models/loras/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/loras"
            ),
        },
    ],
    "wan22-i2v-4step": [
        {
            "role": "text_encoder",
            "name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "quantization": "FP8",
            "destination_hint": "ComfyUI/models/text_encoders/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/text_encoders"
            ),
        },
        {
            "role": "diffusion_model_high_noise",
            "name": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
            "quantization": "FP8",
            "destination_hint": "ComfyUI/models/diffusion_models/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "blob/main/split_files/diffusion_models/"
                "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
            ),
        },
        {
            "role": "diffusion_model_low_noise",
            "name": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            "quantization": "FP8",
            "destination_hint": "ComfyUI/models/diffusion_models/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/diffusion_models"
            ),
        },
        {
            "role": "vae",
            "name": "wan_2.1_vae.safetensors",
            "destination_hint": "ComfyUI/models/vae/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/"
                "tree/main/split_files/vae"
            ),
        },
        {
            "role": "lora",
            "name": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "strength_model": 1.0,
            "destination_hint": "ComfyUI/models/loras/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/loras"
            ),
        },
        {
            "role": "lora",
            "name": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "strength_model": 1.0,
            "destination_hint": "ComfyUI/models/loras/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/"
                "tree/main/split_files/loras"
            ),
        },
    ],
    "ace-step-1-t2a": [
        {
            "role": "checkpoint",
            "name": "ace_step_v1_3.5b.safetensors",
            "destination_hint": "ComfyUI/models/checkpoints/",
            "download_url": (
                "https://huggingface.co/Comfy-Org/ACE-Step_ComfyUI_repackaged/"
                "blob/main/all_in_one/ace_step_v1_3.5b.safetensors"
            ),
        },
    ],
}


# MiniMax H3 open-weight stack. Sizes are GiB from the Unsloth GGUF model card
# and the Comfy-Org repackaged repo; they drive the "highest quant that fits
# the GPU" choice. Q2_K is the smallest published rung.
H3_QUANT_RUNGS: dict[str, list[tuple[str, float, str]]] = {
    "fl2va": [
        ("Q8_0", 19.97, "q4"),
        ("Q6_K", 15.45, "q4"),
        ("Q5_0", 12.97, "q4"),
        ("Q4_K", 10.64, "q4"),
        ("UD-Q3_K_XL", 8.90, "q4"),
        ("Q3_K", 8.16, "q4"),
        ("UD-Q2_K_XL", 7.51, "q2"),
        ("Q2_K", 6.26, "q2"),
    ],
    "ref2va": [
        ("Q8_0", 19.94, "q4"),
        ("Q6_K", 15.42, "q4"),
        ("Q5_0", 12.94, "q4"),
        ("Q4_K", 10.60, "q4"),
        ("Q3_K", 8.12, "q4"),
        ("Q2_K", 6.22, "q2"),
    ],
}
H3_GGUF_TEXT_ENCODERS: dict[str, tuple[str, float]] = {
    "q4": ("qwen3vl_32b_minimax_h3-Q4_K_M.gguf", 16.97),
    "q2": ("qwen3vl_32b_minimax_h3-Q2_K_M.gguf", 12.20),
}
H3_SAFETENSORS_DENOISERS: dict[str, list[tuple[str, str, float]]] = {
    "fl2va": [
        ("minimax_h3_fl2va_pruned_bf16.safetensors", "BF16", 38.0),
        (
            "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "INT8 ConvRot",
            19.53,
        ),
    ],
    "ref2va": [
        ("minimax_h3_ref2va_pruned_bf16.safetensors", "BF16", 38.0),
        (
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "INT8 ConvRot",
            19.5,
        ),
    ],
}
H3_SAFETENSORS_TEXT_ENCODERS: list[tuple[str, str, float]] = [
    ("qwen3vl_32b_minimax_h3_bf16.safetensors", "BF16", 60.0),
    ("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "INT8 ConvRot", 30.0),
    ("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "NVFP4 AWQ", 14.61),
]
H3_VIDEO_VAES: list[tuple[str, float]] = [
    ("minimax_h3_video_vae_fp16.safetensors", 5.0),
    ("minimax_h3_video_vae_int8_convrot.safetensors", 2.62),
]
H3_AUDIO_VAE: tuple[str, float] = ("minimax_h3_audio_vae_fp32.safetensors", 0.58)
H3_VRAM_OVERHEAD_GIB = 4.0

H3_GGUF_URL = "https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/main"
H3_OFFICIAL_URL = "https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main"


class H3ModelSelectionError(ValueError):
    """No usable local MiniMax H3 model stack could be selected."""

    def __init__(
        self, message: str, missing_models: list[dict[str, Any]] | None = None
    ) -> None:
        super().__init__(message)
        self.missing_models = missing_models or []


def _h3_missing(name: str, role: str, destination: str, url: str) -> dict[str, Any]:
    return {
        "name": name,
        "role": role,
        "destination_hint": destination,
        "download_url": url,
    }


def _h3_denoiser_candidates(variant: str) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for rung, gib, te_tier in H3_QUANT_RUNGS[variant]:
        candidates.append(
            {
                "name": f"minimax_h3_{variant}_pruned-{rung}.gguf",
                "quantization": rung,
                "gib": gib,
                "loader": "UnetLoaderGGUF",
                "te_tier": te_tier,
                "source": "gguf",
            }
        )
    for name, quantization, gib in H3_SAFETENSORS_DENOISERS[variant]:
        candidates.append(
            {
                "name": name,
                "quantization": quantization,
                "gib": gib,
                "loader": "UNETLoader",
                "te_tier": None,
                "source": "safetensors",
            }
        )
    return sorted(candidates, key=lambda item: item["gib"], reverse=True)


def _pick_h3_text_encoder(
    clip_models: list[str], te_tier: str | None, denoiser_source: str
) -> dict[str, Any] | None:
    available = set(clip_models)
    gguf_names = {
        tier: name for tier, (name, _gib) in H3_GGUF_TEXT_ENCODERS.items()
    }
    if denoiser_source == "gguf":
        order = ([te_tier] if te_tier in gguf_names else []) + [
            tier for tier in ("q4", "q2") if tier != te_tier
        ]
        for tier in order:
            name = gguf_names[tier]
            if name in available:
                return {
                    "name": name,
                    "quantization": "GGUF " + tier.upper(),
                    "gib": H3_GGUF_TEXT_ENCODERS[tier][1],
                    "loader": "CLIPLoaderGGUF",
                }
        for name, quantization, gib in H3_SAFETENSORS_TEXT_ENCODERS:
            if name in available:
                return {
                    "name": name,
                    "quantization": quantization,
                    "gib": gib,
                    "loader": "CLIPLoader",
                }
        return None
    for name, quantization, gib in H3_SAFETENSORS_TEXT_ENCODERS:
        if name in available:
            return {
                "name": name,
                "quantization": quantization,
                "gib": gib,
                "loader": "CLIPLoader",
            }
    for tier in ("q4", "q2"):
        name = gguf_names[tier]
        if name in available:
            return {
                "name": name,
                "quantization": "GGUF " + tier.upper(),
                "gib": H3_GGUF_TEXT_ENCODERS[tier][1],
                "loader": "CLIPLoaderGGUF",
            }
    return None


def resolve_h3_model_plan(
    available_models: dict[str, list[str]],
    variant: str,
    *,
    requested_quant: str | None = None,
    vram_mb: float | None = None,
) -> dict[str, Any]:
    """Pick the highest-quality installed H3 stack that fits the GPU.

    ``available_models`` is the dict returned by ``ComfyUIClient.list_models``
    (diffusion_models / clip / vae). Files that are not installed are never
    selected; a requested quant must match an installed file for the task's
    variant (fl2va vs ref2va checkpoints are not interchangeable).
    """
    if variant not in H3_QUANT_RUNGS:
        raise H3ModelSelectionError(f"unknown H3 variant {variant!r}")
    diffusion = list(available_models.get("diffusion_models", []))
    clip_models = list(available_models.get("clip", []))
    vae_models = list(available_models.get("vae", []))

    all_candidates = _h3_denoiser_candidates(variant)
    installed = [c for c in all_candidates if c["name"] in set(diffusion)]
    requested = (requested_quant or "").strip()
    if requested and requested.lower() != "auto":
        if "ref2va" in requested.lower() and variant == "fl2va" or (
            "fl2va" in requested.lower() and variant == "ref2va"
        ):
            raise H3ModelSelectionError(
                f"requested H3 checkpoint {requested!r} is for the other task "
                f"({variant} required: use {variant} for this operation)"
            )
        exact = [
            c
            for c in all_candidates
            if c["name"].lower() == requested.lower()
            or c["quantization"].lower() == requested.lower()
        ]
        if not exact:
            raise H3ModelSelectionError(
                f"unknown H3 quant {requested!r}; expected a rung such as "
                f"{', '.join(r for r, _, _ in H3_QUANT_RUNGS[variant])} or a "
                "model filename"
            )
        matching = [c for c in exact if c["name"] in set(diffusion)]
        if not matching:
            raise H3ModelSelectionError(
                f"H3 model {exact[0]['name']} is not installed on the ComfyUI "
                f"server. Installed {variant} denoisers: "
                f"{', '.join(c['name'] for c in installed) or 'none'}",
                missing_models=[
                    _h3_missing(
                        exact[0]["name"],
                        "diffusion_model",
                        "ComfyUI/models/diffusion_models/",
                        H3_GGUF_URL if exact[0]["source"] == "gguf" else H3_OFFICIAL_URL + "/diffusion_models",
                    )
                ],
            )
        candidates = matching
    else:
        candidates = installed

    if not candidates:
        missing = [
            _h3_missing(
                f"minimax_h3_{variant}_pruned-Q2_K.gguf",
                "diffusion_model",
                "ComfyUI/models/diffusion_models/",
                H3_GGUF_URL,
            ),
            _h3_missing(
                f"minimax_h3_{variant}_pruned_int8_convrot.safetensors",
                "diffusion_model",
                "ComfyUI/models/diffusion_models/",
                f"{H3_OFFICIAL_URL}/diffusion_models",
            ),
        ]
        raise H3ModelSelectionError(
            f"No MiniMax H3 {variant} diffusion model is installed on the "
            "ComfyUI server. Install a GGUF quant (Q2_K upward, Unsloth) or "
            f"the Comfy-Org checkpoint for {variant}; fl2va and ref2va are "
            "different checkpoints and do not substitute for each other.",
            missing_models=missing,
        )

    audio_available = set(vae_models)
    if H3_AUDIO_VAE[0] not in audio_available:
        raise H3ModelSelectionError(
            f"MiniMax H3 needs the audio VAE {H3_AUDIO_VAE[0]} in ComfyUI/models/vae/ "
            "(H3 generates picture and stereo audio jointly; without it the workflow "
            "has no audio track).",
            missing_models=[
                _h3_missing(
                    H3_AUDIO_VAE[0],
                    "audio_vae",
                    "ComfyUI/models/vae/",
                    f"{H3_OFFICIAL_URL}/vae",
                )
            ],
        )
    video_vaes = [
        (name, gib) for name, gib in H3_VIDEO_VAES if name in audio_available
    ]
    if not video_vaes:
        raise H3ModelSelectionError(
            "No MiniMax H3 video VAE is installed in ComfyUI/models/vae/ "
            f"(expected {H3_VIDEO_VAES[0][0]} or {H3_VIDEO_VAES[1][0]}).",
            missing_models=[
                _h3_missing(
                    H3_VIDEO_VAES[0][0],
                    "video_vae",
                    "ComfyUI/models/vae/",
                    f"{H3_OFFICIAL_URL}/vae",
                )
            ],
        )

    vram_gib = float(vram_mb) / 1024.0 if vram_mb and vram_mb > 0 else None
    chosen: dict[str, Any] | None = None
    fallback_choice: dict[str, Any] | None = None
    for denoiser in candidates:
        text_encoder = _pick_h3_text_encoder(
            clip_models, denoiser["te_tier"], denoiser["source"]
        )
        if text_encoder is None:
            continue
        for video_vae_name, video_vae_gib in video_vaes:
            total = (
                denoiser["gib"]
                + text_encoder["gib"]
                + video_vae_gib
                + H3_AUDIO_VAE[1]
                + H3_VRAM_OVERHEAD_GIB
            )
            option = {
                "variant": variant,
                "checkpoint": denoiser["name"],
                "quantization": denoiser["quantization"],
                "denoiser_loader": denoiser["loader"],
                "denoiser_gib": denoiser["gib"],
                "text_encoder": text_encoder["name"],
                "text_encoder_quantization": text_encoder["quantization"],
                "text_encoder_loader": text_encoder["loader"],
                "text_encoder_gib": text_encoder["gib"],
                "video_vae": video_vae_name,
                "video_vae_gib": video_vae_gib,
                "audio_vae": H3_AUDIO_VAE[0],
                "audio_vae_gib": H3_AUDIO_VAE[1],
                "estimated_vram_gib": round(total, 2),
                "estimated_vram_mb": int(round(total * 1024)),
                "vram_mb": int(vram_mb) if vram_mb else None,
                "fits_vram": (total <= vram_gib) if vram_gib else None,
                "model_stack": [
                    {
                        "role": "diffusion_model",
                        "name": denoiser["name"],
                        "quantization": denoiser["quantization"],
                        "variant": variant,
                    },
                    {
                        "role": "text_encoder",
                        "name": text_encoder["name"],
                        "quantization": text_encoder["quantization"],
                    },
                    {"role": "video_vae", "name": video_vae_name},
                    {"role": "audio_vae", "name": H3_AUDIO_VAE[0]},
                    {
                        "role": "sampler",
                        "sampler": "res_multistep",
                        "scheduler": "simple",
                    },
                ],
            }
            if vram_gib is None or total <= vram_gib:
                chosen = option
                break
            fallback_choice = option
        if chosen is not None:
            break

    if chosen is None:
        if fallback_choice is not None:
            chosen = fallback_choice
        else:
            raise H3ModelSelectionError(
                "A MiniMax H3 diffusion model is installed, but no compatible "
                "Qwen3-VL text encoder was found in ComfyUI/models/text_encoders/ "
                f"(expected one of {', '.join([n for n, _, _ in H3_SAFETENSORS_TEXT_ENCODERS] + [n for n, _ in H3_GGUF_TEXT_ENCODERS.values()])}).",
                missing_models=[
                    _h3_missing(
                        H3_GGUF_TEXT_ENCODERS["q4"][0],
                        "text_encoder",
                        "ComfyUI/models/text_encoders/",
                        H3_GGUF_URL,
                    ),
                    _h3_missing(
                        H3_SAFETENSORS_TEXT_ENCODERS[-1][0],
                        "text_encoder",
                        "ComfyUI/models/text_encoders/",
                        f"{H3_OFFICIAL_URL}/text_encoders",
                    ),
                ],
            )
    return chosen


def workflow_hash(workflow: dict[str, Any]) -> str:
    """Return a stable hash of the final workflow JSON submitted to ComfyUI."""
    payload = json.dumps(workflow, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def model_stack(
    workflow_key: str | None, inputs: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return bundled or caller-supplied model stack metadata."""
    if workflow_key:
        return [dict(item) for item in BUNDLED_MODEL_STACKS[workflow_key]]
    stack = inputs.get("workflow_model_stack")
    return stack if isinstance(stack, list) else []


def missing_models_payload(
    missing: list[str],
    *,
    workflow_key: str,
    workflow_name: str,
    operation: str | None = None,
) -> dict[str, Any]:
    """Build a machine-readable missing-model error payload."""
    stack_by_name = {
        item["name"]: item for item in BUNDLED_MODEL_STACKS.get(workflow_key, [])
    }
    items = []
    for name in missing:
        meta = dict(stack_by_name.get(name, {}))
        meta.setdefault("name", name)
        meta.setdefault("role", "unknown")
        meta.setdefault(
            "destination_hint", "ComfyUI/models/ matching the workflow node"
        )
        meta.setdefault("download_url", None)
        items.append(meta)

    return {
        "provider": "comfyui",
        "workflow": workflow_name,
        "operation": operation,
        "missing_models": items,
        "setup_offer": COMFYUI_SETUP_OFFER,
    }
