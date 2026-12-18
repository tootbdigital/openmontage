"""ComfyUI video generation via a local or remote ComfyUI server.

Supports text-to-video and image-to-video using WAN 2.2 14B with
4-step LightX2V LoRA acceleration.  Custom workflows are accepted
via the ``workflow_json`` input.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import requests

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)
from tools._comfyui.client import ComfyUIClient, ComfyUIError
from tools._comfyui.metadata import (
    BUNDLED_MODEL_STACKS,
    COMFYUI_SETUP_OFFER,
    H3ModelSelectionError,
    H3_QUANT_RUNGS,
    missing_models_payload,
    model_stack,
    resolve_h3_model_plan,
    workflow_hash,
)
from tools.video._shared import probe_output
from tools.video.minimax_h3_prompt import (
    DEFAULT_STYLE,
    H3PromptError,
    build_h3_prompt,
    h3_prompt_warnings,
)

_WORKFLOWS = Path(__file__).resolve().parent.parent / "_comfyui" / "workflows"

# Output node IDs in the bundled workflows
_T2V_OUTPUT_NODE = "16"
_I2V_OUTPUT_NODE = "108"

# Built-in local MiniMax H3 recipe (official ComfyUI graph + open weights).
_H3_OUTPUT_NODE = "16"
_H3_SAMPLER = "res_multistep"
_H3_SCHEDULER = "simple"
_H3_FPS = 24
_H3_DEFAULT_STEPS = 20
_H3_MIN_STEPS = 20
_H3_CANVAS_MULTIPLE = 32
_H3_MAX_SHORT_EDGE = 768
_H3_MAX_PIXELS = 768 * 1344
_H3_MIN_FRAMES = 124
_H3_MAX_FRAMES = 362
_H3_CONDITIONING_NODES = ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo")
_H3_OPERATION_VARIANTS = {
    "text_to_video": "fl2va",
    "image_to_video": "fl2va",
    "first_last_frame_to_video": "fl2va",
    "fl2va": "fl2va",
    "reference_to_video": "ref2va",
    "ref2va": "ref2va",
}


def h3_frame_length(
    duration: float | None = None, num_frames: int | None = None
) -> int:
    """Snap to H3's 17k+5 frame grid at 24 fps (5s = 124, 10s = 243)."""
    if num_frames is not None:
        raw = int(num_frames)
    else:
        seconds = float(duration) if duration is not None else 5.0
        raw = max(5, int(round(seconds * _H3_FPS)))
    frames = max(5, raw)
    frames += (5 - frames % 17) % 17
    while frames < _H3_MIN_FRAMES:
        frames += 17
    if frames > _H3_MAX_FRAMES:
        raise ValueError(
            f"MiniMax H3 open weights are trained on 5-15s clips "
            f"(17k+5 frames, {_H3_MIN_FRAMES}-{_H3_MAX_FRAMES} at 24 fps); "
            f"{raw} frames snaps to {frames}. Shorten the duration."
        )
    return frames


def h3_canvas(
    width: int | None = None,
    height: int | None = None,
    aspect_ratio: str = "16:9",
    megapixels: float = 0.4,
) -> tuple[int, int]:
    """Return a 32-aligned H3 canvas capped at the local 768p ceiling."""

    def snap(value: float) -> int:
        return max(_H3_CANVAS_MULTIPLE, int(round(float(value) / _H3_CANVAS_MULTIPLE)) * _H3_CANVAS_MULTIPLE)

    if width is None and height is None:
        numerator, _, denominator = str(aspect_ratio).partition(":")
        try:
            ratio = float(numerator) / float(denominator)
        except (ValueError, ZeroDivisionError):
            ratio = 16 / 9
        long_ratio = max(ratio, 1.0 / ratio)
        short = min(
            snap(math.sqrt(megapixels * 1_000_000 / long_ratio)),
            _H3_MAX_SHORT_EDGE,
        )
        long_edge = snap(short * long_ratio)
        w, h = (long_edge, short) if ratio >= 1 else (short, long_edge)
    elif width is None or height is None:
        raise ValueError(
            "MiniMax H3 local needs both width and height, or neither "
            "(omit both to derive 0.4 MP from aspect_ratio)."
        )
    else:
        w, h = snap(width), snap(height)
    if min(w, h) > _H3_MAX_SHORT_EDGE or w * h > _H3_MAX_PIXELS:
        raise ValueError(
            f"MiniMax H3 open weights cap the canvas at a 768px short edge "
            f"and {_H3_MAX_PIXELS} pixels; snapped {w}x{h} exceeds that. "
            "2K is hosted-only (H3-Regenerate-2K / hosted API)."
        )
    return w, h

# Models required by the bundled WAN 2.2 workflows
_REQUIRED_MODELS_COMMON = [
    "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
]
_REQUIRED_MODELS_I2V = [
    *_REQUIRED_MODELS_COMMON,
    "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
    "wan_2.1_vae.safetensors",
    "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
    "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
]
_REQUIRED_MODELS_T2V = [
    *_REQUIRED_MODELS_COMMON,
    "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
    "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
    "wan_2.1_vae.safetensors",
    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
]

_RESOURCE_PROFILES = {
    "provider_floor": {
        "vram_mb": 8000,
        "ram_mb": 16000,
        "applies_to": (
            "ComfyUI provider availability and low-VRAM custom workflows. "
            "Actual requirements depend on workflow_json/workflow_path."
        ),
    },
    "bundled_wan22_14b_fp8": {
        "vram_mb": 16000,
        "ram_mb": 32000,
        "applies_to": (
            "Bundled WAN 2.2 14B FP8 T2V/I2V workflows. This is not a "
            "ComfyUI provider-wide requirement."
        ),
    },
    "low_vram_custom_workflows": {
        "vram_mb": "8000-12000",
        "ram_mb": "16000-32000",
        "examples": [
            "Wan 2.1 1.3B",
            "LTX-Video / LTXV FP8 or quantized workflows",
            "Wan 2.2 GGUF / quantized community workflows",
        ],
    },
    "minimax_h3_local": {
        "vram_mb": "24000-128000",
        "ram_mb": "32000-128000",
        "applies_to": (
            "Built-in local MiniMax H3 workflow. Auto-selects the highest GGUF "
            "quant / Comfy-Org checkpoint that fits the GPU alongside the "
            "Qwen3-VL text encoder and both VAEs. Q8_0 (20 GiB) + Q4_K_M "
            "encoder (17 GiB) fit a 128 GB GPU without offload; a 24 GB GPU "
            "falls back to Q2_K-class denoiser with offload."
        ),
    },
}


class ComfyUIVideo(BaseTool):
    name = "comfyui_video"
    version = "0.2.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "comfyui"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU

    dependencies = []
    setup_offer = COMFYUI_SETUP_OFFER
    install_instructions = (
        "Start a ComfyUI server and set COMFYUI_SERVER_URL "
        "(default http://localhost:8188).\n"
        "Bundled local WAN requires WAN 2.2 models and LightX2V LoRAs. Local "
        "MiniMax H3 requires its official model stack and exported API workflow.\n"
        "Gemini Omni, Seedance 2.5, and MiniMax H3 Partner Nodes require a "
        "logged-in Comfy account, credits, and network access.\n"
        "Running a separate ComfyUI instance for video? Set COMFYUI_VIDEO_SERVER_URL "
        "instead -- it takes priority over COMFYUI_SERVER_URL for this tool only."
    )
    agent_skills = [
        "comfyui",
        "gemini-omni",
        "seedance-2-5",
        "minimax-h3",
        "ai-video-gen",
        "ltx2",
    ]

    capabilities = ["text_to_video", "image_to_video"]
    supports = {
        "seed": True,
        "reference_image": True,
        "custom_workflow": True,
        "custom_output_node": True,
        "offline": True,
        "gemini_omni_flash_partner_node": True,
        "seedance_2_5_partner_node": True,
        "minimax_h3_partner_node": True,
        "minimax_h3_local_weights": True,
        "minimax_h3_local_builtin_workflow": True,
    }
    best_for = [
        "local GPU video generation without API costs",
        "Blackwell / DGX Spark hardware where diffusers is unsupported",
        "image-to-video with WAN 2.2 14B (4-step accelerated)",
        "text-to-video with WAN 2.2 14B (4-step accelerated)",
        "custom low-VRAM ComfyUI workflows on 8GB-12GB GPUs",
        "ComfyUI Partner Node workflows for Gemini Omni Flash, Seedance 2.5, and MiniMax H3",
        "open-weight MiniMax H3 custom workflows with native stereo audio",
    ]
    not_good_for = [
        "setups without a running ComfyUI server",
        "CPU-only machines",
        "running the bundled WAN 2.2 14B FP8 workflows on GPUs below 16GB VRAM",
    ]
    fallback = "wan_video"
    fallback_tools = ["wan_video", "hunyuan_video", "ltx_video_local", "kling_video"]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": "Text prompt for video generation",
            },
            "operation": {
                "type": "string",
                "enum": [
                    "text_to_video",
                    "image_to_video",
                    "first_last_frame_to_video",
                    "reference_to_video",
                ],
                "default": "text_to_video",
            },
            "model_family": {
                "type": "string",
                "enum": [
                    "wan2.2",
                    "gemini_omni_flash",
                    "seedance_2.5",
                    "minimax_h3_api",
                    "minimax_h3_local",
                    "ltx_2.5_local",
                ],
                "default": "wan2.2",
                "description": (
                    "Built-in execution family. The *_api/hosted families use "
                    "ComfyUI Partner Nodes and credits. minimax_h3_local builds "
                    "the official H3-Base graph on the fly (fl2va or ref2va "
                    "chosen from the task) and still accepts workflow_json/"
                    "workflow_path for a custom graph."
                ),
            },
            "reference_image_path": {
                "type": "string",
                "description": "Local path to reference image (for image_to_video)",
            },
            "reference_image_url": {
                "type": "string",
                "description": "URL of reference image (for image_to_video, downloaded first)",
            },
            "last_image_path": {
                "type": "string",
                "description": (
                    "Local path to the last frame (MiniMax H3 fl2va, or L2VA "
                    "when given without a first frame)."
                ),
            },
            "reference_image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Up to 9 local reference images for MiniMax H3 ref2va "
                    "(operation reference_to_video). Reference them in the "
                    "prompt as <Picture 1>, <Picture 2>..."
                ),
            },
            "script": {
                "type": "object",
                "description": (
                    "OpenMontage script artifact. MiniMax H3 local converts its "
                    "sections into official shot blocks and voiceover dialogue."
                ),
            },
            "scene_plan": {
                "type": "object",
                "description": (
                    "OpenMontage scene_plan artifact. MiniMax H3 local converts "
                    "scenes into official shot blocks (pair with script for "
                    "voiceover)."
                ),
            },
            "shots": {
                "type": "array",
                "items": {"type": "object"},
                "description": (
                    "Explicit structured shots for MiniMax H3 local: "
                    "description, start_seconds (shot 2+), camera, speaker, "
                    "dialogue, language, voiceover."
                ),
            },
            "language": {"type": "string", "default": "English"},
            "style": {
                "type": "string",
                "description": "Style phrase opening [Shot 1] for MiniMax H3 local.",
            },
            "soundscape": {
                "type": "string",
                "description": "overall_soundscape text for MiniMax H3 local.",
            },
            "music": {
                "type": "string",
                "description": "non_diegetic_music text for MiniMax H3 local (default N/A).",
            },
            "silent": {"type": "boolean", "default": False},
            "h3_variant": {
                "type": "string",
                "enum": ["auto", "fl2va", "ref2va"],
                "default": "auto",
                "description": (
                    "MiniMax H3 checkpoint task. auto picks fl2va for text/first/"
                    "last-frame work and ref2va when reference inputs are given."
                ),
            },
            "h3_quant": {
                "type": "string",
                "description": (
                    "MiniMax H3 local quant rung (e.g. Q8_0, Q4_K, Q2_K) or "
                    "exact filename. Default auto picks the highest installed "
                    "quant that fits the GPU."
                ),
            },
            "steps": {
                "type": "integer",
                "description": (
                    "Sampling steps for MiniMax H3 local. Minimum 20; the 4/8 "
                    "step turbo recipe needs an explicit LoRA custom workflow."
                ),
            },
            "cfg": {
                "type": "number",
                "description": "Must be 1.0 for MiniMax H3 (distilled, CFG-free).",
            },
            "width": {
                "type": "integer",
                "default": 832,
                "description": "T2V default 832, I2V default 640",
            },
            "height": {
                "type": "integer",
                "default": 480,
                "description": "T2V default 480, I2V default 640",
            },
            "num_frames": {
                "type": "integer",
                "default": 81,
                "description": "81 frames = 5s at 16fps",
            },
            "duration": {
                "type": "integer",
                "minimum": 3,
                "maximum": 30,
                "default": 5,
                "description": "Partner Node duration; bundled WAN still uses num_frames.",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                "default": "16:9",
            },
            "resolution": {
                "type": "string",
                "enum": ["480p", "720p", "768P", "2K"],
                "default": "720p",
            },
            "generate_audio": {"type": "boolean", "default": True},
            "seed": {"type": "integer", "description": "Random if omitted"},
            "output_path": {"type": "string", "description": "Where to save the video"},
            "workflow_json": {
                "type": "string",
                "description": "Optional full ComfyUI workflow JSON. Requires output_node.",
            },
            "workflow_path": {
                "type": "string",
                "description": "Optional path to a ComfyUI workflow JSON file. Requires output_node.",
            },
            "output_node": {
                "type": "string",
                "description": "ComfyUI output node ID for custom workflow_json/workflow_path.",
            },
            "workflow_name": {
                "type": "string",
                "description": "Optional human-readable provenance label for a custom workflow.",
            },
            "workflow_model": {
                "type": "string",
                "description": "Optional model/provenance label for a custom workflow.",
            },
            "workflow_model_stack": {
                "type": "array",
                "description": (
                    "Optional provenance metadata for custom workflow dependencies. "
                    "Items should include name, role, quantization, scheduler, "
                    "and LoRA strengths when known."
                ),
                "items": {"type": "object"},
            },
            "timeout_seconds": {
                "type": "integer",
                "description": (
                    "How long to wait for the ComfyUI job to finish before giving up. "
                    "Default 3600s (1hr) covers slow/local GPUs and non-accelerated "
                    "custom workflows; raise it further for large frame counts or "
                    "high resolutions. On timeout the job is NOT cancelled server-side "
                    "and the error's data.prompt_id can be passed back via "
                    "resume_prompt_id to keep waiting without resubmitting."
                ),
            },
            "resume_prompt_id": {
                "type": "string",
                "description": (
                    "A prompt_id from a previous timed-out call (see error data on "
                    "timeout). Skips resubmission and just resumes waiting/downloading."
                ),
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=16000,
        vram_mb=8000,
        disk_mb=2000,
        network_required=False,
    )
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=["timeout"])
    idempotency_key_fields = [
        "prompt",
        "operation",
        "width",
        "height",
        "num_frames",
        "seed",
    ]
    side_effects = ["writes video file to output_path"]
    user_visible_verification = [
        "Watch generated clip for motion coherence and artifacts"
    ]

    def __init__(self) -> None:
        self._client = ComfyUIClient(capability="video")
        self._last_progress_log = 0.0

    def _log_progress(self, data: dict) -> None:
        """Print a throttled progress line for long video renders.

        Video jobs can run for tens of minutes; without this the process
        looks hung. Throttled to once per 10s since ComfyUI pushes a
        ``progress`` event per sampling step, which would otherwise flood
        stdout on fast GPUs.
        """
        now = time.monotonic()
        if now - self._last_progress_log < 10:
            return
        self._last_progress_log = now
        value, max_value = data.get("value"), data.get("max")
        if value is not None and max_value:
            print(f"[comfyui_video] step {value}/{max_value}")

    def get_status(self) -> ToolStatus:
        if not self._client.is_available():
            return ToolStatus.UNAVAILABLE
        statuses = self.operation_statuses()
        if any(status == "available" for status in statuses.values()):
            return ToolStatus.AVAILABLE
        if statuses:
            return ToolStatus.DEGRADED
        return ToolStatus.UNAVAILABLE

    def operation_statuses(self) -> dict[str, str]:
        """Return per-operation readiness for selector routing and preflight."""
        if not self._client.is_available():
            return {
                "text_to_video": "unavailable",
                "image_to_video": "unavailable",
            }

        _, missing_t2v = self._client.check_models(_REQUIRED_MODELS_T2V)
        _, missing_i2v = self._client.check_models(_REQUIRED_MODELS_I2V)
        return {
            "text_to_video": "available" if not missing_t2v else "degraded",
            "image_to_video": "available" if not missing_i2v else "degraded",
        }

    def is_operation_available(self, operation: str) -> bool:
        if operation not in {"text_to_video", "image_to_video"}:
            return False
        return self.operation_statuses().get(operation) == "available"

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["operation_statuses"] = self.operation_statuses()
        info["resource_profiles"] = _RESOURCE_PROFILES
        info["setup_offer"] = self.setup_offer
        info["bundled_model_stacks"] = {
            "text_to_video": BUNDLED_MODEL_STACKS["wan22-t2v-4step"],
            "image_to_video": BUNDLED_MODEL_STACKS["wan22-i2v-4step"],
            "minimax_h3_local": BUNDLED_MODEL_STACKS["minimax-h3-local"],
        }
        info["minimax_h3_local"] = {
            "quant_rungs": {
                variant: [rung for rung, _, _ in rungs]
                for variant, rungs in H3_QUANT_RUNGS.items()
            },
            "defaults": {
                "cfg": 1.0,
                "steps": _H3_DEFAULT_STEPS,
                "sampler": _H3_SAMPLER,
                "scheduler": _H3_SCHEDULER,
                "fps": _H3_FPS,
                "canvas_default_mp": 0.4,
                "canvas_default_16x9": list(h3_canvas()),
                "frame_grid": "17k+5 (124 = 5s, 243 = 10s)",
                "max_short_edge": _H3_MAX_SHORT_EDGE,
            },
            "prompt_format": "H3-Base three-field prompt (see minimax_h3_prompt tool)",
        }
        info["resource_profile_note"] = (
            "The top-level resource_profile is a ComfyUI provider floor, not a "
            "promise that every workflow fits 8GB VRAM. Bundled WAN 2.2 14B FP8 "
            "workflows recommend 16GB VRAM; custom low-VRAM workflows can target "
            "8GB-12GB depending on model, quantization, resolution, and frame count."
        )
        info["execution_modes"] = {
            "wan2.2": {
                "hosted": False,
                "network_required": False,
                "cost": "local compute",
            },
            "minimax_h3_local": {
                "hosted": False,
                "network_required": False,
                "cost": "local compute",
            },
            "gemini_omni_flash": {
                "hosted": True,
                "network_required": True,
                "billing": "ComfyUI Partner Node credits",
            },
            "seedance_2.5": {
                "hosted": True,
                "network_required": True,
                "billing": "ComfyUI Partner Node credits",
            },
            "minimax_h3_api": {
                "hosted": True,
                "network_required": True,
                "billing": "ComfyUI Partner Node credits",
            },
        }
        return info

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        family = str(inputs.get("model_family", "wan2.2"))
        duration = float(inputs.get("duration", 5))
        if family == "gemini_omni_flash":
            return round(0.146 * duration, 4)
        if family == "seedance_2.5":
            rate = 0.1483 if inputs.get("resolution", "720p") == "480p" else 0.3333
            return round(rate * duration, 4)
        if family == "minimax_h3_api":
            rate = 0.1287 if inputs.get("resolution", "768P") == "768P" else 0.1859
            return round(rate * duration, 4)
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        operation = inputs.get("operation", "text_to_video")
        if operation == "image_to_video":
            return 210.0  # ~3.5 min
        return 240.0  # ~4 min

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        custom_workflow = bool(
            inputs.get("workflow_json") or inputs.get("workflow_path")
        )
        model_family = str(inputs.get("model_family", "wan2.2"))
        partner_nodes = {
            "gemini_omni_flash": "GeminiVideoOmni",
            "seedance_2.5": "ByteDance2TextToVideoNode",
            "minimax_h3_api": "MinimaxHailuo03TextToVideoNode",
        }
        if model_family == "ltx_2.5_local" and not custom_workflow:
            return ToolResult(
                success=False,
                error="LTX-2.5 local requires an installed model stack and an exported ComfyUI API workflow via workflow_path/workflow_json plus output_node. No older LTX or WAN fallback is performed.",
                data={"model": "LTX-2.5", "setup_required": True},
            )
        if (
            model_family in partner_nodes
            and inputs.get("operation", "text_to_video") != "text_to_video"
        ):
            return ToolResult(
                success=False,
                error=(
                    f"Built-in {model_family} Partner Node execution currently supports "
                    "text_to_video; use an official ComfyUI custom workflow for other modes."
                ),
            )
        if custom_workflow and not inputs.get("output_node"):
            return ToolResult(
                success=False,
                error=(
                    "Custom ComfyUI workflows require output_node so OpenMontage "
                    "knows which ComfyUI node to download artifacts from."
                ),
            )

        h3_local_builtin = model_family == "minimax_h3_local" and not custom_workflow
        h3_variant: str | None = None
        h3_settings: dict[str, Any] | None = None
        h3_prompt: str | None = None
        if h3_local_builtin:
            try:
                h3_variant = self._h3_variant(inputs)
                h3_settings = self._h3_settings(inputs, h3_variant)
                h3_prompt = self._h3_prompt_for(
                    inputs,
                    self._h3_alignment_mode(inputs, h3_variant),
                    h3_settings["duration_seconds"],
                )
            except (H3PromptError, ValueError) as exc:
                return ToolResult(
                    success=False,
                    error=str(exc),
                    data={
                        "provider": "comfyui",
                        "model": "MiniMax-H3",
                        "errors": getattr(exc, "errors", [str(exc)]),
                    },
                )

        if not self._client.is_available():
            return ToolResult(
                success=False,
                error=self._client.unavailable_reason(),
            )

        operation = inputs.get("operation", "text_to_video")

        if not custom_workflow and model_family == "wan2.2":
            required = (
                _REQUIRED_MODELS_I2V
                if operation == "image_to_video"
                else _REQUIRED_MODELS_T2V
            )
            _, missing = self._client.check_models(required)
            if missing:
                workflow_key = (
                    "wan22-i2v-4step"
                    if operation == "image_to_video"
                    else "wan22-t2v-4step"
                )
                return ToolResult(
                    success=False,
                    data=missing_models_payload(
                        missing,
                        workflow_key=workflow_key,
                        workflow_name=f"{workflow_key}.json",
                        operation=operation,
                    ),
                    error=(
                        f"ComfyUI server is running but missing models for {operation}: "
                        f"{', '.join(missing)}.\n"
                        f"See data.missing_models for destination hints and download URLs."
                    ),
                )
        start = time.time()
        seed = inputs.get("seed") or ComfyUIClient.random_seed()
        output_path = Path(
            inputs.get("output_path", f"comfyui_video_{operation}_{seed}.mp4")
        )

        h3_plan: dict[str, Any] | None = None
        h3_custom_warnings: list[str] = []
        try:
            if h3_local_builtin:
                assert h3_variant is not None and h3_settings is not None and h3_prompt is not None
                try:
                    h3_plan = resolve_h3_model_plan(
                        self._client.list_models(),
                        h3_variant,
                        requested_quant=inputs.get("h3_quant"),
                        vram_mb=self._client.gpu_vram_mb(),
                    )
                except H3ModelSelectionError as exc:
                    return ToolResult(
                        success=False,
                        error=str(exc),
                        data={
                            "provider": "comfyui",
                            "model": "MiniMax-H3",
                            "missing_models": exc.missing_models,
                        },
                    )
                self._require_h3_nodes(h3_plan)
                workflow, output_node = self._build_h3_local_workflow(
                    inputs,
                    seed,
                    output_path,
                    h3_variant,
                    h3_settings,
                    h3_plan,
                    h3_prompt,
                )
            elif custom_workflow:
                workflow = self._load_custom_workflow(inputs)
                output_node = str(inputs["output_node"])
                if model_family == "minimax_h3_local":
                    errors, h3_custom_warnings = self._validate_h3_custom_workflow(
                        workflow, inputs
                    )
                    if errors:
                        return ToolResult(
                            success=False,
                            error=(
                                "MiniMax H3 custom workflow settings need fixing: "
                                + "; ".join(errors)
                            ),
                            data={
                                "provider": "comfyui",
                                "model": "MiniMax-H3",
                                "errors": errors,
                                "warnings": h3_custom_warnings,
                            },
                        )
                    if self._has_h3_conditioning_node(workflow):
                        try:
                            custom_duration = (
                                float(inputs["duration"])
                                if inputs.get("duration") is not None
                                else 5.0
                            )
                            h3_prompt = self._h3_prompt_for(
                                inputs,
                                self._h3_custom_alignment_mode(workflow, inputs),
                                custom_duration,
                            )
                        except (H3PromptError, ValueError) as exc:
                            return ToolResult(
                                success=False,
                                error=str(exc),
                                data={
                                    "provider": "comfyui",
                                    "model": "MiniMax-H3",
                                    "errors": getattr(exc, "errors", [str(exc)]),
                                },
                            )
                        for node in workflow.values():
                            if node.get("class_type") in _H3_CONDITIONING_NODES:
                                node.setdefault("inputs", {})["prompt"] = h3_prompt
            elif model_family in partner_nodes:
                node_class = partner_nodes[model_family]
                if not self._client.has_node(node_class):
                    raise ComfyUIError(
                        f"ComfyUI server does not expose {node_class}; update ComfyUI "
                        "and enable Partner Nodes. These are hosted API nodes, not offline models."
                    )
                workflow, output_node = self._build_partner_t2v(
                    inputs, seed, output_path, model_family
                )
            elif operation == "image_to_video":
                workflow, output_node = self._build_i2v(inputs, seed, output_path)
            else:
                workflow, output_node = self._build_t2v(inputs, seed, output_path)

            provenance = self._workflow_provenance(
                inputs,
                custom_workflow,
                output_node,
                operation,
                workflow,
                model_family,
                h3_plan=h3_plan,
                h3_settings=h3_settings,
            )
            paths = self._client.generate(
                workflow,
                output_node=output_node,
                dest=output_path,
                timeout=inputs.get("timeout_seconds", 3600),
                interval=10,
                resume_prompt_id=inputs.get("resume_prompt_id"),
                on_progress=self._log_progress,
            )

        except ComfyUIError as exc:
            data = {"prompt_id": exc.prompt_id} if exc.prompt_id else {}
            if exc.prompt_id:
                error_msg = (
                    f"{exc}\n\nThis job was NOT cancelled and is very likely still "
                    f"running server-side. To recover it without resubmitting, call "
                    f"execute() again with resume_prompt_id={exc.prompt_id!r} "
                    f"(and a longer timeout_seconds if it needs more time), or poll "
                    f"GET {{COMFYUI_SERVER_URL}}/history/{exc.prompt_id} directly."
                )
            else:
                error_msg = str(exc)
            return ToolResult(success=False, error=error_msg, data=data)
        except Exception as exc:
            return ToolResult(
                success=False, error=f"ComfyUI video generation failed: {exc}"
            )

        model_name = self._model_name(inputs, custom_workflow, h3_plan)
        partner_execution = model_family in partner_nodes and not custom_workflow
        prompt_used = h3_prompt if h3_prompt is not None else inputs.get("prompt")
        result_data: dict[str, Any] = {
            "provider": "comfyui",
            "model": model_name,
            "prompt": prompt_used,
            "operation": operation,
            "output": str(paths[0]),
            "format": "mp4",
            "workflow_provenance": provenance,
            "hosted": partner_execution,
            "network_required": partner_execution,
        }
        if h3_custom_warnings:
            result_data["warnings"] = h3_custom_warnings
        if h3_local_builtin and h3_settings is not None and h3_plan is not None:
            result_data.update(
                {
                    "width": h3_settings["width"],
                    "height": h3_settings["height"],
                    "num_frames": h3_settings["num_frames"],
                    "fps": _H3_FPS,
                    "duration_seconds": h3_settings["duration_seconds"],
                    "h3_settings": h3_settings,
                    "h3_model_plan": {
                        key: h3_plan[key]
                        for key in (
                            "variant",
                            "checkpoint",
                            "quantization",
                            "text_encoder",
                            "video_vae",
                            "audio_vae",
                            "estimated_vram_mb",
                            "vram_mb",
                            "fits_vram",
                        )
                    },
                }
            )
            if h3_prompt:
                result_data["prompt_warnings"] = h3_prompt_warnings(
                    h3_prompt, duration=h3_settings["duration_seconds"]
                )
        elif partner_execution:
            result_data.update(
                {
                    "duration_seconds": int(inputs.get("duration", 5)),
                    "fps": 24,
                    "aspect_ratio": inputs.get("aspect_ratio", "16:9"),
                    "resolution": inputs.get("resolution", "720p"),
                    "billing": "ComfyUI Partner Node credits",
                }
            )
        else:
            width = inputs.get("width", 832 if operation == "text_to_video" else 640)
            height = inputs.get("height", 480 if operation == "text_to_video" else 640)
            num_frames = inputs.get("num_frames", 81)
            result_data.update(
                {
                    "width": width,
                    "height": height,
                    "num_frames": num_frames,
                    "fps": 16,
                    "duration_seconds": round(num_frames / 16, 2),
                }
            )
        wall = round(time.time() - start, 3)
        comfy_timing = dict(getattr(self._client, "last_timing", None) or {})
        exec_s = comfy_timing.get("comfy_prompt_exec_s")
        overhead = wall
        if isinstance(exec_s, (int, float)):
            overhead = round(max(0.0, wall - float(exec_s)), 3)
        result_data["timing"] = {
            **comfy_timing,
            "client_overhead_s": overhead,
            "wall_s": wall,
        }


        result_data.update(self._probe_media(paths[0]))
        return ToolResult(
            success=True,
            data=result_data,
            artifacts=[str(p) for p in paths],
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=round(time.time() - start, 2),
            seed=seed,
            model=model_name,
        )

    # ------------------------------------------------------------------
    # MiniMax H3 local helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _h3_variant(inputs: dict[str, Any]) -> str:
        operation = str(inputs.get("operation") or "text_to_video")
        if operation not in _H3_OPERATION_VARIANTS:
            raise ValueError(
                f"MiniMax H3 local does not support operation {operation!r}; "
                f"use one of {', '.join(sorted(_H3_OPERATION_VARIANTS))}"
            )
        plural_refs = bool(
            inputs.get("reference_image_paths")
            or inputs.get("reference_video_paths")
            or inputs.get("reference_audio_paths")
        )
        if inputs.get("reference_video_paths") or inputs.get("reference_audio_paths"):
            raise ValueError(
                "MiniMax H3 local built-in builder wires image references only; "
                "pass reference video/audio through a custom workflow_json or use "
                "the hosted H3 routes"
            )
        if plural_refs and _H3_OPERATION_VARIANTS[operation] != "ref2va":
            raise ValueError(
                "reference_image_paths / reference videos / reference audio need "
                "operation='reference_to_video' (ref2va checkpoint)"
            )
        has_reference_task = _H3_OPERATION_VARIANTS[operation] == "ref2va" or bool(
            inputs.get("reference_video_paths")
            or inputs.get("reference_audio_paths")
        )
        expected = "ref2va" if has_reference_task else "fl2va"
        explicit = str(inputs.get("h3_variant") or "auto").lower()
        if explicit != "auto":
            if explicit not in {"fl2va", "ref2va"}:
                raise ValueError(
                    f"h3_variant must be 'auto', 'fl2va' or 'ref2va' (got {explicit!r})"
                )
            if explicit != expected:
                raise ValueError(
                    f"MiniMax H3 checkpoint mismatch: h3_variant={explicit!r} but "
                    f"operation {operation!r} needs {expected!r}. fl2va is the "
                    "text/first+last-frame checkpoint and ref2va is the "
                    "reference-conditioned checkpoint; ComfyUI fails silently "
                    "when the wrong one is loaded."
                )
            return explicit
        return expected

    @staticmethod
    def _h3_settings(inputs: dict[str, Any], variant: str) -> dict[str, Any]:
        steps_raw = inputs.get(
            "steps", inputs.get("num_inference_steps", _H3_DEFAULT_STEPS)
        )
        try:
            steps = int(steps_raw)
        except (TypeError, ValueError):
            raise ValueError(f"MiniMax H3 local steps must be an integer (got {steps_raw!r})")
        if steps < _H3_MIN_STEPS:
            raise ValueError(
                f"MiniMax H3 local requires at least {_H3_MIN_STEPS} sampling "
                f"steps (got {steps}). 4/8-step turbo results depend on a turbo "
                "LoRA and a custom workflow; the built-in H3-Base graph is not "
                "trained for 8 steps."
            )
        cfg_raw = inputs.get("cfg", inputs.get("guidance", 1.0))
        try:
            cfg = float(cfg_raw)
        except (TypeError, ValueError):
            raise ValueError(f"MiniMax H3 local cfg must be a number (got {cfg_raw!r})")
        if abs(cfg - 1.0) > 1e-6:
            raise ValueError(
                f"MiniMax H3 is distilled and CFG-free: cfg/guidance must be 1.0 "
                f"(got {cfg:g}). Values above 1.0 abort the base model."
            )
        resolution = inputs.get("resolution")
        if resolution is not None and str(resolution).strip().lower() == "2k":
            raise ValueError(
                "MiniMax H3 local open weights cap at 768p (short edge <= 768, "
                "max 768x1344). 2K is hosted-only (H3-Regenerate-2K / hosted API)."
            )
        if variant == "fl2va" and str(inputs.get("operation") or "") == "first_last_frame_to_video":
            first = (
                inputs.get("reference_image_path")
                or inputs.get("reference_image_url")
                or inputs.get("first_frame_image")
            )
            last = inputs.get("last_image_path") or inputs.get("last_frame_image")
            if not (first and last):
                raise ValueError(
                    "operation='first_last_frame_to_video' needs "
                    "reference_image_path (first frame) and last_image_path (last frame)"
                )
        num_frames = h3_frame_length(inputs.get("duration"), inputs.get("num_frames"))
        width, height = h3_canvas(
            inputs.get("width"),
            inputs.get("height"),
            str(inputs.get("aspect_ratio") or "16:9"),
        )
        return {
            "variant": variant,
            "steps": steps,
            "cfg": 1.0,
            "sampler": _H3_SAMPLER,
            "scheduler": _H3_SCHEDULER,
            "denoise": 1.0,
            "fps": _H3_FPS,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "duration_seconds": round(num_frames / _H3_FPS, 3),
        }

    @staticmethod
    def _h3_alignment_mode(inputs: dict[str, Any], variant: str) -> str:
        if variant == "ref2va":
            return "ref2va"
        first = (
            inputs.get("reference_image_path")
            or inputs.get("reference_image_url")
            or inputs.get("first_frame_image")
        )
        last = inputs.get("last_image_path") or inputs.get("last_frame_image")
        if first and last:
            return "fl2va"
        if first:
            return "i2va"
        if last:
            return "l2va"
        return "t2va"

    @staticmethod
    def _h3_prompt_for(
        inputs: dict[str, Any], alignment_mode: str, duration: float | None
    ) -> str:
        script = inputs.get("script") if isinstance(inputs.get("script"), dict) else None
        scene_plan = (
            inputs.get("scene_plan")
            if isinstance(inputs.get("scene_plan"), dict)
            else None
        )
        shots = inputs.get("shots") if isinstance(inputs.get("shots"), list) else None
        idea = inputs.get("prompt")
        structured = any((script, scene_plan, shots))
        if not structured and not (isinstance(idea, str) and idea.strip()):
            raise H3PromptError(
                "MiniMax H3 local needs a prompt, script, scene_plan or shots"
            )
        style = inputs["style"] if "style" in inputs else DEFAULT_STYLE
        return build_h3_prompt(
            idea=None if structured else idea,
            script=script,
            scene_plan=scene_plan,
            shots=shots,
            soundscape=inputs.get("soundscape"),
            music=inputs.get("music"),
            style=style,
            language=str(inputs.get("language") or "English"),
            duration=float(duration) if duration is not None else None,
            silent=bool(inputs.get("silent", False)),
            alignment_mode=alignment_mode,
        )

    def _require_h3_nodes(self, plan: dict[str, Any]) -> None:
        conditioning = (
            "MiniMaxH3ReferenceToVideo"
            if plan["variant"] == "ref2va"
            else "MiniMaxH3ImageToVideo"
        )
        required = {
            conditioning,
            "VAELoader",
            "KSamplerSelect",
            "BasicScheduler",
            "BasicGuider",
            "RandomNoise",
            "SamplerCustomAdvanced",
            "VAEDecode",
            "VAEDecodeAudio",
            "CreateVideo",
            "SaveVideo",
        }
        if plan["denoiser_loader"] == "UnetLoaderGGUF":
            required.add("UnetLoaderGGUF")
        if plan["text_encoder_loader"] == "CLIPLoaderGGUF":
            required.add("CLIPLoaderGGUF")
        missing = sorted(
            node for node in required if not self._client.has_node(node)
        )
        if not missing:
            return
        hint = " Update ComfyUI to >=0.30.0 for the MiniMax H3 nodes."
        if any(n in {"UnetLoaderGGUF", "CLIPLoaderGGUF"} for n in missing):
            hint += (
                " Install the ComfyUI-GGUF custom node for .gguf weights, or "
                "install the Comfy-Org safetensors checkpoints instead."
            )
        raise ComfyUIError(
            "ComfyUI server is missing node classes required for local MiniMax "
            f"H3: {', '.join(missing)}.{hint}"
        )

    def _build_h3_local_workflow(
        self,
        inputs: dict[str, Any],
        seed: int,
        output_path: Path,
        variant: str,
        settings: dict[str, Any],
        plan: dict[str, Any],
        prompt_text: str,
    ) -> tuple[dict[str, Any], str]:
        first_path = inputs.get("reference_image_path") or inputs.get("first_frame_image")
        if not first_path and inputs.get("reference_image_url"):
            resp = requests.get(inputs["reference_image_url"], timeout=60)
            resp.raise_for_status()
            first_path = str(output_path.with_suffix(".h3_first.png"))
            Path(first_path).parent.mkdir(parents=True, exist_ok=True)
            Path(first_path).write_bytes(resp.content)
        last_path = inputs.get("last_image_path") or inputs.get("last_frame_image")

        workflow: dict[str, Any] = {
            "1": {
                "class_type": plan["denoiser_loader"],
                "inputs": {"unet_name": plan["checkpoint"]},
            },
            "2": {
                "class_type": plan["text_encoder_loader"],
                "inputs": {"clip_name": plan["text_encoder"], "type": "minimax"},
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": plan["video_vae"]},
            },
            "4": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": plan["audio_vae"]},
            },
            "6": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": _H3_SAMPLER},
            },
            "7": {
                "class_type": "BasicScheduler",
                "inputs": {
                    "model": ["1", 0],
                    "scheduler": _H3_SCHEDULER,
                    "steps": settings["steps"],
                    "denoise": settings["denoise"],
                },
            },
            "8": {
                "class_type": "BasicGuider",
                "inputs": {"model": ["1", 0], "conditioning": ["5", 0]},
            },
            "9": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": seed},
            },
            "12": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["9", 0],
                    "guider": ["8", 0],
                    "sampler": ["6", 0],
                    "sigmas": ["7", 0],
                    "latent_image": ["5", 1],
                },
            },
            "13": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["12", 0], "vae": ["3", 0]},
            },
            "14": {
                "class_type": "VAEDecodeAudio",
                "inputs": {"samples": ["12", 0], "vae": ["4", 0]},
            },
            "15": {
                "class_type": "CreateVideo",
                "inputs": {"images": ["13", 0], "audio": ["14", 0], "fps": _H3_FPS},
            },
            "16": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["15", 0],
                    "filename_prefix": f"video/{output_path.stem}",
                    "format": "auto",
                    "codec": "auto",
                },
            },
        }
        if plan["denoiser_loader"] == "UNETLoader":
            workflow["1"]["inputs"]["weight_dtype"] = "default"
        if plan["text_encoder_loader"] == "CLIPLoader":
            workflow["2"]["inputs"]["device"] = "default"

        if variant == "ref2va":
            ref_paths = [str(p) for p in (inputs.get("reference_image_paths") or [])]
            if not ref_paths and inputs.get("reference_image_path"):
                ref_paths = [str(inputs["reference_image_path"])]
            if len(ref_paths) > 9:
                raise ValueError("MiniMax H3 ref2va accepts at most 9 reference images")
            cond_inputs: dict[str, Any] = {
                "clip": ["2", 0],
                "vae": ["3", 0],
                "audio_vae": ["4", 0],
                "prompt": prompt_text,
                "width": settings["width"],
                "height": settings["height"],
                "length": settings["num_frames"],
                "ref_image_size": "match",
            }
            for index, ref_path in enumerate(ref_paths):
                node_id = str(20 + index)
                upload_name = (
                    f"om_h3_ref_{index + 1}_{output_path.stem}"
                    f"{Path(ref_path).suffix or '.png'}"
                )
                server_name = self._client.upload_image(Path(ref_path), upload_name)
                workflow[node_id] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": server_name},
                }
                cond_inputs[f"ref_images.ref_image_{index}"] = [node_id, 0]
            workflow["5"] = {
                "class_type": "MiniMaxH3ReferenceToVideo",
                "inputs": cond_inputs,
            }
        else:
            cond_inputs = {
                "clip": ["2", 0],
                "vae": ["3", 0],
                "prompt": prompt_text,
                "width": settings["width"],
                "height": settings["height"],
                "length": settings["num_frames"],
            }
            if first_path:
                server_name = self._client.upload_image(
                    Path(first_path),
                    f"om_h3_first_{output_path.stem}{Path(first_path).suffix or '.png'}",
                )
                workflow["10"] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": server_name},
                }
                cond_inputs["first_frame"] = ["10", 0]
            if last_path:
                server_name = self._client.upload_image(
                    Path(last_path),
                    f"om_h3_last_{output_path.stem}{Path(last_path).suffix or '.png'}",
                )
                workflow["11"] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": server_name},
                }
                cond_inputs["last_frame"] = ["11", 0]
            workflow["5"] = {
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": cond_inputs,
            }
        return workflow, _H3_OUTPUT_NODE

    @staticmethod
    def _has_h3_conditioning_node(workflow: dict[str, Any]) -> bool:
        return any(
            isinstance(node, dict)
            and node.get("class_type") in _H3_CONDITIONING_NODES
            for node in workflow.values()
        )

    @staticmethod
    def _h3_custom_alignment_mode(
        workflow: dict[str, Any], inputs: dict[str, Any]
    ) -> str:
        for node in workflow.values():
            if not isinstance(node, dict):
                continue
            if node.get("class_type") == "MiniMaxH3ReferenceToVideo":
                return "ref2va"
            if node.get("class_type") == "MiniMaxH3ImageToVideo":
                ins = node.get("inputs", {})
                first = ins.get("first_frame") is not None
                last = ins.get("last_frame") is not None
                if first and last:
                    return "fl2va"
                if first:
                    return "i2va"
                if last:
                    return "l2va"
                return "t2va"
        return "t2va"

    @staticmethod
    def _validate_h3_custom_workflow(
        workflow: dict[str, Any], inputs: dict[str, Any]
    ) -> tuple[list[str], list[str]]:
        errors: list[str] = []
        warnings: list[str] = []
        nodes = {str(node_id): node for node_id, node in workflow.items() if isinstance(node, dict)}
        cond_classes = {node.get("class_type") for node in nodes.values()}
        for node_id, node in nodes.items():
            cls = node.get("class_type")
            ins = node.get("inputs", {}) or {}
            if cls in {"KSampler", "KSamplerAdvanced"}:
                cfg = ins.get("cfg")
                if isinstance(cfg, (int, float)) and abs(float(cfg) - 1.0) > 1e-6:
                    errors.append(
                        f"node {node_id} ({cls}) cfg={cfg}; MiniMax H3 is "
                        "CFG-free and needs cfg=1.0 (above 1.0 aborts/degrades)"
                    )
                steps = ins.get("steps")
                if isinstance(steps, (int, float)) and int(steps) < _H3_MIN_STEPS:
                    errors.append(
                        f"node {node_id} ({cls}) has {steps} steps; use at least "
                        f"{_H3_MIN_STEPS} for H3-Base (8 steps only works with "
                        "the turbo LoRA, which this workflow does not declare)"
                    )
                if ins.get("sampler_name") not in (None, _H3_SAMPLER):
                    warnings.append(
                        f"node {node_id} uses sampler {ins.get('sampler_name')!r}; "
                        f"the official MiniMax H3 graph uses {_H3_SAMPLER!r}"
                    )
                if ins.get("scheduler") not in (None, _H3_SCHEDULER):
                    warnings.append(
                        f"node {node_id} uses scheduler {ins.get('scheduler')!r}; "
                        f"the official MiniMax H3 graph uses {_H3_SCHEDULER!r}"
                    )
            elif cls == "BasicScheduler":
                steps = ins.get("steps")
                if isinstance(steps, (int, float)) and int(steps) < _H3_MIN_STEPS:
                    errors.append(
                        f"node {node_id} (BasicScheduler) has {steps} steps; use "
                        f"at least {_H3_MIN_STEPS} for H3-Base"
                    )
                if ins.get("scheduler") not in (None, _H3_SCHEDULER):
                    warnings.append(
                        f"node {node_id} uses scheduler {ins.get('scheduler')!r}; "
                        f"the official MiniMax H3 graph uses {_H3_SCHEDULER!r}"
                    )
                denoise = ins.get("denoise")
                if isinstance(denoise, (int, float)) and abs(float(denoise) - 1.0) > 1e-6:
                    warnings.append(
                        f"node {node_id} uses denoise={denoise}; MiniMax H3 local "
                        "uses denoise 1.0"
                    )
            elif cls == "CFGGuider":
                cfg = ins.get("cfg")
                if isinstance(cfg, (int, float)) and abs(float(cfg) - 1.0) > 1e-6:
                    errors.append(
                        f"node {node_id} (CFGGuider) cfg={cfg}; MiniMax H3 needs cfg=1.0"
                    )
            elif cls in {"UNETLoader", "UnetLoaderGGUF"}:
                name = str(ins.get("unet_name") or "")
                if "MiniMaxH3ReferenceToVideo" in cond_classes and "fl2va" in name.lower():
                    errors.append(
                        f"node {node_id} loads {name} (fl2va) but the graph uses "
                        "MiniMaxH3ReferenceToVideo, which needs a ref2va checkpoint; "
                        "ComfyUI does not error on the wrong checkpoint"
                    )
                if "MiniMaxH3ImageToVideo" in cond_classes and "ref2va" in name.lower():
                    errors.append(
                        f"node {node_id} loads {name} (ref2va) but the graph uses "
                        "MiniMaxH3ImageToVideo, which needs an fl2va checkpoint; "
                        "ComfyUI does not error on the wrong checkpoint"
                    )
        if cond_classes & set(_H3_CONDITIONING_NODES):
            if "VAEDecodeAudio" not in cond_classes:
                warnings.append(
                    "custom H3 workflow has no VAEDecodeAudio node; the "
                    "generated stereo audio track will be dropped"
                )
            explicit = str(inputs.get("h3_variant") or "auto").lower()
            if explicit in {"fl2va", "ref2va"}:
                expected = (
                    "ref2va"
                    if "MiniMaxH3ReferenceToVideo" in cond_classes
                    else "fl2va"
                )
                if explicit != expected:
                    errors.append(
                        f"h3_variant={explicit!r} does not match the custom "
                        f"workflow's conditioning node (needs {expected!r})"
                    )
        return errors, warnings

    # ------------------------------------------------------------------
    # Workflow builders
    # ------------------------------------------------------------------

    def _build_t2v(
        self, inputs: dict[str, Any], seed: int, output_path: Path
    ) -> tuple[dict, str]:
        width = inputs.get("width", 832)
        height = inputs.get("height", 480)
        num_frames = inputs.get("num_frames", 81)

        workflow = ComfyUIClient.load_workflow(_WORKFLOWS / "wan22-t2v-4step.json")
        workflow = ComfyUIClient.patch_workflow(
            workflow,
            {
                "2": {"text": inputs["prompt"]},
                # `length` is the frame count, `batch_size` is how many separate
                # clips to make. Node 11 used to be an EmptyLatentImage with
                # batch_size=num_frames, which asks for 81 unrelated images
                # rather than one 81-frame video: the mp4 has the right frame
                # count and duration and passes ffprobe, but strobes. WAN 2.2
                # needs a temporal video latent, as ComfyUI's own
                # video_wan2_2_14B_t2v template uses.
                "11": {
                    "width": width,
                    "height": height,
                    "length": num_frames,
                    "batch_size": 1,
                },
                "12": {"noise_seed": seed},
                "16": {"filename_prefix": output_path.stem},
            },
        )
        return workflow, _T2V_OUTPUT_NODE

    def _build_i2v(
        self, inputs: dict[str, Any], seed: int, output_path: Path
    ) -> tuple[dict, str]:
        width = inputs.get("width", 640)
        height = inputs.get("height", 640)
        num_frames = inputs.get("num_frames", 81)

        # Resolve reference image
        ref_path = inputs.get("reference_image_path")
        ref_url = inputs.get("reference_image_url")

        if ref_url and not ref_path:
            # Download to a temp location
            resp = requests.get(ref_url, timeout=60)
            resp.raise_for_status()
            ref_path = str(output_path.with_suffix(".ref.png"))
            Path(ref_path).parent.mkdir(parents=True, exist_ok=True)
            Path(ref_path).write_bytes(resp.content)

        if not ref_path:
            raise ComfyUIError(
                "image_to_video requires reference_image_path or reference_image_url"
            )

        # Upload to ComfyUI
        upload_name = f"om_{output_path.stem}.png"
        server_name = self._client.upload_image(Path(ref_path), upload_name)

        workflow = ComfyUIClient.load_workflow(_WORKFLOWS / "wan22-i2v-4step.json")
        workflow = ComfyUIClient.patch_workflow(
            workflow,
            {
                "93": {"text": inputs["prompt"]},
                "97": {"image": server_name},
                "98": {"width": width, "height": height, "length": num_frames},
                "86": {"noise_seed": seed},
                "108": {"filename_prefix": output_path.stem},
            },
        )
        return workflow, _I2V_OUTPUT_NODE

    @staticmethod
    def _probe_media(path: Path) -> dict[str, Any]:
        """Measure the downloaded clip instead of trusting the request.

        Custom workflows set their own size, frame count and frame rate, so
        the request values (WAN defaults when omitted) can be wrong. When
        ffprobe cannot read the file, the request values are kept and the
        result is flagged so callers know they were not measured.
        """
        probed = probe_output(path) if path.is_file() else {}
        width = probed.get("video_width")
        height = probed.get("video_height")
        fps = probed.get("video_fps")
        duration = probed.get("duration_seconds")
        if not (width and height and fps and duration):
            warning = (
                f"Could not probe {path} with ffprobe; the reported media "
                "metadata comes from the request, not the output file."
            )
            print(f"[comfyui_video] {warning}")
            return {"metadata_source": "requested", "metadata_warning": warning}
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "num_frames": probed.get("video_num_frames") or round(duration * fps),
            "duration_seconds": duration,
            "metadata_source": "ffprobe",
        }

    @staticmethod
    def _load_custom_workflow(inputs: dict[str, Any]) -> dict:
        if inputs.get("workflow_json"):
            return json.loads(inputs["workflow_json"])
        return ComfyUIClient.load_workflow(Path(inputs["workflow_path"]))

    @staticmethod
    def _model_name(
        inputs: dict[str, Any],
        custom_workflow: bool,
        h3_plan: dict[str, Any] | None = None,
    ) -> str:
        if h3_plan is not None:
            return (
                f"MiniMax-H3 (local, {h3_plan['variant']}, "
                f"{h3_plan['quantization']})"
            )
        if not custom_workflow:
            return {
                "wan2.2": "wan2.2-14b-fp8-4step",
                "gemini_omni_flash": "gemini-omni-flash-preview (ComfyUI Partner Node)",
                "seedance_2.5": "Seedance 2.5 (ComfyUI Partner Node)",
                "minimax_h3_api": "MiniMax-H3 (ComfyUI Partner Node)",
            }.get(str(inputs.get("model_family", "wan2.2")), "custom-comfyui-model")
        if str(inputs.get("model_family")) == "ltx_2.5_local":
            return inputs.get("workflow_model") or "LTX-2.5 (local ComfyUI workflow)"
        if str(inputs.get("model_family")) == "minimax_h3_local":
            return inputs.get("workflow_model") or "MiniMax-H3 (local ComfyUI workflow)"
        return (
            inputs.get("workflow_model")
            or inputs.get("model")
            or inputs.get("workflow_name")
            or "custom-comfyui-workflow"
        )

    @staticmethod
    def _workflow_provenance(
        inputs: dict[str, Any],
        custom_workflow: bool,
        output_node: str,
        operation: str,
        workflow: dict[str, Any],
        model_family: str,
        h3_plan: dict[str, Any] | None = None,
        h3_settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        partner_nodes = {
            "gemini_omni_flash": "GeminiVideoOmni",
            "seedance_2.5": "ByteDance2TextToVideoNode",
            "minimax_h3_api": "MinimaxHailuo03TextToVideoNode",
        }
        if h3_plan is not None:
            return {
                "source": "bundled_minimax_h3_local",
                "workflow": f"minimax-h3-local-{h3_plan['variant']}",
                "variant": h3_plan["variant"],
                "checkpoint": h3_plan["checkpoint"],
                "quantization": h3_plan["quantization"],
                "text_encoder": h3_plan["text_encoder"],
                "video_vae": h3_plan["video_vae"],
                "audio_vae": h3_plan["audio_vae"],
                "settings": h3_settings,
                "vram": {
                    "estimated_mb": h3_plan["estimated_vram_mb"],
                    "gpu_vram_mb": h3_plan["vram_mb"],
                    "fits_vram": h3_plan["fits_vram"],
                },
                "workflow_hash_sha256": workflow_hash(workflow),
                "model_stack": h3_plan["model_stack"],
                "model_stack_source": "auto_selected_for_hardware",
                "output_node": output_node,
            }
        if not custom_workflow and model_family in partner_nodes:
            return {
                "source": "comfyui_partner_node",
                "node_class": partner_nodes[model_family],
                "hosted": True,
                "network_required": True,
                "billing": "ComfyUI Partner Node credits",
                "workflow_hash_sha256": workflow_hash(workflow),
                "output_node": output_node,
            }
        if not custom_workflow:
            workflow_key = (
                "wan22-i2v-4step"
                if operation == "image_to_video"
                else "wan22-t2v-4step"
            )
            return {
                "source": "bundled",
                "workflow": (
                    "wan22-i2v-4step.json"
                    if operation == "image_to_video"
                    else "wan22-t2v-4step.json"
                ),
                "workflow_hash_sha256": workflow_hash(workflow),
                "model_stack": model_stack(workflow_key, inputs),
                "output_node": output_node,
            }
        local_h3 = model_family == "minimax_h3_local"
        return {
            "source": "user_supplied",
            "workflow_name": inputs.get("workflow_name"),
            "workflow_path": inputs.get("workflow_path"),
            "model": inputs.get("workflow_model") or inputs.get("model"),
            "workflow_hash_sha256": workflow_hash(workflow),
            "model_stack": (
                BUNDLED_MODEL_STACKS["minimax-h3-local"]
                if local_h3 and not inputs.get("workflow_model_stack")
                else model_stack(None, inputs)
            ),
            "model_stack_source": (
                "caller_supplied"
                if inputs.get("workflow_model_stack")
                else "official_minimax_h3_stack"
                if local_h3
                else "unknown_custom_workflow"
            ),
            "output_node": output_node,
        }

    @staticmethod
    def _build_partner_t2v(
        inputs: dict[str, Any], seed: int, output_path: Path, model_family: str
    ) -> tuple[dict[str, Any], str]:
        duration = int(inputs.get("duration", 5))
        ratio = inputs.get("aspect_ratio", "16:9")
        resolution = inputs.get("resolution", "720p")
        if model_family == "gemini_omni_flash":
            node_class = "GeminiVideoOmni"
            model = {
                "model": "Omni Flash",
                "prompt": (
                    f"{inputs['prompt']}\nGenerate a {duration}-second {ratio} video."
                ),
                "temperature": 1.0,
                "top_p": 0.95,
            }
        elif model_family == "seedance_2.5":
            node_class = "ByteDance2TextToVideoNode"
            model = {
                "model": "Seedance 2.5",
                "prompt": inputs["prompt"],
                "resolution": resolution if resolution in {"480p", "720p"} else "720p",
                "ratio": ratio,
                "duration": duration,
                "generate_audio": bool(inputs.get("generate_audio", True)),
            }
        else:
            node_class = "MinimaxHailuo03TextToVideoNode"
            model = {
                "model": "MiniMax H3",
                "prompt": inputs["prompt"],
                "resolution": "768P"
                if resolution not in {"768P", "2K"}
                else resolution,
                "ratio": ratio,
                "duration": duration,
            }
        workflow = {
            "1": {
                "class_type": node_class,
                "inputs": {"model": model, "seed": seed, "watermark": False},
            },
            "2": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["1", 0],
                    "filename_prefix": f"video/{output_path.stem}",
                    "format": "auto",
                    "codec": {"codec": "auto"},
                },
            },
        }
        if model_family == "gemini_omni_flash":
            workflow["1"]["inputs"].pop("watermark", None)
        return workflow, "2"
