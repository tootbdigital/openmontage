"""MiniMax H3 local workflow builder tests (no running ComfyUI required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.video.comfyui_video import (
    ComfyUIVideo,
    h3_canvas,
    h3_frame_length,
)


def _gguf_models(variant: str = "fl2va") -> dict[str, list[str]]:
    rungs = ["Q2_K", "UD-Q2_K_XL", "Q3_K", "UD-Q3_K_XL", "Q4_K", "Q5_0", "Q6_K", "Q8_0"]
    if variant == "ref2va":
        rungs = [r for r in rungs if not r.startswith("UD-")]
    return {
        "diffusion_models": [
            f"minimax_h3_{variant}_pruned-{rung}.gguf" for rung in rungs
        ],
        "clip": [
            "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
            "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
        ],
        "vae": [
            "minimax_h3_video_vae_int8_convrot.safetensors",
            "minimax_h3_audio_vae_fp32.safetensors",
        ],
    }


def _make_tool(models: dict[str, list[str]], *, vram_mb: float | None = 128 * 1024):
    tool = ComfyUIVideo()
    tool._client.is_available = lambda: True
    tool._client.list_models = lambda: models
    tool._client.gpu_vram_mb = lambda: vram_mb
    tool._client.has_node = lambda _node: True
    tool._client.upload_image = lambda path, name: f"uploaded-{Path(path).name}"
    seen: dict = {}

    def fake_generate(workflow, output_node, dest, **kwargs):
        seen["workflow"] = workflow
        seen["output_node"] = output_node
        return [Path(dest)]

    tool._client.generate = fake_generate
    return tool, seen


def test_builtin_h3_workflow_uses_sane_defaults_and_audio_vae(tmp_path):
    tool, seen = _make_tool(_gguf_models())

    result = tool.execute(
        {
            "prompt": "a red panda stepping along a mossy log in a misty forest",
            "model_family": "minimax_h3_local",
            "duration": 5,
            "seed": 42,
            "output_path": str(tmp_path / "panda.mp4"),
        }
    )

    assert result.success, result.error
    workflow = seen["workflow"]
    assert seen["output_node"] == "16"
    assert workflow["1"]["class_type"] == "UnetLoaderGGUF"
    assert workflow["1"]["inputs"]["unet_name"].endswith("fl2va_pruned-Q8_0.gguf")
    assert workflow["2"]["class_type"] == "CLIPLoaderGGUF"
    assert workflow["2"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
    assert workflow["2"]["inputs"]["type"] == "minimax"
    assert workflow["3"]["inputs"]["vae_name"] == "minimax_h3_video_vae_int8_convrot.safetensors"
    assert workflow["4"]["inputs"]["vae_name"] == "minimax_h3_audio_vae_fp32.safetensors"
    assert workflow["6"]["inputs"]["sampler_name"] == "res_multistep"
    assert workflow["7"]["inputs"]["scheduler"] == "simple"
    assert workflow["7"]["inputs"]["steps"] == 20
    assert workflow["7"]["inputs"]["denoise"] == 1.0
    assert workflow["8"]["class_type"] == "BasicGuider"
    assert workflow["9"]["inputs"]["noise_seed"] == 42
    assert workflow["14"]["class_type"] == "VAEDecodeAudio"
    assert workflow["14"]["inputs"]["vae"] == ["4", 0]
    assert workflow["15"]["inputs"]["audio"] == ["14", 0]
    assert workflow["15"]["inputs"]["fps"] == 24
    assert workflow["16"]["class_type"] == "SaveVideo"
    assert workflow["16"]["inputs"]["video"] == ["15", 0]

    conditioning = workflow["5"]
    assert conditioning["class_type"] == "MiniMaxH3ImageToVideo"
    assert conditioning["inputs"]["width"] == 864
    assert conditioning["inputs"]["height"] == 480
    assert conditioning["inputs"]["length"] == 124
    prompt = conditioning["inputs"]["prompt"]
    assert prompt.startswith("integrated_multimodal_description: [Shot 1] ")
    assert "overall_soundscape:" in prompt
    assert "non_diegetic_music: N/A" in prompt

    assert result.data["prompt"] == prompt
    assert result.data["h3_settings"]["cfg"] == 1.0
    assert result.data["h3_settings"]["steps"] == 20
    assert result.data["h3_model_plan"]["quantization"] == "Q8_0"
    assert result.data["h3_model_plan"]["fits_vram"] is True
    assert result.data["workflow_provenance"]["source"] == "bundled_minimax_h3_local"
    assert result.model == "MiniMax-H3 (local, fl2va, Q8_0)"


def test_quant_selection_picks_highest_that_fits_vram(tmp_path):
    tool, seen = _make_tool(_gguf_models(), vram_mb=40 * 1024)
    result = tool.execute(
        {
            "prompt": "a calm product shot",
            "model_family": "minimax_h3_local",
            "output_path": str(tmp_path / "a.mp4"),
        }
    )
    assert result.success, result.error
    assert seen["workflow"]["1"]["inputs"]["unet_name"].endswith("Q6_K.gguf")
    assert result.data["h3_model_plan"]["fits_vram"] is True

    small, small_seen = _make_tool(_gguf_models(), vram_mb=24 * 1024)
    result = small.execute(
        {
            "prompt": "a calm product shot",
            "model_family": "minimax_h3_local",
            "output_path": str(tmp_path / "b.mp4"),
        }
    )
    assert result.success, result.error
    assert small_seen["workflow"]["1"]["inputs"]["unet_name"].endswith("Q2_K.gguf")
    assert small_seen["workflow"]["2"]["inputs"]["clip_name"].endswith("Q2_K_M.gguf")
    assert result.data["h3_model_plan"]["fits_vram"] is False


def test_safetensors_stack_uses_unet_and_clip_loaders(tmp_path):
    models = {
        "diffusion_models": ["minimax_h3_fl2va_pruned_int8_convrot.safetensors"],
        "clip": ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
        "vae": [
            "minimax_h3_video_vae_fp16.safetensors",
            "minimax_h3_audio_vae_fp32.safetensors",
        ],
    }
    tool, seen = _make_tool(models, vram_mb=64 * 1024)
    result = tool.execute(
        {
            "prompt": "a lighthouse in a storm",
            "model_family": "minimax_h3_local",
            "output_path": str(tmp_path / "s.mp4"),
        }
    )
    assert result.success, result.error
    assert seen["workflow"]["1"]["class_type"] == "UNETLoader"
    assert seen["workflow"]["1"]["inputs"]["weight_dtype"] == "default"
    assert seen["workflow"]["2"]["class_type"] == "CLIPLoader"
    assert seen["workflow"]["3"]["inputs"]["vae_name"] == "minimax_h3_video_vae_fp16.safetensors"


def test_explicit_quant_must_match_variant_and_be_installed(tmp_path):
    tool, _ = _make_tool(_gguf_models())
    wrong = tool.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "h3_quant": "minimax_h3_ref2va_pruned-Q4_K.gguf",
            "output_path": str(tmp_path / "x.mp4"),
        }
    )
    assert not wrong.success
    assert "variant" in wrong.error or "other task" in wrong.error

    missing = tool.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "h3_quant": "Q4_K",
            "h3_variant": "auto",
            "output_path": str(tmp_path / "y.mp4"),
        }
    )
    # Q4_K is installed for fl2va; ensure it is selected
    assert missing.success, missing.error


def test_grid_snapping_and_limits():
    assert h3_frame_length(5) == 124
    assert h3_frame_length(10) == 243
    assert h3_frame_length(None, 120) == 124
    assert h3_frame_length(None, 81) == 124
    assert h3_canvas() == (864, 480)
    assert h3_canvas(aspect_ratio="9:16") == (480, 864)
    assert h3_canvas(width=860, height=478) == (864, 480)
    assert h3_canvas(width=960, height=544) == (960, 544)

    with pytest.raises(ValueError, match="17k\\+5"):
        h3_frame_length(20)
    with pytest.raises(ValueError, match="768px short edge"):
        h3_canvas(width=1920, height=1080)


def test_execute_snaps_explicit_grid_and_rejects_2k(tmp_path):
    tool, seen = _make_tool(_gguf_models())
    result = tool.execute(
        {
            "prompt": "a runner on a rooftop",
            "model_family": "minimax_h3_local",
            "duration": 10,
            "width": 960,
            "height": 544,
            "output_path": str(tmp_path / "g.mp4"),
        }
    )
    assert result.success, result.error
    cond = seen["workflow"]["5"]["inputs"]
    assert cond["width"] == 960
    assert cond["height"] == 544
    assert cond["length"] == 243

    rejected = tool.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "resolution": "2K",
            "output_path": str(tmp_path / "2k.mp4"),
        }
    )
    assert not rejected.success
    assert "2K" in rejected.error
    assert "hosted" in rejected.error


def test_rejects_eight_steps_and_non_unit_cfg(tmp_path):
    tool, _ = _make_tool(_gguf_models())
    low_steps = tool.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "steps": 8,
            "output_path": str(tmp_path / "e.mp4"),
        }
    )
    assert not low_steps.success
    assert "at least 20" in low_steps.error

    bad_cfg = tool.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "cfg": 2.0,
            "output_path": str(tmp_path / "f.mp4"),
        }
    )
    assert not bad_cfg.success
    assert "cfg/guidance must be 1.0" in bad_cfg.error


def test_reference_task_uses_ref2va_and_uploads_references(tmp_path):
    models = _gguf_models("ref2va")
    models["diffusion_models"].extend(
        n for n in _gguf_models("fl2va")["diffusion_models"] if n not in models["diffusion_models"]
    )
    tool, seen = _make_tool(models)

    result = tool.execute(
        {
            "prompt": "<Picture 1> walks through the market while <Picture 2> watches",
            "model_family": "minimax_h3_local",
            "operation": "reference_to_video",
            "reference_image_paths": [str(tmp_path / "a.png"), str(tmp_path / "b.png")],
            "output_path": str(tmp_path / "r.mp4"),
        }
    )

    assert result.success, result.error
    workflow = seen["workflow"]
    assert workflow["1"]["inputs"]["unet_name"] == "minimax_h3_ref2va_pruned-Q8_0.gguf"
    conditioning = workflow["5"]
    assert conditioning["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert conditioning["inputs"]["audio_vae"] == ["4", 0]
    assert conditioning["inputs"]["ref_images.ref_image_0"] == ["20", 0]
    assert conditioning["inputs"]["ref_images.ref_image_1"] == ["21", 0]
    assert workflow["20"]["inputs"]["image"] == "uploaded-a.png"
    assert workflow["21"]["inputs"]["image"] == "uploaded-b.png"
    assert "<Picture 1>" in conditioning["inputs"]["prompt"]
    assert "aligns with the" not in conditioning["inputs"]["prompt"]


def test_mismatched_h3_variant_is_rejected(tmp_path):
    tool, _ = _make_tool(_gguf_models("ref2va"))
    result = tool.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "operation": "reference_to_video",
            "h3_variant": "fl2va",
            "output_path": str(tmp_path / "m.mp4"),
        }
    )
    assert not result.success
    assert "checkpoint mismatch" in result.error


def test_fl2va_first_and_last_frames_wire_alignment_prompt(tmp_path):
    tool, seen = _make_tool(_gguf_models("fl2va"))
    result = tool.execute(
        {
            "prompt": "A cyclist opens an umbrella in the rain",
            "model_family": "minimax_h3_local",
            "operation": "first_last_frame_to_video",
            "reference_image_path": str(tmp_path / "first.png"),
            "last_image_path": str(tmp_path / "last.png"),
            "output_path": str(tmp_path / "fl.mp4"),
        }
    )
    assert result.success, result.error
    cond = seen["workflow"]["5"]["inputs"]
    assert cond["first_frame"] == ["10", 0]
    assert cond["last_frame"] == ["11", 0]
    assert cond["prompt"].startswith("How the reference pictures align with the target video")
    assert "Picture 2 (from [Shot 1]) aligns with the 5.17-second mark" in cond["prompt"]


def test_missing_models_error_reports_missing_stack(tmp_path):
    tool, _ = _make_tool({"diffusion_models": [], "clip": [], "vae": []})
    result = tool.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "output_path": str(tmp_path / "n.mp4"),
        }
    )
    assert not result.success
    assert "fl2va" in result.error and "ref2va" in result.error
    assert len(result.data["missing_models"]) == 2

    no_audio = _gguf_models()
    no_audio["vae"] = ["minimax_h3_video_vae_int8_convrot.safetensors"]
    tool2, _ = _make_tool(no_audio)
    result2 = tool2.execute(
        {
            "prompt": "x",
            "model_family": "minimax_h3_local",
            "output_path": str(tmp_path / "a.mp4"),
        }
    )
    assert not result2.success
    assert "audio VAE" in result2.error


def test_custom_h3_workflow_validates_settings_and_patches_prompt(tmp_path):
    def custom_workflow(*, steps: int = 20, cfg: float | None = None) -> dict:
        workflow = {
            "1": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": "minimax_h3_fl2va_pruned-Q4_K.gguf"},
            },
            "5": {
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": {"prompt": "raw", "width": 864, "height": 480, "length": 124},
            },
            "7": {
                "class_type": "BasicScheduler",
                "inputs": {"steps": steps, "scheduler": "simple", "denoise": 1.0},
            },
            "14": {"class_type": "VAEDecodeAudio", "inputs": {}},
            "16": {"class_type": "SaveVideo", "inputs": {}},
        }
        if cfg is not None:
            workflow["9"] = {"class_type": "KSampler", "inputs": {"cfg": cfg, "steps": steps}}
        return workflow

    tool, seen = _make_tool(_gguf_models())

    low = tool.execute(
        {
            "prompt": "a calm shot",
            "model_family": "minimax_h3_local",
            "workflow_json": json.dumps(custom_workflow(steps=8)),
            "output_node": "16",
            "output_path": str(tmp_path / "custom_low.mp4"),
        }
    )
    assert not low.success
    assert "at least 20" in low.error

    bad_cfg = tool.execute(
        {
            "prompt": "a calm shot",
            "model_family": "minimax_h3_local",
            "workflow_json": json.dumps(custom_workflow(cfg=2.0)),
            "output_node": "16",
            "output_path": str(tmp_path / "custom_cfg.mp4"),
        }
    )
    assert not bad_cfg.success
    assert "cfg=1.0" in bad_cfg.error

    ok = tool.execute(
        {
            "prompt": "a calm shot",
            "model_family": "minimax_h3_local",
            "workflow_json": json.dumps(custom_workflow()),
            "output_node": "16",
            "output_path": str(tmp_path / "custom_ok.mp4"),
        }
    )
    assert ok.success, ok.error
    assert seen["workflow"]["5"]["inputs"]["prompt"].startswith(
        "integrated_multimodal_description: [Shot 1] "
    )
    assert ok.data["prompt"] == seen["workflow"]["5"]["inputs"]["prompt"]


def test_custom_h3_workflow_rejects_wrong_checkpoint_for_node(tmp_path):
    workflow = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors"},
        },
        "5": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {"prompt": "raw", "width": 864, "height": 480, "length": 124},
        },
        "7": {
            "class_type": "BasicScheduler",
            "inputs": {"steps": 20, "scheduler": "simple", "denoise": 1.0},
        },
        "16": {"class_type": "SaveVideo", "inputs": {}},
    }
    tool, _ = _make_tool(_gguf_models())
    result = tool.execute(
        {
            "prompt": "a calm shot",
            "model_family": "minimax_h3_local",
            "workflow_json": json.dumps(workflow),
            "output_node": "16",
            "output_path": str(tmp_path / "wrong.mp4"),
        }
    )
    assert not result.success
    assert "ref2va" in result.error and "fl2va" in result.error


def test_custom_h3_workflow_warns_when_audio_vae_not_decoded(tmp_path):
    workflow = {
        "5": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {"prompt": "raw", "width": 864, "height": 480, "length": 124},
        },
        "7": {
            "class_type": "BasicScheduler",
            "inputs": {"steps": 20, "scheduler": "simple", "denoise": 1.0},
        },
        "16": {"class_type": "SaveVideo", "inputs": {}},
    }
    tool, _ = _make_tool(_gguf_models())
    result = tool.execute(
        {
            "prompt": "a calm shot",
            "model_family": "minimax_h3_local",
            "workflow_json": json.dumps(workflow),
            "output_node": "16",
            "output_path": str(tmp_path / "warn.mp4"),
        }
    )
    assert result.success, result.error
    assert any("VAEDecodeAudio" in w for w in result.data["warnings"])
