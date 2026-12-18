"""Tests for the MiniMax H3-Base prompt builder and validator."""

from __future__ import annotations

import pytest

from tools.video.minimax_h3_prompt import (
    H3PromptError,
    MiniMaxH3Prompt,
    build_h3_prompt,
    h3_prompt_warnings,
    validate_h3_prompt,
)


def _valid_prompt() -> str:
    return build_h3_prompt(
        idea="a red panda stepping along a mossy log in a misty forest",
        duration=5,
    )


def test_build_from_idea_produces_official_three_field_prompt():
    prompt = _valid_prompt()

    assert prompt.startswith("integrated_multimodal_description: [Shot 1] ")
    assert "Live-action, cinematic," in prompt
    assert "\n\noverall_soundscape: " in prompt
    assert "\n\nnon_diegetic_music: N/A" in prompt
    assert validate_h3_prompt(prompt, duration=5) == []
    shot_one = prompt.split("overall_soundscape:")[0]
    assert "At 00:" not in shot_one


def test_build_from_script_sections_uses_cut_timestamps_and_voiceover():
    script = {
        "version": "1.0",
        "title": "Bakery",
        "total_duration_seconds": 10,
        "sections": [
            {
                "id": "s1",
                "text": "First line here.",
                "start_seconds": 0,
                "end_seconds": 5,
                "speaker_directions": "A warm female narrator",
            },
            {
                "id": "s2",
                "text": "Second line here.",
                "start_seconds": 5,
                "end_seconds": 10,
            },
        ],
    }

    prompt = build_h3_prompt(script=script, duration=10)

    assert "[Shot 1]" in prompt
    assert "[Shot 2] At 00:05.000, the camera cuts to" in prompt
    assert (
        "A warm female narrator (S1) says in an off-screen voiceover: "
        "<d>[English] First line here.</d>"
        in prompt
    )
    assert "while the lips of any on-screen character remain completely closed." in prompt
    assert "<d>[English] Second line here.</d>" in prompt
    assert "(S1)" in prompt.split("<d>[English] Second line here.</d>")[0]
    assert validate_h3_prompt(prompt, duration=10) == []


def test_build_from_scene_plan_with_script_keeps_speaker_ids_stable():
    scene_plan = {
        "version": "1.0",
        "scenes": [
            {
                "id": "sc1",
                "type": "generated",
                "description": "A wide shot of a morning market",
                "start_seconds": 0,
                "end_seconds": 4,
                "script_section_id": "sec1",
                "character_actions": [
                    {
                        "character_id": "maria",
                        "action_sequence": ["waves"],
                        "dialogue": "Buenos días.",
                    }
                ],
            },
            {
                "id": "sc2",
                "type": "generated",
                "description": "A close-up of fresh bread on the counter",
                "start_seconds": 4,
                "end_seconds": 8,
                "script_section_id": "sec2",
                "character_actions": [
                    {
                        "character_id": "maria",
                        "action_sequence": ["smiles"],
                        "dialogue": "Pan caliente.",
                    }
                ],
            },
        ],
    }
    script = {
        "version": "1.0",
        "title": "Market",
        "total_duration_seconds": 8,
        "sections": [
            {"id": "sec1", "text": "Morning starts early.", "start_seconds": 0, "end_seconds": 4},
            {"id": "sec2", "text": "The bread is ready.", "start_seconds": 4, "end_seconds": 8},
        ],
    }

    prompt = build_h3_prompt(
        scene_plan=scene_plan,
        script=script,
        duration=8,
        language="Spanish",
    )

    assert "[Shot 2] At 00:04.000, the camera cuts to" in prompt
    assert "<d>[Spanish] Buenos días.</d>" in prompt
    assert "<d>[Spanish] Pan caliente.</d>" in prompt
    assert "The on-screen character (maria) (S1)" in prompt
    assert prompt.count("(S1)") >= 2
    assert "(S2)" in prompt
    assert validate_h3_prompt(prompt, duration=8) == []


def test_build_converts_viral_timecode_template_into_shot_blocks():
    raw = (
        "Cinematic action trailer.\n"
        "[0s-1s] A runner leaps across a rooftop.\n"
        "[1s-2.5s] The runner lands and rolls.\n"
        "Audio: wind and distant traffic.\n"
        "Negative prompt: blurry, watermark"
    )

    prompt = build_h3_prompt(idea=raw, duration=5)

    assert "[0s-1s]" not in prompt
    assert "[1s-2.5s]" not in prompt
    assert "[Shot 1]" in prompt
    assert "[Shot 2] At 00:01.000, the camera cuts to" in prompt
    assert "overall_soundscape: wind and distant traffic." in prompt
    assert "blurry" not in prompt
    assert validate_h3_prompt(prompt, duration=5) == []


def test_alignment_instructions_for_reference_modes():
    i2va = build_h3_prompt(
        idea="a woman looks out of a train window",
        duration=5,
        alignment_mode="i2va",
    )
    assert i2va.startswith(
        "For the target video, at 0.00 seconds into the target video, "
        "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
        "integrated_multimodal_description:"
    )
    assert validate_h3_prompt(i2va, duration=5) == []

    shots = [
        {"description": "A cyclist holds an umbrella.", "start_seconds": 0},
        {"description": "The umbrella opens in the rain.", "start_seconds": 4},
    ]
    fl2va = build_h3_prompt(
        shots=shots,
        duration=8,
        alignment_mode="fl2va",
    )
    assert fl2va.startswith("How the reference pictures align with the target video")
    assert "Picture 2 (from [Shot 2]) aligns with the 8.00-second mark" in fl2va
    assert validate_h3_prompt(fl2va, duration=8) == []

    l2va = build_h3_prompt(
        idea="a glass tips off the table and shatters",
        duration=6,
        alignment_mode="l2va",
    )
    assert "<Picture 1> (from [Shot 1]) aligns with the 6.00-second mark" in l2va
    assert validate_h3_prompt(l2va, duration=6) == []

    ref2va = build_h3_prompt(
        idea="<Picture 1> walks through the market as <Audio 1> plays",
        duration=5,
        alignment_mode="ref2va",
    )
    assert ref2va.startswith("integrated_multimodal_description:")
    assert validate_h3_prompt(ref2va, duration=5) == []


def test_formatted_prompt_is_validated_and_reused():
    official = (
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic, "
        "a medium-wide shot frames a baker opening the shutters. The "
        "middle-aged baker (S1) says: <d>[English] First batch.</d>\n\n"
        "overall_soundscape: Wooden shutters scrape open over a quiet street.\n\n"
        "non_diegetic_music: Soft acoustic guitar at a moderate tempo."
    )

    assert build_h3_prompt(official, duration=5) == official

    with pytest.raises(H3PromptError) as exc:
        build_h3_prompt(
            official.replace("[Shot 1]", "[Shot 1] At 00:00.000,"), duration=5
        )
    assert any("[Shot 1]" in error for error in exc.value.errors)


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (
            "integrated_multimodal_description: [Shot 1] At 00:00.000, the camera "
            "cuts to a room.\n\noverall_soundscape: Rain.\n\nnon_diegetic_music: N/A",
            "[Shot 1] must not carry a timestamp",
        ),
        (
            "integrated_multimodal_description: [Shot 1] [0s-2s] A room.\n\n"
            "overall_soundscape: Rain.\n\nnon_diegetic_music: N/A",
            "timecode",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A room.\n\n"
            "overall_soundscape: Rain.\n\nnon_diegetic_music: N/A\n\n"
            "Negative prompt: blurry, watermark",
            "negative prompt",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A room.\n\n"
            "non_diegetic_music: N/A",
            "missing required field 'overall_soundscape:'",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A man speaks: "
            "<d>[English] Hello.</d>\n\noverall_soundscape: Rain.\n\n"
            "non_diegetic_music: N/A",
            "speaker ID",
        ),
        (
            "integrated_multimodal_description: [Shot 1] The man (S1) says: "
            "<d>Hello.</d>\n\noverall_soundscape: Rain.\n\n"
            "non_diegetic_music: N/A",
            "language tag",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A room. [Shot 2] At "
            "00:03.000, the camera cuts to a door. [Shot 3] At 00:02.000, the "
            "camera cuts to a window.\n\noverall_soundscape: Rain.\n\n"
            "non_diegetic_music: N/A",
            "strictly greater",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A room. [Shot 2] At "
            "00:06.000, the camera cuts to a door.\n\noverall_soundscape: Rain.\n\n"
            "non_diegetic_music: N/A",
            "must fall within",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A room.\n\n"
            "overall_soundscape: One. Two. Three. Four. Five.\n\n"
            "non_diegetic_music: N/A",
            "1-4 sentences",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A room.\n\n"
            "overall_soundscape: One. Two. Three. Four.\n\n"
            "non_diegetic_music: One. Two. Three. Four.",
            "1-3 sentences",
        ),
        (
            "integrated_multimodal_description: [Shot 1] A room.\n\n"
            "overall_soundscape: A man says <d>[English] Hi.</d>\n\n"
            "non_diegetic_music: N/A",
            "dialogue belongs in integrated_multimodal_description",
        ),
    ],
)
def test_validation_rejects_bad_prompt_shapes(prompt, expected):
    errors = validate_h3_prompt(prompt, duration=5)
    assert errors, "expected validation to fail"
    assert any(expected in error for error in errors), errors


def test_dialogue_density_warns_over_guide_limit():
    prompt = (
        "integrated_multimodal_description: [Shot 1] The woman (S1) says: "
        "<d>[English] One. Two. Three.</d>\n\n"
        "overall_soundscape: Rain.\n\nnon_diegetic_music: N/A"
    )
    assert validate_h3_prompt(prompt, duration=5) == []
    warnings = h3_prompt_warnings(prompt, duration=5)
    assert any("1-2 sentences per 5s" in warning for warning in warnings)


def test_tool_builds_and_validates():
    tool = MiniMaxH3Prompt()
    built = tool.execute(
        {"mode": "build", "idea": "a lantern flickers in a dark corridor", "duration": 5}
    )
    assert built.success, built.error
    assert built.data["valid"] is True
    assert built.data["prompt"].startswith("integrated_multimodal_description:")

    invalid = tool.execute({"mode": "validate", "prompt": "just a vague idea"})
    assert not invalid.success
    assert invalid.data["valid"] is False
    assert invalid.data["errors"]
