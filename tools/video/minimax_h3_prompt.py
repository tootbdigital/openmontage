"""MiniMax H3 base-prompt builder and validator.

The open-weight H3-Base checkpoints consume the three-field structured prompt
documented in ``VIDEO_PROMPT_WRITING_GUIDE_base_en.md``:

    integrated_multimodal_description: [Shot 1] ...
    overall_soundscape: ...
    non_diegetic_music: ...

The hosted H3 API puts H3-Context-IR in front of this and also accepts looser
prompts; local weights do not, so local ComfyUI generation goes through this
module. It converts an idea, an OpenMontage script artifact, or a scene plan
into that format and rejects prompt shapes H3-Base was not trained on
(viral ``[0s-2s]`` timecodes, a timestamp on Shot 1, negative-prompt lists,
dialogue outside ``<d>[Language] ...</d>`` with a speaker ID).
"""

from __future__ import annotations

import math
import re
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolTier,
)

CORE_FIELDS = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)
DEFAULT_STYLE = "Live-action, cinematic"
DEFAULT_SOUNDSCAPE = (
    "Quiet natural ambience matches the scene, with subtle physical action "
    "sounds and no intelligible speech."
)
DEFAULT_MUSIC = "N/A"
ALIGNMENT_MODES = ("t2va", "i2va", "fl2va", "l2va", "ref2va")

_TIME_RANGE_RE = re.compile(
    r"\[\s*\d+(?:\.\d+)?\s*s?\s*[-\u2013\u2014]\s*\d+(?:\.\d+)?\s*s?\s*\]"
)
_NEGATIVE_PROMPT_RE = re.compile(
    r"(?i)(?:\bnegative[_ ]prompt\s*[:=]|^\s*negative\s+prompt\b|--no\b)"
)
_SHOT_RE = re.compile(r"\[Shot (\d+)\]")
_CUT_RE = re.compile(r"At\s+(\d{2}):(\d{2})\.(\d{3}),\s*(.*)", re.S)
_SPEAKER_ID_RE = re.compile(r"\(S\d+(?:,S\d+)*\)")
_DIALOGUE_RE = re.compile(r"<d>(.*?)</d>", re.S)
_TIMECODE_LINE_RE = re.compile(
    r"^\[\s*(\d+(?:\.\d+)?)\s*s?\s*[-\u2013\u2014]\s*(\d+(?:\.\d+)?)\s*s?\s*\]\s*(.*)$"
)
_PREAMBLE_PREFIXES = (
    "For the target video, at 0.00 seconds into the target video",
    "How the reference pictures align with the target video",
)


class H3PromptError(ValueError):
    """Raised when an H3-Base prompt cannot be built or fails validation."""

    def __init__(self, errors: list[str] | str) -> None:
        self.errors = errors if isinstance(errors, list) else [str(errors)]
        super().__init__("; ".join(self.errors))


def format_cut_time(seconds: float) -> str:
    """Format seconds as the MM:SS.mmm cut timestamp H3-Base expects."""
    ms = int(round(float(seconds) * 1000))
    minutes, remainder = divmod(ms, 60000)
    return f"{minutes:02d}:{remainder / 1000:06.3f}"


def _sentence_count(text: str) -> int:
    stripped = text.strip()
    if not stripped or stripped == "N/A":
        return 0
    parts = [p for p in re.split(r"(?<=[.!?])\s+", stripped) if p.strip()]
    return max(1, len(parts))


def _ensure_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    return text if text[-1] in ".!?" else text + "."


def _has_all_core_fields(text: str) -> bool:
    return all(
        re.search(rf"(?m)^\s*{name}:\s*", text) is not None for name in CORE_FIELDS
    )


def _alignment_instruction(mode: str, duration: float | None, shot_count: int) -> str:
    if mode == "i2va":
        return (
            "For the target video, at 0.00 seconds into the target video, "
            "<Picture 1> (from [Shot 1]) is fully referenced."
        )
    if mode in {"fl2va", "l2va"} and duration is None:
        raise H3PromptError(
            f"alignment mode {mode!r} needs the video duration to format the "
            "reference-picture alignment instruction"
        )
    if mode == "fl2va":
        return (
            "How the reference pictures align with the target video — "
            "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the "
            "target video; Picture 2 (from [Shot "
            f"{shot_count}]) aligns with the {float(duration):.2f}-second mark "
            "of the target video."
        )
    if mode == "l2va":
        return (
            "How the reference pictures align with the target video — "
            f"<Picture 1> (from [Shot {shot_count}]) aligns with the "
            f"{float(duration):.2f}-second mark of the target video."
        )
    return ""


def validate_h3_prompt(text: str, duration: float | None = None) -> list[str]:
    """Return the list of H3-Base prompt-format errors (empty means valid)."""
    errors: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return ["prompt is empty"]
    text = text.strip()

    if _NEGATIVE_PROMPT_RE.search(text):
        errors.append(
            "negative prompt lists are not part of the H3 prompt format; "
            "describe the scene, sound and music positively instead"
        )

    matches: dict[str, re.Match[str]] = {}
    for name in CORE_FIELDS:
        match = re.search(rf"(?m)^\s*{name}:\s*", text)
        if match is None:
            errors.append(f"missing required field '{name}:'")
        else:
            matches[name] = match
    if len(matches) < len(CORE_FIELDS):
        return errors

    ordered = [matches[name] for name in CORE_FIELDS]
    if not (ordered[0].start() < ordered[1].start() < ordered[2].start()):
        errors.append(
            "fields must appear in order: integrated_multimodal_description, "
            "overall_soundscape, non_diegetic_music"
        )
        return errors

    preamble = text[: ordered[0].start()].strip()
    if preamble and not any(preamble.startswith(p) for p in _PREAMBLE_PREFIXES):
        errors.append(
            "unexpected text before integrated_multimodal_description; only the "
            "I2VA/FL2VA/L2VA reference-picture alignment instruction may precede it"
        )

    desc = text[ordered[0].end() : ordered[1].start()].strip()
    soundscape = text[ordered[1].end() : ordered[2].start()].strip()
    music = text[ordered[2].end() :].strip()

    if _TIME_RANGE_RE.search(desc):
        errors.append(
            "viral [0s-2s] timecode blocks are not supported by H3-Base; use "
            "[Shot 1] without a timestamp and 'At MM:SS.mmm, the camera cuts to' "
            "on later shots (that template only works behind hosted H3-Context-IR)"
        )

    markers = list(_SHOT_RE.finditer(desc))
    if not markers:
        errors.append(
            "integrated_multimodal_description must start a shot block with [Shot 1]"
        )
    else:
        if markers[0].group(1) != "1":
            errors.append("the first shot block must be [Shot 1]")
        previous_cut = -1.0
        for index, marker in enumerate(markers):
            number = int(marker.group(1))
            expected = index + 1
            if number != expected:
                errors.append(
                    f"shot blocks must be numbered sequentially: expected "
                    f"[Shot {expected}] but found [Shot {number}]"
                )
            start = marker.end()
            end = markers[index + 1].start() if index + 1 < len(markers) else len(desc)
            body = desc[start:end].strip()
            if number == 1:
                if re.match(r"At\s+\d{1,2}:\d{2}(?:[.:]\d{1,3})?\b", body):
                    errors.append(
                        "[Shot 1] must not carry a timestamp; start the cut clock "
                        "on [Shot 2] with 'At MM:SS.mmm, the camera cuts to'"
                    )
            else:
                cut_match = _CUT_RE.match(body)
                if cut_match is None:
                    errors.append(
                        f"[Shot {number}] must begin with 'At MM:SS.mmm, the "
                        "camera cuts to ...'"
                    )
                else:
                    cut = (
                        int(cut_match.group(1)) * 60
                        + int(cut_match.group(2))
                        + int(cut_match.group(3)) / 1000.0
                    )
                    if cut <= previous_cut:
                        errors.append(
                            f"[Shot {number}] cut time must be strictly greater "
                            "than the previous shot's cut time"
                        )
                    if duration is not None and cut >= float(duration):
                        errors.append(
                            f"[Shot {number}] cut time {cut:.3f}s must fall "
                            f"within the {float(duration):g}s video"
                        )
                    previous_cut = cut
            errors.extend(_validate_dialogue(body))

    if not soundscape:
        errors.append("overall_soundscape must not be empty")
    elif soundscape != "N/A":
        if "<d>" in soundscape:
            errors.append(
                "dialogue belongs in integrated_multimodal_description, not "
                "overall_soundscape"
            )
        sentences = _sentence_count(soundscape)
        if not 1 <= sentences <= 4:
            errors.append(
                f"overall_soundscape must be 1-4 sentences (got {sentences})"
            )

    if not music:
        errors.append("non_diegetic_music must not be empty; use N/A for no music")
    elif music != "N/A":
        if "<d>" in music:
            errors.append(
                "singing or dialogue belongs in integrated_multimodal_description, "
                "not non_diegetic_music"
            )
        sentences = _sentence_count(music)
        if not 1 <= sentences <= 3:
            errors.append(
                f"non_diegetic_music must be 1-3 sentences or N/A (got {sentences})"
            )

    return errors


def _validate_dialogue(body: str) -> list[str]:
    errors: list[str] = []
    if body.count("<d>") != body.count("</d>"):
        errors.append("unbalanced <d>...</d> dialogue tags")
        return errors
    previous_end = 0
    for match in _DIALOGUE_RE.finditer(body):
        inner = match.group(1)
        if "<d>" in inner or "</d>" in inner:
            errors.append("nested <d> tags are not allowed")
        stripped = inner.strip()
        language_match = re.match(
            r"^\[([A-Za-z][A-Za-z0-9 _-]*)\]\s+(\S.*)$", stripped, re.S
        )
        if language_match is None:
            errors.append(
                "dialogue must start with a language tag: "
                "<d>[Language] exact text</d>"
            )
        else:
            spoken = language_match.group(2).strip()
            if not spoken:
                errors.append("dialogue <d> block has no spoken text")
            if _SPEAKER_ID_RE.search(spoken):
                errors.append(
                    "speaker IDs such as (S1) belong outside the <d> block, next "
                    "to the speaker description and delivery"
                )
        prefix = body[previous_end : match.start()]
        if not _SPEAKER_ID_RE.search(prefix):
            errors.append(
                "each dialogue line needs a speaker ID such as (S1) before its "
                "<d> block"
            )
        previous_end = match.end()
    return errors


def h3_prompt_warnings(text: str, duration: float | None = None) -> list[str]:
    """Non-blocking advisories from the official H3 prompt guide."""
    warnings: list[str] = []
    dialogues = _DIALOGUE_RE.findall(text)
    spoken_sentences = 0
    for dialogue in dialogues:
        cleaned = re.sub(r"^\[[^\]]+\]\s*", "", dialogue.strip(), flags=re.S)
        spoken_sentences += _sentence_count(cleaned)
    if duration and spoken_sentences:
        allowed = max(2, math.ceil(float(duration) / 5.0) * 2)
        if spoken_sentences > allowed:
            warnings.append(
                f"{spoken_sentences} spoken sentences for {float(duration):g}s; "
                f"the guide recommends at most 1-2 sentences per 5s "
                f"(<= {allowed} here)"
            )
    if not _SPEAKER_ID_RE.search(text):
        warnings.append(
            "no speaker IDs (S1): fine only when nobody speaks or sings"
        )
    return warnings


class _SpeakerBook:
    """Stable speaker IDs (S1, S2...) reused across shots."""

    def __init__(self) -> None:
        self._by_key: dict[str, str] = {}
        self._count = 0

    def assign(self, key: str | None, explicit_id: str | None = None) -> str:
        if explicit_id:
            normalized = explicit_id.strip().strip("()")
            if not re.fullmatch(r"S\d+", normalized):
                normalized = "S" + re.sub(r"\D", "", normalized)
            self._by_key[key or normalized] = normalized
            return normalized
        key = key or f"speaker-{self._count + 1}"
        if key not in self._by_key:
            self._count += 1
            self._by_key[key] = f"S{self._count}"
        return self._by_key[key]


def _strip_trailing_period(text: str) -> str:
    return text.strip().rstrip(".")


def _dialogue_sentence(
    speaker_desc: str,
    speaker_id: str,
    dialogue: str,
    language: str,
    voiceover: bool,
) -> str:
    descriptor = _strip_trailing_period(speaker_desc) or "The speaker"
    line = f"{descriptor} ({speaker_id})"
    if voiceover:
        return (
            f"{line} says in an off-screen voiceover: "
            f"<d>[{language}] {dialogue.strip()}</d> while the lips of any "
            "on-screen character remain completely closed."
        )
    return f"{line} says: <d>[{language}] {dialogue.strip()}</d>"


def _shot_visual_text(shot: dict[str, Any]) -> str:
    for key in ("description", "visual", "visual_description", "text"):
        value = shot.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _shots_from_script(script: dict[str, Any]) -> list[dict[str, Any]]:
    sections = script.get("sections")
    if not isinstance(sections, list) or not sections:
        raise H3PromptError("script must contain a non-empty 'sections' list")
    shots: list[dict[str, Any]] = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        narration = str(section.get("text") or "").strip()
        if not narration:
            continue
        visual = (
            str(section.get("visual") or section.get("description") or "").strip()
            or "The scene visualizes the narration with a clear subject and action."
        )
        shots.append(
            {
                "description": visual,
                "start_seconds": section.get("start_seconds", 0),
                "speaker": {
                    "key": "narrator",
                    "description": section.get("speaker_directions")
                    or "A clear, measured narrator",
                    "voiceover": True,
                },
                "dialogue": narration,
            }
        )
    if not shots:
        raise H3PromptError("script sections contain no narration text")
    shots[0]["start_seconds"] = 0
    return shots


def _find_script_section(
    script: dict[str, Any] | None, scene: dict[str, Any]
) -> dict[str, Any] | None:
    if not script or not isinstance(script.get("sections"), list):
        return None
    sections = [s for s in script["sections"] if isinstance(s, dict)]
    section_id = scene.get("script_section_id")
    if section_id is not None:
        for section in sections:
            if str(section.get("id")) == str(section_id):
                return section
    scene_start = float(scene.get("start_seconds") or 0)
    scene_end = float(scene.get("end_seconds") or 0)
    for section in sections:
        start = float(section.get("start_seconds") or 0)
        end = float(section.get("end_seconds") or scene_end)
        if start <= scene_start < max(end, start + 1e-6) or (
            scene_start <= start < max(scene_end, scene_start + 1e-6)
        ):
            return section
    return None


def _shots_from_scene_plan(
    scene_plan: dict[str, Any], script: dict[str, Any] | None
) -> list[dict[str, Any]]:
    scenes = scene_plan.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise H3PromptError("scene_plan must contain a non-empty 'scenes' list")
    shots: list[dict[str, Any]] = []
    for scene in scenes:
        if not isinstance(scene, dict):
            continue
        visual = str(scene.get("description") or "").strip()
        if visual:
            try:
                from lib.shot_prompt_builder import build_shot_prompt

                visual = build_shot_prompt(scene)
            except Exception:
                pass
        if not visual:
            visual = str(scene.get("shot_intent") or "A cinematic shot.").strip()
        shot: dict[str, Any] = {
            "description": visual,
            "start_seconds": float(scene.get("start_seconds") or 0),
        }
        lines: list[dict[str, Any]] = []
        actions = scene.get("character_actions") or []
        if isinstance(actions, list):
            for action in actions:
                if not isinstance(action, dict):
                    continue
                dialogue = str(action.get("dialogue") or "").strip()
                if dialogue:
                    character_id = str(
                        action.get("character_id") or "on-screen character"
                    )
                    lines.append(
                        {
                            "speaker": {
                                "key": character_id,
                                "description": f"The on-screen character ({character_id})"
                                if character_id
                                else "The on-screen character",
                            },
                            "dialogue": dialogue,
                        }
                    )
        section = _find_script_section(script, scene)
        if section and str(section.get("text") or "").strip():
            lines.append(
                {
                    "speaker": {
                        "key": "narrator",
                        "description": section.get("speaker_directions")
                        or "A clear, measured narrator",
                        "voiceover": True,
                    },
                    "dialogue": str(section["text"]).strip(),
                }
            )
        if lines:
            shot["lines"] = lines
        shots.append(shot)
    if not shots:
        raise H3PromptError("scene_plan has no usable scenes")
    shots[0]["start_seconds"] = 0
    return shots


def _shots_from_idea_text(text: str) -> tuple[list[dict[str, Any]], str | None]:
    lines = [line.strip() for line in text.strip().splitlines()]
    timecoded: list[tuple[float, str]] = []
    preamble: list[str] = []
    tail: list[str] = []
    audio_note: str | None = None
    for line in lines:
        if not line:
            continue
        match = _TIMECODE_LINE_RE.match(line)
        if match:
            body = re.sub(
                r"^Shot\s+\d+\s*:\s*", "", match.group(3).strip(), flags=re.I
            )
            timecoded.append((float(match.group(1)), body or "The scene continues."))
            continue
        lowered = line.lower()
        if lowered.rstrip(":") in {"timeline", "storyboard"}:
            continue
        if lowered.startswith("audio:"):
            audio_note = line.split(":", 1)[1].strip() or None
            continue
        if lowered.startswith("negative"):
            continue
        if timecoded:
            tail.append(line)
        else:
            preamble.append(line)
    if not timecoded:
        return [{"description": text.strip(), "start_seconds": 0}], None
    shots: list[dict[str, Any]] = []
    for start, body in timecoded:
        shots.append({"description": body, "start_seconds": start})
    shots[0]["start_seconds"] = 0
    if preamble:
        shots[0]["description"] = (
            " ".join(preamble) + " " + shots[0]["description"]
        ).strip()
    if tail:
        shots[-1]["description"] = (
            shots[-1]["description"] + " " + " ".join(tail)
        ).strip()
    return shots, audio_note


def _render_shots(
    shots: list[dict[str, Any]],
    *,
    style: str | None,
    language: str,
    speakers: _SpeakerBook,
) -> str:
    blocks: list[str] = []
    previous_cut = -1.0
    for index, shot in enumerate(shots):
        if not isinstance(shot, dict):
            raise H3PromptError(f"shot {index + 1} must be an object")
        description = _shot_visual_text(shot)
        if not description:
            raise H3PromptError(f"shot {index + 1} has no description")
        if index == 0:
            style_text = (shot.get("style") or style or "").strip()
            if style_text and not description.lower().startswith(
                style_text.lower()
            ):
                separator = " " if style_text[-1] in ".!?" else ", "
                body = f"{style_text}{separator}{description}"
            else:
                body = description
            prefix = "[Shot 1]"
        else:
            cut = shot.get("start_seconds", shot.get("cut_seconds"))
            if cut is None:
                raise H3PromptError(
                    f"shot {index + 1} needs start_seconds for its cut timestamp"
                )
            cut = float(cut)
            if cut < previous_cut:
                raise H3PromptError(
                    f"shot {index + 1} start_seconds must not go backwards"
                )
            transition = str(shot.get("transition") or "the camera cuts to").strip()
            prefix = f"[Shot {index + 1}] At {format_cut_time(cut)}, {transition}"
            body = description
            previous_cut = cut
        camera = shot.get("camera")
        parts = [f"{prefix} {body}".strip()]
        if isinstance(camera, str) and camera.strip():
            parts.append(_ensure_sentence(camera))
        lines = shot.get("lines")
        if lines is None:
            lines = []
            dialogue = shot.get("dialogue")
            if isinstance(dialogue, str) and dialogue.strip():
                lines = [
                    {
                        "speaker": shot.get("speaker"),
                        "dialogue": dialogue,
                        "language": shot.get("language"),
                        "voiceover": shot.get("voiceover"),
                    }
                ]
        for line in lines or []:
            if not isinstance(line, dict):
                continue
            text = str(line.get("dialogue") or "").strip()
            if not text:
                continue
            speaker = line.get("speaker")
            if isinstance(speaker, dict):
                key = speaker.get("key") or speaker.get("id") or speaker.get(
                    "description"
                )
                explicit_id = speaker.get("id")
                description_text = str(
                    speaker.get("description") or "The speaker"
                )
                voiceover = bool(
                    line.get("voiceover")
                    if line.get("voiceover") is not None
                    else speaker.get("voiceover", False)
                )
            elif isinstance(speaker, str) and speaker.strip():
                key = speaker.strip()
                explicit_id = None
                description_text = speaker.strip()
                voiceover = bool(line.get("voiceover"))
            else:
                key = None
                explicit_id = None
                description_text = "The speaker"
                voiceover = bool(line.get("voiceover"))
            speaker_id = speakers.assign(key, explicit_id)
            line_language = str(line.get("language") or language)
            parts.append(
                _dialogue_sentence(
                    description_text, speaker_id, text, line_language, voiceover
                )
            )
        blocks.append(" ".join(parts).strip())
    if not blocks:
        raise H3PromptError("no shots to render")
    return " ".join(blocks)


def build_h3_prompt(
    source: str | dict[str, Any] | None = None,
    *,
    idea: str | None = None,
    script: dict[str, Any] | None = None,
    scene_plan: dict[str, Any] | None = None,
    shots: list[dict[str, Any]] | None = None,
    soundscape: str | None = None,
    music: str | None = None,
    style: str | None = DEFAULT_STYLE,
    language: str = "English",
    duration: float | None = None,
    silent: bool = False,
    alignment_mode: str = "t2va",
) -> str:
    """Build (or normalize and validate) an official MiniMax H3 base prompt.

    Accepts an idea string, an OpenMontage script artifact, a scene plan
    (optionally paired with a script), a list of shot dicts, or an already
    formatted official prompt (which is validated and returned in place,
    with the alignment instruction added if the mode needs one).
    """
    if alignment_mode not in ALIGNMENT_MODES:
        raise H3PromptError(
            f"unknown alignment_mode {alignment_mode!r}; expected one of "
            f"{', '.join(ALIGNMENT_MODES)}"
        )

    if isinstance(source, dict) and not any(
        (idea, script, scene_plan, shots)
    ):
        if "sections" in source:
            script = source
        elif "scenes" in source:
            scene_plan = source
        elif "shots" in source:
            shots = source["shots"]
        elif _has_all_core_fields(str(source.get("prompt") or "")):
            source = str(source["prompt"])
        else:
            raise H3PromptError(
                "structured source must be a script artifact ('sections'), "
                "a scene plan ('scenes'), or a dict with 'shots'"
            )

    if isinstance(source, str) and _has_all_core_fields(source):
        errors = validate_h3_prompt(source, duration=duration)
        if errors:
            raise H3PromptError(errors)
        text = source.strip()
        if alignment_mode in {"i2va", "fl2va", "l2va"} and not any(
            text.startswith(prefix) for prefix in _PREAMBLE_PREFIXES
        ):
            shot_numbers = [int(n) for n in _SHOT_RE.findall(text)]
            shot_count = max(shot_numbers) if shot_numbers else 1
            instruction = _alignment_instruction(
                alignment_mode, duration, shot_count
            )
            text = f"{instruction}\n\n{text}"
        return text

    audio_note: str | None = None
    if shots is not None:
        shot_list = list(shots)
    elif scene_plan is not None:
        shot_list = _shots_from_scene_plan(scene_plan, script)
    elif script is not None:
        shot_list = _shots_from_script(script)
        if duration is None and script.get("total_duration_seconds"):
            duration = float(script["total_duration_seconds"])
    else:
        raw_idea = idea if idea is not None else source
        if not isinstance(raw_idea, str) or not raw_idea.strip():
            raise H3PromptError("provide an idea, prompt, script, scene_plan or shots")
        shot_list, audio_note = _shots_from_idea_text(raw_idea)

    speakers = _SpeakerBook()
    description = _render_shots(
        shot_list, style=style, language=language, speakers=speakers
    )

    if silent:
        soundscape_text = "N/A"
        music_text = "N/A"
    else:
        soundscape_text = (
            soundscape.strip()
            if isinstance(soundscape, str) and soundscape.strip()
            else (audio_note or DEFAULT_SOUNDSCAPE)
        )
        music_text = (
            music.strip()
            if isinstance(music, str) and music.strip()
            else DEFAULT_MUSIC
        )

    prompt = (
        f"integrated_multimodal_description: {description}\n\n"
        f"overall_soundscape: {soundscape_text}\n\n"
        f"non_diegetic_music: {music_text}"
    )

    if alignment_mode in {"i2va", "fl2va", "l2va"}:
        instruction = _alignment_instruction(
            alignment_mode, duration, len(shot_list)
        )
        prompt = f"{instruction}\n\n{prompt}"

    errors = validate_h3_prompt(prompt, duration=duration)
    if errors:
        raise H3PromptError(errors)
    return prompt


class MiniMaxH3Prompt(BaseTool):
    """Construct or validate the structured prompt H3-Base consumes."""

    name = "minimax_h3_prompt"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "video_prompt"
    provider = "minimax"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    agent_skills = ["minimax-h3"]

    capabilities = ["build_h3_prompt", "validate_h3_prompt"]
    best_for = [
        "turning an idea, OpenMontage script or scene plan into an H3-Base prompt",
        "checking a prompt before running local MiniMax H3 in ComfyUI",
    ]
    not_good_for = ["generating video itself"]

    input_schema = {
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["build", "validate"],
                "default": "build",
            },
            "prompt": {
                "type": "string",
                "description": (
                    "Idea text when building, or the full official prompt to "
                    "validate. A formatted prompt is validated and reused as-is."
                ),
            },
            "idea": {"type": "string"},
            "script": {
                "type": "object",
                "description": "OpenMontage script artifact with sections[]",
            },
            "scene_plan": {
                "type": "object",
                "description": "OpenMontage scene_plan artifact with scenes[]",
            },
            "shots": {
                "type": "array",
                "items": {"type": "object"},
                "description": (
                    "Structured shots: description, start_seconds (shot 2+), "
                    "camera, speaker, dialogue, language, voiceover"
                ),
            },
            "soundscape": {"type": "string"},
            "music": {"type": "string"},
            "style": {"type": "string", "default": DEFAULT_STYLE},
            "language": {"type": "string", "default": "English"},
            "duration": {"type": "number"},
            "silent": {"type": "boolean", "default": False},
            "alignment_mode": {
                "type": "string",
                "enum": list(ALIGNMENT_MODES),
                "default": "t2va",
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=128, vram_mb=0, disk_mb=0, network_required=False
    )
    idempotency_key_fields = ["prompt", "idea", "script", "scene_plan", "shots"]
    side_effects = []
    user_visible_verification = [
        "Read the returned prompt: three fields, [Shot 1] untimed, dialogue in <d> with speaker IDs"
    ]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        duration = inputs.get("duration")
        duration = float(duration) if duration is not None else None
        text = inputs.get("prompt")
        if inputs.get("mode") == "validate":
            if not isinstance(text, str) or not text.strip():
                return ToolResult(
                    success=False,
                    error="mode='validate' requires a 'prompt' string",
                )
            errors = validate_h3_prompt(text, duration=duration)
            warnings = h3_prompt_warnings(text, duration=duration)
            return ToolResult(
                success=not errors,
                error="; ".join(errors) if errors else None,
                data={
                    "prompt": text,
                    "valid": not errors,
                    "errors": errors,
                    "warnings": warnings,
                },
            )
        try:
            prompt = build_h3_prompt(
                idea=inputs.get("idea") or text,
                script=inputs.get("script"),
                scene_plan=inputs.get("scene_plan"),
                shots=inputs.get("shots"),
                soundscape=inputs.get("soundscape"),
                music=inputs.get("music"),
                style=inputs.get("style", DEFAULT_STYLE),
                language=inputs.get("language", "English"),
                duration=duration,
                silent=bool(inputs.get("silent", False)),
                alignment_mode=inputs.get("alignment_mode", "t2va"),
            )
        except H3PromptError as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                data={"valid": False, "errors": exc.errors},
            )
        warnings = h3_prompt_warnings(prompt, duration=duration)
        return ToolResult(
            success=True,
            data={
                "prompt": prompt,
                "valid": True,
                "errors": [],
                "warnings": warnings,
                "duration": duration,
            },
        )
