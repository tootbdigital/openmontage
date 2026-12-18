"""caption_layout: deterministic caption placement + visual preflight on real pixels."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.video.caption_layout import (
    CaptionLayout,
    Cue,
    TextMeasure,
    block_height,
    build_ass,
    find_font,
    layout_cues,
    parse_srt,
    preflight,
    vertical_contract,
)

pytestmark = pytest.mark.skipif(not shutil.which("fc-match") or not shutil.which("ffmpeg"),
                                reason="needs fontconfig and ffmpeg")


@pytest.fixture(scope="module")
def font():
    return find_font("sans-serif", bold=True)


@pytest.fixture(scope="module")
def measure(font):
    return TextMeasure(font[0])


def _ass_fields(ass: str, key: str) -> str:
    return re.search(rf"^{key}:\s*(.+)$", ass, re.M).group(1).strip()


def test_ass_declares_the_output_canvas(font, measure):
    # Regression: an SRT burned through force_style is laid out on libass's 384x288 canvas.
    c = vertical_contract(1080, 1920)
    placed, _ = layout_cues([Cue(0, 1, "olá")], c, measure)
    ass = build_ass(placed, c, font[1])
    assert _ass_fields(ass, "PlayResX") == "1080"
    assert _ass_fields(ass, "PlayResY") == "1920"
    assert _ass_fields(ass, "WrapStyle") == "2"  # we wrap; libass must not re-wrap


def test_oversized_request_is_bounded(measure):
    c = vertical_contract()
    for req in (52 * 1920 / 288, 120, 300):
        placed, notes = layout_cues([Cue(0, 1, "carro dos sonhos")], c, measure, requested_size=req)
        assert c.font_min <= placed[0].size <= c.font_max
        assert notes  # the substitution is reported, not silent


def test_legacy_small_value_is_not_honoured_as_pixels(measure):
    c = vertical_contract()
    placed, notes = layout_cues([Cue(0, 1, "oi")], c, measure, requested_size=14)
    assert placed[0].size == c.font_default and "outside the output scale" in notes[0]


def test_long_cue_wraps_inside_the_safe_width(measure):
    c = vertical_contract()
    text = "você paga um pau pra ser brasileiro mano de verdade"
    placed, _ = layout_cues([Cue(0, 2, text)], c, measure, requested_size=84)
    p = placed[0]
    assert len(p.lines) <= c.max_lines
    assert all(measure.width(line, p.size, c.outline) <= c.max_text_width for line in p.lines)
    assert " ".join(p.lines) == text  # no word dropped or cut
    assert p.box[0] >= c.safe_left and p.box[2] <= c.width - c.safe_right
    assert not p.violations


def test_unbreakable_word_is_flagged_not_clipped(measure):
    c = vertical_contract()
    placed, _ = layout_cues([Cue(0, 1, "x" * 80)], c, measure)
    assert "word_too_wide" in placed[0].violations


def test_campaign_margin_sets_the_caption_bottom(measure):
    # DEADWEB passes legenda_marginv=480; the engine only knows "distance from the bottom, in px".
    c = vertical_contract(caption_margin_v=480)
    placed, _ = layout_cues([Cue(0, 1, "tô louco pra ver")], c, measure)
    assert placed[0].bottom == 1920 - 480
    ass = build_ass(placed, c, "Sans")
    # per-event MarginV = distance from the frame bottom to the block's bottom edge
    ev = [l for l in ass.splitlines() if l.startswith("Dialogue:")][0]
    assert ev.split(",")[7] == "480"


def test_caption_never_enters_the_hook_band(measure):
    c = vertical_contract(caption_margin_v=1700)  # would put captions at the top
    placed, _ = layout_cues([Cue(0, 1, "linha um linha dois linha tres")], c, measure)
    assert placed[0].box[1] >= c.hook_band[1] + c.gap


def test_caption_stays_above_platform_ui(measure):
    c = vertical_contract(caption_margin_v=20)
    placed, _ = layout_cues([Cue(0, 1, "embaixo demais")], c, measure)
    assert placed[0].bottom <= c.height - c.safe_bottom


def test_caption_moves_off_a_face(measure):
    c = vertical_contract()
    face = (380, 1250, 700, 1500)  # face right where captions sit by default
    placed, _ = layout_cues([Cue(0, 1, "olha isso")], c, measure, faces={0: [face]})
    p = placed[0]
    assert p.moved_for_face and not p.violations
    pad = c.face_pad
    assert not (p.box[0] < face[2] + pad and face[0] - pad < p.box[2]
                and p.box[1] < face[3] + pad and face[1] - pad < p.box[3])


def test_no_room_for_caption_is_a_violation(measure):
    c = vertical_contract()
    face = (0, c.hook_band[1], 1080, c.height)  # face fills everything below the hook
    placed, _ = layout_cues([Cue(0, 1, "sem lugar")], c, measure, faces={0: [face]})
    assert "face_obstruction" in placed[0].violations


def test_srt_parsing_drops_empty_cues():
    cues = parse_srt("1\n00:00:00,790 --> 00:00:02,170\n\n2\n00:00:02,200 --> 00:00:03,000\n<b>oi</b> {\\i1}gente\n")
    assert [(c.start, c.text) for c in cues] == [(2.2, "oi gente")]


# --- real pixels ------------------------------------------------------------

def _clean_video(tmp: Path) -> Path:
    v = tmp / "clean.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x406080:s=1080x1920:d=2:r=10",
                    "-pix_fmt", "yuv420p", str(v)], check=True)
    return v


def test_preflight_catches_the_force_style_bug(tmp_path: Path):
    # What the conductor wrote by hand: FontSize=52, MarginV=180 meant as pixels.
    v = _clean_video(tmp_path)
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nnegamos a familia\n", encoding="utf-8")
    bad = tmp_path / "bad.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-vf",
                    f"subtitles='{srt}':force_style='FontName=Sans,FontSize=52,Bold=1,MarginV=180,Alignment=2'",
                    str(bad)], check=True)
    c = vertical_contract()
    r = preflight(str(v), str(bad), [1.0], c, tmp_path / "pf", overlay_is_video=True)
    assert not r["ok"]
    v_ = set(r["frames"][0]["violations"])
    assert v_ & {"caption_in_hook_band", "oversized_caption", "clipped_at_frame_edge", "outside_safe_area"}


def test_layout_passes_preflight_and_writes_renderer_independent_json(tmp_path: Path):
    v = _clean_video(tmp_path)
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nnegamos a família\n\n"
                   "2\n00:00:01,000 --> 00:00:02,000\nvocê paga um pau pra ser brasileiro mano\n", encoding="utf-8")
    ass = tmp_path / "s.ass"
    r = CaptionLayout().execute({"operation": "layout", "subtitle_path": str(srt), "video_path": str(v),
                                 "output_path": str(ass), "caption_margin_v": 480,
                                 "style": {"font": "sans-serif", "font_size": 52 * 1920 / 288}})
    assert r.success, r.error
    assert r.data["violations"] == []
    doc = json.loads(Path(r.data["layout"]).read_text(encoding="utf-8"))
    assert doc["units"] == "px" and doc["canvas"] == {"width": 1080, "height": 1920, "origin": "top-left"}
    assert all(cue["bottom"] == 1440 for cue in doc["cues"])
    pf = CaptionLayout().execute({"operation": "preflight", "video_path": str(v), "overlay_path": str(ass),
                                  "times": [0.5, 1.5], "work_dir": str(tmp_path / "pf")})
    assert pf.success, pf.error
    assert pf.data["ok"], pf.data["frames"]
    for f in pf.data["frames"]:
        box = f["box"]
        assert box[3] <= 1440 + 8 and box[1] >= 600   # low band, below the hook band
        # rendered block matches the planned one within a few pixels of anti-aliasing
    planned = doc["cues"][1]["box"]
    real = pf.data["frames"][1]["box"]
    assert abs(real[3] - planned[3]) <= 24 and abs((real[0] + real[2]) / 2 - doc['cues'][1]['center_x']) <= 12
    assert real[2] - real[0] <= planned[2] - planned[0] + 24   # measured width ≥ rendered width


def test_hook_collision_is_detected(tmp_path: Path):
    v = _clean_video(tmp_path)
    ass = tmp_path / "top.ass"
    ass.write_text("[Script Info]\nPlayResX: 1080\nPlayResY: 1920\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, "
                   "PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                   "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
                   "MarginV, Encoding\nStyle: D,Sans,70,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,"
                   "0,0,1,4,0,8,60,120,300,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, "
                   "MarginV, Effect, Text\nDialogue: 0,0:00:00.00,0:00:02.00,D,,0,0,0,,legenda no lugar do gancho\n",
                   encoding="utf-8")
    r = preflight(str(v), str(ass), [1.0], vertical_contract(), tmp_path / "pf")
    assert "caption_in_hook_band" in r["frames"][0]["violations"]


def test_burn_subtitles_keeps_an_authored_ass(tmp_path: Path):
    from tools.video.video_compose import VideoCompose
    v = _clean_video(tmp_path)
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\noi\n", encoding="utf-8")
    ass = tmp_path / "s.ass"
    assert CaptionLayout().execute({"operation": "layout", "subtitle_path": str(srt),
                                    "output_path": str(ass), "avoid_faces": False}).success
    r = VideoCompose().execute({"operation": "burn_subtitles", "input_path": str(v), "subtitle_path": str(ass),
                                "output_path": str(tmp_path / "out.mp4")})
    assert r.success, r.error
    assert r.data["renderer"] == "libass:ass-as-authored"
    assert "force_style" not in r.data["video_filter"]


def test_text_box_ignores_encoding_specks(tmp_path):
    """A 1-px encoding speck far from the text must not stretch the box (false hook/caption collision)."""
    from PIL import Image, ImageDraw
    from tools.video.caption_layout import text_box
    clean = Image.new("RGB", (1080, 1920), (20, 20, 20))
    text = clean.copy()
    ImageDraw.Draw(text).rectangle([150, 255, 925, 395], fill=(255, 255, 255))   # hook block
    text.putpixel((540, 1380), (255, 255, 255))                                 # speck near the caption
    text.paste((255, 255, 255), (300, 1700, 302, 1702))                         # 2x2 speck
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    clean.save(a); text.save(b)
    assert text_box(a, b) == (150, 255, 926, 396)


def _doc_for(lines_per_cue, size=66):
    from tools.video.caption_layout import find_font, vertical_contract
    from dataclasses import asdict
    path, fam = find_font("sans-serif")
    c = vertical_contract(1080, 1920, caption_margin_v=480, hook=True)
    cues = [{"start": i * 1.0, "end": i * 1.0 + 0.9, "lines": lines, "font_size": size, "bottom": 1440,
             "box": [0, 0, 0, 0], "center_x": c.center_x} for i, lines in enumerate(lines_per_cue)]
    return {"contract": dict(asdict(c), center_x=c.center_x), "font": {"path": path, "family": fam}, "cues": cues}


def test_remotion_props_keep_layout_and_split_words_by_line():
    from tools.video.caption_layout import remotion_props
    doc = _doc_for([["louco pra ver"], ["esse", "carro"]])
    words = [[{"word": "louco", "start": 0.0, "end": 0.3}, {"word": "pra", "start": 0.3, "end": 0.5},
              {"word": "ver", "start": 0.5, "end": 0.8}],
             [{"word": "esse", "start": 1.0, "end": 1.2}, {"word": "carro", "start": 1.2, "end": 1.6}]]
    p = remotion_props(doc, words, "video.mp4", "font.otf", fps=30, duration_s=2.0)
    assert p["durationInFrames"] == 60 and p["width"] == 1080
    c0, c1 = p["cues"]
    assert c0["bottom"] == 1440 and c0["centerX"] == doc["contract"]["center_x"] and c0["lineHeightPx"] == 66
    assert [[w["word"] for w in line] for line in c1["lines"]] == [["esse"], ["carro"]]
    assert c1["lines"][1][0]["startMs"] == 1200
    assert 1.0 <= c0["pop"] <= 1.08


def test_remotion_props_refuse_words_that_do_not_match_the_lines():
    import pytest
    from tools.video.caption_layout import remotion_props
    doc = _doc_for([["louco pra ver"]])
    with pytest.raises(ValueError):
        remotion_props(doc, [[{"word": "louco", "start": 0, "end": 1}]], "v.mp4", "f.otf", 30, 1.0)


def test_remotion_pop_shrinks_when_the_line_fills_the_width():
    from tools.video.caption_layout import remotion_props
    long = "paralelepipedo extraordinariamente"
    doc = _doc_for([[long]], size=84)
    words = [[{"word": w, "start": 0, "end": 0.5} for w in long.split()]]
    p = remotion_props(doc, words, "v.mp4", "f.otf", 30, 1.0)
    assert p["cues"][0]["pop"] < 1.08



def test_long_word_pop_keeps_the_space_beside_it():
    """Real case: "uma águabacteriostática," — the scaled word covered the space."""
    from tools.video.caption_layout import TextMeasure, remotion_props
    doc = _doc_for([["uma água bacteriostática"]])
    words = [[{"word": w, "start": i * 0.2, "end": i * 0.2 + 0.2} for i, w in enumerate("uma água bacteriostática".split())]]
    meas = TextMeasure(doc["font"]["path"])
    space = meas.width("a a", 66) - 2 * meas.width("a", 66)
    for w in remotion_props(doc, words, "v.mp4", "f.otf", 30, 1.0)["cues"][0]["lines"][0]:
        grown = meas.width(w["word"], 66) * (w["pop"] - 1) / 2
        assert w["pop"] >= 1.0 and grown <= 0.45 * space


def test_remotion_props_highlight_only_has_no_pop():
    from tools.video.caption_layout import remotion_props
    doc = _doc_for([["louco pra ver"]])
    words = [[{"word": w, "start": i * 0.2, "end": i * 0.2 + 0.2} for i, w in enumerate("louco pra ver".split())]]
    p = remotion_props(doc, words, "v.mp4", "f.otf", 30, 1.0, {"animate": False})
    assert p["animate"] is False and p["cues"][0]["pop"] == 1.0
