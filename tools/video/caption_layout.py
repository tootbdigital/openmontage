"""Deterministic caption layout and visual preflight for vertical (9:16) video.

Why this exists: an SRT burned with ``subtitles=...:force_style=...`` is laid out by
libass on a 384x288 virtual canvas that is then scaled to the video. ``FontSize=52`` or
``MarginV=180`` therefore mean ~347 px and ~1200 px on a 1080x1920 frame, not 52 and 180.
An agent (or a human) writing pixel values into force_style gets giant captions in the
top third, clipped at the edges. Nothing downstream noticed, because the only "check"
was the agent's own description of what it meant to do.

This module moves the mandatory, technical part of caption placement out of prose and
into code:

* ``LayoutContract`` — the frame's fixed zones: platform UI safe areas, the hook band at
  the top, where captions sit, font-size bounds and the line limit.
* ``layout_cues`` / ``build_ass`` — turn timed cues into an ASS file whose PlayRes is the
  output resolution (units are real pixels), with font size clamped, lines wrapped by
  measuring the actual font, and each cue moved off a face when it would cover one.
  Anything that cannot be satisfied is reported as a violation instead of rendered.
* ``preflight`` — renders a handful of representative frames, finds where text actually
  landed (difference against the clean frame), detects faces, and checks the contract.
  It runs before the full render, so a bad layout costs seconds, not a render.

Creative choices (font, colours, words per cue, requested size, caption height) stay
with whoever writes edit_decisions.subtitles; the contract only bounds them.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ResumeSupport,
    RetryPolicy,
    ToolResult,
    ToolStability,
    ToolTier,
)

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 (pixels, x1/y1 exclusive)


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

@dataclass
class LayoutContract:
    width: int = 1080
    height: int = 1920
    safe_top: int = 220        # status bar / platform header
    safe_bottom: int = 400     # caption, buttons and progress bar of Reels/TikTok/Shorts
    safe_left: int = 60
    safe_right: int = 120      # like/comment/share column
    hook_band: tuple[int, int] | None = (220, 600)   # reserved for the fixed hook (top)
    caption_bottom: int = 1440  # y of the caption block's bottom edge
    font_min: int = 48
    font_max: int = 84
    font_default: int = 66
    max_lines: int = 2
    line_gap: float = 0.12      # extra space between lines, as a fraction of font size
    outline: int = 5
    face_pad: int = 24
    gap: int = 24               # minimum distance between caption block and hook band

    @property
    def max_text_width(self) -> int:
        return self.width - self.safe_left - self.safe_right

    @property
    def center_x(self) -> int:
        # Centred between the side safe margins — the same centre libass uses for an
        # Alignment=2 line with MarginL=safe_left, MarginR=safe_right.
        return (self.safe_left + self.width - self.safe_right) // 2

    @property
    def lowest_bottom(self) -> int:
        return self.height - self.safe_bottom

    @property
    def safe_rect(self) -> Box:
        return (self.safe_left, self.safe_top, self.width - self.safe_right, self.height - self.safe_bottom)


def vertical_contract(width: int = 1080, height: int = 1920, *, caption_margin_v: int | None = None,
                      hook: bool = True) -> LayoutContract:
    """Contract for 9:16 short-form (Reels, TikTok, Shorts), scaled from the 1080x1920 reference.

    caption_margin_v: distance from the frame bottom to the caption block's bottom edge,
    in output pixels (the agency's ``legenda_marginv``). It is clamped so captions stay
    above the platform UI and below the hook band.
    """
    sx, sy = width / 1080, height / 1920
    c = LayoutContract(
        width=width, height=height,
        safe_top=round(220 * sy), safe_bottom=round(400 * sy),
        safe_left=round(60 * sx), safe_right=round(120 * sx),
        hook_band=(round(220 * sy), round(600 * sy)) if hook else None,
        font_min=round(48 * sx), font_max=round(84 * sx), font_default=round(66 * sx),
        outline=max(2, round(5 * sx)), face_pad=round(24 * sx), gap=round(24 * sy),
    )
    c.caption_bottom = height - (round(480 * sy) if caption_margin_v is None else int(caption_margin_v))
    c.caption_bottom = clamp_bottom(c, c.caption_bottom, block_h=block_height(c, c.font_max, c.max_lines))
    return c


def block_height(c: LayoutContract, size: int, lines: int) -> int:
    return round(lines * size + (lines - 1) * size * c.line_gap + 2 * c.outline)


def clamp_bottom(c: LayoutContract, bottom: int, block_h: int) -> int:
    """Keep a caption block between the hook band (plus gap) and the platform UI."""
    top_limit = (c.hook_band[1] if c.hook_band else c.safe_top) + c.gap
    bottom = min(bottom, c.lowest_bottom)
    return max(bottom, top_limit + block_h)


# ---------------------------------------------------------------------------
# Measuring text (mirrors libass sizing: ASS Fontsize = ascent + descent)
# ---------------------------------------------------------------------------

def find_font(name: str | None, bold: bool = True) -> tuple[str, str]:
    """(path, family) of the face fontconfig — and therefore libass — renders for ``name``.

    Bold matters: libass draws Bold=-1 with the bold face, which is ~10% wider than the regular file.
    """
    if shutil.which("fc-match"):
        pattern = (name or "sans-serif") + (":bold" if bold else "")
        out = subprocess.run(["fc-match", "-f", "%{file}\t%{family[0]}", pattern],
                             capture_output=True, text=True).stdout
        if "\t" in out:
            path, fam = out.split("\t", 1)
            if Path(path).exists():
                return path, fam.strip()
    raise RuntimeError(f"no font found for {name!r} (fontconfig/fc-match required)")


class TextMeasure:
    def __init__(self, font_path: str):
        self.path = font_path
        self._cache: dict[int, Any] = {}

    def _font(self, size: int):
        from PIL import ImageFont
        if size not in self._cache:
            probe = ImageFont.truetype(self.path, 100)
            a, d = probe.getmetrics()
            em = max(1, round(size * 100 / (a + d)))
            self._cache[size] = ImageFont.truetype(self.path, em)
        return self._cache[size]

    def width(self, text: str, size: int, outline: int = 0) -> int:
        return round(self._font(size).getlength(text)) + 2 * outline


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

@dataclass
class Cue:
    start: float
    end: float
    text: str


@dataclass
class PlacedCue:
    start: float
    end: float
    lines: list[str]
    size: int
    bottom: int
    box: Box
    moved_for_face: bool = False
    violations: list[str] = field(default_factory=list)


_TS = r"(\d+):(\d+):(\d+)[,.](\d+)"


def parse_srt(text: str) -> list[Cue]:
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = block.strip().splitlines()
        for i, line in enumerate(lines):
            m = re.match(rf"\s*{_TS}\s*-->\s*{_TS}", line)
            if m:
                g = [int(x) for x in m.groups()]
                start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 10 ** len(m.group(4))
                end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 10 ** len(m.group(8))
                body = " ".join(x.strip() for x in lines[i + 1:] if x.strip())
                body = re.sub(r"<[^>]+>|\{[^}]*\}", "", body).strip()
                if body:
                    cues.append(Cue(start, end, body))
                break
    return cues


def wrap(words: list[str], measure: TextMeasure, size: int, max_w: int, outline: int) -> list[str] | None:
    """Greedy wrap by measured width. None if a single word is wider than the line."""
    lines: list[str] = []
    cur = ""
    for w in words:
        if measure.width(w, size, outline) > max_w:
            return None
        cand = f"{cur} {w}".strip()
        if measure.width(cand, size, outline) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _requested_size(c: LayoutContract, requested: Any) -> tuple[int, str | None]:
    try:
        r = float(requested)
    except (TypeError, ValueError):
        return c.font_default, None
    if r < c.font_min / 2 or r > c.font_max * 2:
        # Far outside the frame's scale (e.g. a value meant for libass's 288-line canvas):
        # not a size we can honour by clamping, so fall back to the contract default.
        return c.font_default, f"font_size {requested} outside the output scale; used {c.font_default}"
    s = int(round(min(max(r, c.font_min), c.font_max)))
    return s, (f"font_size {requested} clamped to {s}" if s != r else None)


def _intersects(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _block_box(c: LayoutContract, measure: TextMeasure, lines: list[str], size: int, bottom: int) -> Box:
    w = max(measure.width(x, size, c.outline) for x in lines)
    h = block_height(c, size, len(lines))
    x0 = c.center_x - w // 2
    return (x0, bottom - h, x0 + w, bottom)


def layout_cues(cues: list[Cue], c: LayoutContract, measure: TextMeasure, requested_size: Any = None,
                faces: dict[int, list[Box]] | None = None) -> tuple[list[PlacedCue], list[str]]:
    """Place every cue under the contract. faces: cue index -> face boxes in output pixels."""
    base, note = _requested_size(c, requested_size)
    notes = [note] if note else []
    placed = []
    for i, cue in enumerate(cues):
        words = cue.text.split()
        size, lines, viol = base, None, []
        while size >= c.font_min:
            lines = wrap(words, measure, size, c.max_text_width, c.outline)
            if lines is not None and len(lines) <= c.max_lines:
                break
            size -= 2
        if lines is None:
            size = c.font_min
            viol.append("word_too_wide")
            lines = [cue.text]
        elif len(lines) > c.max_lines:
            size = c.font_min
            lines = wrap(words, measure, size, c.max_text_width, c.outline) or [cue.text]
            viol.append("too_many_lines")
        size = max(size, c.font_min)
        h = block_height(c, size, len(lines))
        bottom = clamp_bottom(c, c.caption_bottom, h)
        box = _block_box(c, measure, lines, size, bottom)
        moved = False
        fboxes = [(f[0] - c.face_pad, f[1] - c.face_pad, f[2] + c.face_pad, f[3] + c.face_pad)
                  for f in (faces or {}).get(i, [])]
        if any(_intersects(box, f) for f in fboxes):
            # Candidates, nearest first: everything between the lowest allowed bottom and the hook band.
            top_limit = (c.hook_band[1] if c.hook_band else c.safe_top) + c.gap + h
            cands = sorted(range(top_limit, c.lowest_bottom + 1, 8), key=lambda b: abs(b - bottom))
            for b in cands:
                cand = _block_box(c, measure, lines, size, b)
                if not any(_intersects(cand, f) for f in fboxes):
                    bottom, box, moved = b, cand, True
                    break
            else:
                viol.append("face_obstruction")
        if box[0] < c.safe_left or box[2] > c.width - c.safe_right:
            viol.append("outside_safe_area")
        placed.append(PlacedCue(cue.start, cue.end, lines, size, bottom, box, moved, viol))
    return placed, notes


def _ass_color(val: Any, default: str) -> str:
    v = str(val or "").strip()
    h = v[1:] if v.startswith("#") else ""
    if len(h) in (6, 8) and all(ch in "0123456789abcdefABCDEF" for ch in h):
        aa = f"{255 - int(h[6:8], 16):02X}" if len(h) == 8 else "00"
        return f"&H{aa}{h[4:6]}{h[2:4]}{h[0:2]}".upper()
    if re.fullmatch(r"&H[0-9A-Fa-f]{6,8}&?", v):
        return v.rstrip("&").upper()
    return default


def _ts(t: float) -> str:
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _esc(s: str) -> str:
    return s.replace("\\", "⧵").replace("{", "(").replace("}", ")")


def build_ass(placed: list[PlacedCue], c: LayoutContract, family: str, style: dict | None = None) -> str:
    st = style or {}
    primary = _ass_color(st.get("color") or st.get("primary_color"), "&H00FFFFFF")
    outline_c = _ass_color(st.get("outline_color"), "&H00000000")
    back = _ass_color(st.get("background") or st.get("back_color"), "&H80000000")
    bold = -1 if st.get("bold", True) else 0
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {c.width}\nPlayResY: {c.height}\n"
        "WrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        f"Style: Caption,{family},{c.font_default},{primary},&H000000FF,{outline_c},{back},{bold},0,0,0,100,100,0,0,"
        f"1,{c.outline},2,2,{c.safe_left},{c.safe_right},{c.height - c.caption_bottom},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ev = []
    for p in placed:
        # Alignment 2 + per-event MarginV = distance from the frame bottom to the block's bottom edge.
        text = "\\N".join(_esc(x) for x in p.lines)
        ev.append(f"Dialogue: 0,{_ts(p.start)},{_ts(p.end)},Caption,,0,0,{c.height - p.bottom},,"
                  f"{{\\fs{p.size}}}{text}")
    return head + "\n".join(ev) + "\n"


def layout_document(placed: list[PlacedCue], c: LayoutContract, family: str, font_path: str,
                    style: dict | None, notes: list[str]) -> dict:
    """Renderer-independent layout: everything in output pixels on an explicit canvas.

    FFmpeg/libass consumes it through build_ass; a Remotion or HyperFrames composition can
    place the same lines at the same boxes (box = x0, y0, x1, y1; bottom = block's bottom edge,
    text centred horizontally) without re-deciding size, wrapping or position.
    """
    return {
        "schema": "openmontage.caption_layout/1",
        "units": "px",
        "canvas": {"width": c.width, "height": c.height, "origin": "top-left"},
        "contract": asdict(c),
        "font": {"family": family, "path": font_path, "size_semantics": "ascent+descent in px (libass Fontsize)"},
        "style": style or {},
        "notes": notes,
        "cues": [{"start": round(p.start, 3), "end": round(p.end, 3), "lines": p.lines, "font_size": p.size,
                  "bottom": p.bottom, "box": list(p.box), "align": "center", "center_x": c.center_x,
                  "moved_for_face": p.moved_for_face, "violations": p.violations} for p in placed],
    }


# ---------------------------------------------------------------------------
# Remotion: the same layout, animated (LayoutCaptionVideo composition)
# ---------------------------------------------------------------------------

def remotion_props(doc: dict, cue_words: list[list[dict]], video_file: str, font_file: str,
                   fps: float, duration_s: float, look: dict | None = None) -> dict:
    """Props for remotion-composer's LayoutCaptionVideo: lines, size and position come from the
    layout document unchanged; Remotion only animates (active-word highlight and pop).

    ``cue_words``: per cue, its words in output seconds ({word, start, end}), in the same order as
    the layout cues (subtitle_gen json). Lines are split back into those words; a mismatch is an
    error, never a silent re-wrap. The pop is limited per cue so the widest line, with its widest
    word scaled, still fits the contract's text width.
    """
    look = dict(look or {})
    c = doc["contract"]
    if len(cue_words) != len(doc["cues"]):
        raise ValueError(f"{len(cue_words)} word groups for {len(doc['cues'])} layout cues")
    meas = TextMeasure(doc["font"]["path"])
    from PIL import ImageFont
    a, d = ImageFont.truetype(doc["font"]["path"], 100).getmetrics()
    max_text_w = c["width"] - c["safe_left"] - c["safe_right"]
    want_pop = float(look.get("pop", 1.08)) if look.get("animate", True) else 1.0

    def word_pop(token: str, size: int, in_line: int) -> float:
        """A scaled word grows into the spaces beside it: keep at least 60% of each space, or a long
        word touches its neighbours."""
        if in_line == 1:
            return want_pop
        space = meas.width("a a", size) - 2 * meas.width("a", size)
        return min(want_pop, 1 + 2 * 0.4 * max(0.0, space) / max(1, meas.width(token, size)))

    cues = []
    for i, (cue, words) in enumerate(zip(doc["cues"], cue_words)):
        tokens = [w["word"].strip() for w in words]
        if [t for line in cue["lines"] for t in line.split()] != tokens:
            raise ValueError(f"cue {i}: lines {cue['lines']} do not match words {tokens}")
        size, k, lines = cue["font_size"], 0, []
        for line in cue["lines"]:
            n = len(line.split())
            lines.append([{"word": w["word"].strip(), "startMs": round(w["start"] * 1000),
                           "endMs": round(w["end"] * 1000), "pop": word_pop(w["word"].strip(), size, n)}
                          for w in words[k:k + n]])
            k += n
        widest_line = max(meas.width(line, size, c["outline"]) for line in cue["lines"])
        widest_word = max(meas.width(t, size) for t in tokens)
        pop = max(1.0, min(want_pop, 1 + (max_text_w - widest_line) / max(1, widest_word)))
        cues.append({"startMs": round(cue["start"] * 1000), "endMs": round(cue["end"] * 1000),
                     "bottom": cue["bottom"], "centerX": cue["center_x"], "fontPx": round(size * 100 / (a + d), 2),
                     "lineHeightPx": size, "lineGapPx": round(size * c["line_gap"], 2), "lines": lines,
                     "pop": round(pop, 3)})
        for line in lines:
            for w in line:
                w["pop"] = round(min(w["pop"], pop), 3)
    return {
        "width": c["width"], "height": c["height"], "fps": fps,
        "durationInFrames": max(1, round(duration_s * fps)),
        "videoFile": video_file, "fontFile": font_file,
        "color": look.get("color", "#FFFFFF"), "highlightColor": look.get("highlight_color", "#FFD400"),
        "outlineColor": look.get("outline_color", "#000000"), "outlinePx": c["outline"],
        "animate": bool(look.get("animate", True)),
        "cues": cues,
    }


# ---------------------------------------------------------------------------
# Visual preflight
# ---------------------------------------------------------------------------

def _frame(video: str, t: float, out: Path, vf: str | None = None) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y", "-copyts", "-ss", f"{t:.3f}", "-i", video]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-frames:v", "1", str(out)]
    subprocess.run(cmd, check=True)


def _ass_filter(path: str) -> str:
    return "ass='" + str(Path(path).resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'") + "'"


def text_box(clean: Path, rendered: Path, threshold: int = 48, min_feature: int = 5) -> Box | None:
    """Bounding box of what differs between a clean frame and the same frame with text.

    The two frames come from separate encodes, so a few isolated pixels differ by more than the
    threshold anywhere in the frame. One such speck stretched a hook box from y 254 down into the
    caption (y 1393) and reported a collision that was not on screen. A morphological opening
    (min then max filter, ``min_feature`` px) removes specks thinner than that; outlined text
    strokes are far thicker, so the text box is unchanged.
    """
    from PIL import Image, ImageChops, ImageFilter
    a = Image.open(clean).convert("L")
    b = Image.open(rendered).convert("L")
    d = ImageChops.difference(a, b).point(lambda v: 255 if v > threshold else 0)
    if min_feature > 1:
        d = d.filter(ImageFilter.MinFilter(min_feature)).filter(ImageFilter.MaxFilter(min_feature))
    return d.getbbox()


def detect_faces(image: Path) -> list[Box]:
    """Frontal + profile Haar cascades (OpenCV). Deterministic; no model service involved."""
    try:
        import cv2
    except ImportError:
        return []
    img = cv2.imread(str(image))
    if img is None:
        return []
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    h = gray.shape[0]
    found: list[Box] = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        casc = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        for (x, y, w, hh) in casc.detectMultiScale(gray, 1.1, 6, minSize=(h // 12, h // 12)):
            found.append((int(x), int(y), int(x + w), int(y + hh)))
    return found


def check_box(c: LayoutContract, box: Box | None, *, kind: str = "caption", faces: list[Box] | None = None,
              max_lines: int | None = None) -> list[str]:
    if box is None:
        return ["no_text_rendered"]
    v = []
    x0, y0, x1, y1 = box
    if x0 <= 1 or y0 <= 1 or x1 >= c.width - 1 or y1 >= c.height - 1:
        v.append("clipped_at_frame_edge")
    s = c.safe_rect
    if x0 < s[0] - 4 or x1 > s[2] + 4 or y0 < s[1] - 4 or y1 > s[3] + 4:
        v.append("outside_safe_area")
    if kind == "caption":
        if c.hook_band and y0 < c.hook_band[1]:
            v.append("caption_in_hook_band")
        lines = max_lines or c.max_lines
        if (y1 - y0) > block_height(c, c.font_max, lines) * 1.25:
            v.append("oversized_caption")
    elif kind == "hook" and c.hook_band and (y0 < c.hook_band[0] - 4 or y1 > c.hook_band[1] + 4):
        v.append("hook_outside_band")
    for f in faces or []:
        if _intersects(box, f):
            v.append("face_obstruction")
            break
    return v


def representative_cues(placed: list[PlacedCue], k: int = 5) -> list[int]:
    """First, last, the widest, the tallest, every moved or flagged cue — at most k (+ flagged)."""
    if not placed:
        return []
    idx = {0, len(placed) - 1,
           max(range(len(placed)), key=lambda i: placed[i].box[2] - placed[i].box[0]),
           max(range(len(placed)), key=lambda i: len(placed[i].lines))}
    idx |= {i for i, p in enumerate(placed) if p.moved_for_face or p.violations}
    rest = [i for i in range(len(placed)) if i not in idx]
    step = max(1, len(rest) // max(1, k - len(idx))) if rest else 1
    idx |= set(rest[::step][: max(0, k - len(idx))])
    return sorted(idx)


def preflight(clean_video: str, overlay: str, times: list[float], c: LayoutContract, work: Path, *,
              kind: str = "caption", overlay_is_video: bool = False) -> dict:
    """Render frames at ``times`` and check where the text landed.

    overlay is an ASS file (applied to clean_video) or, with overlay_is_video, an already
    rendered video to compare against clean_video frame by frame (post-render check, hook check).
    """
    work.mkdir(parents=True, exist_ok=True)
    frames = []
    for n, t in enumerate(times):
        a, b = work / f"{kind}_{n:02d}_clean.png", work / f"{kind}_{n:02d}_text.png"
        _frame(clean_video, t, a)
        if overlay_is_video:
            _frame(overlay, t, b)
        else:
            _frame(clean_video, t, b, _ass_filter(overlay))
        box = text_box(a, b)
        faces = detect_faces(a)
        frames.append({"t": round(t, 3), "box": box, "faces": faces,
                       "violations": check_box(c, box, kind=kind, faces=faces), "frame": str(b)})
    return {"ok": all(not f["violations"] for f in frames), "kind": kind, "frames": frames}


def contact_sheet(paths: list[str], out: Path, thumb_w: int = 216) -> None:
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in paths]
    if not ims:
        return
    th = round(ims[0].height * thumb_w / ims[0].width)
    sheet = Image.new("RGB", (thumb_w * len(ims), th))
    for i, im in enumerate(ims):
        sheet.paste(im.resize((thumb_w, th)), (i * thumb_w, 0))
    sheet.save(out, quality=85)


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

class CaptionLayout(BaseTool):
    name = "caption_layout"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "video_post"
    provider = "ffmpeg"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["cmd:ffmpeg", "cmd:fc-match", "python:PIL"]
    install_instructions = "FFmpeg built with libass, fontconfig, Pillow; opencv-python-headless for face checks."
    agent_skills = ["ffmpeg"]
    capabilities = ["caption_layout", "visual_preflight"]

    input_schema = {
        "type": "object",
        "required": ["operation"],
        "properties": {
            "operation": {"type": "string", "enum": ["layout", "preflight"]},
            "subtitle_path": {"type": "string", "description": "SRT in output time (layout)."},
            "video_path": {"type": "string", "description": "Clean video (no text) the captions go on."},
            "output_path": {"type": "string", "description": "ASS to write (layout)."},
            "layout_path": {"type": "string", "description": "Renderer-independent layout JSON (default: <ass>.layout.json)."},
            "style": {"type": "object", "description": "edit_decisions.subtitles: font, font_size, colours."},
            "width": {"type": "integer", "default": 1080},
            "height": {"type": "integer", "default": 1920},
            "caption_margin_v": {"type": "integer", "description": "Frame bottom to caption bottom, px."},
            "hook": {"type": "boolean", "default": True, "description": "Reserve the top hook band."},
            "avoid_faces": {"type": "boolean", "default": True},
            "overlay_path": {"type": "string", "description": "ASS or rendered video to check (preflight)."},
            "overlay_is_video": {"type": "boolean", "default": False},
            "kind": {"type": "string", "enum": ["caption", "hook"], "default": "caption"},
            "times": {"type": "array", "items": {"type": "number"}},
            "work_dir": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=50, network_required=False)
    retry_policy = RetryPolicy(max_retries=0, retryable_errors=[])
    resume_support = ResumeSupport.FROM_START
    idempotency_key_fields = ["operation", "subtitle_path", "video_path", "overlay_path", "style", "caption_margin_v"]
    side_effects = ["writes the ASS file (layout)", "writes preflight frames and a contact sheet (preflight)"]
    user_visible_verification = ["Open the preflight contact sheet: captions low, hook on top, no face covered."]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        c = vertical_contract(int(inputs.get("width", 1080)), int(inputs.get("height", 1920)),
                              caption_margin_v=inputs.get("caption_margin_v"), hook=bool(inputs.get("hook", True)))
        try:
            if inputs["operation"] == "layout":
                data = self._layout(inputs, c)
            else:
                work = Path(inputs.get("work_dir") or tempfile.mkdtemp(prefix="preflight-"))
                data = preflight(inputs["video_path"], inputs["overlay_path"], list(inputs["times"]), c, work,
                                 kind=inputs.get("kind", "caption"),
                                 overlay_is_video=bool(inputs.get("overlay_is_video")))
                sheet = work / f"{data['kind']}_preflight.jpg"
                contact_sheet([f["frame"] for f in data["frames"]], sheet)
                data["contact_sheet"] = str(sheet)
        except (OSError, RuntimeError, subprocess.CalledProcessError, KeyError) as e:
            return ToolResult(success=False, error=f"{type(e).__name__}: {e}")
        return ToolResult(success=True, data=data, duration_seconds=round(time.time() - started, 2))

    def _layout(self, inputs: dict[str, Any], c: LayoutContract) -> dict:
        style = inputs.get("style") or {}
        path, family = find_font(style.get("font"), bold=bool(style.get("bold", True)))
        measure = TextMeasure(path)
        cues = parse_srt(Path(inputs["subtitle_path"]).read_text(encoding="utf-8"))
        if not cues:
            raise RuntimeError(f"no cues with text in {inputs['subtitle_path']}")
        faces: dict[int, list[Box]] = {}
        if inputs.get("avoid_faces", True) and inputs.get("video_path"):
            with tempfile.TemporaryDirectory() as tmp:
                for i, cue in enumerate(cues):
                    f = Path(tmp) / f"{i}.png"
                    _frame(inputs["video_path"], (cue.start + cue.end) / 2, f)
                    faces[i] = detect_faces(f)
        placed, notes = layout_cues(cues, c, measure, style.get("font_size"), faces)
        out = Path(inputs["output_path"])
        out.write_text(build_ass(placed, c, family, style), encoding="utf-8")
        lay = Path(inputs.get("layout_path") or out.with_suffix(".layout.json"))
        lay.write_text(json.dumps(layout_document(placed, c, family, path, style, notes), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        violations = [{"cue": i, "text": " / ".join(p.lines), "violations": p.violations}
                      for i, p in enumerate(placed) if p.violations]
        return {
            "ass": str(out), "layout": str(lay), "font": {"family": family, "path": path}, "contract": asdict(c),
            "notes": notes, "cues": len(placed), "moved_for_face": sum(p.moved_for_face for p in placed),
            "violations": violations,
            "preflight_times": [round((placed[i].start + placed[i].end) / 2, 3) for i in representative_cues(placed)],
        }


if __name__ == "__main__":  # python -m tools.video.caption_layout '<json inputs>'
    import sys
    r = CaptionLayout().execute(json.loads(sys.argv[1]))
    print(json.dumps(r.data if r.success else {"error": r.error}, ensure_ascii=False, indent=2, default=str))
    sys.exit(0 if r.success and not (r.data or {}).get("violations") and (r.data or {}).get("ok", True) else 2)
