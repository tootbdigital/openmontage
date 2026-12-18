// Animated captions on a pre-computed layout (tools/video/caption_layout.py -> remotion_props).
//
// Size, wrapping and position are decided upstream by the layout contract (safe areas, hook
// band, face avoidance) and validated on real pixels after the render. This composition only
// animates: the spoken word turns the highlight colour and (animate, the default) pops, within a
// scale the contract allows for that cue. Nothing here re-wraps or moves text.
import React, { useEffect, useState } from "react";
import {
  AbsoluteFill,
  CalculateMetadataFunction,
  OffthreadVideo,
  Sequence,
  continueRender,
  cancelRender,
  delayRender,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

// pop: scale this word may reach without touching its neighbours; falls back to the cue's
export interface LayoutWord { word: string; startMs: number; endMs: number; pop?: number }
export interface LayoutCue {
  startMs: number; endMs: number;
  bottom: number; centerX: number;
  fontPx: number; lineHeightPx: number; lineGapPx: number;
  lines: LayoutWord[][];
  pop: number;
}
export type LayoutCaptionVideoProps = {
  width: number; height: number; fps: number; durationInFrames: number;
  videoFile: string; fontFile: string;
  color: string; highlightColor: string; outlineColor: string; outlinePx: number;
  // false: the spoken word only changes colour (no entrance, no pop)
  animate?: boolean;
  cues: LayoutCue[];
};

const FAMILY = "LayoutCaptionFont";

// Outline as a ring of shadows: same look in every Chromium, no paint-order dependency.
function outline(px: number, color: string): string {
  const ring: string[] = [];
  const steps = 16;
  for (let i = 0; i < steps; i++) {
    const a = (2 * Math.PI * i) / steps;
    ring.push(`${(Math.cos(a) * px).toFixed(2)}px ${(Math.sin(a) * px).toFixed(2)}px 0 ${color}`);
  }
  return ring.join(", ");
}

const CueView: React.FC<{ cue: LayoutCue; p: LayoutCaptionVideoProps }> = ({ cue, p }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const nowMs = cue.startMs + (frame / fps) * 1000;
  const animate = p.animate !== false;
  const enter = animate ? spring({ frame, fps, config: { damping: 200, stiffness: 400 }, durationInFrames: 5 }) : 1;
  const shadow = outline(p.outlinePx, p.outlineColor);
  return (
    <div
      style={{
        position: "absolute",
        left: cue.centerX,
        bottom: p.height - cue.bottom,
        transform: `translateX(-50%) scale(${0.94 + 0.06 * enter})`,
        transformOrigin: "50% 100%",
        opacity: enter,
        padding: p.outlinePx,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: cue.lineGapPx,
      }}
    >
      {cue.lines.map((line, li) => (
        <div
          key={li}
          style={{
            fontFamily: FAMILY,
            fontSize: cue.fontPx,
            lineHeight: `${cue.lineHeightPx}px`,
            height: cue.lineHeightPx,
            whiteSpace: "nowrap",
            textShadow: shadow,
          }}
        >
          {line.map((w, wi) => {
            const active = w.startMs <= nowMs && nowMs < w.endMs;
            const into = Math.max(0, Math.round(((nowMs - w.startMs) / 1000) * fps));
            const s = active && animate ? spring({ frame: into, fps, config: { damping: 14, stiffness: 260 } }) : 0;
            return (
              <React.Fragment key={wi}>
                <span
                  style={{
                    display: "inline-block",
                    color: active ? p.highlightColor : p.color,
                    transform: `scale(${1 + ((w.pop ?? cue.pop) - 1) * s})`,
                    transformOrigin: "50% 80%",
                  }}
                >
                  {w.word}
                </span>
                {wi < line.length - 1 ? " " : ""}
              </React.Fragment>
            );
          })}
        </div>
      ))}
    </div>
  );
};

export const LayoutCaptionVideo: React.FC<LayoutCaptionVideoProps> = (p) => {
  const [handle] = useState(() => delayRender("caption font"));
  useEffect(() => {
    const face = new FontFace(FAMILY, `url(${staticFile(p.fontFile)})`);
    face
      .load()
      .then((f) => {
        document.fonts.add(f);
        continueRender(handle);
      })
      .catch((e) => cancelRender(e));
  }, [handle, p.fontFile]);
  const { fps } = useVideoConfig();
  return (
    <AbsoluteFill style={{ backgroundColor: "black" }}>
      <OffthreadVideo src={staticFile(p.videoFile)} />
      {p.cues.map((cue, i) => {
        const from = Math.round((cue.startMs / 1000) * fps);
        const to = Math.round((cue.endMs / 1000) * fps);
        return (
          <Sequence key={i} from={from} durationInFrames={Math.max(1, to - from)} layout="none">
            <CueView cue={cue} p={p} />
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};

export const calculateLayoutCaptionMetadata: CalculateMetadataFunction<LayoutCaptionVideoProps> = ({ props }) => ({
  width: props.width,
  height: props.height,
  fps: props.fps,
  durationInFrames: props.durationInFrames,
});
