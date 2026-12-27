// Canvas drawing. Every position comes from timeline.ts, so the picture and the sound use
// the same numbers. Outgoing track: orange, above the seam. Incoming: blue, below it.
import {
  beatIndexAt, gainAt, heardRange, markersOf, stemGain, timelineToMix, timelineToTrack,
  trackToTimeline, versionEnd, type Marker,
} from "./timeline";
import { STEMS, type PairDetail, type Peaks, type Role, type StemPeaks, type Version } from "./types";

export const COLOUR: Record<Role, string> = { outgoing: "#ff7a1a", incoming: "#54c7ff" };
const DEEP: Record<Role, string> = { outgoing: "#8a3f0b", incoming: "#1f6488" };
const SILENT = "#2b2f36";
const TEXT = "#aab1bb";
const FONT = '"Bahnschrift", "DIN Alternate", "Roboto Condensed", system-ui, sans-serif';
const ROLES: Role[] = ["outgoing", "incoming"];

export interface Scene {
  detail: PairDetail;
  version: Version;
  peaks: Record<Role, Peaks>;
  stems: Record<Role, StemPeaks> | null; // null until loaded
  now: number;
  playing: boolean;
  calm: boolean; // the visitor asked for reduced motion
}

export interface View {
  from: number;
  to: number;
}

/** Match the canvas to its size on screen and to the screen's pixel density. */
export function prepare(canvas: HTMLCanvasElement) {
  const context = canvas.getContext("2d")!;
  const { clientWidth: width, clientHeight: height } = canvas;
  const density = Math.min(window.devicePixelRatio || 1, 2);
  const [w, h] = [Math.round(width * density), Math.round(height * density)];
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  context.setTransform(density, 0, 0, density, 0, 0);
  context.clearRect(0, 0, width, height);
  return { context, width, height };
}

function loudest(values: number[], from: number, to: number): number {
  let top = 0;
  for (let i = Math.max(0, from); i < to && i < values.length; i++)
    if (values[i] > top) top = values[i];
  return top / 255;
}

/** One track as a waveform standing on `base` and growing by `reach` (negative = up). */
function waveform(
  c: CanvasRenderingContext2D, scene: Scene, role: Role, view: View,
  width: number, base: number, reach: number, heat = 0,
) {
  const { version, peaks } = scene;
  const { full, low, per_second } = peaks[role];
  const [heardFrom, heardTo] = heardRange(version, role);
  const step = (view.to - view.from) / width;
  const parts = [
    { values: full, scale: 1, heard: DEEP[role], silent: SILENT },
    { values: low, scale: 0.8, heard: COLOUR[role], silent: "#3a3f48" },
  ];
  // Plain columns: one big path of thousands of small shapes is far too slow to fill.
  for (const part of parts) {
    for (let x = 0; x < width; x++) {
      const t = view.from + x * step;
      const a = Math.floor(timelineToTrack(version, role, t) * per_second);
      const b = Math.floor(timelineToTrack(version, role, t + step) * per_second);
      const level = loudest(part.values, a, Math.max(b, a + 1)) * part.scale;
      if (level <= 0.004) continue;
      const heard = t >= heardFrom && t < heardTo;
      const colour = heard ? part.heard : part.silent;
      if (c.fillStyle !== colour) c.fillStyle = colour;
      c.fillRect(x, base, 1, reach * level);
      if (heard && heat > 0) {
        c.fillStyle = `rgba(255,255,255,${heat})`;
        c.fillRect(x, base, 1, reach * level);
      }
    }
  }
}

function tag(
  c: CanvasRenderingContext2D, text: string, x: number, y: number, width: number,
  options: { fill?: string; ink: string; left?: boolean },
) {
  const w = c.measureText(text).width + 12;
  let from = options.left ? x - w : x;
  from = Math.min(Math.max(0, from), width - w);
  if (options.fill) {
    c.fillStyle = options.fill;
    c.fillRect(from, y, w, 18);
  }
  c.fillStyle = options.ink;
  c.fillText(text, from + 6, y + 13);
}

/** 1 on the moment itself, fading to 0. */
const fade = (since: number, length: number) =>
  since < 0 || since > length ? 0 : (1 - since / length) ** 2;

/** How strongly the drop shows right now: 1 on the drop, 0 after 1.6 seconds. */
const dropMoment = (scene: Scene, markers: Marker[]) =>
  scene.playing ? Math.max(0, ...markers.filter((m) => m.kind === "drop")
    .map((m) => fade(scene.now - m.at, 1.6))) : 0;

/** Row 1: where the transition is. Row 2: bass switch and drop. */
function drawMarkers(
  c: CanvasRenderingContext2D, markers: Marker[], px: (t: number) => number,
  width: number, bottom: number, drop: number,
) {
  // The two labels sit inside the transition, or outside it when it is too narrow for both.
  const ends = markers.filter((m) => m.kind === "start" || m.kind === "end");
  const needed = ends.reduce((sum, m) => sum + c.measureText(m.label).width + 12, 0);
  const crowded = ends.length === 2 && Math.abs(px(ends[1].at) - px(ends[0].at)) < needed;
  for (const marker of markers) {
    const x = px(marker.at);
    if (x < -1 || x > width + 1) continue;
    if (marker.kind === "start" || marker.kind === "end") {
      c.fillStyle = "#6d7683";
      c.fillRect(x - 0.5, 18, 1, bottom - 18);
      tag(c, marker.label, x, 0, width, { ink: "#e8ebef", left: (marker.kind === "end") !== crowded });
    } else if (marker.kind === "bass") {
      c.strokeStyle = "#ffffff";
      c.setLineDash([5, 4]);
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(x, 22);
      c.lineTo(x, bottom);
      c.stroke();
      c.setLineDash([]);
      tag(c, "BASS SWITCH", x, 22, width, { fill: "#2b2f36", ink: "#ffffff", left: true });
    } else {
      c.fillStyle = "#ffffff";
      c.fillRect(x - 1, 22, 2 + 4 * drop, bottom - 22);
      tag(c, "DROP", x + 1, 22, width, { fill: "#ffffff", ink: "#07080a" });
    }
  }
}

export function drawStage(canvas: HTMLCanvasElement, scene: Scene, view: View) {
  const { context: c, width, height } = prepare(canvas);
  if (width < 10) return;
  const { detail, version, now, playing, calm } = scene;
  const px = (t: number) => ((t - view.from) / (view.to - view.from)) * width;
  const top = 44; // two rows of labels
  const bottom = height - 22; // section names of the incoming track
  const sectionTop = top + 20;
  const seam = 26;
  const middle = (sectionTop + bottom) / 2;
  const reach = middle - seam / 2 - sectionTop - 4;
  const base: Record<Role, number> = { outgoing: middle - seam / 2, incoming: middle + seam / 2 };
  const markers = markersOf(version);
  const drop = dropMoment(scene, markers);

  // The transition is a lighter band behind everything.
  const start = px(version.timeline_start_s + version.transition.start_s);
  const end = px(version.timeline_start_s + version.transition.end_s);
  c.fillStyle = "#151920";
  c.fillRect(start, top, end - start, bottom - top);
  if (drop && !calm) {
    c.globalAlpha = 0.34 * drop;
    c.fillStyle = COLOUR.incoming;
    c.fillRect(0, top, width, bottom - top);
    c.globalAlpha = 1;
  }

  waveform(c, scene, "outgoing", view, width, base.outgoing, -reach);
  waveform(c, scene, "incoming", view, width, base.incoming, reach, calm ? 0 : drop * 0.85);

  c.font = `600 12px ${FONT}`;
  for (const role of ROLES) {
    const track = detail.tracks[role];
    const up = role === "outgoing";
    const [heardFrom, heardTo] = heardRange(version, role);

    // Beats grow out of the seam, so the two grids can be compared directly.
    const perBeat = (px(60 / track.bpm) - px(0)) / version.time_stretch_ratio;
    const every = perBeat >= 5 ? 1 : perBeat >= 1.5 ? 4 : 16;
    const first = beatIndexAt(track.beats, timelineToTrack(version, role, view.from));
    for (let i = Math.max(0, first); i < track.beats.length; i++) {
      if (i % every) continue;
      const t = trackToTimeline(version, role, track.beats[i]);
      if (t > view.to) break;
      const one = i % 4 === 0;
      const x = Math.round(px(t));
      c.globalAlpha = t >= heardFrom - 0.01 && t <= heardTo + 0.01 ? (one ? 1 : 0.55) : 0.22;
      c.fillStyle = COLOUR[role];
      const size = one ? 11 : 5;
      c.fillRect(x - (one ? 1 : 0.5), up ? middle - 1 - size : middle + 1, one ? 2 : 1, size);
    }
    c.globalAlpha = 1;

    const y = up ? sectionTop - 6 : height - 6;
    for (const section of track.sections) {
      const a = px(trackToTimeline(version, role, section.start_s));
      const b = px(trackToTimeline(version, role, section.end_s));
      if (b < 0 || a > width) continue;
      c.fillStyle = "#3a404a";
      c.fillRect(Math.round(a), up ? top : bottom, 1, 22);
      const label = section.label === "Drop" ? "DROP SECTION" : section.label;
      const at = Math.max(a, 0) + 6;
      const space = Math.min(b, width) - at - 4;
      const short = section.label === "Drop" ? "Drop" : label;
      const text = [label, short].find((s) => c.measureText(s).width <= space);
      if (!text) continue;
      c.fillStyle = section.label === "Drop" ? COLOUR[role] : TEXT;
      c.fillText(text, at, y);
    }
  }

  drawMarkers(c, markers, px, width, bottom, drop);

  // Playhead, with one half-circle per track that swells on that track's own beats.
  const x = px(now);
  c.fillStyle = "#ffffff";
  c.fillRect(x - 0.75, top, 1.5, bottom - top);
  for (const role of ROLES) {
    const [from, to] = heardRange(version, role);
    if (now < from || now >= to) continue;
    const track = detail.tracks[role];
    const at = timelineToTrack(version, role, now);
    const i = beatIndexAt(track.beats, at);
    const pulse = playing && !calm && i >= 0
      ? fade(at - track.beats[i], 0.3) * (i % 4 ? 0.45 : 1) : 0;
    c.fillStyle = COLOUR[role];
    c.beginPath();
    c.arc(x, middle, 6 + 5 * pulse, role === "outgoing" ? Math.PI : 0,
      role === "outgoing" ? 0 : Math.PI);
    c.fill();
  }
}

const LANE_LABEL = { drums: "Drums", bass: "Bass", vocals: "Vocals", other: "Other" };

/**
 * One lane per stem. Outgoing grows up from the lane's middle, incoming down. The line is the
 * volume curve from the plan; the filled part is the stem's own audio at that volume.
 */
export function drawLanes(canvas: HTMLCanvasElement, scene: Scene, view: View) {
  const { context: c, width, height } = prepare(canvas);
  if (width < 10) return;
  const { version, stems, now, calm } = scene;
  const px = (t: number) => ((t - view.from) / (view.to - view.from)) * width;
  const timeAt = (x: number) => view.from + (x / width) * (view.to - view.from);
  const markers = markersOf(version);
  const drop = dropMoment(scene, markers);
  const top = 44;
  const start = px(version.timeline_start_s + version.transition.start_s);
  const end = px(version.timeline_start_s + version.transition.end_s);
  c.fillStyle = "#151920";
  c.fillRect(start, top, end - start, height - top);
  if (drop && !calm) {
    c.globalAlpha = 0.34 * drop;
    c.fillStyle = COLOUR.incoming;
    c.fillRect(0, top, width, height - top);
    c.globalAlpha = 1;
  }

  // The bass lane is taller, because the bass switch is the moment to see.
  const weight = (stem: string) => (stem === "bass" ? 1.7 : 1);
  const unit = (height - top) / STEMS.reduce((sum, stem) => sum + weight(stem), 0);
  const nowMix = timelineToMix(version, now);
  const labels: { stem: (typeof STEMS)[number]; y: number }[] = [];
  let y = top;
  for (const stem of STEMS) {
    const tall = unit * weight(stem);
    const middle = y + tall / 2;
    const reach = tall / 2 - 5;
    labels.push({ stem, y });
    for (const role of ROLES) {
      const up = role === "outgoing" ? -1 : 1;
      const points = version.curves[role][stem];
      const [heardFrom, heardTo] = heardRange(version, role);
      const first = Math.max(0, Math.floor(px(heardFrom)));
      const last = Math.min(width, Math.ceil(px(heardTo)));

      if (stems) {
        const { per_second, stems: values } = stems[role];
        c.fillStyle = DEEP[role];
        for (let x = first; x < last; x++) {
          const t = timeAt(x);
          const a = Math.floor(timelineToTrack(version, role, t) * per_second);
          const b = Math.floor(timelineToTrack(version, role, timeAt(x + 1)) * per_second);
          const level = loudest(values[stem], a, Math.max(b, a + 1))
            * gainAt(points, timelineToMix(version, t));
          if (level > 0.004) c.fillRect(x, middle, 1, up * reach * level);
        }
      }

      // The curve itself, through the plan's own points, so an instant step stays vertical.
      const at = (t: number, gain: number) => [px(t), middle + up * reach * gain] as const;
      c.beginPath();
      c.moveTo(...at(heardFrom, gainAt(points, timelineToMix(version, heardFrom))));
      for (const [mix, gain] of points) c.lineTo(...at(version.timeline_start_s + mix, gain));
      const final = points[points.length - 1][1];
      c.lineTo(...at(heardTo, final));
      c.strokeStyle = COLOUR[role];
      c.lineWidth = stem === "bass" ? 3 : 2;
      c.stroke();
    }
    c.fillStyle = "#3a404a";
    c.fillRect(0, Math.round(y), width, 1);
    y += tall;
  }

  drawMarkers(c, markers, px, width, height, drop);
  c.fillStyle = "#ffffff";
  c.fillRect(px(now) - 0.75, top, 1.5, height - top);

  // Lane names, with each track's volume at the playhead.
  c.font = `600 13px ${FONT}`;
  for (const { stem, y: laneTop } of labels) {
    c.fillStyle = "rgba(7, 8, 10, 0.86)";
    c.fillRect(0, laneTop + 1, 128, 22);
    c.fillStyle = "#e8ebef";
    c.fillText(LANE_LABEL[stem], 8, laneTop + 16);
    ROLES.forEach((role, i) => {
      const gain = stemGain(version, role, stem, nowMix);
      c.fillStyle = gain === null ? "#8b94a1" : COLOUR[role];
      c.textAlign = "right";
      c.fillText(gain === null ? "\u2013" : String(Math.round(gain * 100)), 90 + i * 32, laneTop + 16);
      c.textAlign = "left";
    });
  }
}

// The strip only changes with the version or its size, so it is drawn once and reused.
let strip: { canvas: HTMLCanvasElement; version: Version; size: string } | null = null;

/** The whole mix in one strip, used for seeking. */
export function drawOverview(
  canvas: HTMLCanvasElement, scene: Scene, length: number, view: View,
) {
  const { context: c, width, height } = prepare(canvas);
  if (width < 10) return;
  const { version, now } = scene;
  const px = (t: number) => (t / length) * width;
  const size = `${canvas.width}x${canvas.height}`;
  if (!strip || strip.version !== version || strip.size !== size) {
    const copy = document.createElement("canvas");
    copy.width = canvas.width;
    copy.height = canvas.height;
    const context = copy.getContext("2d")!;
    context.scale(canvas.width / width, canvas.height / height);
    drawStrip(context, scene, length, width, height);
    strip = { canvas: copy, version, size };
  }
  c.drawImage(strip.canvas, 0, 0, width, height);
  if (view.to - view.from < length - 0.1) {
    c.strokeStyle = "#e8ebef";
    c.lineWidth = 1;
    c.strokeRect(px(view.from) + 0.5, 0.5, px(view.to - view.from) - 1, height - 1);
  }
  c.fillStyle = "#ffffff";
  c.fillRect(px(now) - 1, 0, 2, height);
}

function drawStrip(
  c: CanvasRenderingContext2D, scene: Scene, length: number, width: number, height: number,
) {
  const { version } = scene;
  const whole = { from: 0, to: length };
  const px = (t: number) => (t / length) * width;
  const start = px(version.timeline_start_s + version.transition.start_s);
  const end = px(version.timeline_start_s + version.transition.end_s);
  c.fillStyle = "#1a1f27";
  c.fillRect(start, 0, end - start, height);
  waveform(c, scene, "outgoing", whole, width, height / 2 - 1, -(height / 2 - 4));
  waveform(c, scene, "incoming", whole, width, height / 2 + 1, height / 2 - 4);
  for (const marker of markersOf(version)) {
    c.fillStyle = marker.kind === "drop" ? "#ffffff" : "#8b94a1";
    if (marker.kind === "bass") {
      for (let y = 0; y < height; y += 7) c.fillRect(px(marker.at), y, 1.5, 4);
    } else c.fillRect(px(marker.at) - 0.5, 0, marker.kind === "drop" ? 2 : 1, height);
  }
  const over = px(versionEnd(version));
  if (over < width - 1) {
    c.fillStyle = "#07080a";
    c.fillRect(over, 0, width - over, height);
  }
}
