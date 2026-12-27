// All time conversions live here. See TIME in src/djmix/webapp/data.py:
//   timeline = outgoing track time, the same moment in every version
//   mix      = seconds in one version's WAV
//   track    = seconds in one original track
import type { Role, Stem, Track, Version, VersionName } from "./types";

export const mixToTimeline = (v: Version, mix: number) => v.timeline_start_s + mix;
export const timelineToMix = (v: Version, t: number) => t - v.timeline_start_s;
export const versionEnd = (v: Version) => v.timeline_start_s + v.duration_s;

/** Only the incoming track is stretched: ratio > 1 plays it faster. */
export function trackToTimeline(v: Version, role: Role, trackTime: number): number {
  const mix =
    role === "outgoing"
      ? trackTime - v.outgoing_start_s
      : v.transition.start_s + (trackTime - v.incoming_cue_s) / v.time_stretch_ratio;
  return mixToTimeline(v, mix);
}

export function timelineToTrack(v: Version, role: Role, t: number): number {
  const mix = timelineToMix(v, t);
  return role === "outgoing"
    ? v.outgoing_start_s + mix
    : v.incoming_cue_s + (mix - v.transition.start_s) * v.time_stretch_ratio;
}

/** The part of the timeline where a track can be heard in this version. */
export function heardRange(v: Version, role: Role): [number, number] {
  return role === "outgoing"
    ? [mixToTimeline(v, 0), mixToTimeline(v, v.transition.end_s)]
    : [mixToTimeline(v, v.transition.start_s), versionEnd(v)];
}

export type Status = "before" | "playing" | "ended";

export function statusAt(v: Version, t: number): Status {
  if (t < v.timeline_start_s) return "before";
  return t >= versionEnd(v) ? "ended" : "playing";
}

/** Index of the last beat at or before a track time, or -1. */
export function beatIndexAt(beats: number[], trackTime: number): number {
  let low = 0;
  let high = beats.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (beats[middle] <= trackTime) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

/** "Bar 113, beat 2" uses the pipeline's bar numbers, which start at 0. */
export function barAt(track: Track, trackTime: number): { bar: number; beat: number } | null {
  const i = beatIndexAt(track.beats, trackTime);
  return i < 0 || i >= track.beats.length - 1 ? null : { bar: i >> 2, beat: (i % 4) + 1 };
}

export interface Marker {
  kind: "start" | "bass" | "drop" | "end";
  label: string;
  at: number; // timeline
}

export function markersOf(v: Version): Marker[] {
  const at = (mix: number) => mixToTimeline(v, mix);
  const markers: Marker[] = [
    { kind: "start", label: "Transition starts", at: at(v.transition.start_s) },
    ...v.drops.map((d) => ({ kind: "drop" as const, label: "Drop", at: at(d.mix_s) })),
    { kind: "end", label: "Transition ends", at: at(v.transition.end_s) },
  ];
  if (v.bass_switch)
    markers.push({ kind: "bass", label: "Bass switch", at: at(v.bass_switch.mix_s) });
  const order = { start: 0, bass: 1, drop: 2, end: 3 };
  // Two events within a few ms are the same moment, so they keep a fixed order.
  return markers.sort((a, b) =>
    Math.abs(a.at - b.at) < 0.05 ? order[a.kind] - order[b.kind] : a.at - b.at,
  );
}

/** Volume at a mix time. The same rule as gain_at() in plan.py: held at both ends, and
 *  where two points share a time the later one counts (an instant step). */
export function gainAt(points: [number, number][], mix: number): number {
  let i = points.length - 1;
  while (i >= 0 && points[i][0] > mix) i--;
  if (i < 0) return points[0][1];
  if (i === points.length - 1) return points[i][1];
  const [from, a] = points[i];
  const [to, b] = points[i + 1];
  return a + ((mix - from) / (to - from)) * (b - a);
}

/** Volume of one stem at a mix time, or null while that track is not in the mix. */
export function stemGain(v: Version, role: Role, stem: Stem, mix: number): number | null {
  const [from, to] = heardRange(v, role);
  const t = mixToTimeline(v, mix);
  return t < from || t >= to ? null : gainAt(v.curves[role][stem], mix);
}

/** A choice stays highlighted for 4 bars from its moment. */
export const isHappening = (v: Version, at: number, mix: number) =>
  mix >= at - 0.01 && mix < at + 4 * v.transition.bar_seconds;

export const totalLength = (versions: Partial<Record<VersionName, Version>>) =>
  Math.max(0, ...Object.values(versions).map(versionEnd));

export const gainFromDb = (db: number) => 10 ** (db / 20);

export function clock(seconds: number, tenths = false): string {
  const step = tenths ? 10 : 1;
  const whole = Math.floor(Math.max(0, seconds) * step + 1e-6);
  const minutes = Math.floor(whole / (60 * step));
  const rest = (whole - minutes * 60 * step) / step;
  return `${minutes}:${rest.toFixed(tenths ? 1 : 0).padStart(tenths ? 4 : 2, "0")}`;
}
