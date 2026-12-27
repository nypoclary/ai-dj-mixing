import { describe, expect, it } from "vitest";
import {
  barAt, beatIndexAt, clock, gainAt, heardRange, isHappening, markersOf, stemGain, mixToTimeline, statusAt, timelineToMix,
  timelineToTrack, totalLength, trackToTimeline,
} from "./timeline";
import type { Track, Version } from "./types";

const stems = (points: [number, number][]) =>
  ({ drums: points, bass: points, vocals: points, other: points });

const version = (over: Partial<Version> = {}): Version => ({
  duration_s: 150, timeline_start_s: 0, outgoing_start_s: 88, incoming_cue_s: 22,
  time_stretch_ratio: 1, transition: { start_s: 66, end_s: 110, length_bars: 32, bar_seconds: 1.375 },
  bass_switch: { mix_s: 99, transition_bar: 24 },
  drops: [{ mix_s: 110, transition_bar: 32, track_bar: 48 }],
  decisions: [],
  curves: {
    outgoing: stems([[66, 1], [99, 1], [99, 0], [110, 0]]),
    incoming: stems([[66, 0], [99, 0], [99, 0.9], [110, 0.9]]),
  },
  checked_afterwards: false, errors: [], warnings: [], alignment: null,
  match_gain_db: 0, lead_in_lufs: null, ...over,
});

describe("lining up versions", () => {
  it("keeps the same outgoing moment when versions start at different places", () => {
    const early = version();
    const late = version({ outgoing_start_s: 99, timeline_start_s: 11 });
    const t = 50;
    expect(timelineToTrack(early, "outgoing", t)).toBeCloseTo(timelineToTrack(late, "outgoing", t));
    expect(timelineToMix(early, t) - timelineToMix(late, t)).toBeCloseTo(11);
    expect(statusAt(late, 5)).toBe("before");
  });

  it("knows when a shorter version has ended", () => {
    const short = version({ duration_s: 132 });
    expect(statusAt(short, 131.9)).toBe("playing");
    expect(statusAt(short, 132)).toBe("ended");
    expect(totalLength({ baseline: version(), llm: short })).toBe(150);
  });
});

describe("stretching", () => {
  it("only affects the incoming track", () => {
    const v = version({ time_stretch_ratio: 1.05 });
    expect(trackToTimeline(v, "incoming", 22)).toBeCloseTo(66);
    expect(trackToTimeline(v, "incoming", 22 + 10.5)).toBeCloseTo(76);
    expect(trackToTimeline(v, "outgoing", 98)).toBeCloseTo(10);
    for (const role of ["outgoing", "incoming"] as const)
      expect(timelineToTrack(v, role, trackToTimeline(v, role, 77))).toBeCloseTo(77);
  });
});

it("reads volume curves like the renderer", () => {
  const fade: [number, number][] = [[10, 1], [20, 0]];
  expect(gainAt(fade, 5)).toBe(1);
  expect(gainAt(fade, 12.5)).toBeCloseTo(0.75);
  expect(gainAt(fade, 25)).toBe(0);
  expect(gainAt([[66, 1], [99, 1], [99, 0], [110, 0]], 98.99)).toBe(1);
  expect(gainAt([[66, 1], [99, 1], [99, 0], [110, 0]], 99)).toBe(0);
});

it("only gives a volume while the track is in the mix", () => {
  const v = version({ timeline_start_s: 5 });
  expect(stemGain(v, "incoming", "bass", 60)).toBeNull();
  expect(stemGain(v, "incoming", "bass", 100)).toBe(0.9);
  expect(stemGain(v, "outgoing", "bass", 98)).toBe(1);
  expect(stemGain(v, "outgoing", "bass", 120)).toBeNull();
});

it("highlights a choice for four bars", () => {
  const v = version();
  expect(isHappening(v, 99, 98)).toBe(false);
  expect(isHappening(v, 99, 99)).toBe(true);
  expect(isHappening(v, 99, 99 + 5.6)).toBe(false);
});

it("orders markers that fall on the same moment", () => {
  const kinds = markersOf(version({ bass_switch: { mix_s: 110.0003, transition_bar: 32 } }));
  expect(kinds.map((m) => m.kind)).toEqual(["start", "bass", "drop", "end"]);
  expect(markersOf(version({ bass_switch: null })).some((m) => m.kind === "bass")).toBe(false);
});

it("says where each track is heard", () => {
  const v = version({ timeline_start_s: 5 });
  expect(heardRange(v, "outgoing")).toEqual([5, 115]);
  expect(heardRange(v, "incoming")).toEqual([71, 155]);
  expect(mixToTimeline(v, 0)).toBe(5);
});

it("finds beats and bars", () => {
  const beats = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  expect(beatIndexAt(beats, -1)).toBe(-1);
  expect(beatIndexAt(beats, 5.5)).toBe(5);
  expect(barAt({ beats } as Track, 5.5)).toEqual({ bar: 1, beat: 2 });
  expect(barAt({ beats } as Track, 9)).toBeNull();
});

it("formats time without rounding up to 60", () => {
  expect(clock(59.99)).toBe("0:59");
  expect(clock(110.34, true)).toBe("1:50.3");
  expect(clock(65, true)).toBe("1:05.0");
});
