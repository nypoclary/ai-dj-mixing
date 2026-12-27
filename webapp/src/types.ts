// The JSON sent by src/djmix/webapp/data.py.

export type Role = "outgoing" | "incoming";
export type VersionName = "naive" | "baseline" | "llm";
export const VERSION_NAMES: VersionName[] = ["naive", "baseline", "llm"];
export const VERSION_LABEL: Record<VersionName, string> = {
  naive: "Naive",
  baseline: "Baseline",
  llm: "LLM",
};

export type Stem = "drums" | "bass" | "vocals" | "other";
export const STEMS: Stem[] = ["drums", "bass", "vocals", "other"];

export interface PairSummary {
  id: string;
  outgoing: { id: string; title: string };
  incoming: { id: string; title: string };
  versions: VersionName[];
}

export interface Section {
  label: string;
  first_bar: number;
  last_bar: number;
  start_s: number;
  end_s: number;
}

export interface Track {
  id: string;
  title: string;
  duration_s: number;
  bpm: number;
  key: { name: string; camelot: string; runner_up: string; confidence: number };
  grid: { repaired: boolean; fit_fraction: number; bars_filled_in: number; strays_removed: number;
    usable_s: [number, number] | null; // null: the whole song
    phrase_marked_s: number | null }; // set by hand
  beat_one: { confirmed_by_expert: boolean; automatic_confidence: string; manual_shift: number };
  beats: number[]; // track time; every 4th one is beat 1
  sections: Section[];
  drops_s: number[];
}

export interface Version {
  duration_s: number;
  timeline_start_s: number;
  outgoing_start_s: number;
  incoming_cue_s: number;
  time_stretch_ratio: number;
  transition: { start_s: number; end_s: number; length_bars: number; bar_seconds: number };
  bass_switch: { mix_s: number; transition_bar: number } | null;
  drops: { mix_s: number; transition_bar: number; track_bar: number }[];
  curves: Record<Role, Record<Stem, [number, number][]>>; // [mix time, gain] points
  decisions: Decision[];
  checked_afterwards: boolean;
  errors: string[];
  warnings: string[];
  alignment: { verdict: string; kick_difference_ms: number | null } | null;
  match_gain_db: number;
  lead_in_lufs: number | null;
}

export interface PairDetail extends Omit<PairSummary, "versions"> {
  identical: [VersionName, VersionName][]; // mixes that are the same file
  tracks: Record<Role, Track>;
  versions: Partial<Record<VersionName, Version>>;
  missing: Partial<Record<VersionName, string>>;
}

export interface Decision {
  id: string;
  title: string;
  value: string;
  mix_s: number;
  reason: string | null;
}

export interface StemPeaks {
  per_second: number;
  stems: Record<Stem, number[]>;
}

export interface Peaks {
  per_second: number;
  full: number[];
  low: number[];
}
