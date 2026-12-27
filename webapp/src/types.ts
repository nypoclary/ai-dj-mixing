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
  lengths_s: Partial<Record<VersionName, number>>;
  made: number; // when the newest mix file was saved, in seconds
}

// The JSON sent by src/djmix/webapp/jobs.py.
export interface Job {
  status: "idle" | "working" | "question" | "done" | "failed";
  steps?: string[];
  step?: number;
  step_seconds?: number;
  songs?: string[]; // first the one that plays first
  files?: string[];
  question?: Question | null;
  pair?: string | null;
  message?: string;
  other_order?: boolean;
  can_check?: boolean; // the beat of at least one song may still be changed
  kind?: "mix" | "llm";
  llm_pair?: string; // the pair an LLM version can be made for
  detail?: string;
  cost?: string; // of the LLM calls so far
  llm_max_usd?: number; // above 0 when the LLM version is made too
  llm_made?: boolean;
  llm_problem?: string; // why there is no LLM version, while the other mixes were made
}

/** The price of an LLM version, from src/djmix/webapp/llm_job.py. */
export interface Quote {
  pair: string;
  possible: boolean;
  reason: string | null;
  most_usd: number;
  per_try_usd: number;
  tries: number;
  paid: boolean; // the plan exists, only the mix is missing
  failed_before: boolean;
  last_problem: string | null; // why the last mix of this pair got no LLM version
}

export interface Question {
  number: number;
  title: string;
  duration_s: number;
  bar_seconds: number;
  drops_s: number[];
  suggested_s?: number[]; // where full drums and bass start, when no drop was found
  doubts: string[];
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
  grid: { repaired: boolean; from_drums: boolean; fit_fraction: number; bars_filled_in: number; strays_removed: number;
    usable_s: [number, number] | null; // null: the whole song
    phrase_marked_s: number | null; // set by hand
    phrase_from_drop: boolean }; // chosen by the program from the first drop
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
