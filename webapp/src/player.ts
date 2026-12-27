// Plays all versions at once, in sync, with only one of them audible. Switching version is
// just a very short volume crossfade, so there is nothing to load and no gap.
import { gainFromDb, versionEnd } from "./timeline";
import type { Version, VersionName } from "./types";

const FADE_S = 0.015;
const START_DELAY_S = 0.04;

interface Lane {
  version: Version;
  gain: GainNode;
  buffer: AudioBuffer | null;
  source: AudioBufferSourceNode | null;
}

export class Player {
  readonly context = new AudioContext({ sampleRate: 44100, latencyHint: "interactive" });
  private master = this.context.createGain();
  private lanes = new Map<VersionName, Lane>();
  private active: VersionName | null = null;
  private matched = true;
  private length = 0;
  private position = 0; // timeline position while stopped, or where playback started
  private startedAt = 0; // context time at which `position` was playing
  playing = false;
  onStop: () => void = () => {};

  constructor() {
    this.master.connect(this.context.destination);
  }

  setVersions(versions: Partial<Record<VersionName, Version>>, length: number) {
    this.length = length;
    for (const [name, version] of Object.entries(versions) as [VersionName, Version][]) {
      const gain = this.context.createGain();
      gain.gain.value = 0;
      gain.connect(this.master);
      this.lanes.set(name, { version, gain, buffer: null, source: null });
    }
  }

  async load(name: VersionName, data: ArrayBuffer) {
    const buffer = await this.context.decodeAudioData(data);
    const lane = this.lanes.get(name);
    if (!lane) return;
    lane.buffer = buffer;
    if (this.playing) this.startLane(lane, this.context.currentTime + START_DELAY_S);
  }

  /** What is coming out of the speakers now, so the picture matches the sound. */
  now(): number {
    if (!this.playing) return this.position;
    const delay = this.context.outputLatency || this.context.baseLatency || 0;
    const t = this.position + Math.max(0, this.context.currentTime - delay - this.startedAt);
    return Math.min(t, this.length);
  }

  /** Call often while playing: stops at the end of the longest version. */
  tick() {
    if (this.playing && this.now() >= this.length) {
      this.pause();
      this.onStop();
    }
  }

  async play() {
    if (this.playing) return;
    if (this.position >= this.length - 0.05) this.position = 0;
    await this.context.resume();
    if (this.playing) return;
    this.playing = true;
    this.startAll();
  }

  pause() {
    if (!this.playing) return;
    this.position = this.now();
    this.playing = false;
    this.stopAll();
  }

  seek(t: number) {
    const target = Math.min(Math.max(0, t), this.length);
    if (this.playing) this.stopAll();
    this.position = target;
    if (this.playing) this.startAll();
  }

  select(name: VersionName) {
    this.active = name;
    this.applyGains();
  }

  setMatched(matched: boolean) {
    this.matched = matched;
    this.applyGains();
  }

  setVolume(volume: number) {
    this.ramp(this.master.gain, volume * volume); // squared: feels even to the ear
  }

  close() {
    this.playing = false;
    this.stopAll();
    void this.context.close();
  }

  private applyGains() {
    for (const [name, lane] of this.lanes) {
      const level = this.matched ? gainFromDb(lane.version.match_gain_db) : 1;
      this.ramp(lane.gain.gain, name === this.active ? level : 0);
    }
  }

  private ramp(parameter: AudioParam, value: number) {
    const now = this.context.currentTime;
    if (this.context.state !== "running") {
      parameter.cancelScheduledValues(0);
      parameter.value = value;
      return;
    }
    parameter.cancelScheduledValues(now);
    parameter.setValueAtTime(parameter.value, now);
    parameter.linearRampToValueAtTime(value, now + FADE_S);
  }

  private startAll() {
    this.startedAt = this.context.currentTime + START_DELAY_S;
    for (const lane of this.lanes.values()) this.startLane(lane, this.startedAt);
  }

  private startLane(lane: Lane, when: number) {
    if (!lane.buffer) return;
    const timeline = this.position + (when - this.startedAt);
    if (timeline >= versionEnd(lane.version)) return; // this version is already over
    const offset = timeline - lane.version.timeline_start_s;
    const source = this.context.createBufferSource();
    source.buffer = lane.buffer;
    source.connect(lane.gain);
    // A version that starts later on the timeline waits for its moment.
    source.start(when + Math.max(0, -offset), Math.max(0, offset));
    lane.source = source;
  }

  private stopAll() {
    for (const lane of this.lanes.values()) {
      lane.source?.stop();
      lane.source?.disconnect();
      lane.source = null;
    }
  }
}
