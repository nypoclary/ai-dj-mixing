import { useCallback, useEffect, useRef, useState } from "react";
import { downloadUrl, getMix, getPair, getPairs, getPeaks, getStems } from "./api";
import type { Scene } from "./draw";
import { Comparison, Decisions } from "./Insights";
import LlmOffer from "./LlmOffer";
import Mixes from "./Mixes";
import NewMix from "./NewMix";
import { Player } from "./player";
import Stage from "./Stage";
import {
  barAt, clock, heardRange, markersOf, statusAt, timelineToMix, timelineToTrack, totalLength, versionEnd,
} from "./timeline";
import {
  VERSION_LABEL, VERSION_NAMES, type PairDetail, type PairSummary, type Peaks, type Role,
  type StemPeaks, type Track, type Version, type VersionName,
} from "./types";

const ZOOMS: { label: string; bars: number | null }[] = [
  { label: "8 bars", bars: 8 }, { label: "32 bars", bars: 32 }, { label: "Whole mix", bars: null },
];
const KEYS: [string, string][] = [
  ["Space", "Play or pause"], ["← →", "Back or forward 1 bar (Shift: 8 bars)"],
  ["1 2 3", "Naive, Baseline, LLM"], ["T", "Jump to transition"], ["B", "Jump to bass switch"],
  ["D", "Jump to drop"], ["S", "Waveforms or stems"],
  ["↑ ↓", "Volume"], ["L", "Match loudness on or off"],
];
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

// The address says which screen is open, so Back, reload and links work:
// "/" is the start screen, "/?view=mixes" the list, "/?pair=dnb1_to_dnb4" one mix.
interface Screen { view: "new" | "mixes" | "pair"; pair: string; whole: boolean; show: VersionName | null }
const readScreen = (): Screen => {
  const query = new URLSearchParams(window.location.search);
  const pair = query.get("pair") ?? "";
  return {
    view: pair ? "pair" : query.get("view") === "mixes" ? "mixes" : "new",
    pair, whole: query.get("zoom") === "whole", show: VERSION_NAMES.find((v) => v === query.get("show")) ?? null,
  };
};

export default function App() {
  const [screen, setScreen] = useState(readScreen);
  const go = useCallback((address: string) => {
    window.history.pushState(null, "", address);
    setScreen(readScreen());
    window.scrollTo(0, 0);
  }, []);
  useEffect(() => {
    const back = () => setScreen(readScreen());
    window.addEventListener("popstate", back);
    return () => window.removeEventListener("popstate", back);
  }, []);

  return (
    <main>
      <header>
        <h1>AI DJ mix player</h1>
        <nav>
          <button aria-current={screen.view === "new" ? "page" : undefined} onClick={() => go("/")}>New mix</button>
          <button aria-current={screen.view === "mixes" ? "page" : undefined} onClick={() => go("/?view=mixes")}>
            Previous mixes
          </button>
        </nav>
      </header>
      {screen.view === "new" ? <NewMix onOpen={(pair, llm) =>
        go(`/?pair=${encodeURIComponent(pair)}${llm ? "&show=llm" : ""}`)} />
        : screen.view === "mixes" ? <MixList onOpen={(pair, version) =>
          go(`/?pair=${encodeURIComponent(pair)}&zoom=whole&show=${version}`)} />
        : <Mix key={screen.pair} pairId={screen.pair} whole={screen.whole} show={screen.show}
          onStarted={() => go("/")} />}
    </main>
  );
}

function MixList({ onOpen }: { onOpen: (pair: string, version: VersionName) => void }) {
  const [pairs, setPairs] = useState<PairSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const stop = new AbortController();
    setError(null);
    getPairs(stop.signal).then(setPairs)
      .catch((e) => stop.signal.aborted || setError(message(e)));
    return () => stop.abort();
  }, [attempt]);
  if (error)
    return <Message title="The mixes could not be loaded" text={error}
      retry={() => setAttempt((n) => n + 1)} />;
  if (!pairs) return <Message title="Loading" text="Looking for saved mixes." />;
  if (!pairs.length) return <Message title="No mixes yet" text="Choose New mix and drop two songs." />;
  return <Mixes pairs={pairs} onOpen={onOpen} />;
}

function Message({ title, text, retry }: { title: string; text: string; retry?: () => void }) {
  return (
    <section className="message" role="status">
      <h2>{title}</h2>
      <p>{text}</p>
      {retry && <button className="solid" onClick={retry}>Try again</button>}
    </section>
  );
}

function Mix({ pairId, whole, show, onStarted }: {
  pairId: string; whole: boolean; show: VersionName | null; onStarted: () => void;
}) {
  const [detail, setDetail] = useState<PairDetail | null>(null);
  const [peaks, setPeaks] = useState<Record<Role, Peaks> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const stop = new AbortController();
    setError(null);
    getPair(pairId, stop.signal).then(async (found) => {
      if (found.versions && Object.keys(found.versions).length) {
        const [outgoing, incoming] = await Promise.all(
          [found.outgoing.id, found.incoming.id].map((id) => getPeaks(id, stop.signal)));
        setPeaks({ outgoing, incoming });
      }
      setDetail(found);
    }).catch((e) => stop.signal.aborted || setError(message(e)));
    return () => stop.abort();
  }, [pairId, attempt]);

  if (error)
    return <Message title="This mix could not be loaded" text={error}
      retry={() => setAttempt((n) => n + 1)} />;
  if (!detail)
    return <Message title="Reading the tracks"
      text="The first time takes about half a minute. After that it is saved." />;
  if (!peaks)
    return <Message title="No audio for this direction"
      text={Object.entries(detail.missing).map(([v, why]) =>
        `${VERSION_LABEL[v as VersionName]}: ${why}`).join(" ")} />;
  return <Deck detail={detail} peaks={peaks} whole={whole} show={show} onStarted={onStarted} />;
}

type LoadState = "loading" | "ready" | "failed";

function Deck({ detail, peaks, whole, show, onStarted }: {
  detail: PairDetail; peaks: Record<Role, Peaks>; whole: boolean; show: VersionName | null;
  onStarted: () => void;
}) {
  const names = VERSION_NAMES.filter((n) => detail.versions[n]);
  const [name, setName] = useState<VersionName>(
    show && names.includes(show) ? show : names.includes("baseline") ? "baseline" : names[0]);
  const [loads, setLoads] = useState<Partial<Record<VersionName, LoadState>>>({});
  const [playing, setPlaying] = useState(false);
  const [now, setNow] = useState(0);
  const [matched, setMatched] = useState(true);
  const [volume, setVolume] = useState(0.8);
  const [bars, setBars] = useState<number | null>(whole ? null : 32);
  const [calm, setCalm] = useState(false);
  const [lanes, setLanes] = useState(false);
  const [stems, setStems] = useState<Record<Role, StemPeaks> | null>(null);
  const [stemsFailed, setStemsFailed] = useState(false);
  const player = useRef<Player | null>(null);
  const length = totalLength(detail.versions);
  const version = detail.versions[name]!;

  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setCalm(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  const load = useCallback(async (which: VersionName, p: Player, signal?: AbortSignal) => {
    setLoads((all) => ({ ...all, [which]: "loading" }));
    try {
      await p.load(which, await getMix(detail.id, which, signal));
      if (!signal?.aborted) setLoads((all) => ({ ...all, [which]: "ready" }));
    } catch {
      if (!signal?.aborted) setLoads((all) => ({ ...all, [which]: "failed" }));
    }
  }, [detail.id]);

  useEffect(() => {
    const stop = new AbortController();
    const p = new Player();
    player.current = p;
    p.setVersions(detail.versions, length);
    p.onStop = () => setPlaying(false);
    // The version on screen first, then the others.
    const order = [...names].sort((a, b) => Number(b === name) - Number(a === name));
    (async () => {
      for (const which of order) if (!stop.signal.aborted) await load(which, p, stop.signal);
      try {
        const [outgoing, incoming] = await Promise.all(
          [detail.outgoing.id, detail.incoming.id].map((id) => getStems(id, stop.signal)));
        setStems({ outgoing, incoming });
      } catch {
        if (!stop.signal.aborted) setStemsFailed(true); // the curves still work without it
      }
    })();
    return () => {
      stop.abort();
      p.close();
      player.current = null;
    };
    // One player per direction: `name` only decides what loads first.
  }, [detail]);

  useEffect(() => player.current?.select(name), [name, detail]);
  useEffect(() => player.current?.setMatched(matched), [matched, detail]);
  useEffect(() => player.current?.setVolume(volume), [volume, detail]);

  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      player.current?.tick();
      setNow(player.current?.now() ?? 0);
    }, 80);
    return () => clearInterval(timer);
  }, [playing]);

  const seek = useCallback((t: number) => {
    player.current?.seek(t);
    setNow(player.current?.now() ?? 0);
  }, []);
  const toggle = useCallback(async () => {
    const p = player.current;
    if (!p) return;
    if (p.playing) p.pause();
    else await p.play();
    setPlaying(p.playing);
    setNow(p.now());
  }, []);

  const markers = markersOf(version);
  const bar = version.transition.bar_seconds;
  const jump = (kind: string) => {
    const spots = markers.filter((m) => m.kind === kind);
    if (!spots.length) return;
    const here = player.current?.now() ?? 0;
    // Land 2 bars early, to hear it arrive. With two drops, a second press goes to the next.
    const next = spots.find((m) => m.at - 2 * bar > here + 0.1) ?? spots[0];
    seek(next.at - 2 * bar);
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.altKey || event.metaKey) return;
      const target = event.target as HTMLElement;
      if (target.closest("input[type=range]") && event.key.startsWith("Arrow")) return;
      if (target.closest("button, summary, input[type=checkbox]") && event.key === " ") return;
      const step = (event.shiftKey ? 8 : 1) * bar;
      const here = player.current?.now() ?? 0;
      const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
      const actions: Record<string, () => void> = {
        " ": () => event.repeat || void toggle(),
        ArrowLeft: () => seek(here - step), ArrowRight: () => seek(here + step),
        ArrowUp: () => setVolume((v) => Math.min(1, v + 0.05)),
        ArrowDown: () => setVolume((v) => Math.max(0, v - 0.05)),
        t: () => jump("start"), b: () => jump("bass"), d: () => jump("drop"),
        l: () => setMatched((on) => !on), s: () => setLanes((on) => !on),
      };
      VERSION_NAMES.forEach((n, i) => {
        actions[String(i + 1)] = () => names.includes(n) && setName(n);
      });
      if (!actions[key]) return;
      event.preventDefault();
      actions[key]();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const getScene = (): Scene => ({
    detail, version, peaks, stems, playing, calm, now: player.current?.now() ?? now,
  });

  const label = VERSION_LABEL[name];
  const status = statusAt(version, now);
  const state = loads[name];
  const notice =
    state === "failed" ? `The ${label} mix could not be loaded.`
    : status === "ended" && versionEnd(version) < length - 0.05
      ? `The ${label} mix ended at ${clock(version.duration_s)}. Your place is kept: switch version or go back.`
    : status === "before" ? `The ${label} mix starts later than this point.`
    : null;

  // After a mouse click the button gives up focus, so Space keeps meaning play and pause.
  const release = (event: React.MouseEvent) => {
    if (event.detail > 0) (event.target as HTMLElement).closest("button")?.blur();
  };

  return (
    <div className="deck" onClick={release}>
      <div className="zoom">
        <div role="group" aria-label="View">
          <button aria-pressed={!lanes} onClick={() => setLanes(false)}>Waveforms</button>
          <button aria-pressed={lanes} onClick={() => setLanes(true)}>Stems</button>
        </div>
        <div role="group" aria-label="Zoom">
        {ZOOMS.map((z) => (
          <button key={z.label} aria-pressed={z.bars === bars} onClick={() => setBars(z.bars)}>
            {z.label}
          </button>
        ))}
        </div>
        {lanes && stemsFailed && <p>Stem audio not available. The curves are complete.</p>}
      </div>
      <TrackLine role="outgoing" track={detail.tracks.outgoing} version={version} now={now} />
      <Stage getScene={getScene} length={length} lanes={lanes} bars={bars} now={now}
        onSeek={seek} notice={notice}>
        <TrackLine role="incoming" track={detail.tracks.incoming} version={version} now={now} />
      </Stage>

      <div className="transport">
        <button className="play" onClick={toggle} disabled={state !== "ready" && !playing}
          aria-label={playing ? "Pause" : "Play"}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            {playing ? <path d="M6 4h4v16H6zM14 4h4v16h-4z" /> : <path d="M7 4l13 8-13 8z" />}
          </svg>
        </button>
        <p className="time">
          <strong>{clock(timelineToMix(version, now), true)}</strong>
          <span>{status === "ended" ? "Mix ended" : `of ${clock(version.duration_s, true)}`}</span>
        </p>
        <div className="versions" role="group" aria-label="Version of the mix">
          {VERSION_NAMES.map((n, i) => (
            <button key={n} aria-pressed={n === name} disabled={!names.includes(n)}
              title={detail.missing[n] ?? `Key ${i + 1}`} onClick={() => setName(n)}>
              {VERSION_LABEL[n]}
              {!names.includes(n) ? <small>{n === "llm" ? "not made yet" : "not available"}</small>
                : loads[n] === "failed" ? <small>failed</small>
                : loads[n] !== "ready" ? <small>loading</small> : null}
            </button>
          ))}
        </div>
        {state === "failed" && (
          <button className="solid" onClick={() => player.current && load(name, player.current)}>
            Try again
          </button>
        )}
        <button className="solid" onClick={() => jump("start")}>Jump to transition</button>
        <a className="solid" href={downloadUrl(detail.id, name)} download>Download {label}</a>
        <div className="levels">
          <label>
            <span>Volume</span>
            <input type="range" min={0} max={1} step={0.01} value={volume}
              aria-valuetext={`${Math.round(volume * 100)} percent`}
              onChange={(e) => setVolume(Number(e.target.value))} />
          </label>
          <label className="check">
            <input type="checkbox" checked={matched}
              onChange={(e) => setMatched(e.target.checked)} />
            <span>Match loudness<small>{matched ? `${label} ${version.match_gain_db.toFixed(1)} dB` : "Original levels"}</small></span>
          </label>
        </div>
      </div>

      {!detail.versions.llm && <LlmOffer pair={detail.id} onStarted={onStarted} />}

      <Decisions name={name} version={version} now={now} onSeek={seek} />

      <div className="notes">
        <Comparison versions={detail.versions} current={name} identical={detail.identical} />
        <section>
          <h2>Moments in the {label} mix</h2>
          <ol className="moments">
            {markers.map((m, i) => (
              <li key={i}>
                <button onClick={() => seek(m.at)}>
                  <b>{clock(timelineToMix(version, m.at) + 0.05, true)}</b> {m.label}
                </button>
              </li>
            ))}
          </ol>
          {!version.bass_switch && (
            <p className="quiet">No bass switch: naive fades both full tracks in a straight line.</p>
          )}
        </section>
        <Checks label={label} version={version} />
        <section>
          <h2>Keys</h2>
          <dl className="keys">
            {KEYS.map(([k, what]) => (
              <div key={k}><dt>{k}</dt><dd>{what}</dd></div>
            ))}
          </dl>
        </section>
      </div>
    </div>
  );
}

function TrackLine({ role, track, version, now }: {
  role: Role; track: Track; version: Version; now: number;
}) {
  const [from, to] = heardRange(version, role);
  const spot = now >= from && now < to
    ? barAt(track, timelineToTrack(version, role, now)) : null;
  const one = track.beat_one;
  return (
    <section className={`track ${role}`} aria-label={`${role} track`}>
      <h2><small>{role === "outgoing" ? "Outgoing" : "Incoming"}</small>{track.title}</h2>
      <p className="facts">
        <span><b>{track.bpm.toFixed(1)}</b> BPM</span>
        <span title={`Runner-up: ${track.key.runner_up}. Gap ${track.key.confidence.toFixed(2)}.`}>
          <b>{track.key.camelot}</b> {track.key.name}, estimate
        </span>
        <span title={`${track.grid.bars_filled_in} bars filled in, ${track.grid.strays_removed} strays removed`}>
          {track.grid.from_drums ? "Beat from the drums" : "Grid repaired"}, <b>{Math.round(track.grid.fit_fraction * 100)}%</b> fit
        </span>
        {track.grid.phrase_marked_s !== null && (
          <span title={`A phrase start was marked at ${track.grid.phrase_marked_s} s, because the automatic grid was wrong.`}>
            Phrases set by hand
          </span>
        )}
        {track.grid.phrase_from_drop && (
          <span title="No drop fitted the guessed phrases, so they start at the first place where full drums and bass arrive.">
            Phrases set from the first drop
          </span>
        )}
        {track.grid.usable_s && (
          <span title="The beat grid outside this part was not reliable, so no mix uses it.">
            Only <b>{track.grid.usable_s.map((t) => clock(t)).join(" to ")}</b> usable
          </span>
        )}
        <span className={one.confirmed_by_expert ? "" : "unsure"}>
          {one.confirmed_by_expert ? "Beat 1 confirmed" : "Beat 1 not confirmed by an expert"}
        </span>
        {version.time_stretch_ratio !== 1 && role === "incoming" && (
          <span>Stretched <b>×{version.time_stretch_ratio.toFixed(3)}</b></span>
        )}
        <span className="bar">{spot ? <>Bar <b>{spot.bar}</b>.{spot.beat}</> : "Not playing"}</span>
      </p>
    </section>
  );
}

function Checks({ label, version }: { label: string; version: Version }) {
  const { errors, warnings, alignment } = version;
  return (
    <section>
      <h2>Validator</h2>
      {version.checked_afterwards && (
        <p className="quiet">
          The naive mix never went through the validator. This is what the same checks say about it.
        </p>
      )}
      {!errors.length && !warnings.length && <p>No warnings for the {label} mix.</p>}
      <ul className="checks">
        {errors.map((e) => <li key={e}><b>Breaks a rule.</b> {e}</li>)}
        {warnings.map((w) => <li key={w}><b>Warning.</b> {w}</li>)}
      </ul>
      <p className="quiet">
        {alignment
          ? `Kick alignment: ${alignment.verdict}${alignment.kick_difference_ms === null ? ""
            : `, ${Math.abs(alignment.kick_difference_ms)} ms apart`}.`
          : "Kick alignment: not available for this version."}
      </p>
    </section>
  );
}
