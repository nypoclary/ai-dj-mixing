import { clock, isHappening, mixToTimeline, timelineToMix } from "./timeline";
import { VERSION_LABEL, VERSION_NAMES, type Version, type VersionName } from "./types";

const time = (mix: number) => clock(mix + 0.05, true); // rounded, like the saved reports

const INTRO: Record<VersionName, string> = {
  llm: "The reasons are the model's own words, not checked facts. It made these four choices. "
    + "The fades of drums, vocals and melody follow a fixed recipe.",
  baseline: "No AI here. These fixed rules are based on the \"rolling transition\" of an automatic drum "
    + "and bass DJ (Vande Veire & De Bie, 2018).",
  naive: "No musical choices were made. Both full tracks fade in a straight line, using the "
    + "baseline's cues and length, so every stem has the same curve.",
};

export function Decisions({ name, version, now, onSeek }: {
  name: VersionName; version: Version; now: number; onSeek: (t: number) => void;
}) {
  const mix = timelineToMix(version, now);
  return (
    <section className="decisions">
      <h2>{name === "llm" ? "AI decisions" : name === "baseline" ? "Baseline rules" : "Naive"}</h2>
      <p>{INTRO[name]}</p>
      {version.decisions.length > 0 && (
        <ol>
          {version.decisions.map((d) => {
            const active = isHappening(version, d.mix_s, mix);
            return (
              <li key={d.id} className={active ? "now" : ""} aria-current={active || undefined}>
                <button onClick={() => onSeek(mixToTimeline(version, d.mix_s))}>
                  <span className="what">
                    <span><b>{d.title}:</b> {d.value}</span>
                    <span className="when">{active ? "Now, " : ""}{time(d.mix_s)}</span>
                  </span>
                  <span className="why">{d.reason ?? "Reason not available."}</span>
                </button>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}

const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;

export function Comparison({ versions, current, identical }: {
  versions: Partial<Record<VersionName, Version>>; current: VersionName;
  identical: [VersionName, VersionName][];
}) {
  const rows: [string, (v: Version) => string][] = [
    ["Transition", (v) => `${v.transition.length_bars} bars, `
      + `${(v.transition.end_s - v.transition.start_s).toFixed(1)} s`],
    ["Bass switch", (v) => (v.bass_switch ? time(v.bass_switch.mix_s) : "None, slow fade")],
    ["Drop", (v) => v.drops.map((d) => time(d.mix_s)).join(" and ") || "None"],
    ["Checks", (v) => [
      v.errors.length ? count(v.errors.length, "rule broken", "rules broken") : "",
      count(v.warnings.length, "warning", "warnings"),
    ].filter(Boolean).join(", ")],
  ];
  return (
    <section>
      <h2>The versions side by side</h2>
      {identical.map(([a, b]) => (
        <p key={a + b}>
          <b>{VERSION_LABEL[a]} and {VERSION_LABEL[b]} are the same mix here.</b> They made the
          same four choices, so the audio is identical.
        </p>
      ))}
      <table className="compare">
        <thead>
          <tr>
            <td />
            {VERSION_NAMES.map((n) => (
              <th key={n} scope="col" className={n === current ? "current" : ""}>
                {VERSION_LABEL[n]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([title, value]) => (
            <tr key={title}>
              <th scope="row">{title}</th>
              {VERSION_NAMES.map((n) => (
                <td key={n}>{versions[n] ? value(versions[n]) : n === "llm" ? "Not made yet" : "Not available"}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
