import { useEffect, useState } from "react";
import { downloadUrl, getBaselineProblem } from "./api";
import { clock } from "./timeline";
import { VERSION_LABEL, VERSION_NAMES, type PairSummary, type VersionName } from "./types";

type Open = (id: string, version: VersionName) => void;

/** Every saved pair, newest first, with one row for each version. */
export default function Mixes({ pairs, onOpen }: { pairs: PairSummary[]; onOpen: Open }) {
  return (
    <section className="mixes">
      <h2>Previous mixes</h2>
      <ul>
        {[...pairs].sort((a, b) => b.made - a.made).map((p) => <Pair key={p.id} pair={p} onOpen={onOpen} />)}
      </ul>
    </section>
  );
}

const day = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function Pair({ pair, onOpen }: { pair: PairSummary; onOpen: Open }) {
  const noBaseline = !pair.versions.includes("baseline");
  const [why, setWhy] = useState<string | null>(null);
  useEffect(() => {
    if (!noBaseline) return;
    const stop = new AbortController();
    getBaselineProblem(pair.id, stop.signal).then(setWhy).catch(() => {}); // the row still says "Not available"
    return () => stop.abort();
  }, [pair.id, noBaseline]);

  const songs = `${pair.outgoing.title} into ${pair.incoming.title}`;
  return (
    <li>
      <h3>
        <span className="out">{pair.outgoing.title}</span> into <span className="in">{pair.incoming.title}</span>
      </h3>
      <p className="quiet">{pair.made ? day.format(pair.made * 1000) : "No audio saved"}</p>
      <ul className="rows">
        {VERSION_NAMES.map((v) => (
          <li key={v}>
            <b>{VERSION_LABEL[v]}</b>
            {pair.versions.includes(v) ? <>
              <span className="length">{clock(pair.lengths_s[v] ?? 0)}</span>
              <button className="solid" aria-label={`Open the ${VERSION_LABEL[v]} mix of ${songs}`}
                onClick={() => onOpen(pair.id, v)}>Open</button>
              <a className="solid" href={downloadUrl(pair.id, v)} download
                aria-label={`Download the ${VERSION_LABEL[v]} mix of ${songs}`}>Download</a>
            </> : <span className="quiet none">{v === "llm" ? "Not made yet" : "Not available"}</span>}
          </li>
        ))}
      </ul>
      {why && <p className="quiet why">{why}</p>}
    </li>
  );
}
