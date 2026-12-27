import { useEffect, useRef, useState } from "react";
import { answerJob, getJob, startJob, uploadSong } from "./api";
import LlmOffer from "./LlmOffer";
import { AUDIO, place, type Slots } from "./files";
import { clock } from "./timeline";
import type { Job, Question } from "./types";

const PLACES = [
  { name: "Plays first", role: "out" }, { name: "Comes in second", role: "in" },
] as const;
const LLM_LIMIT_USD = 0.35; // one pair can cost at most about $0.33: 4 tries, each at its longest
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** The start screen: drop two songs, follow the progress, check the beat. */
export default function NewMix({ onOpen }: { onOpen: (pair: string, llm: boolean) => void }) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const watched = useRef(false); // true once this page has seen the mix being made
  const [again, setAgain] = useState(false); // the user went back to the empty start screen

  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const look = async () => {
      try {
        const found = await getJob();
        if (stopped) return;
        setJob(found);
        setError(null);
        if (found.status === "working" || found.status === "question") watched.current = true;
        if (found.status === "done" && watched.current && found.pair) return onOpen(found.pair, !!found.llm_made);
      } catch (e) {
        if (!stopped) setError(message(e));
      }
      if (!stopped) timer = setTimeout(look, 1000);
    };
    void look();
    return () => { stopped = true; clearTimeout(timer); };
  }, []);

  // check: stop at both songs so the user can hear and correct the beat.
  // llm: also make the paid LLM version.
  const begin = async (outgoing: string, incoming: string, check: boolean, llm: boolean) => {
    const started = await startJob(outgoing, incoming, check, llm ? LLM_LIMIT_USD : 0);
    watched.current = true;
    setAgain(false);
    setJob(started);
  };

  if (error && !job)
    return <section className="message" role="alert"><h2>The program is not answering</h2><p>{error}</p></section>;
  if (!job) return null;
  if (job.status === "working" || job.status === "question")
    return <>
      {error && <p className="problem" role="alert">{error}</p>}
      <Progress job={job} />
      {job.question && <BeatCheck key={job.question.number} question={job.question} onAnswered={setJob} />}
    </>;
  if (job.status === "failed" && !again)
    return <Failed job={job} onOpen={() => onOpen(job.pair!, false)}
      onStarted={(started) => { watched.current = true; setJob(started); }} onSwap={() => begin(job.files![1], job.files![0], false, !!job.llm_max_usd)}
      onCheck={() => begin(job.files![0], job.files![1], true, !!job.llm_max_usd)}
      onAgain={() => setAgain(true)} />;
  return <>
    <Drop onMix={begin} />
    {job.status === "done" && job.pair && (
      <p className="ready">Your last {job.kind === "llm" ? "LLM mix" : "mix"} is ready: {job.songs!.join(" into ")}.
        {job.cost && ` It cost ${job.cost}.`}{" "}
        <button className="solid" onClick={() => onOpen(job.pair!, !!job.llm_made)}>Open it</button></p>
    )}
  </>;
}

function Drop({ onMix }: { onMix: (outgoing: string, incoming: string, check: boolean, llm: boolean) => Promise<void> }) {
  const [slots, setSlots] = useState<Slots>([null, null]);
  const [over, setOver] = useState<0 | 1 | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [check, setCheck] = useState(false);
  const [llm, setLlm] = useState(true);

  const add = (files: File[], at: 0 | 1 | null) => {
    if (sending || !files.length) return;
    const result = place(slots, files, at);
    setSlots(result.slots);
    setProblem(result.problem);
  };

  // Files may be dropped anywhere. Without this the browser would open the file instead.
  useEffect(() => {
    const spot = (event: DragEvent) => {
      const at = (event.target as HTMLElement).closest?.("[data-place]")?.getAttribute("data-place");
      return at ? (Number(at) as 0 | 1) : null;
    };
    const onOver = (event: DragEvent) => { event.preventDefault(); setOver(spot(event)); };
    const onDrop = (event: DragEvent) => {
      event.preventDefault();
      setOver(null);
      add([...(event.dataTransfer?.files ?? [])], spot(event));
    };
    const onLeave = (event: DragEvent) => { if (!event.relatedTarget) setOver(null); };
    window.addEventListener("dragover", onOver);
    window.addEventListener("drop", onDrop);
    window.addEventListener("dragleave", onLeave);
    return () => {
      window.removeEventListener("dragover", onOver);
      window.removeEventListener("drop", onDrop);
      window.removeEventListener("dragleave", onLeave);
    };
  });

  const mix = async () => {
    const [first, second] = slots;
    if (!first || !second) return;
    setSending(true);
    setProblem(null);
    try {
      const names = [await uploadSong(first), await uploadSong(second)];
      if (names[0] === names[1]) throw new Error("Those are the same song. Choose two different songs.");
      await onMix(names[0], names[1], check, llm);
    } catch (e) {
      setProblem(message(e));
      setSending(false);
    }
  };

  return (
    <section className="start">
      <h2>Mix two songs</h2>
      <p className="quiet">Drum and bass with one steady tempo, 170 to 178 BPM. The two songs are mixed only with each other.</p>
      <div className="places">
        {PLACES.map((p, i) => (
          <label key={p.name} data-place={i} className={`place ${p.role}${over === i ? " over" : ""}`}>
            <input type="file" accept={AUDIO.join(",")} multiple disabled={sending}
              onChange={(e) => { add([...(e.target.files ?? [])], i as 0 | 1); e.target.value = ""; }} />
            <span className="role">{p.name}</span>
            <strong>{slots[i]?.name ?? "Drop a song here"}</strong>
            <span className="quiet">{slots[i] ? "Click to choose another" : "or click to choose a file"}</span>
          </label>
        ))}
      </div>
      {problem && <p className="problem" role="alert">{problem}</p>}
      <div className="row">
        <button className="solid" disabled={sending || (!slots[0] && !slots[1])}
          onClick={() => setSlots([slots[1], slots[0]])}>Swap order</button>
        <button className="main" disabled={sending || !slots[0] || !slots[1]} onClick={mix}>
          {sending ? "Copying the songs…" : "Mix them"}
        </button>
        <label className="check">
          <input type="checkbox" checked={llm} disabled={sending} onChange={(e) => setLlm(e.target.checked)} />
          <span>Make the LLM version too (paid)</span>
        </label>
        <label className="check">
          <input type="checkbox" checked={check} disabled={sending} onChange={(e) => setCheck(e.target.checked)} />
          <span>Let me check the beat first (optional)</span>
        </label>
      </div>
      {llm && <p className="quiet">The LLM costs about $0.01 per try, up to 4 tries, and never more than ${LLM_LIMIT_USD.toFixed(2)} per
        pair. Song names and measured numbers go to OpenAI, your audio does not.</p>}
    </section>
  );
}

function Progress({ job }: { job: Job }) {
  return (
    <section className="progress">
      <h2><span className="out">{job.songs![0]}</span> into <span className="in">{job.songs![1]}</span></h2>
      {/* The list steps aside while the beat check needs the room. */}
      {job.status === "question" ? <p className="quiet">Step {job.step! + 1} of {job.steps!.length}: {job.steps![job.step!]}</p> : <ol>
        {job.steps!.map((step, i) => (
          <li key={step} className={i < job.step! ? "past" : i === job.step ? "now" : ""}
            aria-current={i === job.step ? "step" : undefined}>
            <span aria-hidden="true">{i < job.step! ? "✓" : i + 1}</span> {step}
            {i === job.step && <><i className="spinner" aria-hidden="true" /><b>{clock(job.step_seconds ?? 0)}</b></>}
          </li>
        ))}
      </ol>}
      {/* Counts finished steps. Steps differ in length, so this is no time estimate. */}
      {job.status === "working" && (
        <p className="done">
          <progress value={job.step} max={job.steps!.length} aria-label="Finished steps" />
          {job.step} of {job.steps!.length} steps done
        </p>
      )}
      {job.detail && <p>{job.detail}</p>}
      {job.cost && <p>Cost so far: {job.cost}.</p>}
      {job.status === "working" && job.kind === "llm" && (
        <p className="quiet">The LLM may try up to 4 times. This usually takes about a minute.</p>
      )}
      {job.status === "working" && job.kind !== "llm" && (
        <p className="quiet">A new song takes about 3 minutes to analyze. You can reload this page, but keep the program open.</p>
      )}
    </section>
  );
}

function BeatCheck({ question, onAnswered }: { question: Question; onAnswered: (job: Job) => void }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [heard, setHeard] = useState(false);
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const found = question.drops_s.length > 0;
  const places = found ? question.drops_s : question.suggested_s ?? [];

  const send = async (action: string, extra: { time_s?: number; beats?: number } = {}) => {
    setSending(true);
    audio.current?.pause();
    try {
      onAnswered(await answerJob({ question: question.number, action, ...extra }));
    } catch (e) {
      setProblem(message(e));
      setSending(false);
    }
  };
  const listen = (drop: number) => {
    const a = audio.current!;
    a.currentTime = Math.max(0, drop - 4 * question.bar_seconds);
    void a.play();
  };

  return (
    <section className="beatcheck">
      <h2>Check the beat of {question.title}</h2>
      <p>A <b>high click</b> should be on beat 1 and low clicks on the other beats. A <b>long beep</b> starts
        each 16-bar phrase, so every drop should start with a long beep.</p>
      {!found && <p className="problem"><b>No drop was found, so the mix will probably fail.</b> Play the song
        and press "The drop is here" when it drops.</p>}
      {question.doubts.filter((d) => found || d !== "no drop was found").map((d) => <p key={d} className="problem">Listen carefully: {d}.</p>)}
      <audio ref={audio} controls preload="auto" src={`/api/job/clicks/${question.number}`}
        onPlay={() => setHeard(true)} onError={() => setProblem("The click file could not be played.")} />
      <div className="row">
        <span>{found ? "Listen to the drops it found:" : places.length
          ? "Full drums and bass seem to start here:" : "Listen to the song to find the drop."}</span>
        {places.map((d) => (
          <button key={d} className="solid" onClick={() => listen(d)}>{clock(d)}</button>
        ))}
      </div>
      <div className="row">
        <button className={found ? "main" : "solid"} disabled={sending} onClick={() => send("right")}>
          {found ? "Sounds right" : "Go on without a drop"}</button>
        <button className={found ? "solid" : "main"} disabled={sending || !heard}
          title={heard ? undefined : "Play the song first"}
          onClick={() => send("drop", { time_s: audio.current!.currentTime })}>The drop is here</button>
        <button disabled={sending} onClick={() => send("stop")}>Stop</button>
      </div>
      <p className="quiet">If a drop has no long beep, play the song and press "The drop is here" when it drops.</p>
      <div className="row">
        <span>High click on the wrong beat?</span>
        <button className="solid" disabled={sending} onClick={() => send("nudge", { beats: -1 })}>1 beat earlier</button>
        <button className="solid" disabled={sending} onClick={() => send("nudge", { beats: 1 })}>1 beat later</button>
      </div>
      {problem && <p className="problem" role="alert">{problem}</p>}
    </section>
  );
}

function Failed({ job, onSwap, onCheck, onAgain, onOpen, onStarted }: {
  job: Job; onSwap: () => Promise<void>; onCheck: () => Promise<void>; onAgain: () => void; onOpen: () => void;
  onStarted: (job: Job) => void;
}) {
  const llm = job.kind === "llm";
  const [problem, setProblem] = useState<string | null>(null);
  return (
    <section className="message" role="alert">
      <h2>{llm ? "No LLM version was made" : "No mix was made"}</h2>
      <p className="reason">{job.message}</p>
      {job.cost && <p>It cost {job.cost}. Nothing else will be paid unless you press the button again.</p>}
      {job.other_order && <p>The other order works: {job.songs![1]} into {job.songs![0]}.</p>}
      {job.can_check && <p>The program looks for the drops itself and can miss them. You can also mark them by ear.</p>}
      {problem && <p className="problem">{problem}</p>}
      <div className="row">
        {job.other_order && (
          <button className="main" onClick={() => onSwap().catch((e) => setProblem(message(e)))}>
            Swap the order and mix
          </button>
        )}
        {job.can_check && (
          <button className={job.other_order ? "solid" : "main"}
            onClick={() => onCheck().catch((e) => setProblem(message(e)))}>Mark the drops myself</button>
        )}
        {llm && job.pair && <button className="solid" onClick={onOpen}>Back to this pair</button>}
        <button className="solid" onClick={onAgain}>Choose other songs</button>
      </div>
      {!llm && job.llm_pair && <>
        {!job.llm_problem && <p>The LLM has more freedom and may still find a way in this order.</p>}
        {job.llm_problem && <p>The LLM made no mix either: {job.llm_problem}</p>}
        <LlmOffer pair={job.llm_pair} onStarted={onStarted} />
      </>}
    </section>
  );
}
