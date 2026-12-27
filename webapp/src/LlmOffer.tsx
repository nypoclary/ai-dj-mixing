import { useEffect, useState } from "react";
import { getQuote, startLlm } from "./api";
import type { Job, Quote } from "./types";

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** The button that makes the paid LLM version, with its price. Nothing is paid before the click. */
export default function LlmOffer({ pair, onStarted }: { pair: string; onStarted: (job: Job) => void }) {
  const [quote, setQuote] = useState<Quote | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  useEffect(() => {
    const stop = new AbortController();
    getQuote(pair, stop.signal).then(setQuote)
      .catch((e) => stop.signal.aborted || setProblem(message(e)));
    return () => stop.abort();
  }, [pair]);

  const start = async () => {
    setSending(true);
    setProblem(null);
    try {
      onStarted(await startLlm(pair, quote!.most_usd));
    } catch (e) {
      setProblem(message(e));
      setSending(false);
    }
  };

  return (
    <div className="offer">
      <button className="solid" disabled={sending || !quote?.possible} onClick={start}>
        {quote?.paid ? "Make the mix from the saved LLM plan"
          : quote?.possible ? `Make LLM version, at most $${quote.most_usd.toFixed(2)}` : "Make LLM version"}
      </button>
      <p className="quiet">
        {!quote ? (problem ? "" : "Working out the price\u2026")
          : !quote.possible ? quote.reason
          : quote.paid ? "The plan is already paid for, so this is free."
          : <>About ${quote.per_try_usd.toFixed(2)} per try, up to {quote.tries} tries. Song names and measured
            numbers go to OpenAI, your audio does not.</>}
        {quote?.possible && !quote.paid && quote.failed_before && (
          <b> The LLM found no valid plan for this pair before.</b>
        )}
      </p>
      {!problem && quote?.last_problem && <p className="problem">No LLM version was made: {quote.last_problem}</p>}
      {problem && <p className="problem" role="alert">{problem}</p>}
    </div>
  );
}
