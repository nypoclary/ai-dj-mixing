import type { Job, PairDetail, PairSummary, Peaks, Quote, StemPeaks, VersionName } from "./types";

async function get(path: string, signal?: AbortSignal, init: RequestInit = {}): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, { ...init, signal });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error("The player's server is not answering. Is run_app.py still running?");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `The server answered with error ${response.status}.`);
  }
  return response;
}

const part = encodeURIComponent;
const send = (path: string, body: unknown): Promise<Job> =>
  get(path, undefined, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  }).then((r) => r.json());

export const uploadSong = (file: File): Promise<string> =>
  get(`/api/uploads?name=${part(file.name)}`, undefined, { method: "POST", body: file })
    .then((r) => r.json()).then((saved) => saved.name);
export const getJob = (): Promise<Job> => get("/api/job").then((r) => r.json());
export const startJob = (outgoing: string, incoming: string, check: boolean, llmMaxUsd: number) =>
  send("/api/job", { outgoing, incoming, check, llm_max_usd: llmMaxUsd });
export const getQuote = (pair: string, signal?: AbortSignal): Promise<Quote> =>
  get(`/api/llm/${part(pair)}`, signal).then((r) => r.json());
/** PAID: only call this from the button that shows the price. */
export const startLlm = (pair: string, max_usd: number) => send("/api/llm", { pair, max_usd });
export const answerJob = (answer: { question: number; action: string; time_s?: number; beats?: number }) =>
  send("/api/job/answer", answer);

export const getPairs = (signal?: AbortSignal): Promise<PairSummary[]> =>
  get("/api/pairs", signal).then((r) => r.json());
export const getPair = (id: string, signal?: AbortSignal): Promise<PairDetail> =>
  get(`/api/pairs/${part(id)}`, signal).then((r) => r.json());
export const getPeaks = (id: string, signal?: AbortSignal): Promise<Peaks> =>
  get(`/api/tracks/${part(id)}/peaks`, signal).then((r) => r.json());
export const getStems = (id: string, signal?: AbortSignal): Promise<StemPeaks> =>
  get(`/api/tracks/${part(id)}/stems`, signal).then((r) => r.json());
/** null when nothing is wrong. */
export const getBaselineProblem = (id: string, signal?: AbortSignal): Promise<string | null> =>
  get(`/api/pairs/${part(id)}/baseline-problem`, signal).then((r) => r.json());
export const downloadUrl = (id: string, version: VersionName) =>
  `/api/mixes/${part(id)}/${version}?download=true`;
export const getMix = (id: string, version: VersionName, signal?: AbortSignal) =>
  get(`/api/mixes/${part(id)}/${version}`, signal).then((r) => r.arrayBuffer());
