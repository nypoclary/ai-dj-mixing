import type { PairDetail, PairSummary, Peaks, StemPeaks, VersionName } from "./types";

async function get(path: string, signal?: AbortSignal): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, { signal });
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

export const getPairs = (signal?: AbortSignal): Promise<PairSummary[]> =>
  get("/api/pairs", signal).then((r) => r.json());
export const getPair = (id: string, signal?: AbortSignal): Promise<PairDetail> =>
  get(`/api/pairs/${part(id)}`, signal).then((r) => r.json());
export const getPeaks = (id: string, signal?: AbortSignal): Promise<Peaks> =>
  get(`/api/tracks/${part(id)}/peaks`, signal).then((r) => r.json());
export const getStems = (id: string, signal?: AbortSignal): Promise<StemPeaks> =>
  get(`/api/tracks/${part(id)}/stems`, signal).then((r) => r.json());
export const getMix = (id: string, version: VersionName, signal?: AbortSignal) =>
  get(`/api/mixes/${part(id)}/${version}`, signal).then((r) => r.arrayBuffer());
