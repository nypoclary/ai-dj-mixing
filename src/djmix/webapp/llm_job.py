"""Make the LLM version of one pair from the app. PAID, so it only runs after a click.

The planning is djmix.dnb.llm_planner and the price is the one in scripts/plan_dnb_llm.py.
Only song names and measured numbers are sent to OpenAI, never audio.
"""
import json
import math
import sys

from djmix import config
from djmix.dnb.llm_planner import plan_with_llm, usable_cues
from djmix.dnb.profile import PROFILE, read_tracks
from djmix.llm import llm_enabled, model_name
from djmix.plan import load_plan, save_plan
from djmix.webapp.data import NotFound, track_analysis

sys.path.insert(0, str(config.ROOT / "scripts"))
import mix_two  # noqa: E402
import plan_dnb_llm  # noqa: E402


def load_pair(paths, pair):
    """(outgoing ID, incoming ID, tracks, analyses) of a pair like dnb1_to_dnb4."""
    tracks = read_tracks(paths.tracks_csv)
    ids = pair.split("_to_")
    if len(ids) != 2 or ids[0] == ids[1] or any(t not in tracks for t in ids):
        raise NotFound(f"There is no pair called {pair}.")
    # The same beat corrections as the pair's baseline, so the versions can be compared.
    if paths.plan(pair, "baseline").exists():
        baseline = load_plan(paths.plan(pair, "baseline"))
        for role, t in zip(("outgoing", "incoming"), ids):
            tracks[t]["beat1_shift"] = baseline[role].get("beat_one_manual_shift", 0)
            tracks[t]["phrase_start_s"] = baseline[role].get("phrase_start_s")
    analyses = {t: track_analysis(paths, t, tracks[t]["beat1_shift"],
                                  tracks[t]["phrase_start_s"]) for t in ids}
    return *ids, tracks, analyses


NO_ANSWER = ("api_error", "unavailable")  # outcomes where the LLM never answered


def was_rejected(paths, pair):
    """True when the LLM answered for this pair before and an answer broke a rule."""
    log = paths.qa / "llm_calls.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return any(r["pair"] == pair and r["outcome"] == "rejected" for r in map(json.loads, lines))


def refused(record):
    """True when OpenAI refused the call itself (error 401 or 403), which costs nothing."""
    return any("(401)" in e or "(403)" in e for e in record["errors"])


def no_answer_text(attempts):
    """What went wrong when OpenAI gave no answer at all, and what to do about it."""
    if refused(attempts[-1]):
        return ("OpenAI did not accept your API key, so nothing was asked or paid. The program "
                "uses the key in the project's .env file. Check it on the OpenAI website, put a "
                "working key in .env and start the program again.")
    return (f"OpenAI gave no answer in {len(attempts)} {'try' if len(attempts) == 1 else 'tries'}"
            f". Check your internet connection and try again later. Last problem: "
            f"{' '.join(attempts[-1]['errors'])}")


def quote(paths, pair, loaded=None):
    """What the button may say: the price, or the reason why it cannot be pressed."""
    out_id, in_id, tracks, analyses = loaded or load_pair(paths, pair)
    answer = {"pair": pair, "possible": False, "reason": None, "most_usd": 0.0,
              "per_try_usd": 0.0, "tries": PROFILE["llm"]["max_attempts"],
              "paid": paths.plan(pair, "llm").exists(),
              "failed_before": was_rejected(paths, pair)}
    if paths.mix(pair, "llm").exists():
        return {**answer, "reason": "This pair already has an LLM version."}
    if answer["paid"]:  # an earlier run was stopped after the plan and before the mix
        return {**answer, "possible": True}
    if not usable_cues(analyses[out_id], "outgoing") or not usable_cues(analyses[in_id],
                                                                        "incoming"):
        return {**answer, "reason": "These songs leave no room for a transition."}
    if not llm_enabled():
        return {**answer, "reason": "There is no OpenAI key in the .env file, or the LLM is "
                                    "switched off there."}
    try:
        typical, most, _ = plan_dnb_llm.estimate(analyses, tracks, [(out_id, in_id)])
    except SystemExit as error:  # no known price for this model: then nothing is called
        return {**answer, "reason": str(error)}
    return {**answer, "possible": True, "model": model_name(),
            "per_try_usd": round(typical, 4), "most_usd": math.ceil(most * 100) / 100}


def check_price(offer, max_usd):
    """Raise ValueError unless this may start for at most max_usd."""
    if not offer["possible"]:
        raise ValueError(offer["reason"])
    if offer["most_usd"] > max_usd + 1e-9:
        raise ValueError(f"The price changed: it could now cost ${offer['most_usd']:.2f}. "
                         f"Nothing was paid. Load the page again.")


def make_llm_mix(paths, pair, max_usd, on_step, on_attempt):
    """PAID. Plan with the LLM, render the mix. Raises mix_two.Stop when no plan is valid."""
    on_step(0)
    loaded = load_pair(paths, pair)
    out_id, in_id, tracks, analyses = loaded
    check_price(quote(paths, pair, loaded), max_usd)
    name, plan_path = f"{pair}_dnb_llm", paths.plan(pair, "llm")
    if plan_path.exists():
        plan = load_plan(plan_path)
    else:
        on_step(1)
        attempts = []

        def keep(record):
            attempts.append(record)
            plan_dnb_llm.save_call(record, paths.qa / "llm_calls.jsonl")
            on_attempt(record)
        try:
            plan, _ = plan_with_llm(analyses[out_id], analyses[in_id], tracks, on_attempt=keep)
        except ValueError as error:  # not even the fallback plan fits these songs
            if not attempts:
                raise
            plan = {"fallback": True, "fallback_reason": f"no valid plan after {len(attempts)} "
                                                         f"attempt(s), and no fallback: {error}"}
        if attempts and all(r["outcome"] in NO_ANSWER for r in attempts):
            raise mix_two.Stop(no_answer_text(attempts))
        paths.llm_plans.mkdir(parents=True, exist_ok=True)
        if plan["fallback"]:
            save_plan(plan, plan_dnb_llm.fallback_path(name, paths.llm_plans))
            last = " ".join(attempts[-1]["errors"]) if attempts else plan["fallback_reason"]
            raise mix_two.Stop(f"The LLM found no valid plan in {len(attempts)} "
                               f"{'try' if len(attempts) == 1 else 'tries'}. Last problem: {last}")
        save_plan(plan, plan_path)  # at once: this answer is paid for
    on_step(2)
    mix_two.make_dnb_mix.render_and_check(plan, analyses, plan.get("warnings", []), plan_path,
                                          paths.mix(pair, "llm"), paths.report(pair, "llm"))
    return out_id, in_id


def cost_text(records):
    """'about $0.02', from the call records. Says so when a cost is unknown."""
    records = [r for r in records if not refused(r)]
    if not records:
        return "nothing"
    known = [r["estimated_cost_usd"] for r in records if r["estimated_cost_usd"] is not None]
    unknown = len(records) - len(known)
    text = f"about ${math.ceil(sum(known) * 100) / 100:.2f}"
    return text + (f", plus {unknown} call(s) with unknown cost" if unknown else "")
