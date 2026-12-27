"""The local web server: a small API plus the built frontend.

It only answers on this computer. Only POST /api/llm calls an LLM, which costs money.
Reading mixes writes nothing except the cache. Dropping two songs saves them in data/uploads/ and mixes them (jobs.py).
"""
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from djmix import config
from djmix.dnb.grid_repair import GridRejected
from djmix.webapp.data import (NotFound, Paths, download_name, list_pairs, pair_detail,
                               stem_peaks, track_peaks)
from djmix.webapp import llm_job
from djmix.webapp.jobs import Busy, Runner, baseline_problem, save_upload

DIST = config.ROOT / "webapp" / "dist"


class Songs(BaseModel):
    """The names of two uploaded files."""
    outgoing: str
    incoming: str
    check: bool = False
    llm_max_usd: float = Field(0, ge=0, le=1)  # PAID when above 0: the limit shown on the page


class LlmOrder(BaseModel):
    """The user pressed the button that showed this highest price."""
    pair: str
    max_usd: float


class Answer(BaseModel):
    """The answer to one beat check question. See Runner.answer()."""
    question: int
    action: Literal["right", "drop", "nudge", "stop"]
    time_s: float | None = None
    beats: int | None = None


def from_this_page(request: Request):
    """Only our own page may change something: another website must not send songs here."""
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Only the mix player's own page can do this.")


def create_app(paths=None, dist=DIST):
    paths = paths or Paths()
    app = FastAPI(title="AI DJ mix player", docs_url=None, redoc_url=None, openapi_url=None)
    # Refuses requests that reach this computer under another name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def answer(work):
        """Run work() and turn the errors we expect into a message the page can show."""
        try:
            return work()
        except NotFound as error:
            raise HTTPException(404, str(error)) from error
        except (GridRejected, FileNotFoundError, ValueError, KeyError) as error:
            raise HTTPException(422, f"{type(error).__name__}: {error}") from error

    @app.get("/api/pairs")
    def pairs():
        return answer(lambda: list_pairs(paths))

    @app.get("/api/pairs/{pair}")
    def pair(pair: str):
        return answer(lambda: pair_detail(paths, pair))

    @app.get("/api/pairs/{pair}/baseline-problem")
    def why_no_baseline(pair: str):
        return answer(lambda: baseline_problem(paths, pair))

    @app.get("/api/tracks/{track_id}/peaks")
    def peaks(track_id: str):
        return answer(lambda: track_peaks(paths, track_id))

    @app.get("/api/tracks/{track_id}/stems")
    def stems(track_id: str):
        return answer(lambda: stem_peaks(paths, track_id))

    @app.get("/api/mixes/{pair}/{version}")
    def mix(pair: str, version: str, download: bool = False):
        # The names are looked up in the list of real mixes, never used as a path directly.
        found = {p["id"]: p for p in answer(lambda: list_pairs(paths))}
        if pair not in found or version not in found[pair]["versions"]:
            raise HTTPException(404, f"There is no {version} mix for {pair}.")
        # With a file name the browser saves the mix instead of playing it.
        name = download_name(found[pair], version) if download else None
        return FileResponse(paths.mix(pair, version), media_type="audio/wav", filename=name,
                            headers={"Cache-Control": "no-cache"})

    # ---------------------------------------------------------- mixing two new songs

    runner = Runner(paths)
    ours = [Depends(from_this_page)]

    def change(work):
        try:
            work()
        except Busy as error:
            raise HTTPException(409, str(error)) from error
        except NotFound as error:
            raise HTTPException(404, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return runner.state()

    @app.post("/api/uploads", dependencies=ours)
    async def upload(name: str, request: Request):
        try:
            return {"name": await save_upload(paths.uploads, name, request.stream())}
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/job")
    def job():
        return runner.state()

    @app.post("/api/job", dependencies=ours)
    def start(songs: Songs):
        return change(lambda: runner.start(songs.outgoing, songs.incoming, songs.check,
                                           songs.llm_max_usd))

    @app.get("/api/llm/{pair}")
    def llm_price(pair: str):
        return answer(lambda: {**llm_job.quote(paths, pair),
                               "last_problem": runner.llm_problem(pair)})

    @app.post("/api/llm", dependencies=ours)
    def start_llm(order: LlmOrder):
        return change(lambda: runner.start_llm(order.pair, order.max_usd))

    @app.post("/api/job/answer", dependencies=ours)
    def answer_question(reply: Answer):
        return change(lambda: runner.answer(reply.question, reply.action, reply.time_s,
                                            reply.beats))

    @app.get("/api/job/clicks/{number}")
    def clicks(number: int):
        path = runner.clicks(number)
        if path is None:
            raise HTTPException(404, "This click file is not in use any more.")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    if (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=dist, html=True))
    else:
        @app.get("/")
        def not_built():
            return HTMLResponse("<p>The page is not built yet. "
                                "Run: python scripts/run_app.py</p>", 503)
    return app
