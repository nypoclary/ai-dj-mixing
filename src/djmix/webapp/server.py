"""The local web server: a small read-only API plus the built frontend.

It only answers on this computer, writes nothing except its cache, and never calls an LLM.
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from djmix import config
from djmix.dnb.grid_repair import GridRejected
from djmix.webapp.data import NotFound, Paths, list_pairs, pair_detail, stem_peaks, track_peaks

DIST = config.ROOT / "webapp" / "dist"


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

    @app.get("/api/tracks/{track_id}/peaks")
    def peaks(track_id: str):
        return answer(lambda: track_peaks(paths, track_id))

    @app.get("/api/tracks/{track_id}/stems")
    def stems(track_id: str):
        return answer(lambda: stem_peaks(paths, track_id))

    @app.get("/api/mixes/{pair}/{version}")
    def mix(pair: str, version: str):
        # The names are looked up in the list of real mixes, never used as a path directly.
        found = {p["id"]: p["versions"] for p in answer(lambda: list_pairs(paths))}
        if version not in found.get(pair, []):
            raise HTTPException(404, f"There is no {version} mix for {pair}.")
        return FileResponse(paths.mix(pair, version), media_type="audio/wav",
                            headers={"Cache-Control": "no-cache"})

    if (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=dist, html=True))
    else:
        @app.get("/")
        def not_built():
            return HTMLResponse("<p>The page is not built yet. "
                                "Run: python scripts/run_app.py</p>", 503)
    return app
