"""Local web server (standard library only). Open http://localhost:8000"""
import json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .bot import MixMentorBot
from .validator import validate
from .ingest import ROOT

STATIC = os.path.join(ROOT, "static")

def make_handler(bot):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, open(os.path.join(STATIC, "index.html"), "rb").read(), "text/html")
            elif self.path == "/tracks":
                self._send(200, bot.tracks)
            elif self.path == "/info":
                self._send(200, {"backend": bot.backend, "chunks": len(bot.r.chunks), "documents": bot.r.docs,
                                 "tracks": len(bot.tracks)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "Request is not valid JSON"})
            if self.path == "/chat":
                return self._send(200, bot.answer(str(req.get("message", "")), req.get("mode", "strict")))
            if self.path == "/validate":
                try:
                    plan = json.loads(req.get("plan", "")) if isinstance(req.get("plan"), str) else req.get("plan")
                    return self._send(200, validate(plan, bot.tracks))
                except Exception as e:
                    return self._send(200, {"valid": False, "checks": [
                        {"rule": "Plan is readable JSON", "pass": False, "detail": str(e)[:200]}]})
            self._send(404, {"error": "not found"})

        def log_message(self, *a):
            pass
    return H

def serve(port=8000, backend="extractive"):
    bot = MixMentorBot(backend=backend)
    print(f"MixMentor ready: backend={bot.backend}, {len(bot.r.chunks)} chunks from "
          f"{len(bot.r.docs)} documents, {len(bot.tracks)} tracks in catalog")
    print(f"Open http://localhost:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), make_handler(bot)).serve_forever()
