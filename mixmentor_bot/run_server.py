"""Start the MixMentor web app.  python run_server.py [--port 8000] [--backend extractive]"""
import argparse
from mixmentor.server import serve

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MixMentor offline DJ transition chatbot")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", default="extractive", choices=["extractive"],
                    help="offline extractive backend (no internet, no API key)")
    a = ap.parse_args()
    try:
        serve(a.port, a.backend)
    except KeyboardInterrupt:
        print("\nStopped.")
