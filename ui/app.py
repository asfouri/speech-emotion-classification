"""Local browser interface for the project's trained speech emotion classifier."""
import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

UI = Path(__file__).resolve().parent
PROJECT = UI.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT))
os.environ["NUMBA_CACHE_DIR"] = str(UI / ".cache" / "numba")
os.environ["MPLCONFIGDIR"] = str(UI / ".cache" / "matplotlib")
os.environ["MPLBACKEND"] = "Agg"

from ridge_320 import MODEL, audio
import joblib
import numpy as np
import soundfile as sf

MAX_BYTES = 20 * 1024 * 1024
MAX_SECONDS = 30
SAMPLES = ("1013_IEO_HAP_MD.wav", "1001_DFA_ANG_XX.wav", "1040_IEO_SAD_HI.wav")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}


class InvalidClip(ValueError):
    pass


def inspect_clip(data):
    """Reject unreadable or oversized audio before running the expensive extractor."""
    try:
        with sf.SoundFile(BytesIO(data)) as clip:
            if clip.format not in ("WAV", "WAVEX", "RF64", "MP3", "FLAC"):
                raise InvalidClip("Choose a WAV, MP3 or FLAC audio file.")
            if clip.channels not in (1, 2) or not 8000 <= clip.samplerate <= 192000:
                raise InvalidClip("Use a mono or stereo recording at 8–192 kHz.")
            if not 0.25 <= clip.frames / clip.samplerate <= MAX_SECONDS:
                raise InvalidClip("Choose a recording between 0.25 and 30 seconds long.")
            samples = clip.read(dtype="float32", always_2d=True)
            if (len(samples) != clip.frames or not np.isfinite(samples).all()
                    or not np.any(samples.mean(axis=1))):
                raise InvalidClip("No usable sound detected. Try a clear recording of someone speaking.")
    except (sf.LibsndfileError, RuntimeError, OSError) as exc:
        raise InvalidClip("Could not read this recording. Try a valid WAV, MP3 or FLAC file.") from exc


class Predictor:
    def __init__(self):
        self.bundle = joblib.load(MODEL)
        self.lock = threading.Lock()
        audio.smile.init()

    def predict(self, data):
        inspect_clip(data)
        # openSMILE uses shared native extractors. Serialize access across browser tabs.
        with self.lock:
            try:
                frame = audio.recording_row(BytesIO(data), self.bundle)
            except (ValueError, RuntimeError, OSError) as exc:
                raise InvalidClip("Could not extract speech features. Try a longer, clearer recording.") from exc
            model = self.bundle["model"]
            label = model.predict(frame)[0]
            scores = model.decision_function(frame)[0]
            return {"emotion": str(label), "scores": dict(zip(model.classes_.tolist(), scores.tolist()))}


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send(self, body, mime="application/json; charset=utf-8", status=200):
        if isinstance(body, dict):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass

    def local_request(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return False
        return self.headers.get("Origin") in (None, f"http://{host}")

    def do_GET(self):
        if not self.local_request():
            return self.send({"error": "Local access only."}, status=403)
        if self.path in STATIC:
            name, mime = STATIC[self.path]
            return self.send((UI / name).read_bytes(), mime)
        if self.path == "/api/status":
            return self.send({"ready": True, "samples": list(self.server.samples)})
        if self.path in self.server.samples:
            return self.send(self.server.samples[self.path].read_bytes(), "audio/wav")
        self.send({"error": "Not found."}, status=404)

    def do_POST(self):
        if not self.local_request() or self.headers.get("X-Voice-Clip") != "1":
            return self.send({"error": "Local access only."}, status=403)
        if self.path != "/api/predict":
            return self.send({"error": "Not found."}, status=404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BYTES:
            return self.send({"error": "Select a nonempty audio file up to 20 MB."}, status=413)
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                raise InvalidClip("Upload interrupted. Please try again.")
            result = self.server.predictor.predict(data)
        except InvalidClip as exc:
            return self.send({"error": str(exc)}, status=422)
        except Exception:
            self.log_error("Prediction failed. Check the model and installed dependencies.")
            return self.send({"error": "Prediction failed. Check the server and try again."}, status=500)
        self.send(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the interface in your browser")
    args = parser.parse_args()
    if not MODEL.is_file():
        parser.error("The trained model is missing. Expected models/emotion_ridge_320.joblib.")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        parser.error(f"Could not start on port {args.port}. Try --port 8766. {exc}")
    with server:
        server.predictor = Predictor()
        server.samples = {f"/samples/{i}": audio.DATA / "audio" / name
                          for i, name in enumerate(SAMPLES, 1) if (audio.DATA / "audio" / name).is_file()}
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Voxora is ready at {url}  (Ctrl+C to stop)", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
