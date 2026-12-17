"""VisionGuard — Smart Obstacle Detection & Assistive Navigation Backend.

Serves the living Nature-Scenery web interface and proxies image frames to the
Roboflow Serverless RF-DETR Small model over a persistent keep-alive HTTP
session for reduced round-trip latency.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from local .env without overriding host env vars."""
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")

ROBOFLOW_MODEL_ID = "btcs25o1100-piyush-moonat/my-first-project-nvnqv-3-rfdetr-small-t1"
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "").strip()

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8501"))

# Persistent HTTP session reuses the TLS connection across frames
_HTTP_SESSION = requests.Session()
_HTTP_SESSION.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=8))

MODEL_METRICS = {
    "map": "77.73",
    "precision": "85.00",
    "recall": "73.30",
}

CLASS_CATEGORIES = {
    "Person": "Human",
    "stairs": "Structural Hazard",
    "Table": "Indoor Obstacle",
    "Chair": "Indoor Obstacle",
    "door": "Navigation Landmark",
    "Pole": "Outdoor Hazard",
    "Car": "Vehicle Hazard",
    "Motorcycle": "Vehicle Hazard",
}


def analyze_spatial_context(
    pred: dict, img_width: int, img_height: int
) -> dict:
    """Enrich a Roboflow prediction with zone, proximity, and risk level."""
    x_center = float(pred.get("x", 0))
    box_w = float(pred.get("width", 0))
    box_h = float(pred.get("height", 0))

    rel_x = x_center / max(img_width, 1)
    if rel_x < 0.35:
        zone = "Left"
    elif rel_x > 0.65:
        zone = "Right"
    else:
        zone = "Center"

    area_ratio = (box_w * box_h) / max(img_width * img_height, 1)
    if area_ratio >= 0.22:
        proximity = "Close"
    elif area_ratio >= 0.06:
        proximity = "Medium"
    else:
        proximity = "Far"

    cls_name = pred.get("class", "Object")
    if proximity == "Close" and (
        zone == "Center" or cls_name in {"stairs", "Car", "Motorcycle", "Pole"}
    ):
        risk = "HIGH"
    elif proximity in {"Close", "Medium"}:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        **pred,
        "category": CLASS_CATEGORIES.get(cls_name, "Obstacle"),
        "zone": zone,
        "proximity": proximity,
        "risk": risk,
        "area_ratio": round(area_ratio, 4),
    }


def build_voice_alert(enriched: list[dict]) -> str:
    """Generate a natural, concise spoken alert prioritizing close hazards."""
    if not enriched:
        return "Path looks clear."

    risk_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    ordered = sorted(
        enriched,
        key=lambda p: (risk_order.get(p["risk"], 3), -p.get("confidence", 0)),
    )

    top = ordered[:2]
    phrases = []
    for item in top:
        label = item["class"]
        zone = item["zone"].lower()
        prox = item["proximity"].lower()
        location = "ahead" if zone == "center" else f"on {zone}"
        phrases.append(f"{label} {prox} {location}")
    return ". ".join(phrases) + "."


def run_roboflow_inference(image_b64: str, confidence: float = 0.40) -> dict:
    """Send base64-encoded image over keep-alive session and enrich predictions."""
    api_key = os.environ.get("ROBOFLOW_API_KEY", ROBOFLOW_API_KEY).strip()
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY is not configured. Set it in .env or host environment variables."
        )

    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    url = (
        f"https://serverless.roboflow.com/{ROBOFLOW_MODEL_ID}"
        f"?api_key={api_key}&confidence={int(confidence * 100)}"
    )
    t0 = time.perf_counter()
    resp = _HTTP_SESSION.post(
        url,
        data=image_b64,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=25,
    )
    resp.raise_for_status()
    round_trip_ms = round((time.perf_counter() - t0) * 1000, 1)
    raw = resp.json()

    img_info = raw.get("image", {})
    img_w = int(img_info.get("width", 640))
    img_h = int(img_info.get("height", 640))

    filtered = [
        p for p in raw.get("predictions", []) if p.get("confidence", 0) >= confidence
    ]
    enriched = [analyze_spatial_context(p, img_w, img_h) for p in filtered]

    return {
        "model_id": ROBOFLOW_MODEL_ID,
        "inference_time_ms": round(float(raw.get("time", 0)) * 1000, 2),
        "round_trip_ms": round_trip_ms,
        "image": {"width": img_w, "height": img_h},
        "predictions": enriched,
        "voice_alert": build_voice_alert(enriched),
    }


class VisionGuardHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static UI, /api/health, and /api/detect."""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            html_path = STATIC_DIR / "index.html"
            content = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if self.path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": ROBOFLOW_MODEL_ID,
                    "metrics": MODEL_METRICS,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/detect":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body)
            image_b64 = payload.get("image", "")
            confidence = float(payload.get("confidence", 0.40))
            if not image_b64:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing image data"})
                return
            result = run_roboflow_inference(image_b64, confidence=confidence)
            self._send_json(HTTPStatus.OK, result)
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else 502
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"error": f"Roboflow API error: {code}"},
            )
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": str(exc)},
            )

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), VisionGuardHandler)
    local_url = f"http://127.0.0.1:{PORT}"
    lan_url = f"http://{_get_lan_ip()}:{PORT}"
    print(f"Konoha Vision Desktop URL: {local_url}")
    print(f"Mobile / iOS Wi-Fi URL:  {lan_url}")
    print(f"Connected Roboflow Model: {ROBOFLOW_MODEL_ID}")
    print("Press Ctrl+C to stop.")
    is_cloud = any(os.environ.get(k) for k in ("RENDER", "RAILWAY_ENVIRONMENT", "SPACE_ID", "FLY_APP_NAME"))
    if not is_cloud:
        threading.Timer(1.0, lambda: webbrowser.open(local_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
