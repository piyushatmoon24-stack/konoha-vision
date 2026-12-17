"""End-to-end test for VisionGuard AI spatial analysis and Roboflow inference."""

from __future__ import annotations

import base64
import urllib.request

from app import analyze_spatial_context, build_voice_alert, run_roboflow_inference


def test_spatial_logic() -> None:
    pred = {"x": 320, "y": 320, "width": 400, "height": 300, "confidence": 0.92, "class": "stairs"}
    enriched = analyze_spatial_context(pred, 640, 640)
    assert enriched["zone"] == "Center"
    assert enriched["proximity"] == "Close"
    assert enriched["risk"] == "HIGH"
    alert = build_voice_alert([enriched])
    assert "stairs" in alert.lower()


def test_live_roboflow_inference() -> None:
    sample_url = "https://source.roboflow.com/9M8MC7Ob2lf5dotp8aQA7aV9eIk2/00oFmAvlCHzaWs7nOzy9/original.jpg"
    img_bytes = urllib.request.urlopen(sample_url, timeout=15).read()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    result = run_roboflow_inference(b64, confidence=0.40)
    assert result["predictions"], "Expected at least one prediction on sample image"
    print("Live inference passed:", result["predictions"][0]["class"], "in", result["inference_time_ms"], "ms")
    print("Voice alert:", result["voice_alert"])


if __name__ == "__main__":
    test_spatial_logic()
    test_live_roboflow_inference()
    print("ALL TESTS PASSED")
