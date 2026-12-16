"""Smoke-test Signal Lab on loopback with only Python's standard library."""
import json
import math
import sys
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
base = f"http://127.0.0.1:{port}"
opener = build_opener(ProxyHandler({}))


def request(path, history=None):
    body = None if history is None else json.dumps({"snr_db": history}).encode()
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=15) as response:
        return response.read()


def forecast(history):
    prediction = json.loads(request("/predict", history))
    assert prediction["horizon_ms"] == .5 and prediction["model"] == "phase9-lstm"
    assert math.isfinite(prediction["predicted_snr_db"])
    return prediction["predicted_snr_db"]


assert json.loads(request("/health"))["status"] == "ready"
assert b"Signal forecast" in request("/")
assert b"/predict" in request("/assets/app.js")
assert b".chart" in request("/assets/style.css")
reference = forecast([10.62, 2.01, 10.86, 15.25, 16.69, 16.30, 14.76, 13.67])
assert abs(reference-14.611) < .002
try:
    request("/predict", [10, 12])
except HTTPError as exc:
    assert exc.code == 422
else:
    raise AssertionError("Invalid request was accepted")
examples = json.loads(request("/assets/examples.json"))
assert set(examples) == {"5","15","22.5","30","40"}
for rows in examples.values():
    assert len(rows) == 12
    for row in rows:
        assert len(row) == 9
        forecast(row[:8])
print(f"PASS on port {port}. Web assets, health, HTTP 422, 60 traces and reference {reference:.3f} dB.")
