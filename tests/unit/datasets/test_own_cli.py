"""`ewat export-prometheus` → `ewat fit` → `ewat replay` against a stub Prometheus."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from ewat import cli
from ewat.io.prometheus import Export

BASE = {"cpu": 0.4, "mem": 2e8, "load": 50.0, "latency": 0.12, "latency50": 0.05, "error": 0.0}


class _Prom(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        q = parse_qs(urlparse(self.path).query)
        start, end, step = (float(q[k][0]) for k in ("start", "end", "step"))
        feature = q["query"][0]
        ts = np.arange(start, end + 1e-9, step)
        rng = np.random.default_rng(len(feature))
        result = []
        for i, svc in enumerate(["cart", "front", "pay"]):
            v = BASE[feature] * (1 + 0.2 * i) * (1 + 0.03 * rng.standard_normal(len(ts)))
            if feature == "latency" and svc == "pay":
                v = np.where(ts >= 100_000, v * 4, v)  # incident after t = 100000
            values = [[float(t), str(float(x))] for t, x in zip(ts, v)]
            result.append({"metric": {"service": svc}, "values": values})
        body = {"status": "success", "data": {"resultType": "matrix", "result": result}}
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture()
def prom():
    server = HTTPServer(("127.0.0.1", 0), _Prom)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_export_fit_replay(prom, tmp_path, capsys):
    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps({"label": "service", "queries": {f: f for f in BASE}}))

    def export(start, end, out):
        args = ["export-prometheus", "--url", prom, "--queries", str(queries)]
        args += ["--start", str(start), "--end", str(end), "--step", "30", "--out", str(out)]
        assert cli.main(args) == 0

    export(0, 30 * 239, tmp_path / "normal.npz")
    exp = Export.load(tmp_path / "normal.npz")
    assert exp.signal.shape == (240, 3, 8) and exp.services == ["cart", "front", "pay"]
    assert "no data for: diskio, socket" in capsys.readouterr().out

    model = tmp_path / "model.pt"
    fit = ["--model", str(model), "fit", "--normal", str(tmp_path / "normal.npz")]
    assert cli.main([*fit, "--iters", "150"]) == 0
    assert model.exists()

    export(100_000 - 30 * 40, 100_000 + 30 * 20, tmp_path / "recent.npz")
    capsys.readouterr()
    steps = tmp_path / "steps.json"
    replay = ["--model", str(model), "replay", str(tmp_path / "recent.npz"), "--out", str(steps)]
    assert cli.main(replay) == 0
    out = capsys.readouterr().out
    assert "ALERT at step" in out
    first = next(s for s in json.loads(steps.read_text()) if s["alert_type"])
    assert first["t"] >= 40
