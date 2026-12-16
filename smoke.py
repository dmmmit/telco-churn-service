"""Проверка работающего сервиса по пяти сохранённым запросам."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def exchange(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--version", default="1.1.0", choices=["1.0.0", "1.1.0"])
    args = parser.parse_args()
    base = args.url.rstrip("/")
    expected = json.loads((Path(__file__).parent / "artifacts" / args.version / "etalon.json").read_text())
    assert exchange(base + "/health") == (200, {"status": "ok", "model_version": args.version})
    status, meta = exchange(base + "/model-info")
    assert status == 200 and meta["model_version"] == args.version
    responses = []
    for case in expected:
        code, actual = exchange(base + "/predict", case["request"])
        assert code == 200 and actual["model_version"] == args.version
        assert actual["prediction"] == case["prediction"]
        assert abs(actual["probability"] - case["probability"]) <= 1e-10
        responses.append(actual)
    assert exchange(base + "/predict", {"tenure": -1})[0] == 422
    print(json.dumps({"model_version": args.version, "checked": len(expected), "responses": responses}))


if __name__ == "__main__":
    main()
