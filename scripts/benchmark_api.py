"""Measure warm sequential end-to-end HTTP inference latency on a local API."""
import argparse
import json
import platform
from time import perf_counter_ns
import httpx
import numpy as np

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000/predict/anomaly")
    p.add_argument("--payload", required=True, help="JSON file with a valid request body")
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    a = p.parse_args()
    if a.requests < 1 or a.warmup < 0:
        p.error("requests must be positive; warmup nonnegative")
    with open(a.payload) as f:
        payload = json.load(f)
    samples = []
    with httpx.Client(timeout=60) as client:
        for i in range(a.warmup+a.requests):
            start = perf_counter_ns()
            response = client.post(a.url, json=payload)
            response.raise_for_status()
            response.json()
            if i >= a.warmup:
                samples.append((perf_counter_ns()-start)/1e6)
    print(json.dumps({"url":a.url,"requests":a.requests,"warmup":a.warmup,
        "platform":platform.platform(),"p50_ms":float(np.percentile(samples,50)),
        "p95_ms":float(np.percentile(samples,95)),"p99_ms":float(np.percentile(samples,99)),
        "scope":"sequential HTTP, includes network and server; only successful runs"}, indent=2))

if __name__ == "__main__":
    main()
