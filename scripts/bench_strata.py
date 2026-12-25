#!/usr/bin/env python3
"""Bench del door gestionado de NeuralSplice con Strata (Qwen4-35B-A3B-Balanced) en :18094."""
import json, statistics, time, urllib.request

BASE = "http://127.0.0.1:18094"
MODEL = "Qwen4-35B-A3B-Balanced"
PROMPT = "Explica en tres frases por qué el cielo es azul, sin tecnicismos."

def chat(max_tokens=128, stream=True):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": stream}).encode()
    t0 = time.perf_counter()
    ttft = None; pieces = []; reasoning = []
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            d = json.loads(p)
            delta = (d.get("choices") or [{}])[0].get("delta") or {}
            c = delta.get("content") or ""; rc = delta.get("reasoning_content") or ""
            if (c or rc) and ttft is None:
                ttft = time.perf_counter() - t0
            if c: pieces.append(c)
            if rc: reasoning.append(rc)
    total = time.perf_counter() - t0
    n = len(pieces) + len(reasoning)
    return {"ttft_s": ttft, "total_s": total, "tokens": n, "tok_s": n / total if total else 0,
            "content_tokens": len(pieces), "reasoning_tokens": len(reasoning),
            "content": "".join(pieces)[:200], "reasoning": "".join(reasoning)[:100]}

runs = []
for i in range(3):
    r = chat()
    print(f"run {i}: ttft={r['ttft_s']:.3f}s total={r['total_s']:.2f}s tokens={r['tokens']} ({r['content_tokens']} content / {r['reasoning_tokens']} reasoning) tok/s={r['tok_s']:.1f}")
    runs.append(r)

stats = json.loads(urllib.request.urlopen(BASE + "/v1/splice/stats", timeout=10).read())
print(json.dumps({
    "mediana": {
        "tok_s": round(statistics.median([x["tok_s"] for x in runs]), 2),
        "ttft_s": round(statistics.median([x["ttft_s"] or 0 for x in runs]), 3),
        "total_s": round(statistics.median([x["total_s"] for x in runs]), 2),
        "tokens": runs[-1]["tokens"],
    },
    "stats": {k: stats.get(k) for k in ("mode", "engine", "spec_decode_active", "acceleration",
                                        "requests", "completion_tokens", "decode_tok_s", "spec")},
    "contenido": runs[-1]["content"],
    "razonamiento": runs[-1]["reasoning"],
}, ensure_ascii=False, indent=2))
