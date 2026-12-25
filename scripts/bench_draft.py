#!/usr/bin/env python3
"""Decode + aceptación del speculator para dos prompts (prosa y predecible) en el door gestionado."""
import json, time, urllib.request

BASE = "http://127.0.0.1:18094"
MODEL = "Qwen4-35B-A3B-Balanced"
PROMPTS = {
    "prosa": "Explica en tres frases por qué el cielo es azul, sin tecnicismos.",
    "predecible": "Escribe los números del 1 al 80 separados por comas, sin texto adicional.",
    "codigo": "Escribe una función de Python llamada fibonacci(n) iterativa, con docstring y comentarios.",
}


def stats():
    return json.loads(urllib.request.urlopen(BASE + "/v1/splice/stats", timeout=10).read())


def stream(prompt, max_tokens=256):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; n = 0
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
            if (delta.get("content") or "") + (delta.get("reasoning_content") or ""):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n += 1
    total = time.perf_counter() - t0
    return {"ttft_s": ttft, "total_s": total, "tokens": n,
            "decode_tok_s": round(n / max(total - (ttft or 0), 1e-6), 1)}


out = {}
for name, prompt in PROMPTS.items():
    stream(prompt, 8)  # warmup
    s0 = stats()
    r = stream(prompt)
    s1 = stats()
    d_off = (s1["spec"]["offered"] - s0["spec"]["offered"])
    d_acc = (s1["spec"]["accepted"] - s0["spec"]["accepted"])
    out[name] = {**r,
                 "spec_offered": d_off, "spec_accepted": d_acc,
                 "accept_rate": round(d_acc / d_off, 3) if d_off else None,
                 "door_decode_tok_s": s1.get("decode_tok_s")}
    print(name, json.dumps(out[name]))

json.dump(out, open("/home/arkantu/workspace/neuralsplice-docker/strata-draft-profiles.json", "w"), indent=2)
