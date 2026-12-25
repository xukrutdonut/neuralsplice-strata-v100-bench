#!/usr/bin/env python3
"""Mide tok/s autoritativos con usage (non-stream) para prosa, numeros y codigo en :18094."""
import json, time, urllib.request

BASE = "http://127.0.0.1:18094"
MODEL = "Qwen4-35B-A3B-Balanced"
P = {
    "prosa": "Explica en tres frases por qué el cielo es azul, sin tecnicismos.",
    "predecible": "Escribe los números del 1 al 80 separados por comas, sin texto adicional.",
    "codigo": "Escribe una función de Python llamada fibonacci(n) iterativa, con docstring y comentarios.",
}


def stats():
    return json.loads(urllib.request.urlopen(BASE + "/v1/splice/stats", timeout=10).read())


def complete(prompt, max_tokens=256):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    wall = time.perf_counter() - t0
    u = d.get("usage") or {}
    return wall, u, d.get("choices", [{}])[0].get("finish_reason")


for name, prompt in P.items():
    complete(prompt, 8)
    s0 = stats()
    wall, usage, fin = complete(prompt)
    s1 = stats()
    ct = usage.get("completion_tokens") or 0
    d_off = s1["spec"]["offered"] - s0["spec"]["offered"]
    d_acc = s1["spec"]["accepted"] - s0["spec"]["accepted"]
    print(json.dumps({"prompt": name, "completion_tokens": ct, "wall_s": round(wall, 2),
                      "tok_s": round(ct / wall, 1) if wall else None,
                      "finish": fin,
                      "spec_offered": d_off, "spec_accepted": d_acc,
                      "accept_rate": round(d_acc / d_off, 3) if d_off else None,
                      "door_decode_tok_s": s1.get("decode_tok_s")}))
