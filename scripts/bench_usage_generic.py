#!/usr/bin/env python3
"""Igual que bench_usage.py pero para cualquier endpoint OpenAI (p.ej. ninfer :8090)."""
import json, sys, time, urllib.request

BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
P = {
    "prosa": "Explica en tres frases por qué el cielo es azul, sin tecnicismos.",
    "predecible": "Escribe los números del 1 al 80 separados por comas, sin texto adicional.",
    "codigo": "Escribe una función de Python llamada fibonacci(n) iterativa, con docstring y comentarios.",
}


def complete(prompt, max_tokens=256):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    wall = time.perf_counter() - t0
    u = d.get("usage") or {}
    tm = d.get("timings") or {}
    return wall, u, tm, d.get("choices", [{}])[0].get("finish_reason")


for name, prompt in P.items():
    complete(prompt, 8)
    wall, usage, tm, fin = complete(prompt)
    ct = usage.get("completion_tokens") or 0
    print(json.dumps({"prompt": name, "completion_tokens": ct, "wall_s": round(wall, 2),
                      "tok_s": round(ct / wall, 1) if wall else None, "finish": fin,
                      "timings_decode_tps": tm.get("predicted_per_second"),
                      "timings_prefill_tps": tm.get("prompt_per_second")}))
