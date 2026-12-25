#!/usr/bin/env python3
"""Prefill + decode bench comparativo para un endpoint OpenAI-compatible.

Uso: bench_compare.py <url_base> <modelo> [<url_stats>]
Mide:
  - decode: prompt corto, 256 tokens, streaming -> tok/s de decode (sin TTFT) y total
  - prefill: prompt largo ~3300 tokens, max_tokens=8, streaming -> tokens_prompt / TTFT
y para /v1/completions de llama.cpp/ninfer también lee timings si existen.
"""
import json, statistics, sys, time, urllib.request

BASE, MODEL = sys.argv[1].rstrip("/"), sys.argv[2]
STATS = sys.argv[3].rstrip("/") if len(sys.argv) > 3 else None

PARA = ("El cielo parece azul porque la luz del sol se dispersa en la atmósfera: las moléculas "
        "del aire desvían más las longitudes de onda cortas (azul y violeta) que las largas (rojo), "
        "y esa luz dispersa llega a nuestros ojos desde todas las direcciones del cielo. ")
PROMPT_CORTO = "Explica en tres frases por qué el cielo es azul, sin tecnicismos."
PROMPT_LARGO = (PARA * 30) + "\n\nResume el texto anterior en una sola frase."


def stats_prompt_tokens():
    if not STATS:
        return 0
    try:
        d = json.loads(urllib.request.urlopen(STATS + "/v1/splice/stats", timeout=10).read())
        return int(d.get("prompt_tokens") or 0)
    except Exception:
        return 0


def stream_chat(prompt, max_tokens):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; n = 0
    text = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            d = json.loads(p)
            if d.get("usage"):
                usage = d["usage"]
            delta = (d.get("choices") or [{}])[0].get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n += 1
                if len(text) < 40:
                    text.append(piece)
    total = time.perf_counter() - t0
    return {"ttft_s": ttft, "total_s": total, "chunks": n, "usage": usage, "text": "".join(text)}


def completion(prompt, max_tokens):
    body = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return {"wall_s": time.perf_counter() - t0, "usage": d.get("usage"), "timings": d.get("timings"),
            "text": (d.get("choices", [{}])[0].get("text") or "")[:120]}


out = {"base": BASE, "model": MODEL}

# --- decode: 2 runs (1 warm + 1 medida) de 256 tokens
dec = []
for i in range(2):
    r = stream_chat(PROMPT_CORTO, 256)
    if i:
        tok_s_decode = r["chunks"] / max(r["total_s"] - (r["ttft_s"] or 0), 1e-6)
        dec.append({"ttft_s": round(r["ttft_s"], 3), "total_s": round(r["total_s"], 2),
                    "chunks": r["chunks"], "decode_tok_s": round(tok_s_decode, 1),
                    "end_to_end_tok_s": round(r["chunks"] / r["total_s"], 1)})
out["decode"] = dec[-1]

# --- prefill: 2 longitudes, 1 run cada una (con warmup corto antes)
stream_chat("warmup", 4)
prefills = []
for mult in (10, 30):
    prompt = (PARA * mult) + "\n\nResume el texto anterior en una sola frase."
    before = stats_prompt_tokens()
    r = stream_chat(prompt, 8)
    after = stats_prompt_tokens()
    pt = (after - before) if STATS and after > before else None
    # fallback: estimar tokens (~1.05 tokens/palabra española + plantilla)
    if not pt:
        pt = int(len(prompt.split()) * 1.05) + 30
    prefill_s = r["ttft_s"] or r["total_s"]
    prefills.append({"mult": mult, "prompt_tokens": pt,
                     "ttft_s": round(r["ttft_s"] or 0, 3),
                     "prefill_tok_s": round(pt / prefill_s, 1) if prefill_s else None})
out["prefill"] = prefills

# --- timings nativos si el motor los da (/v1/completions non-stream)
try:
    c = completion(PROMPT_CORTO, 32)
    out["completions_timings"] = {k: c["timings"].get(k) for k in
                                  ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second")} if c["timings"] else None
except Exception as e:
    out["completions_timings"] = f"error: {type(e).__name__}: {e}"

print(json.dumps(out, ensure_ascii=False, indent=2))
