#!/usr/bin/env python3
"""Prefill exacto de ninfer (timings nativos) para los mismos prompts largos del bench."""
import json, urllib.request

PARA = ("El cielo parece azul porque la luz del sol se dispersa en la atmósfera: las moléculas "
        "del aire desvían más las longitudes de onda cortas (azul y violeta) que las largas (rojo), "
        "y esa luz dispersa llega a nuestros ojos desde todas las direcciones del cielo. ")

for mult in (10, 30):
    prompt = (PARA * mult) + "\n\nResume el texto anterior en una sola frase."
    body = json.dumps({"model": "qwen4-35b-a3b", "prompt": prompt, "max_tokens": 1,
                       "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8090/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    tm = d.get("timings") or {}
    print(json.dumps({"mult": mult, "prompt_n": tm.get("prompt_n"), "prompt_per_second": tm.get("prompt_per_second"),
                      "prompt_ms": tm.get("prompt_ms")}))
