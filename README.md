# neuralsplice-strata-v100-bench

Prueba de **decode gestionado de NeuralSplice con Strata** (pack Q4Lite `Qwen4-35B-A3B-Balanced`) en una
**Tesla V100 32 GB (sm_70)** frente a **NInfer** sirviendo el mismo modelo en formato `.ninfer`.

## Entorno

| | |
|---|---|
| Host | Khazad-dum (Intel Core Ultra 9 285H, 96 GiB RAM), Linux 7.3 |
| GPU | NVIDIA Tesla V100-PCIE-32GB (Volta, sm_70), CUDA 12.8 |
| NeuralSplice | 1.1.0 (checkout `joshuaswarren/neuralsplice`), imagen Docker `neuralsplice:cuda` (nvidia/cuda:12.8.1-devel-ubuntu24.04, `splice install strata --cuda-arch 70`) |
| Strata | commit fijado por NeuralSplice `5a08db6123e230a898198923ce5bdb55b9fc3b84` (engine 0.1.74, v0.2.29), Q4Lite CUDA sm_70 |
| Pack | `Qwen4-35B-A3B-Balanced.strata` 22,6 GB + `Qwen4-35B-A3B-PLE-Q4.gguf` 11,5 GB (PLE en RAM, 10,73 GiB) + `tokenizer/`; `MTP.strata` 0,38 GB (draft) |
| NInfer | ninfer-all 2026-12-21.1, modelo `qwen4-35b-a3b` (`.ninfer`, 24,8 GB), :8090 |
| NeuralSplice+Strata | :18094 (door gestionado, `--n-ctx 8192`), tokenizer en :18095 |

## Comandos

```bash
# imagen CUDA (sm_70) con choke estrato:
docker build -t neuralsplice:cuda -f Dockerfile.cuda \
  --build-context strata=neuralsplice-strata neuralsplice-repo

# arranque del decode gestionado (pack Balanced + tokenizer; PLE/MTP se detectan solos)
docker run -d --name neuralsplice-strata --gpus all --network host \
  -e LS_STRATA_TOKENIZER=/models/tokenizer/tokenizer.json \
  -v /mnt/data/modelos/strata/qwen4-balanced:/models:ro \
  neuralsplice:cuda up /models/Qwen4-35B-A3B-Balanced.strata --n-ctx 8192 --port 18094

# medir (script incluido)
python3 bench_compare.py http://127.0.0.1:18094 Qwen4-35B-A3B-Balanced http://127.0.0.1:18094
python3 bench_compare.py http://127.0.0.1:8090 qwen4-35b-a3b
python3 bench_ninfer_prefill.py      # timings nativos de ninfer para los prompts largos
```

## Resultados (V100 32 GB, mismo día)

Decode: prompt "Explica en tres frases por qué el cielo es azul, sin tecnicismos.",
`max_tokens=256`, `temperature=0`, streaming, 1 warmup + 1 medida.

Prefill: prompt largo repetido (texto ~670 y ~1990 tokens) + pregunta, `max_tokens=8`;
Strata: `prompt_tokens` de `/v1/splice/stats` ÷ TTFT; ninfer: `timings.prompt_per_second` nativos.

| Métrica | NInfer (`:8090`) | NeuralSplice + Strata (`:18094`) |
|---|---:|---:|
| Prefill 670 tok | **1998 tok/s** (335 ms) | 646 tok/s (1071 ms) |
| Prefill 1990 tok | **1942 tok/s** (1025 ms) | 688 tok/s (2924 ms) |
| Decode (prosa, 256 tok) | 57,3 tok/s | **84,4 tok/s** |
| TTFT (decode) | 25 ms | 2 ms |
| VRAM | 32,2 GiB (con modelo cargado) | 25,3 GiB |
| Modo | engine nativo (NInfer) | managed-decode, `acceleration=true` |

- NInfer con texto predecible (p.ej. enumerar) llega a ~112 tok/s porque su MTP acepta borradores;
  en prosa cae a ~30-57 tok/s.
- Strata sin draft da 84 tok/s estable en esta prueba.
- El factory trial de NeuralSplice elige el arm gestionado; aquí se midió el door directamente.

## Límites encontrados (importantes)

1. **Sin especulación en Volta**: `Qwen4-35B-A3B-MTP.strata` (drafter DFlash2) falla en el worker
   con `q4_dflash2: requires NVIDIA sm_75 or newer ... device is sm_70`, así que
   `spec_decode_active` sí pero `spec.offered=0` / `drafted=0`. La aceleración real de NeuralSplice
   (draft+verify) requiere Turing (sm_75) o superior.
2. **PLE sin lock**: `RLIMIT_MEMLOCK=0` → el worker avisa de que la tabla PLE (10,7 GiB) no queda
   fijada en RAM (hasta ~6 % más lento en decode; en systemd `LimitMEMLOCK=infinity` o
   `ulimit -l unlimited`).
3. **Prefill ~3× más lento que NInfer** con este pack (cublas prefill de NInfer es 1,9-2,0k tok/s;
   Strata Q4Lite 646-688 tok/s). Para contextos largos NInfer gana claramente.
4. `splice up` sin `--draft-model` arranca managed-decode sin spec; **Strata no rellena `auto`**
   (door route por id de modelo exacto: aquí `Qwen4-35B-A3B-Balanced`).

## Conclusión

Con V100 (sm_70) NeuralSplice+Strata **funciona** como decode gestionado (más rápido en decode
de prosa: 84 vs 57 tok/s) pero **no puede activar la especulación** (drafter DFlash2 exige sm_75)
y su **prefill es ~2,9× más lento** que NInfer. Veredicto: mantener NInfer como motor de
producción de `qwen4-35b-a3b`; NeuralSplice queda como compositor/enrutador (y candidato real
de aceleración en GPU Turing o superior con el draft MTP).

## Ficheros

- `scripts/bench_compare.py` — decode + prefill contra cualquier endpoint OpenAI-compatible
- `scripts/bench_strata.py` — chat streaming + stats del door gestionado
- `scripts/bench_ninfer_prefill.py` — timings nativos de prefill de ninfer
- `results/` — salidas JSON de cada medición

## Licencias

- NeuralSplice (Apache-2.0), Strata (MIT), Qwen4-35B-A3B (Apache-2.0), NInfer (sus términos).
- Este repositorio contiene solo scripts y resultados de medición, sin pesos de modelo.
