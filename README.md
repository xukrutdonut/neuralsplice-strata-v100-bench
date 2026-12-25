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

## Ronda 2: backport de PR #9752 → DFlash2 en V100 (sm_70) y prefill con cublasLt (25-dic)

Encontrado en GitHub: **Niko1221/Strata PR #9752** (`[Engine] Fix q4lite S2_K Tensor Core
MoE dispatch and Volta sm_70 WMMA/L2/DFlash2 paths`, mergeado 22-dic). El gate
`q4_dflash2: requires NVIDIA sm_75` era conservador: *"All kernels in `q4_dflash2_bw.cu`
compile and execute cleanly on sm_70 (`__dp4a` is sm_61+)"*. El checkout fijado `5a08db6`
(13-dic) es anterior al merge; aplicado el diff de #9752 sobre él (dos hunks chocaban con
`strata-q4-sm86-win-exact.patch`; resueltos a mano), el gate de `Q4Dflash2::load` y `df2_on`
relajado a `sm_70+`, y el pack DF2P generado con `terminal/tools/dflash2_pack.py` desde
`RadixArk/Qwen4-35B-A3B-Dflash2` (`qwen4-dflash2.q4_0-selq4.pack`, 81 tensores, 222,7 MB).
El diff completo aplicado está en `results/strata-sm70-backport.diff`.

Arranque verificado: `splice up … --draft-spec draft-dflash2 --draft-model
/models/qwen4-dflash2.q4_0-selq4.pack` → `managed-decode`, `spec_decode_active=true`,
`splice /stats` con `spec.offered>0` y `accepted` (p. ej. 650 ofrecidos, 230 aceptados en
prosa = 35,4 %).

Decode (mismos 3 prompts, `max_tokens=256`, non-stream, tok/s = completion_tokens/wall):

| Prompt | NInfer `:8090` (MTP) | Strata+DFlash2 `:18094` (sm_70) | Aceptación DFlash2 |
|---|---:|---:|---:|
| prosa | **98,4 tok/s** | 80,4 tok/s | 32,5 % |
| predecible (números 1-80) | **207,7 tok/s** | 165,8 tok/s | 84,6 % |
| código (fibonacci) | **156,6 tok/s** | 78,9 tok/s | 14,3 % |

Prefill con los opt-in de Volta de #9752 (`STRATA_BW_Q4_CUBLASLT=1 STRATA_Q4_TC_MODE=4
STRATA_Q4_MOE_TC_MODE=4`): 796 tok/s (692 tok) y 849 tok/s (2012 tok), frente a 646 y 688
sin ellos — pero NInfer sigue ~2,3× por encima (1998 / 1942 tok/s).

**Conclusión ronda 2**: el especulador DFlash2 **sí se puede usar con Strata en V100** con
el backport de #9752 (hasta 84,6 % de aceptación y 166 tok/s en texto predecible), pero en
esta máquina NInfer sigue ganando en los tres perfiles de prompt y en prefill, así que se
mantiene NInfer en producción; la vía V100 + Strata queda documentada y reproducible.

## Límites encontrados (importantes)

1. ~~**Sin especulación en Volta**~~: con el pin `5a08db6` original `Qwen4-35B-A3B-MTP.strata`
   (drafter) falla con `q4_dflash2: requires NVIDIA sm_75 or newer ... device is sm_70`. Es
   una puerta conservadora: el backport de PR #9752 la levanta y DFlash2 corre en sm_70
   (ver Ronda 2; el `MTP.strata` del repo de Strata es un pack `STRATA` con cabeza MTP, no un
   DF2P; para q4lite se necesita el `.pack` DF2P generado con `dflash2_pack.py`). La
   aceleración real de NeuralSplice (draft+verify) requiere Turing (sm_75) o superior según
   la documentación, pero en V100 funciona con el parche y da hasta 166 tok/s en texto
   predecible.
2. **PLE sin lock**: `RLIMIT_MEMLOCK=0` → el worker avisa de que la tabla PLE (10,7 GiB) no queda
   fijada en RAM (hasta ~6 % más lento en decode; en systemd `LimitMEMLOCK=infinity` o
   `ulimit -l unlimited`).
3. **Prefill ~3× más lento que NInfer** con este pack (cublas prefill de NInfer es 1,9-2,0k tok/s;
   Strata Q4Lite 646-688 tok/s). Para contextos largos NInfer gana claramente.
4. `splice up` sin `--draft-model` arranca managed-decode sin spec; **Strata no rellena `auto`**
   (door route por id de modelo exacto: aquí `Qwen4-35B-A3B-Balanced`).

## Conclusión

Con V100 (sm_70) NeuralSplice+Strata **funciona** como decode gestionado (más rápido en decode
de prosa: 84 vs 57 tok/s con la config de la ronda 1) y, con el backport de PR #9752, el
**especulador DFlash2 también corre en sm_70** (aceptación 35 % prosa / 85 % predecible; 166
tok/s en predecible). Aun así NInfer (MTP propio + prefill cublas) sigue siendo mejor en los
tres prompts y ~2,3× más rápido en prefill, así que se mantiene NInfer como motor de
producción de `qwen4-35b-a3b`; NeuralSplice queda como compositor/enrutador y la vía
V100+Strata+DFlash2 documentada y reproducible en este repo.

## Ficheros

- `scripts/bench_compare.py` — decode + prefill contra cualquier endpoint OpenAI-compatible
- `scripts/bench_strata.py` — chat streaming + stats del door gestionado
- `scripts/bench_ninfer_prefill.py` — timings nativos de prefill de ninfer
- `results/` — salidas JSON de cada medición

## Licencias

- NeuralSplice (Apache-2.0), Strata (MIT), Qwen4-35B-A3B (Apache-2.0), NInfer (sus términos).
- Este repositorio contiene solo scripts y resultados de medición, sin pesos de modelo.
