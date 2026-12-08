# ESTADO ACTUAL DE A.R.I.A (canónica)

Actualizado: 2026-11-08 (Sesión 6)
Ver histórico detallado en `SESION_2026-11-08.md` y sesiones anteriores.

## Resumen ejecutivo
ARIA funciona **al 100% en el PC** (284/285 tests + 1 pendiente PyQt6; 285/285
con deps completas) y en el ESP32. El entrenador del GPT local quedó **por
lotes vectorizado ~10.3x** (B=32) con equivalencia bit-exacta demostrada
(B=1) y batch-mean (B>1). Los scripts `data/neural/*.py` se perdieron con
el checkout (gitignored): se **recrearon versionados en `scripts/`**
(`harvest_wikipedia.py`, `train_wide.py`, `probe_wide.py`) + flag
`word_aware` en `tokenizer_bpe.py`. El WIDE (`vocab 4096, embed 192,
heads 8, layers 6 = 4.28M params`) quedó **lanzado en segundo plano**
(2026-11-08): cosecha 3342 textos + tokenizer word-aware + ventanas +
entrenamiento por chunks reanudables (~61 min/pasada, meta romper meseta
5.58). **Hallazgo histórico**: a lr constante bajo el modelo quedaba en un
atractor (~7.69); con **lr inicial 1e-2 + reset de step por pasada** la loss
bajó hasta **~6.88 (acc 5.9%)** en 11 pasadas (OLD) y **~5.59 (acc 38.8%)**
con BPE word-aware. La generación aún no monta palabras (temp baja = solo
espacios) → **NO promocionar todavía**; toca dar más pasadas (meta loss < 6.3).

## Qué funciona
- **PC completo**: cerebro neural GPT local (377,472 params, desplegado) + voz
  + tools + memoria + GUI web. Sin API keys para el cerebro local.
- **ESP32**: nodo de IA local TensorFlow Lite Micro (inferencia offline).
- **Aprendizaje del internet**: `learn_from_web.py` (filtra extractos cortos y
  duplicados sintéticos) + `retrain_full.py` fusiona el corpus al reentrenar.
- **Clasificador de intenciones**: fiable (reglas + red, confianza ≥0.9).
- **Guardián de respuestas**: detecta bucles degenerados de bigramas → ARIA
  usa el fallback elegante en vez de hablar basura.

## Datos / modelos actuales
- Modelo GPT desplegado: vocab 2048, embed 64, 4 heads, 2 layers, seq 256 =
  377,472 params. Reentrenado con corpus limpio.
- Modelo experimental `scaled_model_v3`: vocab 2048, embed 128, 8 heads, 4
  layers, seq 256 = 1,345,792 params (reentrenado sobre corpus histórico
  3342 textos / 3.11 MB; datos perdidos con el checkout, se están
  recolectando en 2026-11-08).
- Modelo WIDE en entrenamiento (2026-11-08): vocab 4096, embed 192,
  heads 8, layers 6, seq 256 = **4,281,216 params** sobre corpus Wikipedia
  es recolectado + base en código, vía `scripts/train_wide.py`
  (~61 min/pasada medida; salida `data/neural/scaled_v3_bpe4096_WIDE/`).
- Corpus aprendido (histórico limpio): `data/neural/corpus.json` = **59
  conversaciones + 20 textos**. Corpus masivo histórico: 3342 textos /
  3.11 MB (se está recolectando de nuevo vía `scripts/harvest_wikipedia.py`).
- Base en código: 118 conv + 48 textos (train_neural) + 71 conv/27 textos
  (talk_to_aria). Total reentrenado ≈ 210 conv + 71 textos.

## CUADRO DE MANDO — pendientes priorizados
1. **[ALTA] Experimento bias unigrama (en curso)**: diagnóstico 2026-12-08: el
   WIDE (loss 5.745) está POR ENCIMA del unigrama del corpus (5.078); el
   espacio (35% de tokens) se aprende bien pero el resto queda casi uniforme.
   Modelo nuevo con `--init-bias unigram` en `data/neural/exp_bias_uni`
   (5 chunks, log `data/neural/exp_bias.log`). Comparar contra la curva vieja
   (chunk 5 = 6.0685) y contra la loss unigrama (~5.08). Si mejora, relanzar
   el WIDE real desde cero con bias unigrama y `--max-min` por tiempo activo.
2. **[ALTA] Decidir promoción**: validar generación del escalado (sin `<unk>` ni
   bucles) y decidir si se despliega; si no mejora, GPT local queda experimental.
3. **[MEDIA→HECHA] Revisar tokenizer BPE**: word-aware recreado como flag
   `word_aware` en `tokenizer_bpe.py` (python verifica: clásico crea
   `"a "`, `"la "`; word-aware solo `" "`/`"\n"`). Ya no es el cuello de
   botella: el limitante es entrenamiento/capacidad.
4. **[BAJA] Limpiar experimentos**: `data/scaled_model*` no desplegados.
5. **[MEDIA] Medir antes de tocar `trainer.py`**: contrato por lotes
   (`trainer_batch` equivalencia per-seq vs batched, **incluido el bias**
   desde 2026-12-08) y `pytest` (284 passed + 1 PyQt6 pendiente).

## Notas de manejo
- `data/*` está gitignored (solo `data/.gitkeep` se versiona). Modelos, corpus
  (`corpus_masivo.json`, `scaled_v3_bpe4096_WIDE/`) y logs son datos locales.
  Los scripts de entrenamiento viven versionados en `scripts/` (antes en
  `data/neural/`, perdidos con el checkout — no repetir).
- Los archivos `brain.py`, `train_neural.py`, `talk_to_aria.py` traían cambios
  SIN commitear del usuario: NO tocarlos sin preguntar. (No se tocaron en
  2026-11-08; solo `tokenizer_bpe.py` flag `word_aware` + 3 scripts nuevos.)
- Carpeta canónica hoy: `/home/samuel/A.R.I.A-Adaptative-Response-Information-Assistant-/`
  (ya no existen `A.R.I.A-main` / `A.R.I-A-main` de sesiones anteriores).
- Interfaz de chat local: `python scripts/talk_to_aria.py`.
- WIDE en curso: `tail -f data/neural/wide_pipeline.log`; sondas con
  `python scripts/probe_wide.py --out data/neural/scaled_v3_bpe4096_WIDE`.
- Monitor ESP32: `pio device monitor -b 115200` (requiere terminal propia).