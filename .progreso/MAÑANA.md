# MAÑANA — arranque rápido (Sesión 7)

Léeme primero y arranca sin perder tiempo. (Detalles en `SESION_2026-11-08.md`)

## Estado (2026-11-08)
- Pipeline WIDE **recreado versionado en `scripts/`** (los `data/neural/*.py`
  se perdieron): `harvest_wikipedia.py` + `train_wide.py` (tokenizer
  word-aware + ventanas + chunks reanudables) + `probe_wide.py`.
  Flag `word_aware` en `tokenizer_bpe.py` (verificado: sin piezas `"a "`).
- pytest **284 passed** (+1 PyQt6 pendiente). Humo tiny OK; benchmark WIDE
  **4.28M params, ~61 min/pasada** (B=32, 7108 ventanas estimadas).
- **WIDE lanzado en segundo plano** (10h): cosecha 3342 → tokenizer 4096
  word-aware (600 textos) → ventanas → entrenamiento 4096/192/8/6,
  lr 3e-3 constante, chunk 400/batch 32. Log `data/neural/wide_pipeline.log`.

## La misión de hoy
1. Vigilar `wide_pipeline.log` hasta que pase de cosecha a entrenamiento.
2. Cada 2-3 pasadas: `python scripts/probe_wide.py --out data/neural/scaled_v3_bpe4096_WIDE`
   (¿top-1 sigue siendo espacio? ¿palabras con p>0.01?).
3. Meta: romper meseta 5.58 (histórica). NO promocionar hasta generación
   sin `<unk>`/bucles.
4. Reanudar si se cortó: mismo comando de entrenamiento (lee `state.json`
   solo) o el pipeline completo de abajo.

## Comandos útiles
```bash
source .venv/bin/activate
tail -f data/neural/wide_pipeline.log
cat data/neural/scaled_v3_bpe4096_WIDE/state.json
python scripts/probe_wide.py --out data/neural/scaled_v3_bpe4096_WIDE
pytest  # 284 passed + 1 PyQt6

# Reanudar entrenamiento (si se cortó):
python scripts/train_wide.py --corpus data/neural/corpus_masivo.json \
    --out data/neural/scaled_v3_bpe4096_WIDE --vocab 4096 --embed 192 \
    --heads 8 --layers 6 --lr 3e-3 --lr-decay 1.0 --max-min 600 \
    --chunk 400 --batch 32 --bpe-sample 600 --stride 256
```

## Ojo (¡importante!)
- Carpeta única: `/home/samuel/A.R.I.A-Adaptative-Response-Information-Assistant-/`
  (con git + .venv). Ya no existen las rutas `A.R.I.A-main` / `A.R.I-A-main`.
- NO tocar `brain.py`, `train_neural.py`, `talk_to_aria.py` sin preguntar.
- `data/*` gitignored (corpus/modelos/logs locales); `scripts/*.py` y
  `.progreso/` sí se versionan (commitear al terminar).
- Guardar progreso al final: `SESION_YYYY-MM-DD.md` + `ESTADO.md`.
