#!/usr/bin/env python3
"""Entrenador WIDE del GPT local de A.R.I.A (recreación versionada).

Reemplaza versionado de los scripts que vivían en data/neural/ (gitignored,
perdidos con el checkout): rebuild_bpe_v3.py + retrain_bpe.py + gen_v3.py.
Utiliza el motor existente (GPTModel + GPTTrainer + trainer_batch) con
batch vectorizado y checkpoint reanudable por chunks.

Flujo:
  1. Entrena tokenizer BPE word-aware (vocab N) sobre una muestra del corpus
     (--bpe-sample textos). Dice "word-aware": el espacio nunca se fusiona.
  2. Cachea ventanas tokenizadas (--windows): cada texto -> secuencias de
     --max-seq con --stride (0 = max-seq, sin solape).
  3. Entrena el GPT WIDE por chunks reanudables (--chunk secuencias por
     checkpoint, --batch tamaño de lote, --lr constante si --lr-decay 1.0).

Config WIDE según SESION_2026-09-12 (siguiente gran capacidad):
    --vocab 4096 --embed 192 --heads 8 --layers 6 --lr 3e-3 --lr-decay 1.0

Layout de salida (--out):
    --out/model.json        pesos del GPT (GPTModel.save)
    --out/tokenizer/bpe.json tokenizer (word_aware incluido)
    --out/state.json        {epoch, done, step, loss, acc, total, config}
    --out/windows.json      (solo si --windows-out no se pasó: copia)
    --out/train.log         (si se usa con >> desde consola)

Ejemplos:
    # humo rápido (puerta de enlace antes del WIDE real):
    python scripts/train_wide.py --corpus /tmp/corpus_test.json --out /tmp/wide_smoke \\
        --vocab 512 --embed 32 --heads 2 --layers 1 --max-min 3 --bpe-sample 50

    # WIDE real (ver MAÑANA.md):
    python scripts/train_wide.py --vocab 4096 --embed 192 --heads 8 --layers 6 \\
        --lr 3e-3 --lr-decay 1.0 --max-min 60 --chunk 400 --batch 32
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ai.neural.transformer.gpt_model import GPTModel
from app.ai.neural.transformer.tokenizer_bpe import BPETokenizer
from app.ai.neural.transformer.trainer import GPTTrainer


def load_corpus_texts(corpus_path: Path, include_convs: bool = True) -> list[str]:
    """Lee el corpus masivo (masivo o corpus.json) y devuelve textos planos."""
    texts: list[str] = []
    if not corpus_path.exists():
        print(f"[aviso] corpus no existe ({corpus_path}); se usará solo corpus de código", flush=True)
        corpus = {}
    else:
        raw = corpus_path.read_text(encoding="utf-8")
        corpus = json.loads(raw)
    if isinstance(corpus, list):
        texts.extend(str(t) for t in corpus if t)
    elif isinstance(corpus, dict):
        if "texts" in corpus:
            texts.extend(str(t) for t in corpus["texts"] if t)
        # corpus.json: textos de conocimiento + conversaciones como texto
        if "extra_texts" in corpus:
            texts.extend(str(t) for t in corpus["extra_texts"] if t)
        if include_convs and "conversations" in corpus:
            for p in corpus["conversations"]:
                u, a = p.get("user", ""), p.get("assistant", "")
                if u and a:
                    texts.append(f"<user>{u}<assistant>{a}<eos>")
        if include_convs and "texts" not in corpus and "extra_texts" not in corpus:
            # corpora {"conversations": [...]} puros
            pass
    if include_convs:
        # Corpus base en código (siempre, captura las conversaciones de
        # train_neural/talk_to_aria sin duplicar si ya vienen en el json).
        try:
            import importlib.util

            def load_mod(name: str, path: str):
                spec = importlib.util.spec_from_file_location(name, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

            tn = load_mod("tn", str(ROOT / "scripts" / "train_neural.py"))
            ta = load_mod("ta", str(ROOT / "scripts" / "talk_to_aria.py"))
            seen = set(texts)
            for c in list(tn.CONVERSATIONS) + list(ta.TRAINING_CONVERSATIONS):
                t = f"<user>{c['user']}<assistant>{c['assistant']}<eos>"
                if t not in seen:
                    seen.add(t)
                    texts.append(t)
            for t in list(tn.EXTRA_TEXTS) + list(ta.EXTRA_TEXTS):
                if t and t not in seen:
                    seen.add(t)
                    texts.append(t)
        except Exception as exc:  # noqa: BLE001
            print(f"[aviso] no se pudo cargar corpus de código: {exc}", flush=True)
    # Limpiar: sin vacíos ni duplicados exactos (preserva orden)
    out = []
    seen2 = set()
    for t in texts:
        if not t or not t.strip():
            continue
        if t in seen2:
            continue
        seen2.add(t)
        out.append(t)
    return out


def cache_windows(
    texts: list[str], tokenizer: BPETokenizer, max_seq: int, stride: int
) -> list[list[int]]:
    """Tokeniza textos a ventanas de max_seq con stride (0 => max_seq)."""
    stride = stride or max_seq
    windows: list[list[int]] = []
    for text in texts:
        if text.startswith("<user>"):
            ids = tokenizer.encode(text)
            if len(ids) < 3:
                continue
            if len(ids) > max_seq:
                ids = ids[:max_seq]
            windows.append(ids)
        else:
            ids = tokenizer.encode(f"<bos>{text}<eos>")
            for i in range(0, max(len(ids) - 1, 0), stride):
                chunk = ids[i : i + max_seq]
                if len(chunk) >= 4:
                    windows.append(chunk)
    return windows


def train_chunk(
    trainer: GPTTrainer,
    seqs: list[list[int]],
    batch_size: int,
) -> dict[str, float]:
    """Una época sobre un chunk; devuelve loss/acc medios del chunk."""
    if not seqs:
        return {"loss": 0.0, "acc": 0.0}
    # Misma agrupación que GPTTrainer._train_sequences: ordenar por longitud,
    # trocear en lotes, mezclar lotes. El trainer aplica lr schedule + decay.
    seqs = sorted(seqs, key=len)
    batches = [seqs[i : i + max(batch_size, 1)] for i in range(0, len(seqs), max(batch_size, 1))]
    random.shuffle(batches)
    total_loss = 0.0
    total_correct = 0
    total_pos = 0
    for batch in batches:
        batch = [s for s in batch if len(s) >= 3]
        if not batch:
            continue
        batch.sort(key=len, reverse=True)
        if len(batch) > 1:
            loss, correct, total = trainer._train_batch(batch)
            total_loss += float(loss) * len(batch)
            total_correct += correct
            total_pos += total
        else:
            for seq in batch:
                input_ids = seq[:-1]
                target_ids = seq[1:]
                logits = trainer.model.forward(input_ids)
                loss, correct, total = trainer._loss_stats(logits, target_ids)
                total_loss += loss
                total_correct += correct
                total_pos += total
                trainer._backward_pass(input_ids, target_ids, logits, loss)
                trainer._step += 1
    avg_loss = total_loss / len(seqs) if seqs else 0.0
    acc = total_correct / total_pos if total_pos else 0.0
    return {"loss": avg_loss, "acc": acc}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=ROOT / "data" / "neural" / "corpus_masivo.json")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "neural" / "scaled_v3_bpe4096_WIDE")
    p.add_argument("--windows-out", type=Path, default=None,
                   help="dónde cachear ventanas (default: <out>/windows.json)")
    p.add_argument("--tok-out", type=Path, default=None,
                   help="dónde guardar tokenizer (default: <out>/tokenizer)")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--embed", type=int, default=192)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--max-seq", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-decay", type=float, default=1.0)
    p.add_argument("--lr-decay-every", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--chunk", type=int, default=400)
    p.add_argument("--max-min", type=float, default=60,
                   help="presupuesto de ENTRENAMIENTO ACTIVO (suma de chunks), no wall-clock")
    p.add_argument("--init-bias", choices=["unigram", "zeros"], default="unigram",
                   help="bias del lm_head al crear modelo nuevo: log-frecuencias del "
                        "corpus (unigram) o ceros (uniforme)")
    p.add_argument("--stride", type=int, default=0, help="0 = sin solape (= max-seq)")
    p.add_argument("--bpe-sample", type=int, default=600)
    p.add_argument("--no-convs", action="store_true",
                   help="no mezclar conversaciones de código (solo corpus masivo)")
    p.add_argument("--rebuild-tok", action="store_true",
                   help="reentrenar tokenizer aunque ya exista")
    p.add_argument("--rebuild-windows", action="store_true",
                   help="recachear ventanas aunque ya existan")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    import numpy as np

    np.random.seed(args.seed)
    out_dir: Path = args.out
    tok_dir: Path = args.tok_out or (out_dir / "tokenizer")
    windows_path: Path = args.windows_out or (out_dir / "windows.json")
    state_path = out_dir / "state.json"
    model_path = out_dir / "model.json"

    print("=" * 60, flush=True)
    print(" A.R.I.A - Entrenador WIDE (tokenizer word-aware + GPT por chunks)", flush=True)
    print(f" out={out_dir} vocab={args.vocab} embed={args.embed} "
          f"heads={args.heads} layers={args.layers} seq={args.max_seq}", flush=True)
    print(f" lr={args.lr} decay={args.lr_decay} batch={args.batch} "
          f"chunk={args.chunk} max-min={args.max_min}", flush=True)
    print("=" * 60, flush=True)

    texts = load_corpus_texts(args.corpus, include_convs=not args.no_convs)
    total_chars = sum(len(t) for t in texts)
    print(f"Corpus: {len(texts)} textos / {total_chars/1024/1024:.2f} MB", flush=True)
    if not texts:
        print("Sin corpus: nada que entrenar. Ejecuta antes harvest_wikipedia.py", flush=True)
        sys.exit(1)

    # --- 1. Tokenizer word-aware ---
    need_tok = args.rebuild_tok or not (tok_dir / "bpe.json").exists()
    tokenizer = BPETokenizer(vocab_size=args.vocab, word_aware=True)
    if not need_tok:
        tokenizer.load(tok_dir)
        print(f"Tokenizer cargado: {tokenizer.vocab_len} tokens (word_aware={tokenizer.word_aware})", flush=True)
    else:
        sample = list(texts)
        random.shuffle(sample)
        sample = sample[: max(1, args.bpe_sample)]
        print(f"Entrenando tokenizer BPE word-aware (vocab {args.vocab}) "
              f"sobre muestra de {len(sample)} textos...", flush=True)
        t0 = time.time()
        tokenizer.train(sample, verbose=True)
        print(f"  Tokenizer listo en {time.time()-t0:.1f}s: {tokenizer.vocab_len} tokens "
              f"({len(tokenizer.merges)} merges)", flush=True)
        unk_check = 0
        for txt in sample[:50]:
            unk_check += sum(1 for i in tokenizer.encode(txt) if i == 1)
        print(f"  <unk> en muestra (50 textos): {unk_check}", flush=True)
        tokenizer.save(tok_dir)

    # --- 2. Ventanas cacheadas ---
    need_windows = args.rebuild_windows or not windows_path.exists()
    windows: list[list[int]] = []
    if not need_windows:
        windows = json.loads(windows_path.read_text(encoding="utf-8"))
        print(f"Ventanas cargadas: {len(windows)} (desde {windows_path})", flush=True)
    else:
        print("Tokenizando corpus a ventanas (esto tarda ~2-3 min en 3 MB)...", flush=True)
        t0 = time.time()
        windows = cache_windows(texts, tokenizer, args.max_seq, args.stride)
        print(f"  {len(windows)} ventanas en {time.time()-t0:.1f}s", flush=True)
        windows_path.parent.mkdir(parents=True, exist_ok=True)
        windows_path.write_text(json.dumps(windows), encoding="utf-8")

    if not windows:
        print("Sin ventanas (corpus demasiado corto).", flush=True)
        sys.exit(1)

    # --- 3. Modelo + trainer (con resume) ---
    model = GPTModel(
        vocab_size=args.vocab,
        embed_dim=args.embed,
        num_heads=args.heads,
        num_layers=args.layers,
        max_seq_len=args.max_seq,
    )
    trainer = GPTTrainer(
        model,
        tokenizer,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_decay=args.lr_decay,
        lr_decay_every=args.lr_decay_every,
    )
    state = {"epoch": 0, "done": 0, "step": 0, "loss": None, "acc": None,
             "total": len(windows)}
    resumed = False
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
            state.update({k: prev.get(k, state[k]) for k in state})
            if model_path.exists():
                model.load(out_dir)
                resumed = True
                print(f"Modelo reanudado: epoch={state['epoch']} done={state['done']}/"
                      f"{state['total']} step={state['step']} loss={state['loss']}", flush=True)
        except (json.JSONDecodeError, OSError, KeyError) as exc:
            print(f"[aviso] no se pudo retomar state: {exc}", flush=True)
    if not resumed and args.init_bias == "unigram":
        # Arrancar en la pérdida unigrama (≈5.08) en vez de uniforme (≈8.32):
        # el bias aprende las frecuencias de tokens y las capas solo el contexto.
        counts = np.zeros(args.vocab, dtype=np.float64)
        for w in windows:
            for tid in w:
                if 0 <= tid < args.vocab:
                    counts[tid] += 1.0
        model.init_lm_bias_from_counts(counts)
        probs = (counts + 1.0) / (counts.sum() + args.vocab)
        expected = float(-(probs * np.log(probs)).sum())
        print(f"Bias lm_head inicializado con unigram (tokens={int(counts.sum()):,}); "
              f"loss de partida esperada≈{expected:.3f}", flush=True)
    print(f"Parámetros: {model.count_params():,} (vocab {model.vocab_size} "
          f"embed {model.embed_dim} heads {model.num_heads} layers {model.num_layers})", flush=True)

    def save_all() -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save(out_dir)
        tokenizer.save(tok_dir)
        state["total"] = len(windows)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- 4. Bucle de entrenamiento por chunks hasta --max-min ---
    # El presupuesto cuenta SOLO tiempo de cómputo (suma de duraciones de chunk),
    # no wall-clock: una suspensión del portátil no debe consumir el presupuesto.
    t_start = time.time()
    budget = args.max_min * 60
    active = 0.0
    total = len(windows)
    chunk_no = 0
    while active < budget:
        done = int(state["done"])
        if done >= total:
            state["epoch"] = int(state["epoch"]) + 1
            state["done"] = 0
            state["step"] = 0  # reset por pasada (receta SESION_2026-09-12)
            done = 0
            print(f"\n--- Pasada {state['epoch']+1} comenzada ---", flush=True)
            save_all()
        nxt = min(done + args.chunk, total)
        chunk = windows[done:nxt]
        chunk_no += 1
        t_chunk = time.time()
        metrics = train_chunk(trainer, chunk, args.batch)
        elapsed = time.time() - t_chunk
        active += elapsed
        state["done"] = nxt
        state["step"] = trainer._step
        state["loss"] = metrics["loss"]
        state["acc"] = metrics["acc"]
        ppl = math.exp(min(metrics["loss"], 20))
        print(f"chunk {chunk_no}: {done}->{nxt}/{total} loss={metrics['loss']:.4f} "
              f"acc={metrics['acc']:.1%} ppl={ppl:.1f} {elapsed:.1f}s "
              f"activo={active/60:.1f}/{args.max_min:.0f} min", flush=True)
        save_all()
        if nxt >= total:
            # al completar la pasada, el bucle siguiente la reinicia; si el
            # presupuesto se acabó, paramos y dejamos estado consistente.
            if active >= budget:
                break

    wall = time.time() - t_start
    print(f"\nFin: epoch={state['epoch']} done={state['done']}/{total} "
          f"última loss={state['loss']} acc={state['acc']}", flush=True)
    print(f"Tiempo activo={active/60:.1f} min | wall={wall/60:.1f} min", flush=True)
    print(f"Checkpoint en {out_dir}", flush=True)


if __name__ == "__main__":
    main()
