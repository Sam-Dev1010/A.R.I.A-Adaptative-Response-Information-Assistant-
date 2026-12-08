#!/usr/bin/env python3
"""Sonda de generación para el GPT WIDE (gen_v3.py versionado).

Carga GPTModel + BPETokenizer de un directorio entrenado (--out) y:
  - muestra top-k tokens tras un prompt dado (diagnóstico "¿monta palabras?");
  - genera texto libre a varias temperaturas.

Uso:
    python scripts/probe_wide.py --out data/neural/scaled_v3_bpe4096_WIDE
    python scripts/probe_wide.py --out /tmp/wide_smoke --prompt "la ciudad de "
"""
import argparse
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ai.neural.transformer.gpt_model import GPTModel
from app.ai.neural.transformer.tokenizer_bpe import BPETokenizer


def topk_after(model: GPTModel, tokenizer: BPETokenizer, prompt: str, k: int = 10) -> None:
    ids = tokenizer.encode(prompt)
    if not ids:
        print("  (prompt vacío tras tokenizar)", flush=True)
        return
    logits = model.forward(ids)[-1]
    max_l = max(logits)
    exps = [math.exp(v - max_l) for v in logits]
    tot = sum(exps)
    probs = [e / tot for e in exps]
    ranked = sorted(range(len(probs)), key=lambda i: -probs[i])[:k]
    print(f"  prompt={prompt!r} -> top-{k}:", flush=True)
    for i in ranked:
        tok = tokenizer.id_to_token.get(i, f"<{i}>")
        print(f"    p={probs[i]:.4f} id={i} tok={tok!r}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tok-out", type=Path, default=None)
    p.add_argument("--prompt", type=str, default="la ciudad de ")
    p.add_argument("--temp", type=float, default=0.35)
    args = p.parse_args()

    tok_dir = args.tok_out or (args.out / "tokenizer")
    model_path = args.out / "model.json"
    if not model_path.exists():
        print(f"No existe {model_path}", flush=True)
        sys.exit(1)
    tok_path = tok_dir / "bpe.json"
    if not tok_path.exists():
        print(f"No existe {tok_path}", flush=True)
        sys.exit(1)

    tokenizer = BPETokenizer(vocab_size=4096)
    tokenizer.load(tok_dir)
    # El modelo se construye con config derivada del checkpoint: necesitamos
    # leerla sin cargar pesos aún (GPTModel.load la sobreescribe).
    import json

    cfg = json.loads(model_path.read_text(encoding="utf-8"))["config"]
    model = GPTModel(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        max_seq_len=cfg["max_seq_len"],
    )
    model.load(args.out)
    print(f"Modelo: vocab={model.vocab_size} embed={model.embed_dim} "
          f"heads={model.num_heads} layers={model.num_layers} "
          f"params={model.count_params():,}", flush=True)
    print(f"Tokenizer: {tokenizer.vocab_len} tokens word_aware={tokenizer.word_aware}", flush=True)

    for prompt in [args.prompt, "Hola", "640", "Madrid es la"]:
        print(f"\nSonda: top-k tras {prompt!r}", flush=True)
        topk_after(model, tokenizer, prompt, k=10)

    # Generación libre comparativa a temperaturas (solo espacios vs palabras)
    for temp in [0.2, 0.35, 0.5, 0.8]:
        random.seed(42)
        ids = tokenizer.encode(args.prompt)
        gen = model.generate(
            ids, max_new_tokens=40, temperature=temp, top_k=40, top_p=0.9,
            vocab_mask_size=tokenizer.vocab_len, repetition_penalty=1.5,
            min_new_tokens=6,
        )
        text = tokenizer.decode(gen[len(ids):])
        print(f"\nGeneración temp={temp}: {text!r}", flush=True)


if __name__ == "__main__":
    main()
