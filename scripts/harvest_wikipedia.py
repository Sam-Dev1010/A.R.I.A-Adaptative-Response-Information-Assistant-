#!/usr/bin/env python3
"""Recolecta corpus masivo de Wikipedia en español (reanudable).

Equivalente versionado de data/neural/harvest_masivo.py (que vivía en data/
gitignored y se perdió con el checkout). Usa la API MediaWiki
action=query + generator=random + prop=extracts + exintro + explaintext,
con throttle y backoff exponencial en 429/5xx.

Estado persistente (todo gitignored, local):
  - --out (default data/neural/corpus_masivo.json): {"texts": [...], "titles": [...]}
  - --state (default data/neural/harvest_state.json): {fetched, skipped, target}
  - log a stdout.

Uso:
    python scripts/harvest_wikipedia.py --target 3342
    python scripts/harvest_wikipedia.py --target 50 --out /tmp/corpus_test.json --state /tmp/harvest_test_state.json
"""
import argparse
import json
import sys
import time
from pathlib import Path
from urllib import parse, request
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "neural" / "corpus_masivo.json"
DEFAULT_STATE = ROOT / "data" / "neural" / "harvest_state.json"
WIKI_API = "https://es.wikipedia.org/w/api.php"
USER_AGENT = "ARIA-harvest/1.0 (asistente local; contacto: samuel@localhost)"
MIN_EXTRACT_LEN = 200


def fetch_batch(limit: int = 10, timeout: int = 30) -> list[dict[str, str]] | None:
    """Pide `limit` artículos aleatorios con extracto (exintro). None si falla."""
    params = {
        "action": "query",
        "generator": "random",
        "grnnamespace": "0",
        "grnlimit": str(limit),
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "format": "json",
        "formatversion": "2",
    }
    url = WIKI_API + "?" + parse.urlencode(params)
    req = request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        # Señal de backoff para el llamador (status code en mensaje)
        raise RuntimeError(f"HTTPError {exc.code}") from exc
    except (URLError, ValueError, OSError) as exc:
        raise RuntimeError(f"fetch error: {exc}") from exc
    pages = (payload.get("query") or {}).get("pages") or []
    out: list[dict[str, str]] = []
    for p in pages:
        title = (p.get("title") or "").strip()
        extract = (p.get("extract") or "").strip()
        if title and extract:
            out.append({"tema": title, "texto": extract})
    return out


def load_corpus(out_path: Path) -> dict:
    if out_path.exists():
        try:
            data = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                # Compat: lista plana de textos
                return {"texts": list(data), "titles": []}
            texts = data.get("texts", [])
            titles = data.get("titles", [])
            return {"texts": list(texts), "titles": list(titles)}
        except (json.JSONDecodeError, OSError, AttributeError):
            pass
    return {"texts": [], "titles": []}


def save_corpus(out_path: Path, corpus: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_state(state_path: Path) -> dict:
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"fetched": 0, "skipped": 0, "target": 0}


def save_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--target", type=int, default=3342)
    parser.add_argument("--limit-batch", type=int, default=10)
    parser.add_argument("--throttle", type=float, default=1.0,
                        help="segundos entre peticiones")
    parser.add_argument("--min-len", type=int, default=MIN_EXTRACT_LEN)
    parser.add_argument("--max-failures", type=int, default=10,
                        help="fallos consecutivos antes de abortar")
    args = parser.parse_args()

    corpus = load_corpus(args.out)
    state = load_state(args.state)
    state["target"] = args.target

    seen_titles = set(corpus.get("titles") or [])
    # Reconstruir sets de dedup por título y por texto (texto completo: barato hasta ~3k)
    seen_texts = set(corpus.get("texts") or [])
    # Si el corpus viejo solo tiene textos sin títulos, deducimos títulos vacíos.
    print(f"Corpus actual: {len(corpus['texts'])} textos (objetivo {args.target})", flush=True)
    print(f"Salida: {args.out}\nEstado: {args.state}\n", flush=True)

    if len(corpus["texts"]) >= args.target:
        print("Objetivo ya alcanzado.", flush=True)
        return

    consecutive_failures = 0
    batch_no = 0
    while len(corpus["texts"]) < args.target:
        batch_no += 1
        need = min(args.limit_batch, args.target - len(corpus["texts"]))
        try:
            batch = fetch_batch(limit=max(need, 1))
            consecutive_failures = 0
        except RuntimeError as exc:
            consecutive_failures += 1
            state["skipped"] += 1
            wait = min(2 ** consecutive_failures, 60)
            print(f"[{batch_no}] error ({exc}); backoff {wait}s "
                  f"(fallo {consecutive_failures}/{args.max_failures})", flush=True)
            if consecutive_failures >= args.max_failures:
                print("Demasiados fallos consecutivos, abortando.", flush=True)
                save_corpus(args.out, corpus)
                save_state(args.state, state)
                sys.exit(1)
            time.sleep(wait)
            continue
        fetched = state.get("fetched", 0)
        skipped = state.get("skipped", 0)
        for item in batch or []:
            fetched += 1
            title = item["tema"]
            texto = item["texto"]
            if len(texto) < args.min_len:
                skipped += 1
                continue
            if title in seen_titles or texto in seen_texts:
                skipped += 1
                continue
            seen_titles.add(title)
            seen_texts.add(texto)
            corpus["texts"].append(texto)
            corpus["titles"].append(title)
            if len(corpus["texts"]) >= args.target:
                break
        state["fetched"] = fetched
        state["skipped"] = skipped
        # Guardado incremental: si se corta, se reanuda sin perder nada.
        save_corpus(args.out, corpus)
        save_state(args.state, state)
        total_chars = sum(len(t) for t in corpus["texts"])
        print(f"[{batch_no}] +lote -> {len(corpus['texts'])}/{args.target} textos "
              f"({total_chars / 1024 / 1024:.2f} MB) | fetched={fetched} skipped={skipped}",
              flush=True)
        if batch is not None and len(batch) == 0:
            print("Wikipedia no devolvió páginas en este lote; reintentando...", flush=True)
        # Throttle cortés
        if len(corpus["texts"]) < args.target:
            time.sleep(args.throttle)

    total_chars = sum(len(t) for t in corpus["texts"])
    print(f"\nListo: {len(corpus['texts'])} textos / {total_chars/1024/1024:.2f} MB "
          f"en {args.out}", flush=True)


if __name__ == "__main__":
    main()
