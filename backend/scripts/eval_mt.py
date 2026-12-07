"""Compare Latvian → English translators on samples/mt_eval_lv_en.jsonl.

    python scripts/eval_mt.py opus ollama:translategemma:4b ollama:translategemma:12b
    python scripts/eval_mt.py --context ollama:translategemma:4b

Prints chrF / BLEU against the references, the median latency, and every
output line so the translations can be read side by side.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sacrebleu  # noqa: E402

from app import ai  # noqa: E402
from app.config import settings  # noqa: E402


def build(spec: str):
    if spec == "opus":
        return ai.OpusTranslator()
    if spec.startswith("nllb"):
        settings.mt_model = spec.split(":", 1)[1] if ":" in spec else "facebook/nllb-200-distilled-1.3B"
        return ai.NLLBTranslator()
    if spec.startswith("ollama:"):
        settings.mt_ollama_model = spec.split(":", 1)[1]
        translator = ai.OllamaTranslator()
        translator.model = settings.mt_ollama_model
        return translator
    raise SystemExit(f"unknown translator: {spec}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("specs", nargs="+")
    parser.add_argument("--data", default=str(ROOT / "samples" / "mt_eval_lv_en.jsonl"))
    parser.add_argument("--context", action="store_true", help="pass previous lines as context")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    refs = [r["en"] for r in rows]
    ai._prepare_cuda_dlls()
    summary = []

    for spec in args.specs:
        translator = build(spec)
        translator.load()
        hyps, times, history = [], [], []
        for row in rows:
            started = time.perf_counter()
            if args.context:
                en = translator.translate(row["lv"], history[-settings.mt_context_segments :])
            else:
                en = translator.translate(row["lv"])
            times.append((time.perf_counter() - started) * 1000)
            hyps.append(en)
            history.append((row["lv"], en))
            if not args.quiet:
                print(f"  LV  {row['lv']}\n  REF {row['en']}\n  OUT {en}\n")
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        summary.append((spec, chrf, bleu, statistics.median(times), max(times)))
        print(f"== {spec}: chrF {chrf:.1f}  BLEU {bleu:.1f}  median {statistics.median(times):.0f} ms\n")
        del translator

    print("translator                          chrF   BLEU  median_ms  max_ms")
    for spec, chrf, bleu, med, worst in summary:
        print(f"{spec:34} {chrf:5.1f}  {bleu:5.1f}  {med:9.0f}  {worst:6.0f}")


if __name__ == "__main__":
    main()
