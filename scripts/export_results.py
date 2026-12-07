#!/usr/bin/env python
"""Write docs/RESULTS.md from the artifacts of a real training run (numbers are copied, never typed).

    python scripts/export_results.py            # uses models/real
    python scripts/export_results.py --source synthetic   # labelled as synthetic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.models.artifacts import ArtifactStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="real", choices=config.SOURCES)
    ap.add_argument("--out", default=str(config.ROOT / "docs" / "RESULTS.md"))
    a = ap.parse_args()
    lines = ["# Results (generated from an actual training run)", ""]
    if a.source == "synthetic":
        lines += ["> **SYNTHETIC DEMO DATA - not WESAD. These numbers have no scientific meaning.**", ""]
    found = False
    for sensor in config.SENSORS:
        st = ArtifactStore(a.source, sensor)
        if not st.is_trained():
            continue
        found = True
        meta, res = st.metadata(), st.results()
        sp = res["split"]
        lines += [f"## {sensor.title()} pipeline", "",
                  f"- Trained: {meta['trained_at']} | participants: {meta['n_subjects']} | seed {meta['seed']}",
                  f"- Window {meta['preprocess']['window_s']:g}s / step {meta['preprocess']['step_s']:g}s / purity {meta['preprocess']['min_label_purity']:g}",
                  f"- Development participants: {', '.join(sp['development_subjects'])}",
                  f"- Held-out test participants: {', '.join(sp['test_subjects'])} ({sp['n_windows_test']} windows)",
                  f"- Class counts (all windows): {sp['class_counts_all']}",
                  f"- Selected model (development validation): **{res['models'][res['best_model']]['display']}**", "",
                  "| Model | Thr. | Dev stress recall | Dev stress precision | Test stress recall | Test stress precision | Test stress F1 | Test macro F1 | Test acc. | Test FN | Test FP |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, m in res["models"].items():
            d, t = m["dev_oof_at_threshold"], m["test_at_threshold"]
            lines.append(f"| {m['display']}{' (selected)' if k == res['best_model'] else ''} | {m['threshold']:.2f} | {d['stress_recall']:.3f} | {d['stress_precision']:.3f} | "
                         f"{t['stress_recall']:.3f} | {t['stress_precision']:.3f} | {t['stress_f1']:.3f} | {t['macro_f1']:.3f} | {t['accuracy']:.3f} | {t['stress_fn']} | {t['stress_fp']} |")
        b = res["models"][res["best_model"]]
        lines += ["", f"Selected-model confusion matrix on held-out participants (rows actual, columns predicted; {', '.join(config.CLASS_NAMES)}):", "",
                  "```", *[str(r) for r in b["test_at_threshold"]["confusion_matrix"]], "```", ""]
        if "loso_overall" in b:
            lo = b["loso_overall"]
            lines += [f"Nested leave-one-subject-out over development participants (selected model; hyper-parameters and threshold re-selected inside every fold): "
                      f"stress recall {lo['stress_recall']:.3f}, precision {lo['stress_precision']:.3f}, macro F1 {lo['macro_f1']:.3f}.", ""]
        lines += ["Evaluation protocol recorded by the run:", "", *[f"- **{k}**: {v}" for k, v in res.get("protocol", {}).items() if k != "synchronization"], ""]
        if res.get("fold_warnings"):
            lines += ["Fold-level class warnings:", "", *[f"- {w}" for w in res["fold_warnings"]], ""]
        inactive = meta.get("feature_quality", {}).get("inactive_features", {})
        if inactive:
            lines += [f"Features excluded from the models (no information in development data): {inactive}", ""]
    if not found:
        lines += ["No trained artifacts found. Run `python train.py --data-path PATH_TO_WESAD` first."]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
