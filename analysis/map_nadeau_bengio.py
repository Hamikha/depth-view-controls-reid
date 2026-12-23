"""Family A and the control families C1-C3 in mAP, with the Nadeau-Bengio correction (Table S15).

Post hoc analysis. The families, the paired differences, the Holm adjustment, and the correction are
those of focal_comparisons.py, and only the metric changes from Rank-1 to mAP. On PRID-2011 and
iLIDS-VID each query has one correct match, so mAP equals the mean reciprocal rank. It uses the rank
of every query, whereas Rank-1 uses only the first place, and its paired differences vary less
between splits.

    python analysis/map_nadeau_bengio.py results > analysis/map_nadeau_bengio_output.txt

Reads result files only; writes nothing except to standard output.
"""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from focal_comparisons import FAMILIES, NAMES, SIZES, nadeau_bengio  # noqa: E402

from analyze import collect, load  # noqa: E402
from reid3d.stats import holm_adjust, paired_interval, sign_flip_pvalue  # noqa: E402


def main(results: Path) -> None:
    patterns = [str(results / f"{prefix}_*.jsonl") for prefix in ("q1", "bb", "fx")]
    table = collect(load([p for p in patterns if list(results.glob(Path(p).name))]))
    print(__doc__.split("\n\n")[0])
    for backbone in ("resnet50", "dinov2_s"):
        for family in ("A", "C1", "C2", "C3"):
            rows = []
            for dataset, k, label, baseline, treatment in FAMILIES[family]:
                runs = table[(dataset, None, 1500, str(k), backbone)]
                if baseline not in runs or treatment not in runs:
                    continue  # this control was not run for this backbone
                base, treat = runs[baseline], runs[treatment]
                diffs = [treat[s]["mAP"] - base[s]["mAP"] for s in sorted(set(base) & set(treat))]
                rows.append((dataset, k, label, mean(diffs), *paired_interval(diffs), sign_flip_pvalue(diffs),
                             *nadeau_bengio(diffs, *SIZES[dataset])))
            if not rows:
                continue
            adjusted, nb_adjusted = holm_adjust([r[6] for r in rows]), holm_adjust([r[10] for r in rows])
            print(f"\nBackbone {backbone}, Family {family} in mAP ({len(rows)} comparisons; Holm within this family)")
            print(f"{'dataset':<10}{'k':>2}  {'comparison':<30}{'diff':>6}  {'t 95% CI':<16}{'p':>6}{'Holm':>7}  "
                  f"{'NB 95% CI':<17}{'NB t':>6}{'NB p':>7}{'NB Holm':>9}")
            for (dataset, k, label, diff, low, high, p, nb_low, nb_high, nb_t, nb_p), holm, nb_holm in zip(rows, adjusted, nb_adjusted):
                print(f"{NAMES[dataset]:<10}{k:>2}  {label:<30}{diff:>+6.1f}  [{low:+5.1f}, {high:+5.1f}]  {p:>6.3f}{holm:>7.3f}  "
                      f"[{nb_low:+5.1f}, {nb_high:+5.1f}]  {nb_t:>6.2f}{nb_p:>7.3f}{nb_holm:>9.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results")
