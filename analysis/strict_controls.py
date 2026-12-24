"""The control families C4 to C6: two stricter controls against the views they control (results st_*.jsonl).

The comparisons and families below were fixed before the runs. Each family has eight comparisons:
Light+V and Strong+V, one and two images per identity, on PRID-2011 and iLIDS-VID.

    C4  estimated depth against depth borrowed from another person (never the same person)
    C5  estimated depth against the matched warp, a random planar warp added like the views
    C6  matched flat views against the matched warp: does the rotation matter among planar warps?

The paired differences, the sign-flip test, the Holm adjustment, and the Nadeau-Bengio correction are
those of focal_comparisons.py. The last table gives the gain of each control over the 2D baseline.

    python analysis/strict_controls.py results results/strict

Reads result files only; writes nothing except to standard output.
"""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from focal_comparisons import (LIGHT, LIGHT_V, LIGHT_V_FLATM, NAMES, SIZES, STRONG, STRONG_V, STRONG_V_FLATM,  # noqa: E402
                               nadeau_bengio)

from analyze import collect, load  # noqa: E402
from reid3d.stats import holm_adjust, paired_interval, sign_flip_pvalue  # noqa: E402

LIGHT_V_OTHER, STRONG_V_OTHER = ("rgb", "real_synth_weak", "shuffledother"), ("rgb", "real_synth", "shuffledother")
LIGHT_V_WARP, STRONG_V_WARP = ("rgb", "real_synth_weak", "warpm"), ("rgb", "real_synth", "warpm")
SETTINGS = [(d, k) for d in SIZES for k in (1, 2)]


def family(label: str, light: tuple, strong: tuple) -> list[tuple]:
    """Eight comparisons (dataset, k, label, baseline, treatment) from a (baseline, treatment) pair per augmentation."""
    return [(d, k, f"{label} ({name})", *pair) for name, pair in (("Light+V", light), ("Strong+V", strong)) for d, k in SETTINGS]


FAMILIES = {
    "C4": family("est vs other-person depth", (LIGHT_V_OTHER, LIGHT_V), (STRONG_V_OTHER, STRONG_V)),
    "C5": family("est vs matched warp", (LIGHT_V_WARP, LIGHT_V), (STRONG_V_WARP, STRONG_V)),
    "C6": family("matched flat vs matched warp", (LIGHT_V_WARP, LIGHT_V_FLATM), (STRONG_V_WARP, STRONG_V_FLATM)),
    "Gain over 2D, other-person depth": family("other-person depth vs 2D", (LIGHT, LIGHT_V_OTHER), (STRONG, STRONG_V_OTHER)),
    "Gain over 2D, matched warp": family("matched warp vs 2D", (LIGHT, LIGHT_V_WARP), (STRONG, STRONG_V_WARP)),
}


def main(folders: list[Path]) -> None:
    patterns = [str(folder / f"{prefix}_*.jsonl") for folder in folders for prefix in ("q1", "fx", "st")
                if any(folder.glob(f"{prefix}_*.jsonl"))]
    table = collect(load(patterns))
    print(__doc__.split("\n\n")[0])
    for metric, label in (("rank1", "Rank-1"), ("mAP", "mAP")):
        for name, members in FAMILIES.items():
            rows = []
            for dataset, k, text, baseline, treatment in members:
                runs = table[(dataset, None, 1500, str(k), "resnet50")]
                if baseline not in runs or treatment not in runs:
                    continue
                base, treat = runs[baseline], runs[treatment]
                shared = sorted(set(base) & set(treat))
                if len(shared) < 2:
                    continue
                diffs = [treat[s][metric] - base[s][metric] for s in shared]
                means = mean(base[s][metric] for s in shared), mean(treat[s][metric] for s in shared)
                rows.append((dataset, k, text, len(shared), *means, mean(diffs), *paired_interval(diffs),
                             sign_flip_pvalue(diffs), *nadeau_bengio(diffs, *SIZES[dataset])))
            if not rows:
                continue
            adjusted, nb_adjusted = holm_adjust([r[9] for r in rows]), holm_adjust([r[13] for r in rows])
            print(f"\n{name} in {label} ({len(rows)} comparisons; Holm within this family)")
            print(f"{'dataset':<10}{'k':>2}  {'comparison':<40}{'n':>3}{'first':>7}{'second':>7}{'diff':>7}  {'t 95% CI':<16}"
                  f"{'p':>6}{'Holm':>7}  {'NB 95% CI':<17}{'NB t':>6}{'NB p':>7}{'NB Holm':>9}")
            for row, holm, nb_holm in zip(rows, adjusted, nb_adjusted):
                dataset, k, text, n, base_mean, treat_mean, diff, low, high, p, nb_low, nb_high, nb_t, nb_p = row
                print(f"{NAMES[dataset]:<10}{k:>2}  {text:<40}{n:>3}{treat_mean:>7.1f}{base_mean:>7.1f}{diff:>+7.1f}  "
                      f"[{low:+5.1f}, {high:+5.1f}]  {p:>6.3f}{holm:>7.3f}  [{nb_low:+5.1f}, {nb_high:+5.1f}]  {nb_t:>6.2f}{nb_p:>7.3f}{nb_holm:>9.3f}")


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    main([Path(item) for item in sys.argv[1:]] or [results, results / "strict"])
