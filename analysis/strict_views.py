"""Checks of the views behind the two stricter controls (stage "strict" of run_paper.py).

For each dataset it reports
  - how often the borrowed depth shows the same person, for the first and the stricter shuffled control;
  - how many training images have views, and how many views, for each view source;
  - whether the stricter shuffled control repeats the first one where the borrowed image did not change;
  - how far the pixels move in the matched warp and in the rotated plane it is matched to.

    python analysis/strict_views.py --work work --data prid2011=DATA/prid ilidsvid=DATA/ilids

Reads images and prints a report. It writes and changes no file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_views as R  # noqa: E402
from reid3d import data as D  # noqa: E402
from reid3d import geometry as G  # noqa: E402

SOURCES = ("estimated", "flatm", "shuffled", "shuffledother", "warpm")


def borrowed_shares(tracklets: list[D.Tracklet], donor: dict[Path, Path], splits: list[int], k: int) -> tuple[float, float]:
    """Percentage of training images whose borrowed depth shows the same person, and shows a test person of the split."""
    owner = {path: t.pid for t in tracklets for path in t.paths}
    same = test = total = 0
    for seed in splits:
        split = D.make_split(tracklets, seed)
        test_ids = set(split.test_pids)
        for path, pid, _ in D.sample_images(tracklets, split.train_pids, k, seed):
            total += 1
            same += owner[donor[path]] == pid
            test += owner[donor[path]] in test_ids
    return 100 * same / total, 100 * test / total


def pixel_shift(dataset: str, frames: list[Path], root: Path, est_root: Path) -> dict[str, list[float]]:
    """Root-mean-square pixel shift of the rotated plane and of the matched warp, one value per image and angle."""
    height, width = D.IMAGE_SIZE[dataset]
    camera = G.Camera.centered(height, width, R.default_focal(dataset, "flat_matched", height, width))
    angles, far = R.parse_angles(R.DEFAULT_ANGLES[dataset]), R.DEFAULT_FAR[dataset]
    raw = D.load_images([D.estimated_depth_path(f, root, est_root) for f in frames], (height, width), D.read_raw_depth)
    layout = G.depth_from_disparity(1.0 / raw.clamp_min(1.0), 1.0, far)
    points = G.lift_points(torch.full_like(layout, (1.0 + far) / 2)[:, 0], camera)
    pivot = G.person_pivot(points, G.split_near_far(G.prepare_depth(layout, 0.05)[0][:, 0]))
    offsets = torch.tensor([R.warp_offsets(f, root, angles) for f in frames])
    column = lambda p: camera.fx * p[..., 0] / p[..., 2]  # noqa: E731
    row = lambda p: camera.fy * p[..., 1] / p[..., 2]  # noqa: E731
    shift = lambda p: ((column(p) - column(points)) ** 2 + (row(p) - row(points)) ** 2).mean(dim=(1, 2)).sqrt()  # noqa: E731
    result = {}
    for view, (yaw, pitch) in enumerate(angles):
        moved = (points - pivot) @ G.rotation_matrix(yaw, pitch).T + pivot
        warped = G.matched_warp(points, moved, pivot, camera, offsets[:, view])
        result[f"{yaw:+.0f}"] = [mean(shift(moved).tolist()), mean(shift(warped).tolist())]
    return result


def different_pixels(a: Path, b: Path) -> float:
    """Percentage of pixels whose color differs between two views.

    Single pixels may differ between two renderings of the same view. When two source pixels land on one
    target pixel at the same depth, either color may be written, and the order is not fixed.
    """
    with Image.open(a) as first, Image.open(b) as second:
        return 100.0 * float((np.asarray(first) != np.asarray(second)).any(axis=-1).mean())


def report(dataset: str, root: Path, work: Path, splits: list[int], ks: list[int], sample: int) -> None:
    tracklets = D.DATASETS[dataset](root)
    frames = sorted(D.training_frames(tracklets, splits, max(ks)))
    owner = {path: t.pid for t in tracklets for path in t.paths}
    first = dict(zip(frames, R.donors(frames)))
    strict = dict(zip(frames, R.donors(frames, [owner[f] for f in frames])))
    unchanged = [f for f in frames if first[f] == strict[f]]
    print(f"\n{dataset}: {len(frames)} training images over {len(splits)} splits")
    print(f"  borrowed image changed for {len(frames) - len(unchanged)} of them")
    for k in ks:
        for label, donor in (("shuffled", first), ("shuffledother", strict)):
            same, test = borrowed_shares(tracklets, donor, splits, k)
            print(f"  k={k} {label:<14} same person {same:5.1f}%   test person {test:5.1f}%")
    folders = {tag: work / dataset / f"views_{tag}" for tag in SOURCES}
    for tag, folder in folders.items():
        counts = [len(D.synthetic_views(f, root, folder)) for f in frames]
        print(f"  views_{tag:<14} images with views {sum(c > 0 for c in counts):>5}   views {sum(counts):>6}")
    step = max(1, len(unchanged) // sample)
    pairs = [(a, b) for f in unchanged[::step] for a, b in zip(D.synthetic_views(f, root, folders["shuffled"]),
                                                               D.synthetic_views(f, root, folders["shuffledother"]))]
    if pairs:
        print(f"  same borrowed image: {mean(different_pixels(a, b) for a, b in pairs):.3f}% of the pixels differ ({len(pairs)} views compared)")
    chosen = frames[::max(1, len(frames) // sample)][:sample]
    for angle, (plane, warp) in pixel_shift(dataset, chosen, root, work / dataset / "estimated_depth").items():
        print(f"  yaw {angle:>4}: pixels move {plane:.2f} px in the rotated plane and {warp:.2f} px in the matched warp (RMS, {len(chosen)} images)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", nargs="+", required=True, help="dataset folders, as name=path")
    parser.add_argument("--splits", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--k", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--sample", type=int, default=64, help="images used for the comparisons that open images")
    args = parser.parse_args(argv)
    print(__doc__.split("\n\n")[0])
    for item in args.data:
        name, _, root = item.partition("=")
        report(name, Path(root), args.work, args.splits, args.k, args.sample)


if __name__ == "__main__":
    main()
