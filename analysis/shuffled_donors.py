"""Which image lends its depth in the shuffled control (Note S8)?

The control run renders shuffled-depth views for the training images of all ten splits with one and
two images per identity. The frames are sorted by path, and each frame takes the estimated depth of
the frame half the list away (`donors` in render_views.py). This script counts how often the donor
shows the same person, and how often it belongs to a test identity of the split at hand. It reads
only the file names of the datasets.

    python analysis/shuffled_donors.py --prid DATA/prid --ilids DATA/ilids
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reid3d import data as D  # noqa: E402
from render_views import donors  # noqa: E402

SPLITS = range(10)
IMAGES = (1, 2)  # images per identity in the shuffled control (`angle_k` in run_paper.py)


def shares(tracklets: list[D.Tracklet]) -> dict:
    """Length of the frame list and, for each number of images, the two shares in percent."""
    owner = {path: (t.pid, t.cam) for t in tracklets for path in t.paths}
    frames = sorted(D.training_frames(tracklets, list(SPLITS), max(IMAGES)))
    donor = dict(zip(frames, donors(frames)))
    result = {"frames": len(frames)}
    for k in IMAGES:
        total = same = same_camera = test = 0
        for seed in SPLITS:
            split = D.make_split(tracklets, seed)
            test_ids = set(split.test_pids)
            for path, _, _ in D.sample_images(tracklets, split.train_pids, k, seed):
                (pid, cam), (donor_pid, donor_cam) = owner[path], owner[donor[path]]
                total += 1
                same += pid == donor_pid
                same_camera += pid == donor_pid and cam == donor_cam
                test += donor_pid in test_ids
        result[k] = {"same person": 100 * same / total, "same person and camera": 100 * same_camera / total,
                     "test identity": 100 * test / total}
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prid", help="root folder of PRID-2011")
    parser.add_argument("--ilids", help="root folder of iLIDS-VID")
    args = parser.parse_args(argv)
    for name, key, root in (("PRID-2011", "prid2011", args.prid), ("iLIDS-VID", "ilidsvid", args.ilids)):
        if not root:
            continue
        result = shares(D.DATASETS[key](Path(root)))
        print(f"{name}: {result['frames']} frames in the list")
        for k in IMAGES:
            print(f"  k={k}: " + ", ".join(f"{label} {value:.1f}%" for label, value in result[k].items()))


if __name__ == "__main__":
    main()
