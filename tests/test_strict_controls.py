"""Tests for the two stricter controls: depth from another person only, and the matched warp."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import estimate_depth  # noqa: E402
import render_views  # noqa: E402
import run_paper  # noqa: E402
import strict_controls  # noqa: E402
import strict_views  # noqa: E402
from reid3d import data as D  # noqa: E402
from reid3d import geometry as G  # noqa: E402
from test_proposed_study import DEVICE, fake_depth_model, fake_prid, make_results, result_row  # noqa: E402,F401

HEIGHT, WIDTH = 64, 32
CAMERA = G.Camera.centered(HEIGHT, WIDTH, 1.2 * HEIGHT)


def plane(batch: int, pivot_column: float = 4.0, pivot_row: float = -6.0):
    """Points of a plane that faces the camera, and a rotation center on it."""
    points = G.lift_points(torch.full((batch, HEIGHT, WIDTH), 1.15), CAMERA)
    pivot = torch.tensor([pivot_column / CAMERA.fx * 1.15, pivot_row / CAMERA.fy * 1.15, 1.15]).expand(batch, 3).view(batch, 1, 1, 3)
    return points, pivot


def project(points: torch.Tensor) -> torch.Tensor:
    return torch.stack([CAMERA.fx * points[..., 0] / points[..., 2], CAMERA.fy * points[..., 1] / points[..., 2]], dim=-1)


def corners(values: torch.Tensor) -> torch.Tensor:
    return torch.stack([values[:, 0, 0], values[:, 0, -1], values[:, -1, -1], values[:, -1, 0]], dim=1)


def test_strict_donors_never_show_the_same_person_and_keep_all_other_pairs():
    persons = [1, 1, 2, 3, 3, 1, 2, 2, 3, 3]
    paths = [pathlib.Path(f"p{i}.png") for i in range(len(persons))]
    owner = dict(zip(paths, persons))
    first, strict = render_views.donors(paths), render_views.donors(paths, persons)
    assert any(owner[a] == owner[b] for a, b in zip(paths, first))
    assert all(owner[a] != owner[b] for a, b in zip(paths, strict))
    assert all(new == old for a, old, new in zip(paths, first, strict) if owner[old] != owner[a])
    with pytest.raises(ValueError):
        render_views.donors(paths, [1] * len(paths))


def test_corner_homography_maps_the_corners():
    source = torch.tensor([[[-1.0, -2.0], [1.0, -2.0], [1.0, 2.0], [-1.0, 2.0]]]).expand(5, 4, 2)
    target = source + 0.2 * torch.rand(5, 4, 2)
    mapped = torch.cat([source.double(), torch.ones(5, 4, 1, dtype=torch.float64)], dim=-1) @ G.corner_homography(source, target).transpose(1, 2)
    assert torch.allclose(mapped[..., :2] / mapped[..., 2:], target.double(), atol=1e-9)


@pytest.mark.parametrize("yaw", [-30.0, 15.0, 30.0])
def test_matched_warp_is_as_strong_as_the_rotation_and_keeps_the_pivot(yaw):
    torch.manual_seed(0)
    points, pivot = plane(64)
    moved = (points - pivot) @ G.rotation_matrix(yaw, 0.0).T + pivot
    warped = G.matched_warp(points, moved, pivot, CAMERA, torch.randn(64, 4, 2))
    strength = lambda p: (project(p) - project(points)).pow(2).sum(dim=-1).mean(dim=(1, 2)).sqrt()  # noqa: E731
    assert torch.allclose(strength(warped), strength(moved), rtol=1e-4)
    assert (warped[..., 2] > 0).all()
    assert (project(warped) - project(moved)).abs().mean() > 0.2  # but it is another warp
    # The pivot lies between pixels, so it is read from the homography of the warp itself.
    homography = G.corner_homography(corners(project(points)), corners(project(warped)))
    center = torch.cat([project(pivot).view(64, 1, 2).double(), torch.ones(64, 1, 1, dtype=torch.float64)], dim=-1) @ homography.transpose(1, 2)
    assert torch.allclose(center[..., :2] / center[..., 2:], project(pivot).view(64, 1, 2).double(), atol=1e-3)


def test_matched_warp_repeats_the_rotation_when_the_corners_move_the_same_way():
    points, pivot = plane(1)
    moved = (points - pivot) @ G.rotation_matrix(30.0, 0.0).T + pivot
    pattern = corners(project(moved) - project(points)) + 3.0  # a shift shared by all corners must not matter
    warped = G.matched_warp(points, moved, pivot, CAMERA, pattern)
    assert torch.allclose(warped, moved, atol=1e-4)  # positions and depths


def test_matched_warp_without_rotation_changes_nothing():
    points, pivot = plane(2)
    assert torch.allclose(G.matched_warp(points, points, pivot, CAMERA, torch.randn(2, 4, 2)), points, atol=1e-5)


def test_views_with_the_pattern_of_the_rotation_equal_the_matched_flat_views():
    rgb = torch.randint(0, 255, (1, 3, HEIGHT, WIDTH), dtype=torch.uint8)
    layout = torch.full((1, 1, HEIGHT, WIDTH), 1.3)
    layout[:, :, 10:54, 6:18] = 1.0
    flat = torch.full_like(layout, 1.15)
    points = G.lift_points(flat[:, 0], CAMERA)
    pivot = G.person_pivot(points, G.split_near_far(layout[:, 0]))
    moved = (points - pivot) @ G.rotation_matrix(30.0, 0.0).T + pivot
    pattern = corners(project(moved) - project(points)).unsqueeze(1)
    expected = G.render_views(rgb, flat, CAMERA, [(30.0, 0.0)], layout=layout)
    same = G.render_views(rgb, flat, CAMERA, [(30.0, 0.0)], layout=layout, offsets=pattern)
    other = G.render_views(rgb, flat, CAMERA, [(30.0, 0.0)], layout=layout, offsets=torch.randn(1, 1, 4, 2))
    assert (same.rgb == expected.rgb).float().mean() > 0.97  # rounding may move single pixels
    assert (other.rgb == expected.rgb).float().mean() < 0.9


def test_warp_offsets_depend_only_on_the_frame_and_the_angle(tmp_path):
    angles = [(-15.0, 0.0), (15.0, 0.0)]
    frame = pathlib.Path("cam_a") / "person_0001" / "0001.png"
    here = render_views.warp_offsets(tmp_path / "a" / frame, tmp_path / "a", angles)
    assert here == render_views.warp_offsets(tmp_path / "b" / frame, tmp_path / "b", angles)
    assert here[1:] == render_views.warp_offsets(tmp_path / "a" / frame, tmp_path / "a", angles[1:])
    assert here[0] != here[1]
    assert here != render_views.warp_offsets(tmp_path / "a" / frame.with_name("0002.png"), tmp_path / "a", angles)


def test_strict_views_are_rendered_checked_and_repeatable(tmp_path, fake_prid, capsys):
    work = tmp_path / "work"
    # With three images per person the two cameras hold different numbers of images, so the first donors show both cases.
    common = ["--dataset", "prid2011", "--data-root", str(fake_prid), "--splits", "0", "--k-max", "3", "--device", DEVICE]
    estimated = work / "prid2011" / "estimated_depth"
    estimate_depth.main([*common, "--out", str(estimated), "--batch-size", "8"])
    folders = {"estimated": "estimated", "flatm": "flat_matched", "shuffled": "shuffled", **run_paper.STRICT_VIEWS}
    for tag, geometry in folders.items():
        render_views.main([*common, "--geometry", geometry, "--est-root", str(estimated), "--out", str(work / "prid2011" / f"views_{tag}"),
                           "--min-visible", "0"])
        manifest = json.loads((work / "prid2011" / f"views_{tag}" / "manifest.json").read_text())
        assert manifest["geometry"] == geometry and manifest["views_written"] == 4 * manifest["frames_total"]
    again = tmp_path / "again"
    render_views.main([*common, "--geometry", "warp_matched", "--est-root", str(estimated), "--out", str(again), "--min-visible", "0",
                       "--batch-size", "3"])
    for path in again.rglob("view_*.png"):
        assert strict_views.different_pixels(path, work / "prid2011" / "views_warpm" / path.relative_to(again)) < 0.1
    before = sorted(p for p in tmp_path.rglob("*"))
    capsys.readouterr()
    strict_views.main(["--work", str(work), "--data", f"prid2011={fake_prid}", "--splits", "0", "--k", "1", "3", "--sample", "4"])
    text = capsys.readouterr().out
    assert sorted(p for p in tmp_path.rglob("*")) == before  # the check writes nothing
    strict_lines = [line for line in text.splitlines() if "shuffledother" in line and "same person" in line]
    assert len(strict_lines) == 2 and all("same person   0.0%" in line for line in strict_lines)
    compared = next(line for line in text.splitlines() if "same borrowed image" in line)
    assert float(compared.split(":")[1].split("%")[0]) < 0.1
    for line in (line for line in text.splitlines() if "yaw" in line):
        plane_px, warp_px = float(line.split("move ")[1].split()[0]), float(line.split("and ")[1].split()[0])
        assert abs(plane_px - warp_px) <= 0.01 and plane_px > 0


def test_strict_stage_plans_both_controls_from_the_folder_it_is_started_in(tmp_path, fake_prid, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(run_paper.subprocess, "run", lambda command, **kwargs: calls.append(([str(part) for part in command], kwargs)))
    run_paper.main(["--stage", "strict", "--prid", str(fake_prid), "--ilids", str(fake_prid), "--work", str(tmp_path / "w"),
                    "--results", str(tmp_path / "r")])
    # 2 datasets x 10 splits x 2 view sources x 2 augmentations x 2 numbers of images
    assert "Planned trainings: 160," in capsys.readouterr().out
    assert all(kwargs["cwd"] is None for _, kwargs in calls)
    commands = [command for command, _ in calls]
    renders = [c for c in commands if c[1].endswith("render_views.py")]
    assert sorted((c[c.index("--geometry") + 1], pathlib.Path(c[c.index("--out") + 1]).name) for c in renders) == \
        sorted([("shuffled_other", "views_shuffledother"), ("warp_matched", "views_warpm")] * 2)
    assert all(c[c.index("--k-max") + 1] == "2" for c in renders)
    grids = [c for c in commands if c[1].endswith("run_grid.py")]
    assert len(grids) == 20 and all(pathlib.Path(c[c.index("--out") + 1]).name.startswith("st_") for c in grids)
    assert [c for c in commands if c[1].endswith("strict_views.py")] == [commands[4]]  # after the views, before any training


def test_strict_analysis_pairs_each_control_with_its_views(tmp_path, capsys):
    rows = []
    for split in range(10):
        wobble = split % 3
        for arm, tag, value in (("real", None, 50.0), ("real_synth_weak", "estimated", 56.0), ("real_synth_weak", "flatm", 54.0),
                                ("real_synth_weak", "shuffledother", 52.0), ("real_synth_weak", "warpm", 53.0 + 0.1 * wobble)):
            row = result_row("rgb", arm, tag, split, value + wobble)
            row["config"].update(dataset="ilidsvid", k=1, iterations=1500, low_res=None)
            rows.append(row)
    make_results(tmp_path / "q1_x.jsonl", [r for r in rows if r["config"].get("synth_tag") in (None, "estimated")])
    (tmp_path / "new").mkdir()
    make_results(tmp_path / "fx_x.jsonl", [r for r in rows if r["config"].get("synth_tag") == "flatm"])
    make_results(tmp_path / "new" / "st_x.jsonl", [r for r in rows if r["config"].get("synth_tag") in ("shuffledother", "warpm")])
    strict_controls.main([tmp_path, tmp_path / "new"])
    text = capsys.readouterr().out
    line = lambda label: next(row for row in text.splitlines() if label in row)  # noqa: E731
    assert "+4.0" in line("est vs other-person depth (Light+V)")
    assert "+2.9" in line("est vs matched warp (Light+V)")
    assert "+0.9" in line("matched flat vs matched warp (Light+V)")
    assert "+2.0" in line("other-person depth vs 2D (Light+V)")
    assert "Strong+V" not in text.split("\n\n", 2)[2]  # nothing is reported for runs that do not exist
    assert all(len(members) == 8 for members in strict_controls.FAMILIES.values())
