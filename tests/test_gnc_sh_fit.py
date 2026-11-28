"""scripts/gnc/sh_fit.py: solid-harmonic basis conventions and the held-out fit machinery."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nibabel")
pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "gnc"))
import sh_fit as shf  # noqa: E402

R = shf.R_FIT_MM


def _points(n=4000, centre=(0.0, 0.0, 0.0), radius=80.0, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p *= (radius * rng.uniform(0, 1, n) ** (1 / 3) / np.linalg.norm(p, axis=1))[:, None]
    return p + np.asarray(centre)


def test_low_degree_terms_match_closed_forms_without_condon_shortley_phase():
    p = _points()
    x, y, z = (p / R).T
    A = shf.solid_harmonics(p, 2)
    lab = shf.term_labels(2)
    col = {t: A[:, i] for i, t in enumerate(lab)}
    assert np.allclose(col[(0, 0, "c")], 1.0)
    assert np.allclose(col[(1, 0, "c")], z)
    assert np.allclose(col[(1, 1, "c")], x)  # positive: no (-1)^m phase
    assert np.allclose(col[(1, 1, "s")], y)
    assert np.allclose(col[(2, 0, "c")], (3 * z * z - (x * x + y * y + z * z)) / 2)
    assert np.allclose(col[(2, 2, "c")], np.sqrt(3) / 2 * (x * x - y * y))


def test_every_basis_function_is_harmonic():
    p = _points(500, radius=60.0)
    h = 1e-2
    A0 = shf.solid_harmonics(p, 6)
    lap = -6 * A0
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = h
        lap += shf.solid_harmonics(p + e, 6) + shf.solid_harmonics(p - e, 6)
    lap /= h * h
    scale = np.abs(A0).max(axis=0) / (R * R)
    assert np.all(np.abs(lap).max(axis=0) < 1e-3 * np.maximum(scale, 1e-12) + 1e-9)


def test_lower_orders_are_leading_column_blocks():
    p = _points(300)
    assert np.allclose(shf.solid_harmonics(p, 3), shf.solid_harmonics(p, 5)[:, :shf.n_terms(3)])
    assert len(shf.term_labels(5)) == shf.n_terms(5)


def test_mse_from_moments_matches_direct_residual():
    p = _points(2000)
    d = np.random.default_rng(3).normal(size=(2000, 3))
    mom = shf.moments(p, d, 4)
    c = np.random.default_rng(4).normal(size=(shf.n_terms(2), 3))
    direct = np.mean(np.sum((d - shf.solid_harmonics(p, 2) @ c) ** 2, axis=1))
    assert shf.mse_from_moments(mom, c) == pytest.approx(direct, rel=1e-9)


def test_held_out_placement_recovers_a_known_field_and_order(monkeypatch):
    rng = np.random.default_rng(7)
    true_L = 4
    c_true = rng.normal(scale=0.05, size=(shf.n_terms(true_L), 3))
    centres = [(0, 0, 0), (10, -15, 20), (-12, 8, -18), (5, 20, 10), (-20, -10, 5)]
    moms, data = {}, {}
    for i, ctr in enumerate(centres):
        p = _points(3000, ctr, seed=10 + i)
        d = shf.solid_harmonics(p, true_L) @ c_true + rng.normal(scale=1e-4, size=(3000, 3))
        data[f"p{i}"] = (p, d)
        moms[f"p{i}"] = shf.moments(p, d, max(shf.ORDERS))
    names = sorted(moms)
    L, cv = shf.select_order(moms, names[1:])
    assert L >= true_L
    c = shf.fit_on(moms, names[1:], L)
    p0, d0 = data[names[0]]
    assert np.abs(shf.evaluate(p0, c) - d0).max() < 1e-3


def test_affine_part_reads_a_linear_field():
    p = _points(1000)
    M = np.array([[-0.008, 0.001, 0.0], [0.0, -0.002, 0.0], [0.0, 0.0, -0.01]])
    d = p @ M.T + np.array([0.1, -0.2, 0.05])
    assert np.allclose(shf.affine_part(p, d), M, atol=1e-10)


def test_in_fov_box_in_world_coordinates():
    fov = {"affine": np.diag([2.0, 2.0, 2.0, 1.0]).tolist(), "shape": [10, 10, 10]}
    fov["affine"][0][3] = -9.0  # RAS x spans -10 .. 10
    ras = np.array([[0.0, 5.0, 5.0], [12.0, 5.0, 5.0], [0.0, 5.0, 25.0]])
    assert shf._in_fov(ras @ shf.LPS.T, fov).tolist() == [True, False, False]
