import math

import numpy as np
import pytest

from data_pipeline.alignment import available_hsd, r_min, spline_curvature, ssd_aashto, superelevation_method1
from models.conformal_geom_verifier import conformal_threshold
from models.features import SCALES, causal_ls, causal_sg


def test_spline_curvature_recovers_circle_radius():
    # analytic test geometry for the estimator only (never used as experimental data)
    R = 400.0
    th = np.linspace(0, 1.2, 80)
    xy = np.column_stack([R * np.cos(th), R * np.sin(th)])
    s, _, _, _, k = spline_curvature(xy)
    mid = (s > 50) & (s < s[-1] - 50)
    assert np.median(1 / np.abs(k[mid])) == pytest.approx(R, rel=0.02)


def test_aashto_relations():
    assert r_min(105) == pytest.approx(105 ** 2 / (127 * (0.08 + 0.115)), rel=1e-9)
    e = superelevation_method1(np.array([r_min(105), 5000.0]), 105)
    assert e[0] == pytest.approx(0.08) and e[1] == 0.0
    assert ssd_aashto(np.array([100.0]), np.array([0.0]))[0] == pytest.approx(0.278 * 100 * 2.5 + 100 ** 2 / (254 * 3.4 / 9.81), rel=1e-9)
    assert np.isinf(available_hsd(np.array([1e5]))[0])


def test_causal_filters_are_exact_on_quadratics():
    t = np.arange(300) * 0.1
    x = 1.0 + 2.0 * t + 0.75 * t ** 2
    sg = causal_sg(x)
    assert np.allclose(sg[30:, 1], 2.0 + 1.5 * t[30:], atol=1e-8)
    assert np.allclose(sg[30:, 2], 1.5, atol=1e-8)
    for h in SCALES:
        sl, acc, rms = causal_ls(x, h)
        assert np.allclose(acc[h:], 1.5, atol=1e-7) and np.allclose(rms[h:], 0, atol=1e-7)


def test_causality():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    y = x.copy()
    y[200:] += 10
    for h in SCALES:
        assert np.allclose(causal_ls(x, h)[1][:200], causal_ls(y, h)[1][:200])


def test_split_conformal_validity():
    rng = np.random.default_rng(1)
    alpha, n, reps = 0.1, 99, 4000
    hits = 0
    for _ in range(reps):
        cal = rng.normal(size=n)
        hits += rng.normal() > conformal_threshold(cal, alpha)
    assert hits / reps <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / reps)
    assert conformal_threshold(np.arange(5.0), 0.01) == float("inf")
