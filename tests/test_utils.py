import sys, os
import warnings
from math import comb

import numpy as np
from scipy.spatial.distance import cdist

from scipy.stats import kstwo

from pted.utils import (
    _as_rng,
    _band_accept_probability,
    _lattice_band,
    _sampled_label_blocks,
    _lattice_counts,
    _enumerate_label_blocks,
    PermutationResolutionWarning,
    _allocate,
    two_tailed_p,
    simulation_based_calibration_histogram,
    pit_plot,
    hdp_coverage_test,
    permutation_energy_test,
    _cdist,
    _label_drawer,
    _BATCH_BYTES,
    _index_like,
    _landmark_columns,
    _prepare_test,
    _prepare_statistic,
)


def _evaluate_statistic(prep, U):
    """The statistic for a batch of labellings, through this prep's evaluator."""
    return prep["evaluate"](prep, U)


try:
    import torch
except ImportError:
    torch = None

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax = None
    jnp = None

import pytest

BACKENDS = ["numpy", "torch", "jax"]


def _require_backend(backend):
    if backend == "torch" and torch is None:
        pytest.skip("torch not installed")
    if backend == "jax" and jax is None:
        pytest.skip("jax not installed")


def test_two_tailed_p():

    # assert np.isclose(two_tailed_p(4, 6), 1.0), "p-value at mode should be 1.0"

    assert two_tailed_p(0.01, 10) < 0.01, "p-value should be less than 0.01 for small chi2"
    assert two_tailed_p(100, 10) < 0.01, "p-value should be less than 0.01 for large chi2"
    assert two_tailed_p(10, 10) > 0.01, "p-value should be close to 0.5 for chi2 near mode"

    assert two_tailed_p(0, 10) < 0.01
    assert two_tailed_p(1e-25, 1000) < 0.01


def test_sbc_histogram(monkeypatch):

    ranks = np.random.uniform(size=1000)
    simulation_based_calibration_histogram(ranks, "sbc_hist.pdf", bins=10)
    os.remove("sbc_hist.pdf")

    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    with pytest.warns():
        simulation_based_calibration_histogram(ranks, "sbc_hist.pdf", bins=10)


def test_pit_plot_no_matplotlib(monkeypatch):

    pvals = np.random.uniform(size=50)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    with pytest.warns(UserWarning, match="matplotlib"):
        pit_plot(pvals, "pit_no_mpl.pdf")


def test_hdp_coverage_test():
    np.random.seed(42)
    # Null is true
    ground_truth = np.random.normal(loc=0, scale=1, size=128)
    posterior_samples = np.random.normal(loc=0, scale=1, size=(1024, 128))
    pvalue = hdp_coverage_test(ground_truth, posterior_samples)
    assert 1e-3 <= pvalue <= 0.999, "p-value should be between 0 and 1"

    # Posterior is biased
    posterior_samples = np.random.normal(loc=5, scale=1, size=(1024, 128))
    pvalue = hdp_coverage_test(ground_truth, posterior_samples)
    assert pvalue < 0.01, "p-value should be small for poorly calibrated posterior samples"

    # Posterior is underconfident
    posterior_samples = np.random.normal(loc=0, scale=2, size=(1024, 128))
    pvalue = hdp_coverage_test(ground_truth, posterior_samples)
    assert pvalue < 0.01, "p-value should be small for poorly calibrated posterior samples"
    pvalue = hdp_coverage_test(ground_truth, posterior_samples, two_tailed=False)
    assert pvalue > 0.01, "p-value should not be small for underconfident and one_tailed test"


# ---------------------------------------------------------------------------
# Rectangular / batched permutation backend
# ---------------------------------------------------------------------------


def _unbiased_energy(x, y):
    """Energy statistic from first principles, within-group means over
    distinct pairs only."""
    n1, n2 = len(x), len(y)
    dxx, dyy = cdist(x, x), cdist(y, y)
    exx = (dxx.sum() - np.trace(dxx)) / (n1 * (n1 - 1)) if n1 > 1 else 0.0
    eyy = (dyy.sum() - np.trace(dyy)) / (n2 * (n2 - 1)) if n2 > 1 else 0.0
    return (n1 * n2 / (n1 + n2)) * (2 * cdist(x, y).mean() - exx - eyy)


def _brute_block_means(z, small_indicator, landmarks, n):
    """Energy statistic by explicit block sums over the rectangular matrix."""
    D = cdist(z, z[landmarks])
    is_s = small_indicator.astype(bool)
    rows_s, rows_l = np.flatnonzero(is_s), np.flatnonzero(~is_s)
    ks, kl = np.flatnonzero(is_s[landmarks]), np.flatnonzero(~is_s[landmarks])
    n_s, n_l = len(rows_s), len(rows_l)

    def block(rows, kk, drop_self):
        tot = cnt = 0
        for i in rows:
            for k in kk:
                if drop_self and landmarks[k] == i:
                    continue
                tot += D[i, k]
                cnt += 1
        return tot, cnt

    s_ss, c_ss = block(rows_s, ks, True)
    s_ll, c_ll = block(rows_l, kl, True)
    s_sl, c_sl = block(rows_s, kl, False)
    s_ls, c_ls = block(rows_l, ks, False)
    mu_ss = 0.0 if c_ss == 0 else s_ss / c_ss
    mu_ll = 0.0 if c_ll == 0 else s_ll / c_ll
    parts = [s_sl / c_sl] + ([s_ls / c_ls] if c_ls else [])
    return (n_s * n_l / n) * (2 * sum(parts) / len(parts) - mu_ss - mu_ll)


ALLOCATIONS = [
    # n1, n2, n_landmarks, expected regime
    (100, 100, 200, "full"),
    (3, 40, 43, "full"),
    (1, 60, 12, "singleton"),
    (1, 200, 20, "singleton"),
    (6, 80, 40, "small_group_in_L"),
    (40, 50, 30, "proportional"),
    (40, 50, 3, "proportional"),
]

LANDMARK_ALLOCATIONS = [a for a in ALLOCATIONS if a[3] != "full"]


@pytest.mark.parametrize("n1,n2,c,regime", LANDMARK_ALLOCATIONS)
def test_allocate_landmarks_regimes(n1, n2, c, regime):
    """Each size combination lands in the intended regime with a consistent
    set of columns."""
    alloc = _allocate(n1, n2, c, _as_rng(0))
    landmarks = alloc["landmarks"]
    n = n1 + n2

    assert alloc["regime"] == regime
    assert landmarks.shape == (c,)
    assert len(np.unique(landmarks)) == c, "columns must be distinct points"
    assert landmarks.min() >= 0 and landmarks.max() < n
    assert np.all(np.diff(landmarks) > 0), "columns are returned sorted"

    # n_small_landmarks must be the number of columns actually belonging to the small group
    assert np.sum(np.isin(landmarks, alloc["small_idx"])) == alloc["n_small_landmarks"]
    assert alloc["n_small_landmarks"] + alloc["n_large_landmarks"] == c
    assert alloc["n_large_landmarks"] >= 1, "the large group must keep at least one column"


@pytest.mark.parametrize("n1,n2,c,regime", [a for a in ALLOCATIONS if a[3] == "full"])
def test_full_allocation_carries_no_landmark_fields(n1, n2, c, regime):
    """The full regime has no landmark set, so it does not describe one: the
    statistic, the subgroup and the distance matrix are all built without."""
    alloc = _allocate(n1, n2, c, _as_rng(0))
    assert alloc["regime"] == "full"
    assert not [k for k in alloc if "landmark" in k]
    exact = comb(n1 + n2, min(n1, n2))
    assert alloc["reference_size"] in (exact, float("inf"))

    z = np.random.default_rng(0).standard_normal((n1 + n2, 3))
    assert _landmark_columns(z, alloc, "numpy") is z, "no column gather"


def test_allocate_landmarks_reference_size():
    """reference_size counts the label assignments the subgroup can reach."""
    for n1, n2, m, _ in LANDMARK_ALLOCATIONS:
        alloc = _allocate(n1, n2, m, _as_rng(1))
        n = n1 + n2
        n_small, n_small_landmarks = alloc["n_small"], alloc["n_small_landmarks"]
        expected = comb(m, n_small_landmarks) * comb(n - m, n_small - n_small_landmarks)
        got = alloc["reference_size"]
        # counted exactly while it is small enough to matter, inf beyond that
        assert got == expected or (got == float("inf") and expected > 10**15)


def test_sample_and_landmark_counts_are_validated():
    """The allocators assume valid input; permutation_energy_test is the gate."""
    x = np.zeros((5, 2))
    with pytest.raises(ValueError, match="at least 2 landmarks"):
        permutation_energy_test(x, x, permutations=1, n_landmarks=1)
    with pytest.raises(ValueError, match="both samples need at least one point"):
        permutation_energy_test(np.zeros((0, 2)), x, permutations=1)
    # more landmarks than points is the full matrix, not an error
    stat, perm = permutation_energy_test(x, x, permutations=4, n_landmarks=10_000, rng=0)
    assert np.isfinite(stat)


def _prep_for(n1, n2, c, seed=3, backend="numpy"):
    """An allocation plus its prepared statistic, on the given backend."""
    rng = np.random.default_rng(seed)
    alloc = _allocate(n1, n2, c, rng)
    z = rng.standard_normal((n1 + n2, 4))
    if backend == "torch":
        z = torch.tensor(z)
    elif backend == "jax":
        z = jnp.array(z)
    zc = _landmark_columns(z, alloc, backend)
    return alloc, _prepare_statistic(_cdist(z, zc, backend), alloc, backend)


@pytest.mark.parametrize("n1,n2,c,regime", ALLOCATIONS)
def test_draw_labels_stays_in_subgroup(n1, n2, c, regime):
    """Permutations never move a label across the L / L^c boundary, so the
    per-group landmark counts -- and hence every normalising constant -- are
    fixed. This is what makes the observed labelling exchangeable with the
    permuted ones."""
    alloc, prep = _prep_for(n1, n2, c)
    U = np.asarray(_label_drawer(prep, np.random.default_rng(17))(200))

    assert np.all(np.isin(U, [0.0, 1.0]))
    assert np.all(U.sum(1) == alloc["n_small"]), "small group size is preserved"
    if alloc["regime"] != "full":
        assert np.all(
            U[:, alloc["landmarks"]].sum(1) == alloc["n_small_landmarks"]
        ), "column counts are preserved"
    # and the labels really do move around within each part
    if alloc["reference_size"] > 100:
        assert len(np.unique(U, axis=0)) > 1


@pytest.mark.parametrize("n1,n2,c,regime", ALLOCATIONS)
def test_statistic_matches_brute_force_block_means(n1, n2, c, regime):
    """The bilinear-form shortcut agrees with explicit block sums, for the
    observed labelling and for permuted ones."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((n1, 4))
    y = rng.standard_normal((n2, 4)) + 0.4
    z = np.vstack([x, y])

    alloc = _allocate(n1, n2, c, rng)
    # the full regime keeps no landmark index; its columns are every point
    columns = np.arange(n1 + n2) if regime == "full" else alloc["landmarks"]
    prep = _prepare_statistic(cdist(z, z[columns]), alloc, "numpy")

    U = np.concatenate(
        [
            prep["base_small"][None, :],
            _label_drawer(prep, np.random.default_rng(11))(5),
        ]
    )
    got = _evaluate_statistic(prep, U)
    expect = [_brute_block_means(z, U[b], columns, n1 + n2) for b in range(len(U))]
    assert np.allclose(got, expect, atol=1e-9)


@pytest.mark.parametrize("n1,n2", [(30, 30), (7, 23), (1, 40), (2, 2)])
def test_full_matrix_is_the_energy_distance(n1, n2):
    """With every point a column, the statistic is exactly the energy
    distance with within-group means over distinct pairs."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal((n1, 3))
    y = rng.standard_normal((n2, 3)) + 0.6
    test_stat, _ = permutation_energy_test(x, y, permutations=0)
    assert np.isclose(test_stat, _unbiased_energy(x, y), atol=1e-9)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_statistic_backend_agreement(backend):
    """numpy, torch and jax evaluate the same statistic for the same labels."""
    _require_backend(backend)
    rng = np.random.default_rng(5)
    n1, n2, c = 40, 60, 30
    x = rng.standard_normal((n1, 5))
    y = rng.standard_normal((n2, 5)) + 0.3
    z = np.vstack([x, y])

    alloc = _allocate(n1, n2, c, rng)
    U = None
    results = {}
    for be in ("numpy", backend):
        zb = {"numpy": lambda: z, "torch": lambda: torch.tensor(z), "jax": lambda: jnp.array(z)}[
            be
        ]()
        D = _cdist(zb, zb[_index_like(alloc["landmarks"], zb, be)], be)
        prep = _prepare_statistic(D, alloc, be)
        if U is None:
            U = np.concatenate(
                [
                    prep["base_small"][None, :],
                    _label_drawer(prep, np.random.default_rng(13))(8),
                ]
            )
        results[be] = _evaluate_statistic(prep, U)
    # jax defaults to float32, so compare with a float32-appropriate tolerance
    assert np.allclose(results["numpy"], results[backend], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("n1,n2,c", [(40, 50, 30), (6, 80, 40), (1, 60, 12)])
def test_device_draw_labels_stays_in_subgroup(backend, n1, n2, c):
    """The on-device draw obeys the same subgroup constraints as the numpy
    one -- the labels moved to the accelerator, the guarantees did not."""
    _require_backend(backend)
    alloc, prep = _prep_for(n1, n2, c, backend=backend)
    U = np.asarray(_label_drawer(prep, np.random.default_rng(23))(128))

    assert np.all(np.isin(U, [0.0, 1.0]))
    assert np.all(U.sum(1) == alloc["n_small"])
    assert np.all(U[:, alloc["landmarks"]].sum(1) == alloc["n_small_landmarks"])
    if alloc["reference_size"] > 100:
        assert len(np.unique(U, axis=0)) > 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_label_draws_are_reproducible(backend):
    """A fixed rng pins the draw, and a run yields exactly `permutations` valid
    rows in blocks no larger than batch_size."""
    _require_backend(backend)
    _, prep = _prep_for(20, 30, 50, backend=backend)

    a = np.asarray(_label_drawer(prep, np.random.default_rng(5))(40))
    b = np.asarray(_label_drawer(prep, np.random.default_rng(5))(40))
    assert np.array_equal(a, b), "the same rng must give the same draw"

    for batch in (7, 40, 1000):
        rng = np.random.default_rng(5)
        blocks = [np.asarray(x) for x in _sampled_label_blocks(prep, 40, batch, rng)]
        assert sum(len(x) for x in blocks) == 40
        assert max(len(x) for x in blocks) <= batch
        rows = np.concatenate(blocks)
        assert np.all(rows.sum(1) == prep["base_small"].sum())


def test_evaluate_is_independent_of_batch_size():
    """Splitting one set of labellings across batches must not change their
    statistics, beyond the reordering a different matmul shape costs in
    floating point. (Which labellings get drawn does depend on batch_size --
    the draw is a running stream -- but every batching is an exact test.)"""
    x = np.random.default_rng(0).standard_normal((50, 4))
    y = np.random.default_rng(1).standard_normal((70, 4))
    alloc, prep = _prep_for(50, 70, 30)
    U = _label_drawer(prep, np.random.default_rng(2))(64)

    whole = _evaluate_statistic(prep, U)
    for batch in (1, 7, 64):
        pieces = np.concatenate(
            [_evaluate_statistic(prep, U[s : s + batch]) for s in range(0, len(U), batch)]
        )
        assert np.allclose(pieces, whole, rtol=1e-10, atol=1e-12), f"batch_size={batch}"


def test_every_batch_size_gives_a_valid_test():
    """batch_size stays a free knob: any value returns the requested number of
    null statistics and a p-value in range."""
    x = np.random.default_rng(0).standard_normal((50, 4))
    y = np.random.default_rng(1).standard_normal((70, 4))
    for batch in (1, 7, 64, 1000):
        stat, perm = permutation_energy_test(
            x, y, permutations=64, n_landmarks=30, rng=12345, batch_size=batch
        )
        assert len(perm) == 64 and np.all(np.isfinite(perm))


def test_n_landmarks_covering_the_sample_is_the_full_test():
    """None, or any count at or above the pooled size, is the exact test."""
    x = np.random.default_rng(0).standard_normal((20, 3))
    y = np.random.default_rng(1).standard_normal((30, 3))
    ref = permutation_energy_test(x, y, permutations=32, rng=5)
    for m in (50, 500):
        stat, perm = permutation_energy_test(x, y, permutations=32, n_landmarks=m, rng=5)
        assert stat == ref[0] and np.array_equal(perm, ref[1])


def test_singleton_keeps_its_point_out_of_the_landmarks():
    """A lone point has no within-group pairs, so leaving it out of L costs
    nothing and its label roams over the n - m positions outside. The reference
    set therefore shrinks as m grows -- which is why landmarks are for m << n,
    and why the resolution warning exists."""
    n2 = 200
    n = 1 + n2
    for m in range(2, n):
        alloc = _allocate(1, n2, m, _as_rng(0))
        assert alloc["regime"] == "singleton"
        assert alloc["n_small_landmarks"] == 0
        assert alloc["reference_size"] == n - m
        assert 0 not in alloc["landmarks"], "the lone point is never a landmark"


def test_reference_size_is_inf_when_astronomical():
    """Only smallness matters, so the count is not carried past what anyone
    would read."""
    from pted.utils import _reference_size

    assert _reference_size(20, 20, 10, 10) == comb(20, 10)
    assert _reference_size(201, 20, 1, 0) == 181
    assert _reference_size(2000, 1000, 500, 250) == float("inf")


def test_permutation_resolution_warning():
    """Column counts that starve the permutation group are flagged."""
    rng = np.random.default_rng(2)

    # singleton: only a genuinely tiny pooled sample is short of assignments now
    with pytest.warns(PermutationResolutionWarning, match="single point"):
        permutation_energy_test(
            rng.standard_normal((1, 3)),
            rng.standard_normal((10, 3)),
            permutations=100,
            n_landmarks=5,
        )

    # small_group_in_L: too FEW columns is the failure mode here
    with pytest.warns(PermutationResolutionWarning, match="use more landmarks"):
        permutation_energy_test(
            rng.standard_normal((2, 3)),
            rng.standard_normal((30, 3)),
            permutations=100,
            n_landmarks=5,
        )

    # a singleton with too many landmarks now warns rather than flipping sides
    with pytest.warns(PermutationResolutionWarning, match="use fewer landmarks"):
        permutation_energy_test(
            rng.standard_normal((1, 3)),
            rng.standard_normal((60, 3)),
            permutations=100,
            n_landmarks=55,
        )

    # a sensible landmark count is quiet
    with warnings.catch_warnings():
        warnings.simplefilter("error", PermutationResolutionWarning)
        permutation_energy_test(
            rng.standard_normal((1, 3)),
            rng.standard_normal((60, 3)),
            permutations=100,
            n_landmarks=8,
        )


# ---------------------------------------------------------------------------
# PIT plot confidence bands
# ---------------------------------------------------------------------------


def _band_rejects(pvals, t, lower, upper):
    counts = _lattice_counts(np.asarray(pvals), t)[0] / len(pvals)
    return bool(np.any((counts < lower - 1e-12) | (counts > upper + 1e-12)))


def _ks_rejects(pvals, d_crit):
    n = len(pvals)
    s = np.sort(pvals)
    i = np.arange(1, n + 1)
    return max(np.max(i / n - s), np.max(s - (i - 1) / n)) > d_crit


def test_lattice_band_is_deterministic_and_pinches_at_the_corners():
    """The band tracks the binomial variance of the ECDF count, so it is far
    tighter at the ends than a constant-half-width KS band."""
    n, confidence = 100, 0.95
    t, lower, upper, _, _ = _lattice_band(n, 151, confidence)
    again, lower2, _, _, _ = _lattice_band(n, 151, confidence)
    assert np.array_equal(t, again) and np.array_equal(lower, lower2)

    assert np.all(lower <= upper)
    half = (upper - lower) / 2
    assert half[0] < half[len(t) // 2] and half[-1] < half[len(t) // 2], "must pinch at the ends"
    assert half[np.searchsorted(t, 0.05)] < kstwo.ppf(confidence, n)


@pytest.mark.parametrize("n,lattice", [(100, 151), (100, 1000), (60, 41), (100, None)])
def test_lattice_band_level_is_exact(n, lattice):
    """The escape probability is computed by a forward recursion over the
    counting process, not estimated, so the band's level is known exactly --
    and it lands on the target rather than being conservative."""
    confidence = 0.95
    _, _, _, _, achieved = _lattice_band(n, lattice, confidence)
    assert abs((1 - achieved) - (1 - confidence)) < 0.002, f"achieved {1 - achieved}"


def test_band_recursion_matches_brute_force():
    """The forward recursion agrees with simulating the null directly."""
    n, L, trials = 40, 61, 40000
    t, lo, hi, _, _ = _lattice_band(n, L, 0.95)
    lower, upper = np.round(lo * n).astype(int), np.round(hi * n).astype(int)
    exact = _band_accept_probability(t, n, lower, upper)

    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(0, trials, 4000):
        p = rng.integers(1, L + 1, size=(4000, n)) / L
        counts = _lattice_counts(p, t)
        hits += int(np.sum(np.all((counts >= lower) & (counts <= upper), axis=1)))
    mc = hits / trials
    assert abs(exact - mc) < 4 * np.sqrt(mc * (1 - mc) / trials), f"{exact} vs {mc}"


def test_lattice_band_holds_level_against_simulation():
    """Sanity check the level end to end, on the coarse lattice a real
    coverage test produces -- where an order-statistic band rejects ~60%."""
    n, lattice, confidence, trials = 100, 151, 0.95, 4000
    t, lower, upper, _, _ = _lattice_band(n, lattice, confidence)
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(trials):
        p = rng.integers(1, lattice + 1, size=n) / lattice
        hits += _band_rejects(p, t, lower, upper)
    rate = hits / trials  # se = 0.0034
    assert abs(rate - (1 - confidence)) < 0.015, f"rejected {rate}"


def test_lattice_band_beats_ks_on_tail_deviations():
    """More power against the p-value shapes a miscalibrated posterior makes,
    on the coarse lattice a real coverage test produces."""
    n, L, trials = 100, 151, 1500
    t, lower, upper, _, _ = _lattice_band(n, L, 0.95)
    d_crit = kstwo.ppf(0.95, n)
    rng = np.random.default_rng(4)
    for a, b in ((0.7, 1.0), (0.85, 0.85)):  # skewed low, and U-shaped
        draws = [np.ceil(rng.beta(a, b, n) * L) / L for _ in range(trials)]
        ks = np.mean([_ks_rejects(p, d_crit) for p in draws])
        lat = np.mean([_band_rejects(p, t, lower, upper) for p in draws])
        assert lat > ks, f"Beta({a},{b}): lattice {lat:.3f} did not beat KS {ks:.3f}"


def test_pit_plot_writes_a_file(tmp_path):
    rng = np.random.default_rng(0)
    for label, pvals, lattice in (
        ("continuous", rng.random(100), None),
        ("lattice", rng.integers(1, 152, size=100) / 151, 151),
    ):
        out = tmp_path / f"pit_{label}.pdf"
        pit_plot(pvals, str(out), lattice=lattice)
        assert out.exists()


def test_pit_plot_warns_when_discrete_pvalues_have_no_lattice(tmp_path):
    """Discrete p-values need their lattice declared; without it the band is
    built from the wrong null. Saying so is better than silently over-rejecting."""
    rng = np.random.default_rng(1)
    coarse = rng.integers(1, 201, size=100) / 200  # 199 permutations

    with pytest.warns(UserWarning, match="no lattice was given"):
        pit_plot(coarse, str(tmp_path / "coarse.pdf"))

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pit_plot(coarse, str(tmp_path / "told.pdf"), lattice=200)
        pit_plot(rng.random(100), str(tmp_path / "cont.pdf"))


# ---------------------------------------------------------------------------
# Exhaustive enumeration of small permutation groups
# ---------------------------------------------------------------------------


def test_small_groups_are_enumerated_not_sampled():
    """Asking for more permutations than the subgroup has members walks the
    whole group instead, returning reference_size - 1 null statistics."""
    x = np.random.default_rng(0).standard_normal((1, 3))
    y = np.random.default_rng(1).standard_normal((60, 3))
    reference = _allocate(1, 60, 61, _as_rng(0))["reference_size"]
    assert reference == 61

    _, permute = permutation_energy_test(x, y, permutations=1000, rng=0)
    assert len(permute) == reference - 1, "should have enumerated the group"

    # ask for fewer than the group holds and it samples, as before
    _, permute = permutation_energy_test(x, y, permutations=30, rng=0)
    assert len(permute) == 30


def test_enumeration_covers_the_group_exactly_once():
    """Every assignment the subgroup reaches appears once, bar the observed."""
    n1, n2, m = 1, 12, 5
    alloc = _allocate(n1, n2, m, _as_rng(0))
    z = np.random.default_rng(0).standard_normal((n1 + n2, 2))
    prep = _prepare_statistic(cdist(z, z[alloc["landmarks"]]), alloc, "numpy")

    rows = np.concatenate(list(_enumerate_label_blocks(prep, 4)))
    assert len(rows) == alloc["reference_size"] - 1
    assert len(np.unique(rows, axis=0)) == len(rows), "no assignment repeats"
    assert np.all(rows.sum(1) == alloc["n_small"]), "group size preserved"
    assert np.all(rows[:, alloc["landmarks"]].sum(1) == alloc["n_small_landmarks"])
    assert not np.any(np.all(rows == prep["base_small"], axis=1)), "observed excluded"


def test_enumerated_pvalues_are_exactly_lattice_uniform():
    """Enumeration removes the tie inflation that sampling a small group
    causes, so P(p <= t) sits on the lattice instead of below it."""
    from pted.pted import pted as pted_api

    nsamp, trials = 40, 6000  # group of 41, so p lands on multiples of 1/41
    rng = np.random.default_rng(5)
    pvals = np.empty(trials)
    for t in range(trials):
        loc, sd = rng.standard_normal(2) * 3, rng.uniform(1, 3, size=2)
        pvals[t] = pted_api(
            rng.normal(loc, sd, size=(1, 2)),
            rng.normal(loc, sd, size=(nsamp, 2)),
            permutations=500,
            two_tailed=False,
            rng=rng,
        )
    R = nsamp + 1
    assert len(np.unique(pvals)) <= R
    # a valid p-value on an R-point lattice has P(p <= t) = floor(tR)/R
    for t in (0.1, 0.2, 0.5):
        expected = np.floor(t * R) / R
        observed = np.mean(pvals <= t)
        assert abs(observed - expected) < 4 * np.sqrt(
            expected * (1 - expected) / trials
        ), f"P(p<={t}) was {observed:.4f}, lattice value is {expected:.4f}"
        assert observed <= t + 1e-9, "must stay valid"


def test_lattice_band_one_sided_lowers_the_ceiling():
    """Dropping the floor spends the whole error budget upward, so the ceiling
    comes down -- which is what makes it worth using where only an excursion
    above is evidence."""
    _, _, two_sided, _, _ = _lattice_band(100, 201, 0.95)
    _, lower, one_sided, _, achieved = _lattice_band(100, 201, 0.95, one_sided=True)
    assert np.all(lower == 0.0), "one-sided means no floor"
    assert np.all(one_sided <= two_sided)
    assert np.any(one_sided < two_sided), "and strictly lower somewhere"
    assert abs((1 - achieved) - 0.05) < 0.01, f"level was {1 - achieved}"


# ---------------------------------------------------------------------------
# Batch sizing and setup reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n1,n2,m",
    [
        (1, 100_000, 10),  # huge sample, few landmarks: rows x n is the cost
        (2_000, 3_000, 50),
        (200, 300, None),  # full matrix
        (50, 50, 8),
    ],
)
@pytest.mark.parametrize("containment", [False, True])
def test_auto_batch_size_stays_within_the_memory_budget(n1, n2, m, containment):
    """No batch-scaling tensor may exceed the byte budget, whatever the shape.

    Every regime holds at least one (rows, n) tensor, so bounding that one is
    a necessary condition and does not restate the per-regime element counts.
    Sizing off the matrix product alone misses this entirely: n * m is small
    exactly when n is large and m is tiny."""
    prep, _, _ = _prepare_test(np.zeros((n1, 2)), np.zeros((n2, 2)), m, 0, containment)
    n = n1 + n2
    held = prep["batch_size"] * n * prep["ref"].dtype.itemsize
    assert held <= _BATCH_BYTES, f"a batch would hold {held / 2**30:.2f} GiB of (rows, n)"
    assert prep["batch_size"] >= 1


def test_containment_plot_reuses_the_test_setup(tmp_path, monkeypatch):
    """Asking for the plot must not re-run the allocation or the distance
    matrix. Doing so cost a second O(n*m*d) build, and -- because _as_rng
    passes a Generator through untouched -- drew landmarks from an already
    advanced stream, so the figure described a different landmark set than the
    statistic it was meant to explain."""
    import pted.utils as U
    from pted import pted_containment_test

    seen = []
    original = U._allocate
    monkeypatch.setattr(U, "_allocate", lambda *a, **k: seen.append(original(*a, **k)) or seen[-1])

    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((30, 5)) * 0.5, rng.standard_normal((80, 5))
    out = str(tmp_path / "containment.png")

    for label in ("Generator", "None"):
        seen.clear()
        pted_containment_test(
            x,
            y,
            permutations=50,
            n_landmarks=40,
            rng=np.random.default_rng(3) if label == "Generator" else None,
            pit_plot=out,
        )
        assert len(seen) == 1, f"rng={label}: allocated landmarks {len(seen)} times"
    assert os.path.exists(out)


# ---------------------------------------------------------------------------
# Distance histogram diagnostic
# ---------------------------------------------------------------------------


def test_distance_histogram_components_match_brute_force():
    """The bincount-by-class shortcut must agree with explicit block slicing,
    including dropping the self-pairs the statistic also drops."""
    from pted.utils import _component_bin_counts

    rng = np.random.default_rng(3)
    n, m, bins = 40, 12, 7
    columns = np.sort(rng.choice(n, size=m, replace=False))
    bidx = rng.integers(0, bins, size=(n, m)).astype(np.int32)
    bidx[columns, np.arange(m)] = bins  # self-pairs, excluded from every block
    u = (rng.random(n) < 0.4).astype(np.int32)

    xx, yy, xy = _component_bin_counts(bidx, bins, columns, u, rows_per_chunk=7)

    rows_x, cols_x = u.astype(bool), u[columns].astype(bool)
    want = lambda r, c: np.bincount(bidx[np.ix_(r, c)].ravel(), minlength=bins + 1)[:bins]
    assert np.array_equal(xx, want(rows_x, cols_x))
    assert np.array_equal(yy, want(~rows_x, ~cols_x))
    assert np.array_equal(xy, want(rows_x, ~cols_x) + want(~rows_x, cols_x))
    # the self-pairs went nowhere: every real entry is counted exactly once
    assert xx.sum() + yy.sum() + xy.sum() == n * m - m

    # chunking is an implementation detail, not a result
    for chunk in (1, 3, n, 2 * n):
        assert all(
            np.array_equal(a, b)
            for a, b in zip((xx, yy, xy), _component_bin_counts(bidx, bins, columns, u, chunk))
        )


@pytest.mark.parametrize("n1,n2,m", [(60, 90, None), (60, 90, 40)])
def test_distance_histogram_writes_a_file(tmp_path, n1, n2, m):
    """Both the pted trigger and the standalone entry point produce a figure,
    for the full matrix and for a landmark allocation."""
    import pted
    from pted.utils import distance_histogram

    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((n1, 3)), rng.standard_normal((n2, 3)) + 0.5

    direct = tmp_path / "direct.png"
    distance_histogram(x, y, str(direct), permutations=5, bins=12, n_landmarks=m, rng=0)
    assert direct.exists()

    triggered = tmp_path / "triggered.png"
    pval = pted.pted(
        x,
        y,
        permutations=20,
        n_landmarks=m,
        rng=0,
        distance_histogram=str(triggered),
        distance_permutations=5,
        distance_bins=12,
    )
    assert triggered.exists()
    assert 0.0 < pval <= 1.0

    # asking for the plot must not perturb the test it came from
    assert pval == pted.pted(x, y, permutations=20, n_landmarks=m, rng=0)


def test_distance_histogram_skips_when_the_matrix_is_gone(tmp_path):
    """The singleton allocation keeps only row sums, so the histogram has
    nothing to bin and says so rather than failing late or writing junk."""
    from pted.utils import distance_histogram

    rng = np.random.default_rng(0)
    out = tmp_path / "singleton.png"
    with pytest.warns(UserWarning, match="singleton"):
        distance_histogram(
            rng.standard_normal((1, 3)),
            rng.standard_normal((60, 3)),
            str(out),
            permutations=2,
            n_landmarks=12,
            rng=0,
        )
    assert not out.exists()


def test_distance_histogram_draws_the_final_bin(tmp_path, monkeypatch):
    """A `where="post"` step draws from x[i] to x[i+1], so a histogram must
    carry the right-hand edge and repeat the last height. Without that the
    final bin spans nothing and is silently dropped from the figure."""
    import matplotlib.pyplot as plt
    from pted.utils import distance_histogram

    captured = {}
    real_subplots = plt.subplots

    def spy(*args, **kwargs):
        fig, ax = real_subplots(*args, **kwargs)
        captured["ax"] = ax
        return fig, ax

    monkeypatch.setattr(plt, "subplots", spy)

    rng = np.random.default_rng(0)
    bins = 9
    distance_histogram(
        rng.standard_normal((40, 2)),
        rng.standard_normal((50, 2)),
        str(tmp_path / "bins.png"),
        permutations=3,
        bins=bins,
        rng=0,
    )

    lines = captured["ax"].lines
    assert len(lines) == 4, "three components plus the permuted median"
    for line in lines:
        xs, ys = line.get_xdata(), line.get_ydata()
        assert len(xs) == bins + 1, "the right-hand edge must be carried"
        assert len(ys) == bins + 1
        assert ys[-1] == ys[-2], "the final height repeats, or the last bin is not drawn"
        assert np.allclose(np.diff(xs), xs[1] - xs[0]), "edges are uniform"


def test_distance_histogram_batches_the_labels(tmp_path, monkeypatch):
    """Relabellings are drawn in batches summing to `permutations`, so the
    (rows, n) label block stays bounded however many are asked for."""
    import pted.utils as U

    drawn = []
    real_drawer = U._label_drawer

    def spy(prep, rng):
        draw = real_drawer(prep, rng)

        def wrapped(rows):
            drawn.append(rows)
            return draw(rows)

        return wrapped

    monkeypatch.setattr(U, "_label_drawer", spy)

    rng = np.random.default_rng(0)
    U.distance_histogram(
        rng.standard_normal((30, 2)),
        rng.standard_normal((40, 2)),
        str(tmp_path / "batched.png"),
        permutations=7,
        bins=6,
        batch_size=3,
        rng=0,
    )
    assert drawn == [3, 3, 1], f"expected an uneven 3+3+1 split, got {drawn}"

    drawn.clear()
    U.distance_histogram(
        rng.standard_normal((30, 2)),
        rng.standard_normal((40, 2)),
        str(tmp_path / "unbatched.png"),
        permutations=7,
        bins=6,
        rng=0,
    )
    assert sum(drawn) == 7, "an unset batch_size still draws exactly `permutations` rows"


# ---------------------------------------------------------------------------
# Alternate kernels and metrics (the MMD form of the test)
# ---------------------------------------------------------------------------


def _rbf_mmd2(x, y, sigma):
    """Unbiased MMD^2 with a Gaussian kernel, written out from the definition."""
    k = lambda a, b: np.exp(-(cdist(a, b) ** 2) / (2 * sigma**2))
    n1, n2 = len(x), len(y)
    Kxx, Kyy = k(x, x), k(y, y)
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    return Kxx.sum() / (n1 * (n1 - 1)) + Kyy.sum() / (n2 * (n2 - 1)) - 2 * k(x, y).mean()


def test_kernel_statistic_is_the_mmd():
    """A kernel passed to pted makes the statistic exactly 2 * MMD^2, scaled by
    the usual n1*n2/n. The sign matters more than the value: handing the raw
    similarity to `2c - s - l` would compute MINUS MMD^2, which a one-sided
    test ranks backwards while a two-sided one still rejects -- so the error
    would stay hidden until someone asked for the one-sided p-value."""
    from pted import kernels, pted as pted_test

    rng = np.random.default_rng(0)
    n1, n2 = 50, 70
    x, y = rng.standard_normal((n1, 3)), rng.standard_normal((n2, 3)) * 1.3 + 0.2
    sigma = float(np.median(cdist(np.vstack([x, y]), np.vstack([x, y]))))

    stat, _, _ = pted_test(
        x, y, permutations=0, return_all=True, rng=0, kernel=kernels.rbf(bandwidth=sigma)
    )
    expected = (n1 * n2 / (n1 + n2)) * 2.0 * _rbf_mmd2(x, y, sigma)
    assert np.isclose(stat, expected, rtol=1e-10), f"{stat} != {expected}"
    assert stat > 0, "the induced semimetric must keep the statistic pointing up"


def test_energy_kernel_alpha_one_is_the_default():
    """kernels.energy(1.0) induces rho = d, which is what pted does already."""
    from pted import kernels, pted as pted_test

    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((30, 2)), rng.standard_normal((40, 2)) + 0.5
    plain = pted_test(x, y, permutations=0, return_all=True, rng=0)[0]
    viak = pted_test(x, y, permutations=0, return_all=True, rng=0, kernel=kernels.energy(1.0))[0]
    assert np.isclose(plain, viak, rtol=1e-12)


@pytest.mark.parametrize(
    "kernel_factory",
    [lambda k: k.rbf(), lambda k: k.laplace(), lambda k: k.energy(0.5)],
)
@pytest.mark.parametrize("n_landmarks", [None, 25])
def test_kernels_keep_the_pvalue_valid(kernel_factory, n_landmarks):
    """Any kernel leaves the permutation test exact, with or without landmarks:
    the p-value is a rank among relabellings of one fixed matrix, so the
    geometry cannot disturb it. Values near the floor confirm the one-sided
    direction is right -- a sign flip would push them to 1."""
    from pted import kernels, pted as pted_test

    rng = np.random.default_rng(4)
    x = rng.standard_normal((45, 3))
    y = rng.standard_normal((55, 3)) * 2.0
    p = pted_test(
        x,
        y,
        permutations=299,
        rng=0,
        two_tailed=False,
        n_landmarks=n_landmarks,
        kernel=kernel_factory(kernels),
    )
    assert 0.0 < p <= 1.0
    assert p < 0.05, "a 2x spread difference should be detected by every kernel here"


def test_metric_replaces_the_distance_entirely():
    """Tier two: a callable standing in for cdist. Reproducing the Euclidean
    distance through it must reproduce the default answer exactly."""
    from pted import pted as pted_test

    rng = np.random.default_rng(5)
    x, y = rng.standard_normal((30, 4)), rng.standard_normal((40, 4)) + 0.6

    seen = []

    def euclidean(z, columns):
        seen.append((z.shape, columns.shape))
        return cdist(z, columns)

    plain = pted_test(x, y, permutations=99, rng=0, return_all=True)
    custom = pted_test(x, y, permutations=99, rng=0, return_all=True, metric=euclidean)
    assert np.isclose(plain[0], custom[0], rtol=1e-12)
    assert np.array_equal(plain[1], custom[1])
    assert seen and seen[0][0] == (70, 4), "the metric sees the pooled sample, not the labels"


def test_metric_shape_is_checked():
    """A metric that returns the wrong shape fails immediately and says so,
    rather than producing a plausible number from a misaligned matrix."""
    from pted import pted as pted_test

    rng = np.random.default_rng(6)
    x, y = rng.standard_normal((10, 2)), rng.standard_normal((12, 2))
    with pytest.raises(ValueError, match="one row per pooled point"):
        pted_test(x, y, permutations=4, rng=0, metric=lambda z, c: cdist(z, c)[:-1])


def test_non_radial_kernel_is_rejected():
    """The elementwise hook can only express kernels that are a function of
    distance alone. One that is not gives different values at zero distance,
    which is detectable, so say so instead of silently using the first."""
    from pted import pted as pted_test

    rng = np.random.default_rng(8)
    x, y = rng.standard_normal((15, 2)), rng.standard_normal((18, 2))
    with pytest.raises(ValueError, match="distance alone"):
        pted_test(x, y, permutations=4, rng=0, kernel=lambda D: D + np.arange(D.shape[1]))


def test_kernel_bandwidth_is_validated():
    """A degenerate sample makes the median heuristic zero; that is a clear
    error, not a division by zero deep in the kernel."""
    from pted import kernels, pted as pted_test

    identical = np.zeros((20, 3))
    with pytest.raises(ValueError, match="median pairwise distance is zero"):
        pted_test(identical, identical, permutations=4, rng=0, kernel=kernels.rbf())
    with pytest.raises(ValueError, match="strictly between 0 and 2"):
        kernels.energy(2.0)


def test_diagnostics_accept_the_same_geometry(tmp_path):
    """The plots take kernel/metric too, so a figure cannot quietly describe
    Euclidean distance while the test it illustrates used a kernel."""
    from pted import kernels
    from pted.utils import containment_pit_plot, distance_histogram

    rng = np.random.default_rng(9)
    x, y = rng.standard_normal((25, 3)), rng.standard_normal((35, 3)) * 1.5
    hist, pit = tmp_path / "hist.png", tmp_path / "pit.png"
    distance_histogram(x, y, str(hist), permutations=4, bins=10, kernel=kernels.rbf(), rng=0)
    containment_pit_plot(x, y, str(pit), kernel=kernels.rbf(), rng=0)
    assert hist.exists() and pit.exists()
