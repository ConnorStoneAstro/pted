from tqdm.auto import trange
from typing import Union, Optional
import numpy as np

from .utils import (
    permutation_energy_test as _energy_test,
    _prepare_test,
    _permutation_distribution,
    _draw_containment_pit,
    _draw_distance_histogram,
    _as_rng,
    two_tailed_p,
    confidence_alert,
    simulation_based_calibration_histogram,
    pit_plot as _pit_plot,
)

__all__ = ["pted", "pted_coverage_test", "pted_containment_test"]


def pted(
    x,
    y,
    permutations: int = 1000,
    return_all: bool = False,
    n_landmarks: Optional[int] = None,
    two_tailed: bool = True,
    prog_bar: bool = False,
    batch_size: Optional[int] = None,
    rng=None,
    distance_histogram: Optional[str] = None,
    distance_permutations: int = 200,
    distance_bins: int = 50,
    kernel=None,
    metric=None,
) -> Union[float, tuple[float, np.ndarray, float]]:
    """
    Two sample null hypothesis test using a permutation test on the energy
    distance (Euclidean).

    A "two sample test" is a statistical test that compares two samples to
    determine if they come from the same distribution. The null hypothesis is
    that the two samples come from the same distribution. A permutation test is
    a non-parametric test that compares a test statistic (in this case, the
    energy distance) to that same statistic computed on random re-shuffling
    (permutations) of the data. Under the null hypothesis, x and y were drawn
    from the same distribution so test statistic should be randomly distributed
    among the permutation statistics. If the test statistic is significantly
    larger than the permuted statistics, the p-value will be very small. Before
    running pted, you should choose a threshold at which you will reject the
    null. for example, if you choose a threshold of 0.01, you will reject the
    null hypothesis if the p-value is less than 0.01. However, note that in this
    case you will reject the null 1% of the time even if the null is true. This
    is a trade-off between false positives and false negatives.

    Here is a pseudo-code description of the algorithm:
        test_stat = energy_distance(x, y)
        permute_stats = []
        for i in range(permutations):
            z = concatenate(x, y)
            z = shuffle(z)
            x, y = z[:nx], z[nx:]
            permute_stats.append(energy_distance(x, y))
        p = sum(permute_stats > test_stat)
        return (1 + p) / (1 + permutations)

    The energy distance is computed with the within-group means taken over
    distinct pairs, excluding the zero self-pairs. This makes the statistic an
    unbiased estimator of the population energy distance, so it may come out
    slightly negative when x and y are drawn from the same distribution (and
    strongly negative when they are more alike than chance allows, e.g. shared
    samples). Only its rank among the permuted statistics matters.

    Example
    -------
        import numpy as np
        from pted import pted

        # Generate two samples from the same distribution
        x = np.random.normal(size=(100, 10))
        y = np.random.normal(size=(100, 10))

        p = pted(x, y)

        print(f"p-value: {p}") # expect p in U(0,1)

    Parameters
    ----------
        x (Union[np.ndarray, Tensor, jax.Array]): first set of samples. Shape (N, *D)
        y (Union[np.ndarray, Tensor, jax.Array]): second set of samples. Shape (M, *D)
        permutations (int): number of permutations to run. This determines how
            accurately the p-value is computed.
        return_all (bool): if True, return the test statistic and the permuted
            statistics with the p-value. If False, just return the p-value.
            The permuted statistics are ``permutations`` random draws, or the
            whole permutation subgroup when that is smaller (see the note
            below), so check its length rather than assuming.
            bool (default: False)
        n_landmarks (Optional[int]): if not None, estimate the energy distance
            from a rectangular distance matrix instead of the full pairwise
            matrix. ``n_landmarks`` points are drawn from the pooled sample as
            "landmarks", and only the distance from every sample to each
            landmark is computed, so the cost drops from ``O(n^2 d)`` to
            ``O(n m d)`` for ``m = n_landmarks``. Worth it only for
            ``m << n``. A value covering the whole pooled sample, or None,
            runs the exact full-matrix computation.
        two_tailed (bool): if True, compute a two-tailed p-value. This is useful
            if you want to reject the null hypothesis when x and y are either
            too similar or too different. Default is True.
        prog_bar (bool): if True, show a progress bar to track the progress
            of permutation tests. Default is False.
        batch_size (Optional[int]): number of permutations evaluated per matrix
            product. Larger values are faster (especially on GPU) at
            ``O(batch_size * n)`` extra memory. None picks a size that keeps a
            batch to a few million elements.
        rng: seed, ``np.random.Generator``, or None to draw from the global
            numpy state, so ``np.random.seed`` still controls reproducibility.
        distance_histogram (Optional[str]): if given, the path to save a
            diagnostic plot of the three pairwise-distance distributions the
            energy distance is built from, against a permuted null band. Shows
            *where* two samples differ, not just that they do. See
            :func:`pted.utils.distance_histogram`.
        distance_permutations (int): relabellings behind that plot's null
            band; 0 omits the band. Each costs a pass over the distance
            matrix, so this is far smaller than ``permutations``.
        distance_bins (int): histogram bins for that plot.
        kernel (Optional[Callable]): a positive-definite kernel ``k(d)`` of
            the distances, which turns this into an MMD test with that kernel
            -- same exactness, same landmarks, different geometry.
            ``pted.kernels`` supplies ready ones (``rbf``, ``laplace``,
            ``energy``); None keeps the Euclidean energy distance. Pass the
            *similarity*, not a distance: MMD and the energy distance are one
            statistic with opposite signs, so the semimetric ``2(k(0) - k(d))``
            is formed internally, which is what keeps a one-sided p-value
            pointing the right way. Only radial kernels fit here; see
            ``metric``.
        metric (Optional[Callable]): ``f(z, z_columns) -> (n, m)``, replacing
            Euclidean distance outright -- a non-radial kernel, a learned
            embedding, a distance on objects that are not vectors. Must return
            a semimetric, so a general kernel ``k`` goes in as
            ``k(a,a) + k(b,b) - 2 k(a,b)``. It is handed the pooled sample and
            never the labels, so whatever it computes, the p-value stays exact.

    Note
    ----
        The full test builds the ``(n, n)`` distance matrix in ``O(n^2 d)``
        time, where n is the pooled sample size and d the dimension. Each
        permutation then costs ``O(n^2)``, though permutations are evaluated in
        batches as a single matrix product rather than one at a time. For large
        datasets this gets unwieldy, so landmarks are recommended: only a
        rectangular ``(n, m)`` matrix of distances to ``m`` landmark points is
        built, in ``O(n m d)`` time, and each permutation costs ``O(n m)``.

        Landmarks keep the p-value exact. Permutations are drawn from the
        subgroup that holds the landmark set fixed, shuffling labels within
        the landmarks and within their complement but never between, so the
        observed labelling is exchangeable with the permuted ones. The test
        simply becomes less sensitive as ``m`` shrinks: the null spread grows
        like ``sqrt(n / m)``, so the detectable energy distance scales as
        ``(n m)^-0.5`` rather than ``n^-1``.

        The one thing landmarks do cost is p-value resolution, and it bites
        hardest when one group holds a single point (the per-simulation test
        inside ``pted_coverage_test``). That lone point is kept out of the
        landmark set, so the subgroup reaches only ``n - m`` distinct label
        assignments and the smallest attainable p-value is about ``1 / (n - m)``
        however many permutations are drawn. Landmarks are for ``m << n``: at
        ``m = n / 2`` the rectangular matrix saves a factor of two over the
        exact test, which does not pay for the lost sensitivity. A ``PermutationResolutionWarning`` is raised
        when the reachable set is too small to resolve the p-value requested.
        When the permutation subgroup has no more than ``permutations``
        members, PTED walks the whole group instead of sampling it. That is
        both cheaper and exact: sampling a small group keeps redrawing the
        observed labelling, and every such tie inflates the p-value under the
        ``>=`` convention. In that case the returned array of permuted
        statistics holds ``reference_size - 1`` entries rather than
        ``permutations``.
    """
    assert type(x) == type(y), f"x and y must be of the same type, not {type(x)} and {type(y)}"
    assert len(x.shape) >= 2, f"x must be at least 2D, not {x.shape}"
    assert len(y.shape) >= 2, f"y must be at least 2D, not {y.shape}"
    assert (
        x.shape[1:] == y.shape[1:]
    ), f"x and y samples must have the same shape (past first dim), not {x.shape} and {y.shape}"
    x = x.reshape(x.shape[0], -1)
    y = y.reshape(y.shape[0], -1)

    # A landmark count covering the whole pooled sample lands in the exact
    # full-matrix regime, so there is no separate branch for it here.
    # Prepared once and used twice, so the diagnostic shows the same landmarks
    # and the same distance matrix the statistic was computed from.
    prep, alloc, rng = _prepare_test(x, y, n_landmarks, rng, False, kernel, metric)
    test, permute = _permutation_distribution(prep, alloc, permutations, prog_bar, batch_size, rng)

    if distance_histogram is not None:
        _draw_distance_histogram(
            prep,
            alloc,
            len(x),
            distance_histogram,
            distance_permutations,
            distance_bins,
            batch_size,
            rng,
        )

    # Compute p-value. The null set is `permutations` random draws, or the
    # whole permutation subgroup when that is smaller, so count what came back
    # rather than what was asked for.
    n_null = len(permute)
    if two_tailed:
        q = 2 * min(np.sum(permute >= test), np.sum(permute <= test))
        q = min(q, n_null)
    else:
        q = np.sum(permute >= test)

    pval = (1.0 + q) / (1.0 + n_null)

    if return_all:
        return test, permute, pval
    return pval


def pted_containment_test(
    x,
    y,
    permutations: int = 1000,
    return_all: bool = False,
    n_landmarks: Optional[int] = None,
    prog_bar: bool = False,
    batch_size: Optional[int] = None,
    rng=None,
    pit_plot: Optional[str] = None,
    pit_confidence: float = 0.95,
    pit_threshold: float = 0.05,
    kernel=None,
    metric=None,
) -> Union[float, tuple[float, np.ndarray, float]]:
    """
    One-sided test of whether ``y`` covers ``x``.

    Where :func:`pted` asks "are these the same distribution?", this asks the
    weaker, directional question "does x sit inside y?". A sample drawn from a
    tighter distribution than y passes; one that spreads beyond y, sits off to
    one side of it, or throws a few points clear of it, fails. The null is the
    composite hypothesis that x is no more peripheral than y, so a small
    p-value is evidence that x is *not* contained.

    Note this is **not** symmetric: ``pted_containment_test(x, y)`` and
    ``pted_containment_test(y, x)`` ask different questions and will usually
    give different answers. That is the point of it.

    How it works
    ------------
        Pool the samples and give every point a *depth*: its mean distance to
        the points labelled y. Peripheral points have large depth. Each point
        of x then carries the p-value of the single-point energy test against
        y -- exactly the per-simulation test inside
        :func:`pted_coverage_test` -- namely the fraction of y points at least
        as peripheral as it is. Those are aggregated with the same
        ``-2 sum log p`` that the coverage test uses, and the aggregate is
        calibrated by permutation rather than against a chi-squared, because
        the per-point p-values share y and so are correlated.

        The energy distance itself cannot answer this question. It is symmetric
        in x and y, so it is just as large when x is *tighter* than y as when x
        is broader; a one-tailed energy test rejects 99.8% of the time on a
        sample that is perfectly contained. Averaging the depths does not help
        either -- the average collapses to the cross term, which is invariant
        under swapping x and y. The comparison against y's own depth
        distribution is what carries the direction.

    Example
    -------
        import numpy as np
        from pted import pted_containment_test

        y = np.random.normal(size=(500, 10))
        inside = np.random.normal(size=(100, 10)) * 0.5
        outside = np.random.normal(size=(100, 10)) * 1.6

        print(pted_containment_test(inside, y))   # large: contained
        print(pted_containment_test(outside, y))  # small: not contained

    Parameters
    ----------
        x (Union[np.ndarray, Tensor, jax.Array]): the sample being tested for
            containment. Shape (N, *D)
        y (Union[np.ndarray, Tensor, jax.Array]): the sample that should
            contain it. Shape (M, *D)
        permutations (int): number of permutations to run.
        return_all (bool): if True, return the test statistic and the permuted
            statistics with the p-value. If False, just return the p-value.
        n_landmarks (Optional[int]): estimate depths from a rectangular
            distance matrix instead of the full pairwise one; see
            :func:`pted`. Both samples must keep at least one landmark.
        prog_bar (bool): if True, show a progress bar over permutations.
        batch_size (Optional[int]): permutations evaluated per matrix product.
        rng: seed, ``np.random.Generator``, or None to draw from the global
            numpy state.
        pit_plot (Optional[str]): if given, the path to save the companion
            diagnostic plot. Strongly recommended -- see the note below.
        pit_confidence (float): simultaneous level for that plot's upper
            bound. Default 0.95.
        pit_threshold (float): where the plot draws its vertical marker;
            x points left of it are more peripheral than all but that fraction
            of y. Default 0.05.
        kernel (Optional[Callable]): a positive-definite kernel ``k(d)`` of
            the distances, which turns this into an MMD test with that kernel
            -- same exactness, same landmarks, different geometry.
            ``pted.kernels`` supplies ready ones (``rbf``, ``laplace``,
            ``energy``); None keeps the Euclidean energy distance. Pass the
            *similarity*, not a distance: MMD and the energy distance are one
            statistic with opposite signs, so the semimetric ``2(k(0) - k(d))``
            is formed internally, which is what keeps a one-sided p-value
            pointing the right way. Only radial kernels fit here; see
            ``metric``.
        metric (Optional[Callable]): ``f(z, z_columns) -> (n, m)``, replacing
            Euclidean distance outright -- a non-radial kernel, a learned
            embedding, a distance on objects that are not vectors. Must return
            a semimetric, so a general kernel ``k`` goes in as
            ``k(a,a) + k(b,b) - 2 k(a,b)``. It is handed the pooled sample and
            never the labels, so whatever it computes, the p-value stays exact.

    Note
    ----
        **Read the plot as well as the p-value.** The Fisher aggregate
        ``-2 sum log p`` is a sum whose per-point floor is zero against a null
        mean of two, so a bulk of x that sits deep inside y banks slack that
        can hide a handful of points y cannot reach at all: 5% of x placed
        five sigma out went undetected in testing while every other failure
        mode was caught. Those escapees are obvious in
        :func:`pted.utils.containment_pit_plot`, where the curve lifts off the
        floor at the smallest p-value and runs above the band for the first
        decade, so pass ``pit_plot`` and look at it.

        The test is exact at the boundary of the null, where x and y share a
        distribution, and conservative inside it -- a genuinely contained x
        rejects far less often than the nominal rate, which is the correct
        behaviour for a one-sided composite null.

        It measures depth, not literal support. A tight cluster of x sitting in
        a low-density pocket well inside y's bulk counts as contained, because
        every one of its points is unremarkable in depth. If you need support
        containment rather than depth containment, this is the wrong tool.
    """
    assert type(x) == type(y), f"x and y must be of the same type, not {type(x)} and {type(y)}"
    assert len(x.shape) >= 2, f"x must be at least 2D, not {x.shape}"
    assert len(y.shape) >= 2, f"y must be at least 2D, not {y.shape}"
    assert (
        x.shape[1:] == y.shape[1:]
    ), f"x and y samples must have the same shape (past first dim), not {x.shape} and {y.shape}"
    x = x.reshape(x.shape[0], -1)
    y = y.reshape(y.shape[0], -1)

    # Prepared once and used twice: the plot describes the same landmarks and
    # the same distance matrix the statistic was computed from.
    prep, alloc, rng = _prepare_test(x, y, n_landmarks, rng, True, kernel, metric)
    test, permute = _permutation_distribution(prep, alloc, permutations, prog_bar, batch_size, rng)

    if pit_plot is not None:
        _draw_containment_pit(prep, pit_plot, pit_confidence, pit_threshold)

    # One-sided by construction: only an unusually large aggregate is evidence
    # that x reaches outside y.
    pval = (1.0 + np.sum(permute >= test)) / (1.0 + len(permute))
    if return_all:
        return test, permute, pval
    return pval


def pted_coverage_test(
    g,
    s,
    permutations: int = 1000,
    warn_confidence: Optional[float] = 1e-3,
    return_all: bool = False,
    n_landmarks: Optional[int] = None,
    sbc_histogram: Optional[str] = None,
    sbc_bins: Optional[int] = None,
    pit_plot: Optional[str] = None,
    pit_confidence: float = 0.95,
    prog_bar: bool = False,
    batch_size: Optional[int] = None,
    rng=None,
    kernel=None,
    metric=None,
) -> Union[float, tuple[np.ndarray, np.ndarray, float]]:
    """
    Coverage test using a permutation test on the energy distance (Euclidean).

    A "coverage test" is a statistical test that determines if the posterior
    samples (s) cover the ground truth samples (g) with the correct uncertainty.
    By "correct uncertainty" we mean that any region R which contains a% of the
    posterior samples should contain the ground truth g with a% probability. A
    posterior s which is "overconfident" will have very little variability in
    it's samples, therefore the ground truth g will tend to be far off from the
    samples in relative terms. This will lead to a low p-value. A posterior s
    which is "underconfident" will have too much variability in it's samples,
    therefore the ground truth g will be enclosed too well within the
    distribution of samples. This will lead to a high p-value. The null
    hypothesis is that the posterior samples cover the ground truth samples with
    the correct uncertainty. If the null hypothesis is true, the p-value will be
    distributed as U(0,1).

    To perform this test, we compute the pted p-value for each simulation
    independently. We then compute the p-value under the null hypothesis that
    the pted p-values are distributed as U(0,1). This is done by computing the
    chi-squared statistic of the p-values (which for U(0,1) means chi2 = -2 *
    log(p)). The total p-value is then computed as 1 - chi2_cdf(sum(chi2), 2 *
    n_sims). Note, that because p is computed with a finite number of
    iterations, it is possible that p=0 in which case log(p) = -inf. To handle
    this, we set p=1/n_permutations. This is essentially the smallest p-value
    estimate reasonable for n_permutations.


    Example Usage
    ----------------
        import numpy as np
        from pted import pted_coverage_test

        # Generate mock ground truth samples (n_simulations, n_dimensions)
        g = np.random.normal(size=(100, 10))

        # Generate mock posterior samples (n_samples, n_simulations, n_dimensions)
        s = np.random.normal(size=(200, 100, 10))

        p = pted_coverage_test(g, s)

        print(f"p-value: {p}") # expect p in U(0,1)


    Parameters
    ----------
        g (Union[np.ndarray, Tensor, jax.Array]): Ground truth samples. Shape (n_sims, *D)
        s (Union[np.ndarray, Tensor, jax.Array]): Posterior samples. Shape (n_samples, n_sims, *D)
        permutations (int): number of permutations to run. This determines how
            accurately the p-value is computed.
        return_all (bool): if True, return the test statistic and the permuted
            statistics with the p-value. If False, just return the p-value. bool
            (default: False)
        n_landmarks (Optional[int]): if not None, estimate the energy distance
            from a rectangular distance matrix instead of the full pairwise
            matrix. ``n_landmarks`` points are drawn from the pooled sample as
            "landmarks", and only the distance from every sample to each
            landmark is computed, so the cost drops from ``O(n^2 d)`` to
            ``O(n m d)`` for ``m = n_landmarks``. Worth it only for
            ``m << n``. A value covering the whole pooled sample, or None,
            runs the exact full-matrix computation.
        sbc_histogram (Optional[str]): If given, the path/filename to save a
            Simulation-Based-Calibration histogram.
        sbc_bins (Optional[int]): If given, force the histogram to have the provided
            number of bins. Otherwise, select an appropriate size: ~sqrt(N).
        pit_plot (Optional[str]): If given, the path/filename to save a
            Probability Integral Transform (PIT) plot. The plot shows the
            empirical CDF of the per-simulation p-values against the expected
            uniform CDF (1:1 diagonal), together with a shaded KS confidence
            band built from the exact null of the p-values. Deviations
            outside the band indicate that the p-values are not uniformly
            distributed. Default is None (no plot saved).
        pit_confidence (float): Confidence level for the PIT plot's band.
            Default is 0.95 (95%). Only used when ``pit_plot`` is not None.
        prog_bar (bool): If True, show a progress bar to track the progress
            of simulations. Default is False.
        batch_size (Optional[int]): number of permutations evaluated per matrix
            product. Larger values are faster (especially on GPU) at
            ``O(batch_size * n)`` extra memory. None picks a size that keeps a
            batch to a few million elements.
        rng: seed, ``np.random.Generator``, or None to draw from the global
            numpy state, so ``np.random.seed`` still controls reproducibility.
        kernel (Optional[Callable]): a positive-definite kernel ``k(d)`` of
            the distances, which turns this into an MMD test with that kernel
            -- same exactness, same landmarks, different geometry.
            ``pted.kernels`` supplies ready ones (``rbf``, ``laplace``,
            ``energy``); None keeps the Euclidean energy distance. Pass the
            *similarity*, not a distance: MMD and the energy distance are one
            statistic with opposite signs, so the semimetric ``2(k(0) - k(d))``
            is formed internally, which is what keeps a one-sided p-value
            pointing the right way. Only radial kernels fit here; see
            ``metric``.
        metric (Optional[Callable]): ``f(z, z_columns) -> (n, m)``, replacing
            Euclidean distance outright -- a non-radial kernel, a learned
            embedding, a distance on objects that are not vectors. Must return
            a semimetric, so a general kernel ``k`` goes in as
            ``k(a,a) + k(b,b) - 2 k(a,b)``. It is handed the pooled sample and
            never the labels, so whatever it computes, the p-value stays exact.

    Note
    ----
        The full test builds the ``(n, n)`` distance matrix in ``O(n^2 d)``
        time, where n is the pooled sample size and d the dimension. Each
        permutation then costs ``O(n^2)``, though permutations are evaluated in
        batches as a single matrix product rather than one at a time. For large
        datasets this gets unwieldy, so landmarks are recommended: only a
        rectangular ``(n, m)`` matrix of distances to ``m`` landmark points is
        built, in ``O(n m d)`` time, and each permutation costs ``O(n m)``.

        Landmarks keep the p-value exact. Permutations are drawn from the
        subgroup that holds the landmark set fixed, shuffling labels within
        the landmarks and within their complement but never between, so every
        normalising constant in the statistic is a constant and the observed
        labelling is exchangeable with the permuted ones. The test simply
        becomes less sensitive as ``m`` shrinks: the null spread grows like
        ``sqrt(n / m)``, so the detectable energy distance scales as
        ``(n m)^-0.5`` rather than ``n^-1``.

        The one thing landmarks do cost is p-value resolution, and it bites
        hardest when one group holds a single point (the per-simulation test
        inside ``pted_coverage_test``). That lone point is kept out of the
        landmark set, so the subgroup reaches only ``n - m`` distinct label
        assignments and the smallest attainable p-value is about ``1 / (n - m)``
        however many permutations are drawn. Landmarks are for ``m << n``: at
        ``m = n / 2`` the rectangular matrix saves a factor of two over the
        exact test, which does not pay for the lost sensitivity. A ``PermutationResolutionWarning`` is raised
        when the reachable set is too small to resolve the p-value requested.
        When the permutation subgroup has no more than ``permutations``
        members, PTED walks the whole group instead of sampling it. That is
        both cheaper and exact: sampling a small group keeps redrawing the
        observed labelling, and every such tie inflates the p-value under the
        ``>=`` convention. In that case the returned array of permuted
        statistics holds ``reference_size - 1`` entries rather than
        ``permutations``.
    """
    nsamp, nsim, *_ = s.shape
    assert nsim > 0, "need some simulations to run test, got 0 simulations"
    assert (
        g.shape == s.shape[1:]
    ), f"g and s must have the same shape (past first dim of s), not {g.shape} and {s.shape}"
    s = s.reshape(nsamp, nsim, -1)
    g = g.reshape(1, nsim, -1)

    # Coerce once, so the generator's state advances across simulations. Passing
    # a bare seed straight through would hand every simulation the same
    # permutation draws.
    rng = _as_rng(rng)

    test_stats = []
    permute_stats = []
    pvals = []
    for i in trange(nsim, disable=not prog_bar):
        test, permute, p = pted(
            g[:, i],
            s[:, i],
            permutations=permutations,
            return_all=True,
            two_tailed=False,
            n_landmarks=n_landmarks,
            batch_size=batch_size,
            rng=rng,
            kernel=kernel,
            metric=metric,
        )
        test_stats.append(test)
        permute_stats.append(permute)
        pvals.append(p)
    test_stats = np.array(test_stats)  # (nsim,)
    permute_stats = np.stack(permute_stats)  # (nsim, npermute)
    pvals = np.array(pvals)

    # Simulation-Based-Calibration histogram
    if sbc_histogram is not None:
        ranks = np.sum(test_stats[:, None] >= permute_stats, axis=1) / permute_stats.shape[1]
        simulation_based_calibration_histogram(ranks, sbc_histogram, bins=sbc_bins)

    # Probability Integral Transform (PIT) plot
    if pit_plot is not None:
        # Under H0 a p-value of (1 + q) / (1 + n_null) is uniform on that many
        # lattice points, so the band can be built from the exact null.
        _pit_plot(
            pvals,
            pit_plot,
            confidence=pit_confidence,
            lattice=permute_stats.shape[1] + 1,
        )

    # Compute p-value
    if nsim == 1:
        return pvals[0]
    chi2 = np.sum(-2 * np.log(pvals))
    if warn_confidence is not None and warn_confidence is not False:
        confidence_alert(chi2, 2 * nsim, warn_confidence)

    p = two_tailed_p(chi2, 2 * nsim)

    if return_all:
        return test_stats, permute_stats, p
    return p
