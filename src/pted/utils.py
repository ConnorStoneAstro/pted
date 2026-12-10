"""Backend-agnostic machinery for the permutation test on the energy distance.

The pooled sample is ``z = [x; y]`` of size ``n = n1 + n2``. Rather than the
full ``n x n`` distance matrix of Szekely & Rizzo (2004), the test may be run
on a rectangular ``n x m`` matrix ``D = cdist(z, z[landmarks])``, where
``landmarks`` indexes ``m`` points drawn from the pooled sample. Every sample
is measured against those ``m`` landmarks and no other distance is computed:
``O(n * m)`` distances and ``O(n * m)`` work per permutation rather than
``O(n^2)``. Setting ``m = n`` recovers the exact full-matrix test, so both
live in one code path. This is the Nystrom-style subsampling familiar from
kernel methods, applied to the energy distance.

Validity
--------
Permutations are always confined to the subgroup ``S_L x S_{L^c}``, where ``L``
is the landmark set: labels are shuffled within the landmark positions and
within their complement, never across. Since ``sigma(L) = L`` identically, the
landmark set is invariant and the test is exact conditional on ``L``. This is
what licenses choosing ``L`` by design (balanced, or aligned with the group
structure). The one requirement is that ``L`` must not be chosen using the data
values -- sample positions and group labels are fine, but maximin, k-means or
leverage selection would break the argument. "Landmark" here means only "a
point everything is measured against", never "a point picked for importance".

Landmark allocation
-------------------
Dispatched on ``n_small = min(n1, n2)``:

``full``
    ``m >= n``. Every point is a landmark, ``S_L x S_{L^c}`` is the full
    symmetric group, and the statistic is the exact energy distance.

``singleton``
    ``n_small == 1``. Its within-group mean is identically zero (a single point
    has no within-group pairs), so keeping it out of ``L`` costs nothing and
    lets its label roam over ``L^c``: ``n - m`` distinct assignments.

``small_group_in_L``
    ``n_small <= m // 2``. ``L`` holds ALL of the small group plus
    ``m - n_small`` from the large group. Every permuted small group is then a
    subset of ``L``, so every within-small-group distance appears in ``D`` and
    that term is computed exactly rather than subsampled.

``proportional``
    Otherwise. ``n_small_landmarks ~ m * n_small / n``, and both within-group
    terms are subsampled.

Cost
----
Null spread grows like ``sqrt(n / m)``, so the detectable energy distance
scales as ``(n * m)^{-1/2}`` versus ``n^{-1}`` for the full test: the detection
threshold degrades as one over the square root of the compute. See Janson
(1984) on incomplete U-statistics.

Landmarks come straight out of p-value resolution in the ``singleton`` regime,
where the reference set is ``n - m``. Keep ``m`` well under ``n / 2`` in any
case: at ``m = n / 2`` the rectangular matrix saves only a factor of two over
the exact test, which is not worth the lost sensitivity. Landmarks are for
``m << n``.

Block means exclude the zero self-pairs, making the statistic unbiased for the
population energy distance. It can therefore be negative under H0, like
unbiased distance covariance. Only its rank among the permutations matters.
"""

from itertools import combinations, islice, product
from math import comb
from typing import Optional
from warnings import warn

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import chi2 as chi2_dist, binom
from tqdm.auto import tqdm

try:
    import torch
except ImportError:

    class torch:
        __version__ = "null"
        Tensor = np.ndarray


try:
    import jax
    import jax.numpy as jnp
    from jax import jit
except ImportError:
    jax = None
    jnp = None
    jit = lambda *a, **k: lambda f: f  # type: ignore


__all__ = (
    "is_torch_tensor",
    "is_jax_array",
    "permutation_energy_test",
    "PermutationResolutionWarning",
    "two_tailed_p",
    "confidence_alert",
    "simulation_based_calibration_histogram",
    "pit_plot",
    "containment_pit_plot",
    "distance_histogram",
    "hdp_coverage_test",
)


def is_torch_tensor(o):
    t = type(o)
    return (
        hasattr(t, "__module__")
        and t.__module__.startswith("torch")
        and hasattr(o, "device")
        and hasattr(o, "dtype")
        and hasattr(o, "shape")
    )


def is_jax_array(o):
    if jax is None:
        return False
    return isinstance(o, jax.Array)


def _backend(x) -> str:
    if is_torch_tensor(x):
        return "torch"
    if is_jax_array(x):
        return "jax"
    return "numpy"


def _concatenate(arrays, backend: str):
    if backend == "torch":
        return torch.cat(arrays, dim=0)
    if backend == "jax":
        return jnp.concatenate(arrays, axis=0)
    return np.concatenate(arrays, axis=0)


def _all_finite(z, backend: str) -> bool:
    if backend == "torch":
        return bool(torch.all(torch.isfinite(z)))
    if backend == "jax":
        return bool(jnp.all(jnp.isfinite(z)))
    return bool(np.all(np.isfinite(z)))


def _to_numpy(x, backend: str) -> np.ndarray:
    if backend == "torch":
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _asarray_like(x, ref, backend: str):
    """Move ``x`` onto the device and dtype of ``ref``."""
    if backend == "torch":
        return torch.as_tensor(x, dtype=ref.dtype, device=ref.device)
    if backend == "jax":
        return jnp.asarray(x, dtype=ref.dtype)
    return np.asarray(x, dtype=ref.dtype)


def _take_along0(a, idx, backend: str):
    """Gather ``a`` along axis 0 with per-column indices."""
    if backend == "torch":
        return torch.take_along_dim(a, idx, dim=0)
    if backend == "jax":
        return jnp.take_along_axis(a, idx, axis=0)
    return np.take_along_axis(a, idx, axis=0)


def _log(a, backend: str):
    if backend == "torch":
        return torch.log(a)
    if backend == "jax":
        return jnp.log(a)
    return np.log(a)


def _exp(a, backend: str):
    if backend == "torch":
        return torch.exp(a)
    if backend == "jax":
        return jnp.exp(a)
    return np.exp(a)


def _median(a, backend: str) -> float:
    """Median of every entry, as a plain float -- one scalar, so no device cost."""
    if backend == "torch":
        return float(torch.median(a))
    if backend == "jax":
        return float(jnp.median(a))
    return float(np.median(a))


def _index_like(idx, ref, backend: str):
    """Move an integer index array onto the device of ``ref``."""
    if backend == "torch":
        return torch.as_tensor(idx, dtype=torch.long, device=ref.device)
    if backend == "jax":
        return jnp.asarray(idx)
    return np.asarray(idx)


@jit
def _jax_cdist(x, y):
    return jax.vmap(lambda xi: jnp.linalg.norm(xi - y, ord=2.0, axis=-1))(x)


def _cdist(a, b, backend: str):
    if backend == "torch":
        return torch.cdist(a, b, p=2.0)
    if backend == "jax":
        return _jax_cdist(a, b)
    return cdist(a, b, metric="euclidean")


def _zero_self_pairs(D, landmarks, backend: str):
    """Set ``D[landmarks[k], k] = 0``, the entries pairing a point with itself.

    Called after ``D`` has been shifted by a constant, to restore the property
    that a point is at distance zero from itself. Self-pairs are excluded from
    every pair count, so leaving them shifted would bias the block means.

    Only positional self-pairs are touched. A genuine duplicate point elsewhere
    in the sample is a real pair at distance zero and stays counted. This also
    scrubs the ~1e-7 that ``torch.cdist`` leaves on the diagonal once it
    switches to its matmul-based algorithm.
    """
    k = np.arange(len(landmarks))
    if backend == "jax":
        return D.at[jnp.asarray(landmarks), jnp.asarray(k)].set(0.0)
    D[_index_like(landmarks, D, backend), _index_like(k, D, backend)] = 0.0
    return D


def _as_rng(rng) -> np.random.Generator:
    """Coerce ``rng`` to a numpy ``Generator``.

    ``None`` seeds a fresh generator from the legacy global state, so that
    ``np.random.seed(...)`` still controls reproducibility for callers who
    rely on it. An existing ``Generator`` is returned untouched, so a caller
    that has already coerced its own argument can pass the result down without
    reseeding anything.
    """
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng(np.random.randint(0, 2**32, dtype=np.uint32))
    return np.random.default_rng(rng)


class PermutationResolutionWarning(UserWarning):
    """The permutation group is too small to resolve the requested p-value."""


# Budgets for the automatic batch size, each bounding a different resource:
# the memory the batch-scaling tensors hold at once, and the work one batch
# does between progress updates.
_BATCH_BYTES = 2**30
_BATCH_ELEMENTS = 2**30


def _reference_size(n: int, n_landmarks: int, n_small: int, n_small_landmarks: int):
    """How many distinct labellings the subgroup ``S_L x S_{L^c}`` reaches.

    It places ``n_small_landmarks`` of the small-group labels among the
    landmarks and the rest among the ``n - n_landmarks`` other positions,
    independently, so the count is the product of two binomials.

    Only smallness matters -- the number is either a handful, in which case the
    p-value resolution is limited and the caller needs to know, or it is
    astronomical. Returns ``inf`` for the latter rather than spending the
    arithmetic on an integer nobody reads.
    """
    total = 1
    for size, small in (
        (n_landmarks, n_small_landmarks),
        (n - n_landmarks, n_small - n_small_landmarks),
    ):
        if min(small, size - small) > 50:
            return float("inf")
        total *= comb(size, small)
    return total


# --------------------------------------------------------------- allocation


def _allocate(n1: int, n2: int, n_landmarks: int, rng) -> dict:
    """Pick the allocation for this landmark count.

    The two branches describe genuinely different things -- a landmark set and
    its subgroup, or no landmark set at all -- so they return different keys.
    ``regime`` says which, and is what everything downstream dispatches on.
    """
    if n_landmarks >= n1 + n2:
        return _allocate_full(n1, n2)
    return _allocate_landmarks(n1, n2, n_landmarks, rng)


def _allocate_full(n1: int, n2: int) -> dict:
    """Every point is a landmark: the classical exact permutation test.

    There is no landmark set to hold fixed, so ``S_L x S_{L^c}`` is the whole
    symmetric group and the subgroup restriction is vacuous. The distance
    matrix is square and symmetric, which the statistic exploits. Nothing
    downstream needs a landmark index, a landmark count or a column gather, so
    this allocation does not carry any.
    """
    n = n1 + n2
    n_small = min(n1, n2)
    return {
        "regime": "full",
        "small_idx": np.arange(n1) if n1 <= n2 else n1 + np.arange(n2),
        "n_small": n_small,
        "n_large": max(n1, n2),
        # every position is free, so the group reaches every way of choosing
        # which n_small of the n labels belong to the small group
        "reference_size": _reference_size(n, n, n_small, n_small),
    }


def _allocate_landmarks(n1: int, n2: int, n_landmarks: int, rng) -> dict:
    """Choose which pooled-sample points serve as landmarks.

    The landmarks are the ``n_landmarks`` points every sample is measured
    against: they supply the columns of the rectangular distance matrix ``D``.
    Selection uses only group sizes and positions, never the data values, which
    together with the restricted permutation group is what keeps the test exact.

    Assumes ``2 <= n_landmarks < n1 + n2`` and that both samples are non-empty;
    :func:`permutation_energy_test` checks that before calling.

    Dispatched on the smaller group:

    ``singleton``
        ``n_small == 1``. A lone point has no within-group pairs, so keeping it
        out of ``L`` costs nothing and lets its label roam over the
        ``n - n_landmarks`` positions outside.

    ``small_group_in_L``
        ``n_small <= n_landmarks // 2``. ``L`` holds ALL of the small group, so
        every permuted small group is still a subset of ``L`` and its
        within-group distances are all present -- that term is exact rather
        than subsampled.

    ``proportional``
        Otherwise. The landmarks are split between the groups in proportion to
        their sizes, and both within-group terms are subsampled.
    """
    n = n1 + n2
    n_small, n_large = min(n1, n2), max(n1, n2)
    x_is_small = n1 <= n2
    small_idx = np.arange(n1) if x_is_small else n1 + np.arange(n2)
    large_idx = n1 + np.arange(n2) if x_is_small else np.arange(n1)

    if n_small == 1:
        landmarks = rng.choice(large_idx, size=n_landmarks, replace=False)
        regime, n_small_landmarks = "singleton", 0
    elif n_small <= n_landmarks // 2:
        landmarks = np.concatenate(
            [small_idx, rng.choice(large_idx, size=n_landmarks - n_small, replace=False)]
        )
        regime, n_small_landmarks = "small_group_in_L", n_small
    else:
        n_small_landmarks = int(
            np.clip(
                round(n_landmarks * n_small / n),
                max(1, n_landmarks - n_large),
                min(n_small, n_landmarks - 1),
            )
        )
        landmarks = np.concatenate(
            [
                rng.choice(small_idx, size=n_small_landmarks, replace=False),
                rng.choice(large_idx, size=n_landmarks - n_small_landmarks, replace=False),
            ]
        )
        regime = "proportional"

    return {
        "landmarks": np.sort(landmarks),
        "regime": regime,
        "small_idx": small_idx,
        "n_small": n_small,
        "n_large": n_large,
        "n_small_landmarks": n_small_landmarks,
        "n_large_landmarks": n_landmarks - n_small_landmarks,
        "n_landmarks": n_landmarks,
        "reference_size": _reference_size(n, n_landmarks, n_small, n_small_landmarks),
    }


def _landmark_columns(z, alloc: dict, backend: str):
    """The points every sample is measured against, i.e. the columns of ``D``.

    All of them in the full regime, the chosen landmark subset otherwise.
    """
    if alloc["regime"] == "full":
        return z
    return z[_index_like(alloc["landmarks"], z, backend)]


def _self_pair_rows(alloc: dict, n: int):
    """The pooled point each matrix column was measured against.

    Column ``k`` holds distances to that point, so ``D[rows[k], k]`` is the
    entry pairing it with itself -- zero distance, and excluded from every
    pair count.
    """
    return np.arange(n) if alloc["regime"] == "full" else alloc["landmarks"]


def _apply_kernel(D, kernel, self_pair_rows, backend: str):
    """Replace distances with the semimetric a positive-definite kernel induces.

    MMD and the energy distance are one statistic read with opposite signs:
    MMD^2 is ``k_xx + k_yy - 2 k_xy`` while the energy distance is
    ``2 rho_xy - rho_xx - rho_yy``. Passing a similarity straight in would
    therefore compute *minus* MMD^2 -- which a one-sided test ranks exactly
    backwards, and which a two-sided test still rejects, so the mistake would
    not show up until someone asked for the one-sided p-value.

    Converting first removes the trap. A kernel ``k`` induces the semimetric

        rho(a, b) = k(a, a) + k(b, b) - 2 k(a, b) = 2 (k(0) - k(d))

    for a kernel that depends only on distance, and the energy distance of
    ``rho`` is ``2 * MMD^2`` of ``k`` (Sejdinovic et al. 2013). Same ordering
    of the permutations, same p-value, correct sign, and every other part of
    the machinery -- landmarks, centring, the subgroup -- is untouched.

    ``k(0)`` is read off the self-pair entries instead of a second call, so a
    kernel that takes its bandwidth from the data settles on one bandwidth.
    """
    K = kernel(D)
    columns = np.arange(len(self_pair_rows))
    at_zero = _to_numpy(
        K[_index_like(self_pair_rows, K, backend), _index_like(columns, K, backend)],
        backend,
    )
    k0 = float(at_zero.flat[0])
    spread = float(np.ptp(at_zero))
    if spread > 1e-6 * max(abs(k0), 1.0):
        raise ValueError(
            "kernel must depend on distance alone: it has to return one value "
            f"for every zero distance, but k(0) varied by {spread:.3g} across "
            "the self-pairs. A kernel that is not radial -- polynomial, linear, "
            "anything on raw coordinates -- needs `metric` instead, returning "
            "the induced semimetric k(a,a) + k(b,b) - 2 k(a,b) directly."
        )
    return 2.0 * (k0 - K)


def _warn_reference_size(alloc: dict, permutations: int) -> None:
    """Warn when the permutation group cannot resolve the requested p-value.

    The observed labelling is itself a member of the group, so with only ``R``
    reachable assignments roughly one draw in ``R`` reproduces it exactly and
    the p-value is floored near ``1/R`` however many permutations are drawn.
    """
    reference = alloc["reference_size"]
    # In the full regime the reference set is fixed by the sample sizes alone,
    # so only flag it when it is degenerate. Everywhere else it is a
    # consequence of the landmark count, which the caller can act on.
    floor = 20 if alloc["regime"] == "full" else max(20, (permutations + 1) // 10)
    if reference >= floor:
        return

    if alloc["regime"] == "full":
        hint = "the samples are too small for a permutation test at this resolution"
    elif alloc["regime"] == "singleton":
        hint = (
            f"the small group holds a single point, so the reference set is "
            f"n - n_landmarks; use fewer landmarks (currently {alloc['n_landmarks']}), "
            f"well under half the pooled sample size"
        )
    else:
        hint = f"use more landmarks (currently {alloc['n_landmarks']}) or more samples"
    warn(
        PermutationResolutionWarning(
            f"the {alloc['regime']!r} allocation reaches only {reference:,} distinct "
            f"label assignments, so the smallest attainable p-value is about "
            f"{1.0 / reference:.3g} no matter how many permutations are drawn "
            f"({permutations} requested): {hint}."
        )
    )


def _label_drawer(prep: dict, rng):
    """Return ``draw(rows) -> (rows, n)`` small-group indicator matrices.

    Each part -- the landmark positions and their complement -- gets a
    uniformly random subset of the size the subgroup fixes, found by ranking
    uniform keys: the ``k`` smallest of ``|part|`` iid uniforms are a uniform
    random ``k``-subset. Ranking is what makes this a device operation, so the
    labels are built wherever the distance matrix lives rather than shuffled on
    the host and shipped over -- for large ``n`` that shuffle costs more than
    the matrix product it feeds, and no accelerator can help with it.

    The returned function carries the generator state, so successive calls
    continue the same stream. Which permutations that yields depends on how the
    run is batched; the test is exact either way, and a fixed ``rng`` with a
    fixed ``batch_size`` reproduces a run exactly.
    """
    backend, ref = prep["backend"], prep["ref"]
    n = prep["base_small"].size
    parts = [(_index_like(idx, ref, backend), k) for idx, k in prep["parts"] if k]

    if backend == "torch":
        gen = torch.Generator(device=ref.device)
        gen.manual_seed(int(rng.integers(0, 2**62)))

        def draw(rows):
            U = torch.zeros((rows, n), dtype=ref.dtype, device=ref.device)
            for idx, k in parts:
                keys = torch.rand(
                    (rows, idx.numel()), generator=gen, device=ref.device, dtype=ref.dtype
                )
                pick = torch.topk(keys, k, dim=1, largest=False, sorted=False).indices
                U.scatter_(1, idx[pick], 1.0)
            return U

    elif backend == "jax":
        key = jax.random.PRNGKey(int(rng.integers(0, 2**62)))

        def draw(rows):
            nonlocal key
            U = jnp.zeros((rows, n), dtype=ref.dtype)
            index = jnp.arange(rows)[:, None]
            for idx, k in parts:
                key, subkey = jax.random.split(key)
                keys = jax.random.uniform(subkey, (rows, int(idx.size)))
                U = U.at[index, idx[jax.lax.top_k(-keys, k)[1]]].set(1.0)
            return U

    else:

        def draw(rows):
            U = np.zeros((rows, n), dtype=ref.dtype)
            for idx, k in parts:
                keys = rng.random((rows, idx.size))
                pick = np.argpartition(keys, k - 1, axis=1)[:, :k]
                np.put_along_axis(U, idx[pick], U.dtype.type(1.0), axis=1)
            return U

    return draw


def _sampled_label_blocks(prep: dict, permutations: int, batch_size: int, rng):
    """Yield blocks of randomly drawn labels, ``permutations`` rows in total."""
    draw = _label_drawer(prep, rng)
    for start in range(0, permutations, batch_size):
        yield draw(min(batch_size, permutations - start))


def _enumerate_label_blocks(prep: dict, batch_size: int):
    """Yield blocks covering the whole subgroup, minus the observed labelling.

    The subgroup fixes how many small labels sit among the landmarks, so it is
    exactly: which of the landmark positions carry a small label, crossed with
    which of the remaining positions carry the rest. Dropping the observed
    assignment leaves ``reference_size - 1`` rows, so the caller's
    ``(1 + q) / (1 + len)`` becomes the exact rank of the observed statistic
    within the group -- no sampling, and no ties from redrawing the observed
    labelling.

    Only ever called when ``reference_size`` is small, so materialising the
    group a block at a time is cheap.
    """
    base = prep["base_small"]
    assignments = product(*(combinations(idx, k) for idx, k in prep["parts"]))
    while chunk := list(islice(assignments, batch_size)):
        U = np.zeros((len(chunk), base.size), dtype=base.dtype)
        for j, picks in enumerate(chunk):
            U[j, [i for pick in picks for i in pick]] = 1.0
        keep = np.any(U != base, axis=1)
        if keep.any():
            yield U[keep]


# ---------------------------------------------------------------- statistic
#
# The energy statistic is a fixed combination of three block means -- the mean
# cross-group distance and the two mean within-group distances:
#
#     E = (n_small * n_large / n) * (2 * cross - small - large)
#
# Each mean is a block of the distance matrix over its pair count, and every
# one of those counts is a constant: the subgroup S_L x S_{L^c} holds the
# per-group landmark counts fixed. So preparing a run means centring the
# matrix and recording the counts; evaluating a batch of labellings means
# forming the block sums and dividing.
#
# Writing u for a row of the (B, n) small-group indicator and v = u[landmarks]
# for its restriction to the landmark columns, each block sum is a bilinear
# form and one matrix product yields all four:
#
#     S_ss = u @ D @ v                 S_sl = u @ D @ 1 - S_ss
#     S_ls = v @ (1 @ D) - S_ss        S_ll = total - S_ss - S_sl - S_ls
#
# The three regimes differ in which of those blocks survive, by enough that
# each gets its own prepare/evaluate pair rather than a shared one with the
# differences hidden in coefficients.


def _prepare_statistic(D, alloc: dict, backend: str) -> dict:
    """Precompute everything constant across permutations, for this regime."""
    prepare = {"full": _prepare_full, "singleton": _prepare_singleton}
    return prepare.get(alloc["regime"], _prepare_landmarks)(D, alloc, backend)


def _centre(D, self_pair_rows, backend: str):
    """Centre ``D`` on its mean and put the self-pairs back to zero.

    In high dimension the pairwise distances concentrate far from zero and the
    uncentred block sums spend most of their significant digits on an offset
    that largely cancels, so centre before any reduction. ``self_pair_rows[k]``
    is the point that column ``k`` was measured against; those entries have to
    return to zero because the pair counts exclude them.

    Returns ``(D, offset, total)``. Add ``offset`` back to any block *mean*
    taken on the centred matrix to recover the mean on the real distances --
    the offset itself needs no precision, since it either cancels in
    ``2 * cross - small - large`` or multiplies a block that is genuinely
    absent. ``total`` is accumulated in float64 because its error does survive
    into the reported statistic.
    """
    offset = float(D.mean())
    D = _zero_self_pairs(D - offset, self_pair_rows, backend)
    total = float(_to_numpy(D.sum(1), backend).sum(dtype=np.float64))
    return D, offset, total


def _itemsize(a, backend: str) -> int:
    """Bytes per element of ``a``."""
    return a.element_size() if backend == "torch" else a.dtype.itemsize


def _auto_batch_size(ref, backend: str, row_elements: int, row_work: int) -> int:
    """Permutations per batch when the caller names none. Two caps, smaller wins.

    ``row_elements`` is how many array elements one permutation needs across
    the tensors an evaluator holds live at once, so the first cap is a direct
    byte budget on them. Sizing off the matrix product alone would miss it: a
    large sample against few landmarks -- which is exactly what landmarks are
    for -- looks cheap as ``n * m`` while the batch really carries ``rows * n``.

    ``row_work`` is the matrix-product cost of one permutation. Capping that
    keeps a single batch from running for minutes without touching the
    progress bar or giving the caller a chance to interrupt.
    """
    by_memory = _BATCH_BYTES // (row_elements * _itemsize(ref, backend))
    by_work = _BATCH_ELEMENTS // row_work
    return max(1, min(by_memory, by_work))


def _subgroup_parts(alloc: dict, n: int):
    """``(positions, how many carry the small label)`` per half of the subgroup.

    Those two counts are exactly what ``S_L x S_{L^c}`` holds fixed. The full
    regime has no ``L^c``, so it is one part spanning every position.
    """
    if alloc["regime"] == "full":
        return ((np.arange(n), alloc["n_small"]),)
    in_l = np.zeros(n, dtype=bool)
    in_l[alloc["landmarks"]] = True
    n_small_landmarks = alloc["n_small_landmarks"]
    return (
        (np.flatnonzero(in_l), n_small_landmarks),
        (np.flatnonzero(~in_l), alloc["n_small"] - n_small_landmarks),
    )


def _base_small(alloc: dict, n: int) -> np.ndarray:
    """The observed labelling, as a small-group indicator."""
    base = np.zeros(n)
    base[alloc["small_idx"]] = 1.0
    return base


# ----------------------------------------------------------- full matrix


def _prepare_full(D, alloc: dict, backend: str) -> dict:
    """``D`` is square and symmetric, so the column sums are the row sums."""
    n_small, n_large = alloc["n_small"], alloc["n_large"]
    n = n_small + n_large
    # the columns are the points themselves, so the self-pairs are the diagonal
    D, offset, total = _centre(D, np.arange(n), backend)
    return {
        "D": D,
        "ref": D,
        "parts": _subgroup_parts(alloc, n),
        "base_small": _base_small(alloc, n),
        "backend": backend,
        "offset": offset,
        "total": total,
        "scale": n_small * n_large / n,
        "n_small": n_small,
        "n_large": n_large,
        # per permutation: the drawn labels, u, W = u @ D, and the W * u
        # temporary, all (rows, n); the block sums that follow are scalars
        "batch_size": _auto_batch_size(D, backend, 4 * n, n * n),
        "evaluate": _evaluate_full,
    }


def _evaluate_full(prep: dict, U) -> np.ndarray:
    """Energy statistic for a batch of labellings, full symmetric matrix.

    Parameters
    ----------
        prep (dict): output of :func:`_prepare_full`.
        U (np.ndarray): ``(B, n)`` indicator of small-group membership.

    Returns
    -------
        ``(B,)`` numpy array of statistics.
    """
    backend, offset = prep["backend"], prep["offset"]
    n_small, n_large = prep["n_small"], prep["n_large"]
    u = _asarray_like(U, prep["D"], backend)

    W = u @ prep["D"]  # (B, n)
    S_ss = (W * u).sum(-1)
    S_sl = W.sum(-1) - S_ss
    # symmetry gives S_ls == S_sl, so there is no column-sum term to form
    S_ll = prep["total"] - S_ss - 2.0 * S_sl

    cross = S_sl / (n_small * n_large) + offset
    # A group of one point has no within-group pairs at all, so its mean is
    # zero on the real distances -- which is exactly where `offset` matters.
    small = 0.0 if n_small == 1 else S_ss / (n_small * (n_small - 1)) + offset
    large = 0.0 if n_large == 1 else S_ll / (n_large * (n_large - 1)) + offset

    stat = prep["scale"] * (2.0 * cross - small - large)
    return _to_numpy(stat, backend).astype(np.float64, copy=False)


# ------------------------------------------------------------- landmarks


def _prepare_landmarks(D, alloc: dict, backend: str) -> dict:
    """``D`` is rectangular, and all four blocks are subsampled over columns.

    Reached whenever the small group has landmarks of its own, which also
    means it holds at least two points: ``n_small == 1`` goes to the singleton
    pair below. ``n_large == 1`` forces ``n <= 2``, which is always full.
    """
    n_small, n_large = alloc["n_small"], alloc["n_large"]
    n_small_landmarks = alloc["n_small_landmarks"]
    n_large_landmarks = alloc["n_large_landmarks"]
    n, m = n_small + n_large, n_small_landmarks + n_large_landmarks
    D, offset, total = _centre(D, alloc["landmarks"], backend)
    return {
        "D": D,
        "ref": D,
        "col_sums": D.sum(0),
        "landmarks": _index_like(alloc["landmarks"], D, backend),
        "parts": _subgroup_parts(alloc, n),
        "base_small": _base_small(alloc, n),
        "backend": backend,
        "offset": offset,
        "total": total,
        "scale": n_small * n_large / n,
        # pairs behind each block: rows times landmark columns, self-pairs out
        "ss_pairs": n_small_landmarks * (n_small - 1),
        "sl_pairs": n_small * n_large_landmarks,
        "ls_pairs": n_large * n_small_landmarks,
        "ll_pairs": n_large_landmarks * (n_large - 1),
        # per permutation: the drawn labels and u at (rows, n), then v, W and
        # the W * v temporary at (rows, m)
        "batch_size": _auto_batch_size(D, backend, 2 * n + 3 * m, n * m),
        "evaluate": _evaluate_landmarks,
    }


def _evaluate_landmarks(prep: dict, U) -> np.ndarray:
    """Energy statistic for a batch of labellings, rectangular matrix.

    Parameters
    ----------
        prep (dict): output of :func:`_prepare_landmarks`.
        U (np.ndarray): ``(B, n)`` indicator of small-group membership.

    Returns
    -------
        ``(B,)`` numpy array of statistics.
    """
    backend, offset = prep["backend"], prep["offset"]
    u = _asarray_like(U, prep["D"], backend)
    v = u[:, prep["landmarks"]]  # the same indicator, restricted to the columns

    W = u @ prep["D"]  # (B, m)
    S_ss = (W * v).sum(-1)
    S_sl = W.sum(-1) - S_ss
    S_ls = v @ prep["col_sums"] - S_ss
    S_ll = prep["total"] - S_ss - S_sl - S_ls

    # The cross block is sampled in both orientations here, small rows against
    # large columns and large rows against small columns. They estimate the
    # same mean over different pairs, so average them.
    cross = 0.5 * (S_sl / prep["sl_pairs"] + S_ls / prep["ls_pairs"]) + offset
    small = S_ss / prep["ss_pairs"] + offset
    large = S_ll / prep["ll_pairs"] + offset

    stat = prep["scale"] * (2.0 * cross - small - large)
    return _to_numpy(stat, backend).astype(np.float64, copy=False)


# ------------------------------------------------------------- singleton


def _prepare_singleton(D, alloc: dict, backend: str) -> dict:
    """The small group is one point, deliberately kept out of the landmarks.

    With no small-group landmarks two of the four blocks vanish: ``S_ss`` and
    ``S_ls`` have no columns to sum over. The only quantity left that varies
    with the labelling is the row sum of whichever point carries the small
    label, so the matrix is reduced to its row sums here and never touched
    again -- there is no matrix product per permutation, only a dot product.
    """
    n_large = alloc["n_large"]
    n_large_landmarks = alloc["n_large_landmarks"]
    n = 1 + n_large
    D, offset, total = _centre(D, alloc["landmarks"], backend)
    row_sums = D.sum(1)
    return {
        "ref": row_sums,
        "row_sums": row_sums,
        "parts": _subgroup_parts(alloc, n),
        "base_small": _base_small(alloc, n),
        "backend": backend,
        "offset": offset,
        "total": total,
        "scale": n_large / n,
        # the one small point against every large landmark
        "sl_pairs": n_large_landmarks,
        "ll_pairs": n_large_landmarks * (n_large - 1),
        # per permutation: the drawn labels and u, nothing wider -- and a dot
        # product against the row sums rather than a matrix product
        "batch_size": _auto_batch_size(row_sums, backend, 2 * n, n),
        "evaluate": _evaluate_singleton,
    }


def _evaluate_singleton(prep: dict, U) -> np.ndarray:
    """Energy statistic for a batch of labellings, one-point small group.

    Parameters
    ----------
        prep (dict): output of :func:`_prepare_singleton`.
        U (np.ndarray): ``(B, n)`` indicator of small-group membership.

    Returns
    -------
        ``(B,)`` numpy array of statistics.
    """
    backend, offset = prep["backend"], prep["offset"]
    u = _asarray_like(U, prep["row_sums"], backend)

    S_sl = u @ prep["row_sums"]  # S_ss and S_ls are empty blocks
    S_ll = prep["total"] - S_sl

    cross = S_sl / prep["sl_pairs"] + offset
    small = 0.0  # one point, no within-group pairs: zero on the real distances
    large = S_ll / prep["ll_pairs"] + offset

    stat = prep["scale"] * (2.0 * cross - small - large)
    return _to_numpy(stat, backend).astype(np.float64, copy=False)


def _containment_curve(prep: dict, U):
    """``(B, n_y + 1)`` running count of x points at each step of the p lattice.

    The per-point p-values live on ``{1/(n_y+1), ..., 1}``, so their empirical
    CDF is fully described by how many x points have accumulated by each lattice
    step. One row per labelling.
    """
    backend, D = prep["backend"], prep["D"]
    Us = _asarray_like(U, D, backend)
    Xs = Us if prep["x_is_small"] else 1.0 - Us
    Vx = Xs if prep["landmarks"] is None else Xs[:, prep["landmarks"]]
    depth = (D @ (1.0 - Vx).T) / prep["n_y_landmarks"]
    order = (-depth).argsort(0)
    ranked_x = _to_numpy(_take_along0(Xs.T, order, backend), backend)
    ranked_y = _to_numpy(_take_along0((1.0 - Xs).T, order, backend), backend)

    n_y, rows = int(prep["n_y"]), ranked_x.shape[1]
    # y points at least as peripheral as each ranked point; this is the count
    # that turns into p = (1 + count) / (n_y + 1).
    above = ranked_y.cumsum(0).astype(np.int64)
    flat = above + np.arange(rows)[None, :] * (n_y + 1)
    hist = np.bincount(flat.ravel(), weights=ranked_x.ravel(), minlength=rows * (n_y + 1))
    return hist.reshape(rows, n_y + 1).cumsum(1)


def _prepare_containment(D, alloc: dict, backend: str, x_is_small: bool) -> dict:
    """Precompute for the containment statistic: is x peripheral within y?

    Every pooled point gets a *depth*, its mean distance to the y-labelled
    points; peripheral points have large depth. Each x point then carries the
    singleton energy p-value ``p_i = (1 + #{j in y : d_j >= d_i}) / (n_y + 1)``,
    and those are aggregated the way :func:`pted.pted_coverage_test` aggregates
    its per-simulation p-values, ``-2 sum log p_i``. Large means x sits further
    out than y does.

    Unlike the energy distance this is *not* symmetric in x and y, which is the
    whole point.
    """
    n = alloc["n_small"] + alloc["n_large"]
    full = alloc["regime"] == "full"
    m = n if full else len(alloc["landmarks"])
    # y is whichever group x is not.
    n_y = alloc["n_large"] if x_is_small else alloc["n_small"]
    self_pair_rows = _self_pair_rows(alloc, n)
    if full:  # every point is a column, so every y point is one
        n_y_landmarks = n_y
    else:
        n_y_landmarks = alloc["n_large_landmarks"] if x_is_small else alloc["n_small_landmarks"]
    if n_y_landmarks < 1:
        raise ValueError(
            "the containing sample has no landmarks, so depth is unestimable; "
            "use more landmarks or the full matrix"
        )

    # Ranks are invariant to a constant offset, but zeroing the self-pairs
    # still matters: a y point counting its own zero distance would look
    # artificially deep.
    D, _, _ = _centre(D, self_pair_rows, backend)

    return {
        "D": D,
        "ref": D,
        "parts": _subgroup_parts(alloc, n),
        "landmarks": None if full else _index_like(alloc["landmarks"], D, backend),
        "x_is_small": x_is_small,
        "n_y_landmarks": float(n_y_landmarks),
        "n_y": float(n_y),
        "base_small": _base_small(alloc, n),
        "backend": backend,
        # The widest path of the three: the depth ranking holds the labels,
        # the depths, the sort order, both ranked indicators and the p-values
        # at (rows, n) simultaneously, so it needs the tightest batches.
        "batch_size": _auto_batch_size(D, backend, 12 * n + 2 * m, n * m),
        "evaluate": _evaluate_containment,
    }


def _evaluate_containment(prep: dict, U) -> np.ndarray:
    """Fisher combination of per-point depth ranks, for a batch of labellings."""
    backend, D = prep["backend"], prep["D"]
    Us = _asarray_like(U, D, backend)
    Xs = Us if prep["x_is_small"] else 1.0 - Us  # (B, n) indicator of the x sample
    Vx = Xs if prep["landmarks"] is None else Xs[:, prep["landmarks"]]

    # Depth of every pooled point against each labelling's y set.
    depth = (D @ (1.0 - Vx).T) / prep["n_y_landmarks"]  # (n, B)

    # Rank by depth, most peripheral first; the running count of y points is
    # then #{j in y : d_j >= d_i} without ever materialising a comparison.
    order = (-depth).argsort(0)
    ranked_x = _take_along0(Xs.T, order, backend)
    ranked_y = _take_along0((1.0 - Xs).T, order, backend)
    p = (1.0 + ranked_y.cumsum(0)) / (prep["n_y"] + 1.0)

    stat = -2.0 * (ranked_x * _log(p, backend)).sum(0)
    return _to_numpy(stat, backend).astype(np.float64, copy=False)


# --------------------------------------------------------------- public API


def permutation_energy_test(
    x,
    y,
    permutations: int,
    n_landmarks: Optional[int] = None,
    prog_bar: bool = False,
    batch_size: Optional[int] = None,
    rng=None,
    containment: bool = False,
    kernel=None,
    metric=None,
) -> tuple[float, np.ndarray]:
    """Observed statistic and its permutation distribution.

    With ``containment=True`` the statistic is the depth-rank aggregate that
    asks whether x sticks out of y, rather than the symmetric energy distance
    that asks whether they differ at all. Everything else -- the landmark
    allocation, the subgroup, the enumeration -- is identical.

    Without ``n_landmarks`` this is the exact full-matrix test: the ``(n, n)``
    distance matrix is built once and the statistic is evaluated for batches of
    permutations as a bilinear form in the group indicator, so no distance is
    recomputed and no matrix is re-indexed. Asking for fewer landmarks switches to the rectangular
    ``(n, m)`` matrix, cutting the cost from ``O(n^2 d)`` to ``O(n m d)``;
    permutations are then confined to the subgroup that fixes the landmark
    set, which keeps the p-value exact. See the module docstring for the
    landmark allocation regimes and what they cost in p-value resolution.

    Works transparently with numpy arrays, torch tensors, and jax arrays.
    Distances and all matrix algebra stay on the backend that ``x`` and ``y``
    live on; only the label bookkeeping and the resulting statistics touch
    numpy.

    Parameters
    ----------
        x, y: samples, shape ``(n1, d)`` and ``(n2, d)``.
        permutations (int): number of permutations to draw.
        n_landmarks (Optional[int]): number of landmarks ``m``, the points
            every sample is measured against. None, or any value covering the
            whole pooled sample, runs the exact full-matrix test.
        prog_bar (bool): show a progress bar over permutations.
        batch_size (Optional[int]): permutations evaluated per matrix product.
            Larger is faster on GPU, at ``O(batch_size * n)`` extra memory.
            None picks the largest size that keeps the batch-scaling tensors
            within 1 GiB and one batch's matrix product bounded, so a run
            cannot allocate unboundedly whatever the sample shape.
        rng: seed, ``np.random.Generator``, or None to draw from the global
            numpy state (so ``np.random.seed`` still applies).
        kernel (Optional[Callable]): a positive-definite kernel ``k(d)`` of
            the distances, applied elementwise, turning the test into MMD with
            that kernel. Pass the *similarity* -- ``pted.kernels`` has ready
            ones -- not a distance: the semimetric it induces is formed here,
            which is what keeps the one-sided p-value pointing the right way.
            Only kernels that depend on distance alone (radial: RBF, Laplace)
            can be written this way; see ``metric`` for the rest.
        metric (Optional[Callable]): ``f(z, z_columns) -> (n, m)``, replacing
            the Euclidean distance entirely. Must return a semimetric, so a
            general kernel goes in as ``k(a,a) + k(b,b) - 2 k(a,b)``. It sees
            only the pooled sample, never the labels, which is what keeps the
            permutation test exact whatever it computes.

    Returns
    -------
        ``(test_stat, permute_stats)``, the observed statistic and an array of
        permuted statistics. That array holds ``permutations`` random draws --
        unless the subgroup has no more than ``permutations`` members, in which
        case it holds every one of them except the observed labelling
        (``reference_size - 1`` entries) and the resulting p-value is exact
        rather than sampled.
    """
    prep, alloc, rng = _prepare_test(x, y, n_landmarks, rng, containment, kernel, metric)
    return _permutation_distribution(prep, alloc, permutations, prog_bar, batch_size, rng)


def _prepare_test(
    x, y, n_landmarks: Optional[int], rng, containment: bool, kernel=None, metric=None
):
    """Everything that does not depend on the permutations.

    Validates the samples, picks the landmarks, builds the distance matrix and
    precomputes the statistic -- which is all of the expensive work, since the
    distance matrix is ``O(n * m * d)``. Split out from the permutation loop so
    that a caller wanting both a test and a diagnostic built from the *same*
    landmarks pays for it once; see :func:`containment_pit_plot`.

    ``kernel`` and ``metric`` redefine the geometry; see
    :func:`permutation_energy_test`. They compose, a custom metric first and
    the kernel on top of it, and both are applied here -- before any label is
    looked at -- so neither can disturb the permutation argument.

    Returns ``(prep, alloc, rng)``. The generator is the coerced one, already
    advanced past the landmark draw, so passing it on continues the stream.
    """
    if is_torch_tensor(x):
        assert torch.__version__ != "null", "PyTorch is not installed! try: `pip install torch`"
    if is_jax_array(x):
        assert jax is not None, "JAX is not installed! try: `pip install jax`"

    backend = _backend(x)
    z = _concatenate((x, y), backend)
    assert _all_finite(z, backend), "Input contains NaN or Inf!"

    n1, n2 = len(x), len(y)
    n = n1 + n2
    if min(n1, n2) < 1:
        raise ValueError(f"both samples need at least one point, got n1={n1}, n2={n2}")
    # More landmarks than points is just the full matrix.
    m = n if n_landmarks is None else min(int(n_landmarks), n)
    if m < 2:
        raise ValueError(f"need at least 2 landmarks, got n_landmarks={n_landmarks}")

    rng = _as_rng(rng)
    alloc = _allocate(n1, n2, m, rng)

    columns = _landmark_columns(z, alloc, backend)
    if metric is None:
        dmatrix = _cdist(z, columns, backend)
    else:
        dmatrix = metric(z, columns)
        if tuple(dmatrix.shape) != (n, len(columns)):
            raise ValueError(
                "metric must return one row per pooled point and one column per "
                f"landmark, so shape {(n, len(columns))}, got {tuple(dmatrix.shape)}"
            )
    if kernel is not None:
        dmatrix = _apply_kernel(dmatrix, kernel, _self_pair_rows(alloc, n), backend)
    assert _all_finite(dmatrix, backend), (
        "Distance matrix contains NaN or Inf! Consider normalizing values to be "
        "more stable (i.e. z-score norm)."
    )

    if containment:
        return _prepare_containment(dmatrix, alloc, backend, n1 <= n2), alloc, rng
    return _prepare_statistic(dmatrix, alloc, backend), alloc, rng


def _permutation_distribution(
    prep: dict, alloc: dict, permutations: int, prog_bar: bool, batch_size, rng
) -> tuple[float, np.ndarray]:
    """Evaluate the observed labelling and the permuted ones."""
    _warn_reference_size(alloc, permutations)
    evaluate = prep["evaluate"]
    test_stat = float(evaluate(prep, prep["base_small"][None, :])[0])
    assert np.isfinite(test_stat), "Observed statistic is not finite!"

    # Each preparer sized its own batches against the tensors its evaluator
    # holds live, so an unset batch_size is already bounded.
    batch_size = max(1, int(prep["batch_size"] if batch_size is None else batch_size))

    # Sampling more permutations than the subgroup has members just redraws the
    # observed labelling over and over, and every such tie inflates q under the
    # >= convention. Below that point, walking the whole group is both exact
    # and cheaper.
    if alloc["reference_size"] <= permutations:
        n_null = int(alloc["reference_size"]) - 1
        blocks = _enumerate_label_blocks(prep, batch_size)
    else:
        n_null = permutations
        blocks = _sampled_label_blocks(prep, permutations, batch_size, rng)

    permute_stats = np.empty(n_null, dtype=np.float64)
    done = 0
    with tqdm(total=n_null, disable=not prog_bar) as bar:
        for U in blocks:
            size = len(U)
            permute_stats[done : done + size] = evaluate(prep, U)
            done += size
            bar.update(size)
    assert done == n_null, f"produced {done} null statistics, expected {n_null}"

    return test_stat, permute_stats


def two_tailed_p(chi2, df):
    p_left = chi2_dist.cdf(chi2, df)
    p_right = chi2_dist.sf(chi2, df)
    return 2 * min(p_left, p_right)


class OverconfidenceWarning(UserWarning):
    """Warning for overconfidence in chi-squared test results."""


class UnderconfidenceWarning(UserWarning):
    """Warning for underconfidence in chi-squared test results."""


def confidence_alert(chi2, df, level):

    left_tail = chi2_dist.cdf(chi2, df)
    right_tail = chi2_dist.sf(chi2, df)

    if left_tail < level:
        warn(
            UnderconfidenceWarning(
                f"Chi^2 of {chi2:.2e} for degrees of freedom {df} indicates underconfidence (left tail p-value {left_tail:.2e} < {level:.2e})."
            )
        )
    elif right_tail < level:
        warn(
            OverconfidenceWarning(
                f"Chi^2 of {chi2:.2e} for degrees of freedom {df} indicates overconfidence (right tail p-value {right_tail:.2e} < {level:.2e})."
            )
        )


def simulation_based_calibration_histogram(ranks, saveto, bins=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warn("No SBC histogram generated! Please install matplotlib.")
        return

    if bins is None:
        bins = max(5, int(np.sqrt(len(ranks))))

    hist, bins = np.histogram(ranks, range=(0, 1), bins=bins)
    plt.bar(
        bins[:-1],
        hist,
        width=np.diff(bins),
        align="edge",
        facecolor="#A34F4F",
        edgecolor="#7F0606",
    )
    q = binom.ppf([0.16, 0.5, 0.84], len(ranks), 1 / len(bins))
    plt.axhline(q[1], color="k", alpha=0.5)
    plt.fill_between(
        [bins[0], bins[-1]], [q[0], q[0]], [q[2], q[2]], color="grey", linewidth=0, alpha=0.5
    )
    plt.xlabel("Rank")
    plt.ylabel("Count")
    plt.xlim([bins[0], bins[-1]])
    plt.title("Simulation-Based-Calibration Histogram")
    plt.savefig(saveto, bbox_inches="tight")
    plt.close()


def _lattice_counts(pvals, t):
    """``N_k = #{p <= t_k}`` for each evaluation point, for one or many rows."""
    p = np.atleast_2d(pvals)
    rows, k = p.shape[0], len(t)
    flat = np.searchsorted(t, p, side="left") + np.arange(rows)[:, None] * k
    return np.cumsum(np.bincount(flat.ravel(), minlength=rows * k).reshape(rows, k), axis=1)


def _band_bounds(local, eta):
    """Counts whose local level clears ``eta``, per evaluation point.

    ``local[k]`` is a lower tail min'd with an upper tail, so it rises then
    falls and the set is a contiguous interval of counts.
    """
    inside = local > eta
    lower = np.argmax(inside, axis=1)
    return lower, lower + inside.sum(axis=1) - 1


def _band_accept_probability(t, n, lower, upper):
    """``P(lower_k <= N_k <= upper_k for every k)`` under the null, exactly.

    The counting process is Markov: given ``N_k = j`` the other ``n - j``
    p-values are iid on ``(t_k, 1]``, so the increment is
    ``Binomial(n - j, rho_k)`` with ``rho_k = (F0(t_k+1) - F0(t_k)) / (1 -
    F0(t_k))``. Pushing the distribution of ``N_k`` forward through those
    transitions, zeroing everything outside the interval at each step, leaves
    exactly the probability of never having escaped. No simulation needed.
    """
    f = binom.pmf(np.arange(n + 1), n, t[0])
    f[: lower[0]] = 0.0
    f[upper[0] + 1 :] = 0.0
    for k in range(len(t) - 1):
        rho = 1.0 if t[k] >= 1.0 else (t[k + 1] - t[k]) / (1.0 - t[k])
        j = np.arange(lower[k], upper[k] + 1)
        j_next = np.arange(lower[k + 1], upper[k + 1] + 1)
        step = binom.pmf(j_next[None, :] - j[:, None], (n - j)[:, None], rho)
        nxt = np.zeros(n + 1)
        nxt[lower[k + 1] : upper[k + 1] + 1] = f[lower[k] : upper[k] + 1] @ step
        f = nxt
    return float(f.sum())


def _lattice_band(n, lattice, confidence, max_points=512, one_sided=False):
    """Simultaneous ECDF band built from the known null of the p-values.

    The ECDF only moves where the p-values can actually land, so this works
    with the counts there rather than with order statistics:

        N_k = #{i : p_i <= t_k}  ~  Binomial(n, F0(t_k))    exactly

    Every evaluation point gets the same two-sided *local* level ``eta``,
    chosen as large as it can be while the probability of *any* count escaping
    its interval stays within ``1 - confidence``. The ECDF then leaves the band
    with at most that probability under H0, so "pokes out of the band" reads as
    "reject", simultaneously over the whole curve. The boundary follows the
    real ``n F0(t) (1 - F0(t))`` variance of the count and pinches to nothing
    at both corners, rather than holding one constant half-width across the
    plot.

    Working with counts rather than order statistics is what lets this handle
    *discrete* p-values: ties are exactly what a binomial count expects,
    whereas the Beta distribution of an order statistic assumes they never
    happen.

    Everything here is exact -- both the escape probability, via
    :func:`_band_accept_probability`, and the search for ``eta``, which is a
    bisection over the finitely many local levels the table can take. There is
    no simulation and no seed.

    Because the null is discrete the attainable levels are discrete too, so the
    band is generally a little conservative; the level it actually achieves is
    returned rather than assumed.

    Parameters
    ----------
        n (int): number of p-values.
        lattice (Optional[int]): ``L`` if the p-values are uniform on
            ``{1/L, 2/L, ..., 1}`` under H0, as permutation p-values are. None
            for a continuous null.
        confidence (float): target simultaneous confidence level.
        max_points (int): cap on evaluation points. A finer lattice is checked
            on an evenly spaced subset, which stays valid and costs a little
            power.
        one_sided (bool): constrain only from above, spending the whole error
            budget on the upper edge. For a composite null where the ECDF is
            expected to sit low, a lower edge would flag the healthy case.

    Returns
    -------
        ``(t, lower, upper, local, achieved)``: evaluation points, the allowed
        ECDF range at each as a fraction of ``n``, the table of local levels
        ``local[k, j]`` for count ``j`` at point ``k``, and the exact
        simultaneous level the band achieves.
    """
    if lattice is None:
        points = min(max_points, max(200, 20 * n))
        t = np.arange(1, points + 1) / points
    else:
        lattice = int(lattice)
        k = (
            np.arange(1, lattice + 1)
            if lattice <= max_points
            else np.unique(np.round(np.linspace(1, lattice, max_points)).astype(int))
        )
        t = k / lattice

    # F0(t_k) = t_k for both nulls; the lattice only changes where we may look.
    j = np.arange(n + 1)
    cdf = binom.cdf(j[None, :], n, t[:, None])  # P(N_k <= j)
    tail = np.empty_like(cdf)
    tail[:, 0] = 1.0
    tail[:, 1:] = 1.0 - cdf[:, :-1]  # P(N_k >= j)
    local = tail if one_sided else np.minimum(cdf, tail)

    # Raising eta tightens every interval, so the acceptance probability falls
    # monotonically: bisect for the largest eta that still clears the target.
    candidates = np.unique(local)
    lo, hi = -1, len(candidates)  # lo = -1 means "eta below every level"
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _band_accept_probability(t, n, *_band_bounds(local, candidates[mid])) >= confidence:
            lo = mid
        else:
            hi = mid
    eta = float(candidates[lo]) if lo >= 0 else -np.inf

    lower, upper = _band_bounds(local, eta)
    return t, lower / n, upper / n, local, _band_accept_probability(t, n, lower, upper)


def pit_plot(pvals, saveto, confidence=0.95, lattice=None):
    """Create a Probability Integral Transform (PIT) plot.

    Plots the empirical CDF of the provided p-values against the expected CDF
    for a uniform distribution (the 1:1 diagonal), inside a shaded band that
    the ECDF stays wholly within with probability ``confidence`` if the
    p-values really are uniform. Any excursion outside the band rejects that
    null at significance ``1 - confidence`` -- and the band is *simultaneous*,
    so it is the whole curve being read at once, not each point separately.

    The band is built from the exact null distribution of the p-values. The
    ECDF only moves where the p-values can land, so rather than constraining
    order statistics it constrains the counts there,
    ``N_k = #{p_i <= t_k} ~ Binomial(n, F0(t_k))``, giving every point the same
    local level and taking that level as large as the target simultaneous level
    allows. The boundary follows the real ``n F0(t) (1 - F0(t))`` variance of
    the count and pinches to nothing at both corners, so it is far tighter
    where miscalibrated p-values pile up -- at n = 100 it is half the width of
    a Kolmogorov-Smirnov band at t = 0.05 -- while giving up about 12% near the
    median. Worth roughly 1.2x the power of KS against skewed p-values and 2x
    against U-shaped or over-central ones.

    Pass ``lattice=L`` when the p-values are uniform on ``{1/L, ..., 1}`` under
    H0, as permutation p-values are; ``pted_coverage_test`` supplies it
    automatically. Because the band constrains counts rather than order
    statistics, ties are exactly what it expects, and it holds its level on
    lattices as coarse as ``L = 151`` where an order-statistic band would
    reject 60% of valid p-value sets.

    Both the escape probability and the search for the local level are exact,
    so the band is deterministic and its achieved level is known rather than
    estimated -- it is annotated on the plot alongside the worst local level
    the data reached and its simultaneous p-value.

    Parameters
    ----------
        pvals (array-like): Array of p-values in [0, 1].
        saveto (str): File path where the plot will be saved. The format is
            inferred from the file extension (e.g. ".pdf", ".png").
        confidence (float): Confidence level for the band. Default is 0.95
            (95%), i.e. the ECDF escapes it 5% of the time under the null.
        lattice (Optional[int]): ``L`` if the p-values are uniform on
            ``{1/L, ..., 1}`` under H0. None treats them as continuous, which
            over-rejects if they are in fact discrete -- a warning fires if
            they look it.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warn("No PIT plot generated! Please install matplotlib.")
        return

    pvals = np.asarray(pvals, dtype=float).ravel()
    n = len(pvals)
    if n < 2:
        warn("PIT plot requires at least 2 p-values. Skipping.")
        return

    sorted_pvals = np.sort(pvals)
    ecdf = np.arange(1, n + 1) / n

    if lattice is None and n - len(np.unique(sorted_pvals)) >= 3:
        warn(
            f"{n - len(np.unique(sorted_pvals))} of the {n} p-values are duplicates, so they "
            f"are discrete, but no lattice was given. Pass lattice=L (permutation p-values "
            f"from B permutations are uniform on L = B + 1 points) so the band is built from "
            f"the right null; treating them as continuous over-rejects."
        )

    t, lower, upper, local, achieved = _lattice_band(n, lattice, confidence)
    counts = _lattice_counts(sorted_pvals, t)[0]
    worst = float(local[np.arange(len(t)), counts].min())
    # The simultaneous p-value is the probability of any point reaching a local
    # level this small, which is one minus the acceptance probability at that
    # threshold -- the same exact recursion that calibrated the band.
    band_pval = 1.0 - _band_accept_probability(t, n, *_band_bounds(local, worst))

    fig, ax = plt.subplots()
    ax.fill_between(
        t,
        lower,
        upper,
        step="post",
        color="grey",
        alpha=0.3,
        linewidth=0,
        label=f"{achieved:.1%} simultaneous band"
        + ("" if lattice is None else f", lattice of {int(lattice)}"),
    )
    curve_label = f"Empirical CDF (worst local level={worst:.2g}, p={band_pval:.3f})"

    ax.plot([0, 1], [0, 1], "k--", alpha=0.8, label="Expected (Uniform)")
    ax.step(
        np.concatenate([[0], sorted_pvals, [1]]),
        np.concatenate([[0], ecdf, [1]]),
        where="post",
        color="#A34F4F",
        label=curve_label,
    )
    ax.set_xlabel("p-value")
    ax.set_ylabel("Empirical CDF")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_title("Probability Integral Transform (PIT) Plot")
    ax.legend()
    fig.savefig(saveto, bbox_inches="tight")
    plt.close(fig)


def containment_pit_plot(
    x,
    y,
    saveto,
    confidence: float = 0.95,
    threshold: float = 0.05,
    n_landmarks: Optional[int] = None,
    kernel=None,
    metric=None,
    rng=None,
):
    """Diagnostic plot for :func:`pted.pted_containment_test`.

    Plots the empirical CDF of the per-point depth p-values -- one step per
    point of x -- against two reference marks, on a logarithmic p axis because
    the whole diagnostic lives at the left edge.

    The **upper bound** is the one-sided simultaneous ceiling for ``n1``
    p-values that really are uniform, the same construction the ordinary PIT
    plot uses, with the lower edge dropped. Only the upper edge is meaningful
    here: the null is composite, and a genuinely contained x has *deeper*
    points than y, so its p-values run large and its curve is expected to sit
    well below any uniform reference. That is why the diagonal is not drawn.

    The **vertical line** marks ``threshold``: x points to its left are more
    peripheral than all but that fraction of y.

    Read them together rather than as a decision rule. A curve that climbs
    above the bound near the floor means x has points where y essentially
    cannot reach -- the failure the Fisher aggregate in
    :func:`pted.pted_containment_test` is blind to, since a deeply covered bulk
    banks enough slack in ``-2 sum log p`` to hide a few escapees. But plenty of
    curves cross the bound harmlessly: a tight x concentrates its p-values at
    one value, so its ECDF is a step, and wherever that step lands it will
    cross a bound drawn for a spread-out sample. Judgement is required, and
    that is deliberate -- how much of x may sit how far out is a question about
    your model, not about the arithmetic.

    Parameters
    ----------
        x, y: the samples, as passed to
            :func:`pted.pted_containment_test`. Shape ``(n1, d)``, ``(n2, d)``.
        saveto (str): file path; the format follows the extension.
        confidence (float): simultaneous level for the upper bound.
        threshold (float): where to draw the vertical marker.
        n_landmarks: as for :func:`pted.pted_containment_test`.
        kernel, metric: as for :func:`pted.pted`. Pass whatever the test was
            given, or the figure describes a different geometry than the test.
        rng: seed, ``np.random.Generator``, or None. Only picks the landmarks.
    """
    prep, _, _ = _prepare_test(x, y, n_landmarks, rng, True, kernel, metric)
    _draw_containment_pit(prep, saveto, confidence, threshold)


def _draw_containment_pit(prep: dict, saveto, confidence: float, threshold: float):
    """Draw the containment PIT plot from an already-prepared statistic.

    Takes ``prep`` rather than the samples so that a caller which has just run
    the test can reuse it: the distance matrix and the landmark choice are then
    literally the same objects the statistic was computed from, rather than an
    independent redraw that would describe a different landmark set.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warn("No containment PIT plot generated! Please install matplotlib.")
        return

    n_y = int(prep["n_y"])
    n1 = prep["base_small"].size - n_y  # x is whichever group y is not
    observed = _containment_curve(prep, prep["base_small"][None, :])[0] / n1

    # Under H0 the depth p-values are uniform on the (n_y + 1)-point lattice,
    # so the ordinary lattice band applies -- upper edge only.
    t, _, upper, _, achieved = _lattice_band(n1, n_y + 1, confidence, one_sided=True)
    at = np.round(t * (n_y + 1)).astype(int) - 1

    lattice = np.arange(1, n_y + 2) / (n_y + 1)
    fig, ax = plt.subplots()
    ax.step(
        t,
        upper,
        where="post",
        color="#40658f",
        linestyle="--",
        linewidth=1.4,
        label=f"{achieved:.0%} upper bound, uniform p",
    )
    ax.axvline(
        threshold,
        color="#555555",
        linestyle=":",
        linewidth=1.4,
        label=f"p = {threshold:g}",
    )
    ax.step(lattice, observed, where="post", color="#A34F4F", linewidth=2.4, label="x points")
    ax.set_xscale("log")
    ax.set_xlim([lattice[0] / 1.6, 1.0])
    ax.set_ylim([0, 1])
    ax.set_xlabel("depth p-value of an x point  (log scale)")
    ax.set_ylabel("fraction of x")
    ax.set_title("Containment check")
    ax.legend(loc="upper left")
    fig.savefig(saveto, bbox_inches="tight")
    plt.close(fig)


def _component_bin_counts(bidx, bins, columns, u, rows_per_chunk):
    """Bin counts of the three energy-distance components for one labelling.

    ``u`` is the 0/1 x-membership of every pooled point and ``u[columns]`` is
    the same membership for the matrix columns, so every entry of the matrix
    falls into one of four classes. Encoding the class into the bin index lets
    a single ``bincount`` pass count all four at once, which is far cheaper
    than taking four boolean-mask copies of the matrix per permutation.
    """
    v = u[columns]
    stride = bins + 1  # the extra slot swallows the self-pairs
    counts = np.zeros(4 * stride, dtype=np.int64)
    for start in range(0, len(u), rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        cls = u[rows, None] + 2 * v[None, :]
        counts += np.bincount((bidx[rows] + stride * cls).ravel(), minlength=4 * stride)
    counts = counts.reshape(4, stride)[:, :bins]
    #      class 3 = x row and x column,  0 = y row and y column,  1 | 2 = cross
    return counts[3], counts[0], counts[1] + counts[2]


def _as_density(counts, width):
    """Normalise bin counts to a density, so unequal sample sizes compare."""
    total = counts.sum()
    return counts / (total * width) if total else np.zeros(len(counts))


def _draw_distance_histogram(prep, alloc, n1, saveto, permutations, bins, batch_size, rng):
    """Draw the distance histogram from an already-prepared statistic."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warn("No distance histogram generated! Please install matplotlib.")
        return
    if "D" not in prep:
        # The singleton preparer keeps only the row sums, and rightly so: a
        # one-point sample has no within-group distances to show anyway.
        warn(
            "No distance histogram generated! The 'singleton' landmark allocation "
            "reduces the distance matrix to its row sums, and a one-point sample "
            "has no within-group pairs to histogram."
        )
        return

    backend = prep["backend"]
    # The preparer centred the matrix and zeroed the self-pairs. Undo the
    # centring to recover the distances themselves; the self-pairs are then
    # dropped rather than restored, exactly as the statistic drops them.
    D = _to_numpy(prep["D"], backend) + prep["offset"]
    n, m = D.shape
    columns = np.arange(n) if alloc["regime"] == "full" else alloc["landmarks"]

    low, high = float(D.min()), float(D.max())
    if not high > low:  # every pair at the same distance
        high = low + 1.0
    edges = np.linspace(low, high, bins + 1)
    width = edges[1] - edges[0]

    # One pass holds a (rows, m) temporary, so chunk the rows to bound it.
    rows_per_chunk = max(1, _BATCH_BYTES // (16 * max(m, 1)))
    bidx = np.empty((n, m), dtype=np.int32)
    for start in range(0, n, rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        bidx[rows] = np.digitize(D[rows], edges[1:-1])
    bidx[columns, np.arange(m)] = bins  # self-pairs land in the discarded slot
    del D

    observed = (np.arange(n) < n1).astype(np.int32)
    seen = np.array(
        [
            _as_density(c, width)
            for c in _component_bin_counts(bidx, bins, columns, observed, rows_per_chunk)
        ]
    )

    # Under the null all three components estimate the same density, so they
    # share one median curve -- but NOT one band. They rest on n1 * (n1 - 1),
    # n2 * (n2 - 1) and 2 * n1 * n2 pairs respectively, so a relabelling moves
    # them by quite different amounts and each needs its own spread. Pooling
    # the three into a single band leaves the smallest group's curve escaping
    # a 16-84 band far more than 32% of the time and the cross term far less.
    #
    # Only the curves are kept, which are tiny; the labels behind them are a
    # (rows, n) block, so they are drawn in batches like the test's own.
    null = None
    if permutations > 0:
        draw = _label_drawer(prep, rng)
        batch_size = max(1, int(prep["batch_size"] if batch_size is None else batch_size))
        curves = []
        for start in range(0, permutations, batch_size):
            U = _to_numpy(draw(min(batch_size, permutations - start)), backend).astype(np.int32)
            if n1 > n - n1:  # the drawer marks the smaller group, which here is y
                U = 1 - U
            curves.extend(
                [
                    _as_density(c, width)
                    for c in _component_bin_counts(bidx, bins, columns, labels, rows_per_chunk)
                ]
                for labels in U
            )
        null = np.array(curves)  # (permutations, component, bin)

    # A `where="post"` step draws from x[i] to x[i+1], so a histogram has to
    # carry the right-hand edge and repeat the final height -- otherwise the
    # last bin spans nothing and is silently never drawn.
    stair = lambda heights: np.append(heights, heights[-1])
    colours = ("b", "r", "purple")
    labels = ("x to x", "y to y", "x to y")
    fig, ax = plt.subplots()
    if null is not None:
        for k, colour in enumerate(colours):
            low_k, high_k = np.percentile(null[:, k], [16, 84], axis=0)
            ax.fill_between(
                edges, stair(low_k), stair(high_k), step="post",
                color=colour, alpha=0.2, zorder=1,
            )  # fmt: skip
        ax.fill_between([], [], [], color="0.6", label="permuted 16-84%")  # one legend entry
        ax.step(
            edges, stair(np.median(null.reshape(-1, bins), 0)), where="post",
            color="k", linewidth=1.4, zorder=2, label="permuted median",
        )  # fmt: skip
    for k, (colour, label) in enumerate(zip(colours, labels)):
        ax.step(
            edges, stair(seen[k]), where="post",
            color=colour, linewidth=2.5, zorder=3 + k, label=label,
        )  # fmt: skip
    ax.set_xlabel("Distance [sample pairs]")
    ax.set_ylabel("density")
    ax.set_title("Energy distance components")
    ax.legend()
    fig.savefig(saveto, bbox_inches="tight")
    plt.close(fig)


def distance_histogram(
    x,
    y,
    saveto,
    permutations: int = 200,
    bins: int = 50,
    n_landmarks: Optional[int] = None,
    batch_size: Optional[int] = None,
    kernel=None,
    metric=None,
    rng=None,
):
    """Diagnostic plot for :func:`pted.pted`: *where* the two samples differ.

    The energy distance is built from three mean pairwise distances -- within
    x, within y, and across the two. This plots the whole distribution behind
    each of those means rather than the mean alone, so a significant p-value
    can be read as a shape: x more tightly clustered than y, the two centred
    in different places, one of them bimodal. The histograms are densities, so
    the three stay comparable when the samples are different sizes.

    Behind them is the null: the same three components recomputed over
    ``permutations`` relabellings, drawn from the same subgroup the test
    itself uses. Under the null all three estimate one common density, which
    is the black median line, so any separation between the coloured curves is
    the signal the energy distance is responding to.

    Each component gets its own shaded band, in its own colour, because they
    rest on very different numbers of pairs -- ``n1 * (n1 - 1)``,
    ``n2 * (n2 - 1)`` and ``2 * n1 * n2``. A relabelling therefore moves them
    by different amounts, and one shared band would be far too tight for the
    smaller sample and far too loose for the cross term. Where the samples are
    the same size the three bands nearly coincide and read as one.

    The bands are pointwise, not simultaneous: roughly a third of the bins of
    a perfectly null curve stray outside, and neighbouring bins stray together
    because the curve is smooth. Read it for shape, not as a decision rule --
    the p-value is the test.

    Parameters
    ----------
        x, y: the samples, as passed to :func:`pted.pted`. Shape ``(n1, d)``,
            ``(n2, d)``.
        saveto (str): file path; the format follows the extension.
        permutations (int): relabellings behind the null band; 0 omits it.
            Each one costs a pass over the distance matrix, so this is
            typically far smaller than the test's own permutation count.
        bins (int): histogram bins, shared by all three components.
        n_landmarks: as for :func:`pted.pted`. With landmarks the histogram
            covers the pairs the statistic actually used, not every pair.
        batch_size (Optional[int]): relabellings drawn per batch, bounding the
            ``O(batch_size * n)`` label block. None reuses the size the
            statistic chose for itself.
        kernel, metric: as for :func:`pted.pted`. Pass whatever the test was
            given, or the figure describes a different geometry than the test.
        rng: seed, ``np.random.Generator``, or None.
    """
    prep, alloc, rng = _prepare_test(x, y, n_landmarks, rng, False, kernel, metric)
    _draw_distance_histogram(prep, alloc, len(x), saveto, permutations, bins, batch_size, rng)


def hdp_coverage_test(
    ground_truth: np.ndarray, posterior_samples: np.ndarray, two_tailed: bool = True
) -> float:
    """
    Perform a Highest Density Posterior (HDP) coverage test. Essentially this
    rank orders the posterior samples by their posterior density and also places
    the ground truth in that ranking. The fraction of posterior samples with
    higher density than the ground truth forms a p-value under the null
    hypothesis. For many repeated experiments, we check that the p-values are
    uniformly distributed.

    Args:
        ground_truth: Posterior density (or log density) at the ground-truth parameters, shape (Nsim,)
        posterior_samples: Posterior density (or log density) for each posterior draw, shape (Nsamp, Nsim)
        two_tailed: Whether to compute a two-tailed p-value (default: True)

    Returns:
        pvalue: The p-value for the coverage test
    """
    from scipy.stats import chi2 as chi2_dist

    Nsamp, Nsim = posterior_samples.shape
    q = np.sum(posterior_samples >= ground_truth[None], axis=0)
    chi2_hdp = -2 * np.sum(np.log((q + 1) / (Nsamp + 1)))
    pvalue_right = chi2_dist.sf(chi2_hdp, 2 * Nsim)
    pvalue_left = chi2_dist.cdf(chi2_hdp, 2 * Nsim)
    if two_tailed:
        return 2 * min(pvalue_left, pvalue_right)
    return pvalue_right
