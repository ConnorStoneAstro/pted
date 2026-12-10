"""Kernels for the MMD form of the test.

The energy distance is already a maximum mean discrepancy -- MMD with one
particular kernel (Sejdinovic, Sriperumbudur, Gretton & Fukumizu 2013). Passing
one of these to ``kernel=`` swaps in a different one, so ``pted`` becomes a
kernel two-sample test while the permutation machinery, the landmarks and the
exactness of the p-value all stay as they are.

Each function here returns a *similarity* ``k(d)``, a plain elementwise
function of the distance matrix. ``pted`` converts it to the semimetric it
induces, ``2 (k(0) - k(d))``, before computing anything. That conversion is not
cosmetic: MMD^2 and the energy distance are the same quantity with opposite
signs, so handing the raw similarity to the statistic would rank every
permutation backwards. Supplying ``k`` and letting ``pted`` do the conversion
means the sign is never yours to get wrong.

What choosing a kernel does and does not affect:

*Validity* is unconditional. The permutation test is exact for any statistic
computed from the pooled sample and the labels, so no kernel can break the
false-positive rate -- not even a badly scaled one.

*Power* is entirely yours to lose. Bandwidth is the live knob. Far below the
typical distance every pair saturates and the samples stop being
distinguishable; far above it, ``2 (1 - exp(-d^2 / 2 s^2))`` tends to
``d^2 / s^2``, and the energy distance of a squared distance is exactly
``2 ||mean_x - mean_y||^2`` -- a test of means only, blind to any difference in
spread or shape. The default, the median pairwise distance, is the usual
heuristic and a sound starting point.

*Consistency* needs a characteristic kernel: RBF and Laplace are, so they
detect any difference in distribution given enough data. The ``energy`` family
is too for ``0 < alpha < 2``, and fails at ``alpha = 2`` for the reason above.
"""

from .utils import _backend, _exp, _median

__all__ = ["rbf", "laplace", "energy"]


def _scale(D, bandwidth, backend: str) -> float:
    """Resolve the bandwidth, defaulting to the median pairwise distance.

    The median is taken over the whole distance matrix, which is built from the
    pooled sample before any label is assigned. That is what keeps it safe: a
    bandwidth read off the labelled groups and then held fixed across
    permutations would break exchangeability and silently invalidate the test.
    """
    scale = float(bandwidth) if bandwidth is not None else _median(D, backend)
    if not scale > 0:
        raise ValueError(
            f"bandwidth must be positive, got {scale}"
            + (
                ""
                if bandwidth is not None
                else " -- the median pairwise distance is zero, so every point "
                "in the pooled sample is identical"
            )
        )
    return scale


def rbf(bandwidth=None):
    """Gaussian kernel ``exp(-d^2 / (2 * bandwidth^2))``.

    The usual default for a kernel two-sample test: characteristic, so the test
    is consistent against every alternative, and in practice the most powerful
    of these against differences in spread or shape rather than location.

    Parameters
    ----------
        bandwidth (Optional[float]): the scale ``s``. None uses the median
            pairwise distance of the pooled sample.
    """

    def kernel(D):
        backend = _backend(D)
        return _exp(-((D / _scale(D, bandwidth, backend)) ** 2) / 2.0, backend)

    return kernel


def laplace(bandwidth=None):
    """Exponential kernel ``exp(-d / bandwidth)``.

    Also characteristic. Its heavier tail makes it less sensitive than
    :func:`rbf` to the bandwidth being too small, at some cost in power when
    the bandwidth is right.

    Parameters
    ----------
        bandwidth (Optional[float]): the scale ``s``. None uses the median
            pairwise distance of the pooled sample.
    """

    def kernel(D):
        backend = _backend(D)
        return _exp(-D / _scale(D, bandwidth, backend), backend)

    return kernel


def energy(alpha: float = 1.0):
    """The energy-distance family, ``rho(d) = d^alpha``.

    ``alpha=1`` is plain Euclidean distance, which is what ``pted`` does with
    no kernel at all, so this exists to reach the rest of the family. Smaller
    ``alpha`` compresses large distances and shifts sensitivity towards the
    bulk of the samples rather than their tails. Unlike the two above it needs
    no bandwidth, which is the practical argument for it.

    Parameters
    ----------
        alpha (float): the exponent, strictly between 0 and 2. At ``alpha=2``
            the statistic collapses to ``2 ||mean_x - mean_y||^2``, a test of
            means alone, so that endpoint is refused rather than silently
            answering a different question.
    """
    if not 0.0 < alpha < 2.0:
        raise ValueError(
            f"alpha must lie strictly between 0 and 2, got {alpha}"
            + (
                " -- at 2 the energy distance of a squared distance is just "
                "2 ||mean_x - mean_y||^2, blind to anything but the means"
                if alpha == 2.0
                else ""
            )
        )

    # k(0) = 0, so the induced semimetric 2 (k(0) - k(d)) is exactly d^alpha.
    def kernel(D):
        return -0.5 * D**alpha

    return kernel
