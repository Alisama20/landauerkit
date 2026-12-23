"""Integrals over the energy, and the poles of the Fermi function."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh_tridiagonal

Array = NDArray[np.float64]

# Rule of Gauss and Kronrod with 15 points. The odd ones are the rule of Gauss with 7.
_HALF = [0.991455371120812639206854697526329, 0.949107912342758524526189684047851]
_HALF += [0.864864423359769072789712788640926, 0.741531185599394439863864773280788]
_HALF += [0.586087235467691130294144691693013, 0.405845151377397166906606412076961]
_HALF += [0.207784955007898467600689403773245]
_KRONROD = [0.022935322010529224963732008058970, 0.063092092629978553290700663189204]
_KRONROD += [0.104790010322250183839876322541518, 0.140653259715525918745189590510238]
_KRONROD += [0.169004726639267902826583426598550, 0.190350578064785409913256402421014]
_KRONROD += [0.204432940075298892414161999234649]
_GAUSS = [0.129484966168869693270611432679082, 0.279705391489276667901467771423780]
_GAUSS += [0.381830050505118944950369775488975]
NODES = np.array([*(-x for x in _HALF), 0, *_HALF[::-1]])
KRONROD = np.array([*_KRONROD, 0.209482141084727828012999174891714, *_KRONROD[::-1]])
GAUSS = np.zeros(15)
GAUSS[1::2] = [*_GAUSS, 0.417959183673469387755102040816327, *_GAUSS[::-1]]


def integrate(
    function: Callable[[Array], Array],
    edges: Array,
    tolerance: float = 1e-9,
    count: Callable[[Array], Array] | None = None,
    bound: float = 0.0,
) -> Array:
    """Integral of a function with several components, with intervals that adapt to it.

    Parameters
    ----------
    function
        Takes ``n`` energies and returns an array of shape ``(n, components)``.
    edges
        Limits of the first intervals, from the lowest.
    tolerance
        Error over the integral of the absolute value.
    count
        Number of states below each energy. An interval with more than half a state is divided
        again. A narrow resonance between two points of the rule is then not missed.
    bound
        The absolute value of the function is not larger than this. It tells when an interval is
        too short to be important.
    """
    edges = np.unique(edges)
    low, high = edges[:-1], edges[1:]
    states = np.zeros((2, len(low)))
    if count is not None and len(low):
        below = count(edges)
        states = np.array([below[:-1], below[1:]])
    done, done_error, done_size = np.zeros(1), 0.0, 0.0
    while len(low):
        half = (high - low) / 2
        points = (low + high)[:, None] / 2 + half[:, None] * NODES
        values = function(points.ravel()).reshape(len(low), 15, -1)
        parts = half[:, None] * np.einsum("k,ikc->ic", KRONROD, values)
        errors = half * np.abs(np.einsum("k,ikc->ic", KRONROD - GAUSS, values)).max(axis=1)
        sizes = half * np.einsum("k,ikc->ic", KRONROD, np.abs(values)).max(axis=1)
        allowed = tolerance * (done_size + sizes.sum())
        again = errors > max(allowed - done_error, allowed / 2) / len(low)
        again |= (states[1] - states[0] > 0.5) & (2 * half * bound > 1e-3 * allowed)
        # There are no more numbers between the limits.
        again &= half > 64 * np.spacing(np.maximum(np.abs(low), np.abs(high)))
        done = done + parts[~again].sum(axis=0)
        done_error += errors[~again].sum()
        done_size += sizes[~again].sum()
        middle = (low[again] + high[again]) / 2
        inside = count(middle) if count is not None and len(middle) else np.zeros(len(middle))
        first, last = states[:, again]
        states = np.array([np.append(first, inside), np.append(inside, last)])
        low, high = np.append(low[again], middle), np.append(middle, high[again])
    return np.asarray(done)


@lru_cache(maxsize=16)
def fermi_poles(count: int) -> tuple[Array, Array]:
    """Poles and residues of an approximation of the Fermi function.

    The function is ``1/2 - sum(2 x residue / (x**2 + pole**2))``. It agrees with ``1 / (exp(x) +
    1)`` up to an ``x`` of ``0.34 count**2`` [1]_.

    References
    ----------
    .. [1] T. Ozaki, "Continued fraction representation of the Fermi-Dirac function for
       large-scale electronic structure calculations", Physical Review B 75, 035123 (2007).
    """
    k = np.arange(1, 2 * count)
    values, vectors = eigh_tridiagonal(
        np.zeros(2 * count), 1 / (2 * np.sqrt((2 * k - 1) * (2 * k + 1)))
    )
    positive = values > 0
    values = values[positive]
    return 1 / values, vectors[0, positive] ** 2 / (4 * values**2)
