"""A field-effect transistor so short that the electrons cross it without a collision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from landauerkit._integrate import Array
from landauerkit.constants import BOLTZMANN, CHARGE, HBAR, KINETIC, VACUUM

__all__ = ["BallisticTransistor"]


@dataclass(frozen=True)
class BallisticTransistor:
    """Transistor with a thin channel and no collisions.

    Only the top of the barrier between the contacts matters [1]_, [2]_. The electrons that go
    to the right there come from the source, and the others from the drain.

    Parameters
    ----------
    mass
        Effective mass over the one of the electron.
    oxide
        Thickness of the insulator under the gate [nm].
    permittivity
        Relative permittivity of the insulator.
    threshold
        Top of the barrier over the chemical potential of the source, without voltages [eV].
    gate_control, drain_control
        Part of each voltage that moves the barrier when there are no electrons. A long channel
        has 1 and 0.
    temperature
        Temperature [K], above zero.
    valleys
        Number of equal valleys of the band.

    References
    ----------
    .. [1] K. Natori, "Ballistic metal-oxide-semiconductor field effect transistor", Journal of
       Applied Physics 76, 4879 (1994).
    .. [2] A. Rahman, J. Guo, S. Datta and M. Lundstrom, "Theory of ballistic nanotransistors",
       IEEE Transactions on Electron Devices 50, 1853 (2003).
    """

    mass: float = 0.19
    oxide: float = 1.5
    permittivity: float = 3.9
    threshold: float = 0.3
    gate_control: float = 1.0
    drain_control: float = 0.0
    temperature: float = 300.0
    valleys: int = 2

    def __post_init__(self) -> None:
        if min(self.mass, self.oxide, self.permittivity, self.temperature) <= 0:
            raise ValueError("mass, oxide, permittivity and temperature must be positive")

    @property
    def capacitance(self) -> float:
        """Capacitance of the insulator [electrons / (V nm^2)]."""
        return VACUUM * self.permittivity / self.oxide

    def barrier(self, gate: ArrayLike, drain: ArrayLike) -> Array:
        """Top of the barrier over the chemical potential of the source [eV].

        Parameters
        ----------
        gate, drain
            Voltages from the source [V], numbers or arrays.
        """
        neutral = float(self._electrons(self.threshold, 0.0))

        def solve(gate: float, drain: float) -> float:
            empty = self.threshold - self.gate_control * gate - self.drain_control * drain

            def excess(top: float) -> float:
                extra = float(self._electrons(top, drain)) - neutral
                return empty + extra / self.capacitance - top

            low = empty - neutral / self.capacitance
            high = empty + float(self._electrons(low, drain)) / self.capacitance
            return float(brentq(excess, low - 1e-9, high + 1e-9, xtol=1e-13))

        return np.asarray(np.vectorize(solve, otypes=[float])(gate, drain))

    def density(self, gate: ArrayLike, drain: ArrayLike) -> Array:
        """Electrons at the top of the barrier [1/nm^2].

        Parameters
        ----------
        gate, drain
            Voltages from the source [V], numbers or arrays.
        """
        return np.asarray(self._electrons(self.barrier(gate, drain), np.asarray(drain)))

    def current(self, gate: ArrayLike, drain: ArrayLike) -> Array:
        """Return the current for each metre of width [A/m], the same number as in uA/um.

        Parameters
        ----------
        gate, drain
            Voltages from the source [V], numbers or arrays.
        """
        thermal = BOLTZMANN * self.temperature
        source = -self.barrier(gate, drain) / thermal
        forwards, backwards = _half(source), _half(source - np.asarray(drain) / thermal)
        # Two spins, and all the directions with a velocity towards the drain.
        flux = self.valleys * (self.mass / KINETIC) ** 0.5 * thermal**1.5 / (np.pi**2 * HBAR)
        return np.asarray(1e9 * CHARGE * flux * (forwards - backwards))

    def _electrons(self, top: ArrayLike, drain: ArrayLike) -> Array:
        thermal = BOLTZMANN * self.temperature
        states = self.valleys * self.mass / (4 * np.pi * KINETIC)  # each half, with both spins
        x = -np.asarray(top) / thermal
        filled = np.logaddexp(0, x) + np.logaddexp(0, x - np.asarray(drain) / thermal)
        return np.asarray(states * thermal * filled)


def _half(x: Array) -> Array:
    """Integral of ``sqrt(t) / (1 + exp(t - x))`` from zero, one for each ``x``."""
    # With t = u^2 the sum of equal steps converges as an exponential.
    top = float(np.maximum(np.max(x), 0))
    u = np.arange(0.0, np.sqrt(top + 40), min(0.05, 0.3 / np.sqrt(top + 1)))
    exponent = u**2 - np.asarray(x)[..., None]
    values = 2 * u**2 / (1 + np.exp(np.clip(exponent, -700, 700)))
    return np.asarray(values.sum(axis=-1) * u[1])
