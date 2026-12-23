"""Layers of semiconductors with doping, where the potential follows the charge."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_banded
from scipy.special import expit

from quansport._integrate import Array, fermi_poles, integrate
from quansport.constants import BOLTZMANN, KINETIC, VACUUM
from quansport.device import Device, _edges, fermi
from quansport.models import chain

__all__ = ["Layers", "LayersState"]

CUBIC = 1e21  # cubic nanometres in a cubic centimetre


@dataclass(frozen=True)
class Layers:
    """Flat layers of semiconductors with doping.

    The electrons feel the potential of the charge, and the charge depends on where the electrons
    are. `solve` finds both together, with the equations of Schrödinger and Poisson. The contacts
    are the first and the last point, without an end.

    Parameters
    ----------
    band
        Bottom of the conduction band at each point, without charge [eV].
    step
        Distance between points [nm].
    mass
        Effective mass over the one of the electron, a number or one for each point. The motion
        along the layers has the one of the first point.
    doping
        Donors that gave their electron, a number or one for each point [1/cm^3]. It cannot be
        zero at the ends.
    permittivity
        Relative permittivity, a number or one for each point.
    reservoirs
        Length at the left and at the right where collisions keep the electrons in equilibrium
        with the contact [nm]. The rest has no collisions. In a diode with a barrier, the well
        that a voltage makes before the barrier only fills if it is in the reservoir.

    Examples
    --------
    A layer with less electrons between two contacts:

    >>> import numpy as np
    >>> from quansport import Layers
    >>> doping = np.full(120, 1e18)
    >>> doping[40:80] = 1e16
    >>> state = Layers(np.zeros(120), step=0.5, mass=0.067, doping=doping).solve(0.05)
    >>> f"{state.density[0]:.1e} {state.density[60]:.1e}"
    '9.7e+17 2.8e+17'
    """

    band: ArrayLike = field(repr=False)
    step: float
    mass: ArrayLike = field(default=0.067, repr=False)
    doping: ArrayLike = field(default=1e18, repr=False)
    permittivity: ArrayLike = field(default=12.9, repr=False)
    reservoirs: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        shape = np.shape(self.band)
        if len(shape) != 1 or shape[0] < 3:
            raise ValueError("the band must be a line of three points or more")
        values: dict[str, Array] = {}
        for name in ("band", "mass", "doping", "permittivity"):
            values[name] = np.broadcast_to(np.asarray(getattr(self, name), dtype=float), shape)
            object.__setattr__(self, name, values[name])
        if min(values["mass"].min(), values["permittivity"].min(), self.step) <= 0:
            raise ValueError("mass, permittivity and step must be positive")
        if values["doping"][[0, -1]].min() <= 0:
            raise ValueError("the contacts need doping")
        if min(self.reservoirs) < 0 or sum(self.reservoirs) > shape[0] * self.step:
            raise ValueError("the reservoirs must be inside the layers")

    def solve(
        self,
        voltage: float = 0.0,
        temperature: float = 300.0,
        start: LayersState | None = None,
        *,
        tolerance: float = 1e-5,
        iterations: int = 40,
    ) -> LayersState:
        """Find the potential and the charge.

        Parameters
        ----------
        voltage
            Voltage of the right contact [V]. The electrons go to the right if it is positive.
        temperature
            Temperature [K], above zero.
        start
            Result for a voltage close to this one. It saves time. If there are two solutions, as
            in some resonant diodes, it also chooses the closest one.
        tolerance
            Largest change of the potential in the last step [eV].
        iterations
            Largest number of steps. After them, the program tries again without the start, and
            then from a lower voltage.
        """
        if temperature <= 0:
            raise ValueError("the temperature must be above zero")
        limits = temperature, tolerance, iterations
        first = self._classical(voltage, temperature)
        potential = None
        if start is not None:
            potential = self._converge(start.potential, voltage, *limits)
        if potential is None:
            potential = self._converge(first, voltage, *limits)
        if potential is None and abs(voltage) > 0.02:
            near = self.solve(voltage / 2, temperature, tolerance=tolerance, iterations=iterations)
            potential = self._converge(near.potential, voltage, *limits)
        if potential is None:
            raise RuntimeError(f"no solution after {iterations} steps; start from a closer voltage")
        density = self._charge(potential, voltage, temperature, tolerance)[0]
        return LayersState(self, voltage, temperature, potential, density * CUBIC)

    def sweep(self, voltages: Iterable[float], temperature: float = 300.0) -> Iterator[LayersState]:
        """Solve for several voltages, each one from the result of the one before.

        Parameters
        ----------
        voltages
            Voltages of the right contact, with small steps [V].
        temperature
            Temperature [K], above zero.
        """
        state = None
        for voltage in voltages:
            state = self.solve(voltage, temperature, state)
            yield state

    def _converge(
        self, potential: Array, voltage: float, temperature: float, tolerance: float, steps: int
    ) -> Array | None:
        """Repeat the charge and the potential until they agree."""
        thermal = BOLTZMANN * temperature
        states = self._states(temperature)[0]
        moves: list[Array] = []
        results: list[Array] = []
        for _ in range(steps):
            density, answer = self._charge(potential, voltage, temperature, tolerance)
            # Until the next step, the charge follows the potential as in a classical gas, with
            # the answer of the quantum one.
            density = np.maximum(density, 1e-20 * states)
            level = _filling(density / states)
            rate = np.maximum(answer, 0) / (states * _gas_slope(level))
            result = self._poisson(potential, level, rate, temperature)
            move = result - potential
            change = np.abs(move).max()
            if change < tolerance:
                return result
            if change > 0.5 * thermal:
                moves, results = [], []
            # The last steps tell how the points answer to each other (Anderson).
            moves, results = [*moves[-5:], move], [*results[-5:], result]
            potential = result
            if len(moves) > 1:
                weights = np.linalg.lstsq(np.diff(moves, axis=0).T, move, rcond=1e-8)[0]
                potential = result - weights @ np.diff(results, axis=0)
        return None

    def _poisson(self, potential: Array, level: Array, rate: Array, temperature: float) -> Array:
        """Potential if the charge follows it as ``_gas(level + rate * change)``."""
        thermal = BOLTZMANN * temperature
        states = self._states(temperature)[0]
        donors = np.asarray(self.doping) / CUBIC
        material = np.asarray(self.permittivity)
        flux = VACUUM * (material[1:] + material[:-1]) / 2 / self.step**2
        bands = np.zeros((3, len(potential)))
        bands[0, 1:], bands[2, :-1] = flux, flux
        ends = np.concatenate([[0], flux, [0]])
        result = potential
        for _ in range(100):
            filled = level + rate * (potential - result)
            field = np.concatenate([[0], flux * np.diff(result - np.asarray(self.band)), [0]])
            charge = donors - states * _gas(filled) - np.diff(field)
            bands[1] = -ends[1:] - ends[:-1] - states * rate * _gas_slope(filled)
            move = np.clip(solve_banded((1, 1), bands, charge), -5 * thermal, 5 * thermal)
            result = result + move
            if np.abs(move).max() < 1e-9:
                break
        return result

    def _classical(self, voltage: float, temperature: float) -> Array:
        """Potential of a classical gas, with the voltage in the middle."""
        thermal = BOLTZMANN * temperature
        doping = np.asarray(self.doping) / CUBIC
        states = self._states(temperature)[0]
        count = len(doping)
        mu = np.where(np.arange(count) < count // 2, 0.0, -voltage)
        neutral = mu - thermal * _filling(doping[[0, -1]] / states).repeat(
            [count // 2, count - count // 2]
        )
        rate = np.full(count, 1 / thermal)
        return self._poisson(neutral, (mu - neutral) / thermal, rate, temperature)

    def _states(self, temperature: float) -> Array:
        """Effective density of states of the band [1/nm^3]."""
        thermal = BOLTZMANN * temperature
        return np.asarray(2 * (np.asarray(self.mass) * thermal / (4 * np.pi * KINETIC)) ** 1.5)

    def _charge(
        self, potential: Array, voltage: float, temperature: float, tolerance: float
    ) -> tuple[Array, Array]:
        """Electrons at each point [1/nm^3], and their answer to the chemical potentials."""
        device = chain(potential, self.step, self.mass)
        contacts = 0.0, -voltage
        count = len(potential)
        thermal = BOLTZMANN * temperature
        # In equilibrium with the contact at the same side of the top of the barrier.
        top = np.flatnonzero(potential > potential.max() - 1e-3)
        first, last = (round(length / self.step) for length in self.reservoirs)
        last = count - last
        cut = min(max(int(top[np.abs(top - count // 2).argmin()]), first), last)
        near = [_wide_charge(device, mu, temperature) for mu in contacts]
        answer = [thermal * device._equilibrium(mu, temperature) / 2 for mu in contacts]
        charge = np.stack([np.append(a[:cut], b[cut:]) for a, b in (near, answer)])
        if voltage and first < last:

            def others(e: Array) -> Array:  # what the other contact changes
                back = np.concatenate(device._mirror._injected(e)[::-1], axis=1)
                ahead = np.concatenate(device._injected(e), axis=1)
                density = np.concatenate([-back[:, first:cut], ahead[:, cut:last]], axis=1)
                density = density / (2 * np.pi)
                window, filling = (
                    f(e, contacts[0], temperature) - f(e, contacts[1], temperature)
                    for f in (_window, fermi)
                )
                return np.hstack([density * window[:, None], thermal * density * filling[:, None]])

            bottom = potential[[0, -1]]
            edges = np.append(_edges(contacts, temperature), bottom)
            edges = edges[edges >= bottom.min()]
            extra = integrate(others, edges, 0.1 * tolerance, device._count, np.inf)
            charge[:, first:last] += extra.reshape(2, last - first)
        charge = charge * np.asarray(self.mass)[0] / (2 * np.pi * KINETIC * self.step)
        return charge[0], charge[1] / thermal


@dataclass(frozen=True)
class LayersState:
    """Potential and charge of some layers with a voltage.

    Attributes
    ----------
    layers
        The layers.
    voltage
        Voltage of the right contact [V].
    temperature
        Temperature [K].
    potential
        Bottom of the conduction band at each point [eV]. The chemical potential of the left
        contact is zero.
    density
        Electrons at each point [1/cm^3].
    """

    layers: Layers
    voltage: float
    temperature: float
    potential: Array = field(repr=False)
    density: Array = field(repr=False)

    @cached_property
    def device(self) -> Device:
        """Device with this potential, for the transmission or the levels."""
        return chain(self.potential, self.layers.step, self.layers.mass)

    @cached_property
    def current_density(self) -> float:
        """Current [A/m^2]."""
        mass = float(np.asarray(self.layers.mass)[0])
        return self.device.current_density(0.0, -self.voltage, self.temperature, mass)


def _window(energies: Array, mu: float, temperature: float) -> Array:
    """Electrons for each state of a line, if they also move in two other directions."""
    thermal = BOLTZMANN * temperature
    return np.asarray(thermal * np.logaddexp(0, (mu - energies) / thermal))


def _gas(level: Array) -> Array:
    """Fill a band, almost as the Fermi integral and easy to invert."""
    return np.asarray(np.logaddexp(0, 2 * level / 3) ** 1.5)


def _gas_slope(level: Array) -> Array:
    return np.asarray(np.sqrt(np.logaddexp(0, 2 * level / 3)) * expit(2 * level / 3))


def _filling(gas: Array) -> Array:
    """Level of `_gas` over the bottom of the band, in units of k T."""
    power = gas ** (2 / 3)
    return np.asarray(1.5 * (power + np.log(-np.expm1(-power))))


def _wide_charge(device: Device, mu: float, temperature: float) -> Array:
    """Charge of a line in equilibrium, if the electrons also move in two other directions.

    It is the integral over the energy of the density of states for one spin times
    ``k T log(1 + exp((mu - E) / k T))``. The logarithm is a sum over the poles of the Fermi
    function. Each term is an integral of the Green's function above the pole.
    """
    thermal = BOLTZMANN * temperature
    onsite = (np.array([block[0, 0].real for block in device.blocks]) - mu) / thermal
    hopping = max(float(np.abs(hopping[0, 0])) for hopping in device.hoppings) / thermal
    heights, weights = _heights(5 + int(1.75 * np.sqrt(np.abs(onsite).max() + 4 * hopping)))
    green = device._diagonal(mu + 1j * thermal * heights).imag * thermal
    return np.asarray(thermal * (np.log(2) - onsite / 2 + weights @ (1 / heights[:, None] + green)))


@lru_cache(maxsize=16)
def _heights(count: int) -> tuple[Array, Array]:
    """Points above the real axis, and their weights, for `_wide_charge`."""
    poles, residues = fermi_poles(count)
    order = np.argsort(poles)
    poles, below = poles[order], np.cumsum(residues[order])
    nodes, weights = np.polynomial.legendre.leggauss(20)
    half = np.diff(poles)[:, None] / 2
    points = (poles[1:] + poles[:-1])[:, None] / 2 + half * nodes
    # After the last pole, with the inverse of the height.
    inverse = (1 + nodes) / 2
    return (
        np.append(points, poles[-1] / inverse),
        2
        * np.append(
            half * weights * below[:-1, None], poles[-1] / inverse**2 * weights / 2 * below[-1]
        ),
    )
