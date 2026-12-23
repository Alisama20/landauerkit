"""A device between two contacts, and the electrons that go through it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import pairwise
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.signal import find_peaks

from landauerkit._integrate import Array, fermi_poles, integrate
from landauerkit.constants import BOLTZMANN, CHARGE, CONDUCTANCE_QUANTUM, HBAR, KINETIC
from landauerkit.leads import Lead

__all__ = ["Device", "Levels", "Thermoelectric", "fermi"]

Matrix = NDArray[Any]
Side = Literal["left", "right"]


class Thermoelectric(NamedTuple):
    """Answer to a small voltage and a small difference of temperature."""

    conductance: float
    """Current over voltage [S]."""
    seebeck: float
    """Voltage over difference of temperature, without current [V/K]."""
    thermal_conductance: float
    """Heat of the electrons over difference of temperature, without current [W/K]."""


class Levels(NamedTuple):
    """Bound states and resonances."""

    energy: Array
    """Centre of each one [eV]."""
    width: Array
    """Full width at half maximum [eV]. The lifetime is the reduced constant of Planck over it."""


def fermi(energy: ArrayLike, mu: float, temperature: float) -> Array:
    """Occupation of a state in equilibrium.

    Parameters
    ----------
    energy, mu
        Energy of the state and chemical potential [eV].
    temperature
        Temperature [K]. It can be zero.

    Examples
    --------
    >>> float(fermi(0.1, 0.1, 300))
    0.5
    """
    x = np.asarray(energy, dtype=float) - mu
    if temperature == 0:
        return np.asarray(np.heaviside(-x, 0.5))
    return np.asarray(1 / (np.exp(np.minimum(x / (BOLTZMANN * temperature), 700)) + 1))


@dataclass(frozen=True)
class Device:
    """A Hamiltonian in slices, with a contact at each end.

    Each slice is only joined to the next one and to the one before. [`chain`][landauerkit.chain],
    [`molecule`][landauerkit.molecule], [`strip`][landauerkit.strip] and
    [`graphene`][landauerkit.graphene] make the usual ones.

    Parameters
    ----------
    blocks
        Hamiltonian of each slice, from left to right [eV]. They can be of different sizes.
    hoppings
        Element ``[i, j]`` of each one joins the site ``i`` of a slice with the site ``j`` of the
        next one [eV]. There is one less than blocks.
    left, right
        Contacts with the first and the last slice, or None for a wall.
    sites
        Position of each site [nm], for the plots.
    spins
        Number of electrons in each state: 2, or 1 if the Hamiltonian already has the spin.
    """

    blocks: Sequence[Matrix] = field(repr=False)
    hoppings: Sequence[Matrix] = field(repr=False)
    left: Lead | None = field(repr=False)
    right: Lead | None = field(repr=False)
    sites: Array | None = field(default=None, repr=False)
    spins: int = 2

    def __post_init__(self) -> None:
        blocks = tuple(np.atleast_2d(block) for block in self.blocks)
        hoppings = tuple(np.atleast_2d(hopping) for hopping in self.hoppings)
        sizes = [len(block) for block in blocks]
        if not blocks or any(block.shape != (n, n) for block, n in zip(blocks, sizes, strict=True)):
            raise ValueError("the blocks must be square matrices, and at least one")
        if [hopping.shape for hopping in hoppings] != list(pairwise(sizes)):
            raise ValueError("the hoppings do not have the sizes of the blocks that they join")
        if not all(np.allclose(block, block.conj().T) for block in blocks):
            raise ValueError("the blocks must be Hermitian")
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "hoppings", hoppings)

    @property
    def size(self) -> int:
        """Number of sites."""
        return sum(len(block) for block in self.blocks)

    def shifted(self, energy: float) -> Device:
        """Return the same device with all its levels higher. The contacts do not change.

        Parameters
        ----------
        energy
            Shift [eV].
        """
        blocks = [block + energy * np.eye(len(block)) for block in self.blocks]
        return replace(self, blocks=blocks)

    # Electrons that go through.

    def transmission(self, energies: ArrayLike) -> Array:
        """Transmission of each spin, summed over the channels.

        Parameters
        ----------
        energies
            Energies [eV], of any shape.
        """

        def total(e: Array) -> Array:
            return np.asarray(np.trace(self._crossing(e), axis1=1, axis2=2).real)

        return self._each(energies, total)

    def channels(self, energies: ArrayLike) -> Array:
        """Transmission of each channel, from the most open one, along a new last axis.

        Parameters
        ----------
        energies
            Energies [eV], of any shape.
        """

        def each(e: Array) -> Array:
            green, left, right = self._across(e)
            amplitudes = _dot(_dot(_root(right), green), _root(left))
            return np.asarray(np.linalg.svd(amplitudes, compute_uv=False) ** 2)

        return self._each(energies, each)

    def fano(self, energies: ArrayLike) -> Array:
        """Fano factor: shot noise over the one of independent electrons, at zero temperature.

        It is 0 if the channels are open, 1 if the electrons seldom cross, and 1/3 in a metal
        with disorder.

        Parameters
        ----------
        energies
            Energies [eV], of any shape.
        """

        def ratio(e: Array) -> Array:
            crossing = self._crossing(e)
            squares = np.einsum("eij,eji->e", crossing, crossing).real
            return np.asarray(1 - squares / np.trace(crossing, axis1=1, axis2=2).real)

        return self._each(energies, ratio)

    def current(self, left: float, right: float, temperature: float) -> float:
        """Return the current of electrons from left to right [A].

        Parameters
        ----------
        left, right
            Chemical potential of each contact [eV]. Their difference is the voltage.
        temperature
            Temperature of the contacts [K]. It can be zero.
        """

        def window(e: Array) -> Array:
            return fermi(e, left, temperature) - fermi(e, right, temperature)

        integral = self._window(window, (left, right), temperature)
        return float(self.spins / 2 * CONDUCTANCE_QUANTUM * integral[0])

    def current_density(
        self, left: float, right: float, temperature: float, mass: float = 1.0
    ) -> float:
        """Return the current through layers that are wide in the other directions [A/m^2].

        The electrons also move along the layers, with the same mass everywhere [1]_.

        Parameters
        ----------
        left, right
            Chemical potential of each contact [eV].
        temperature
            Temperature of the contacts [K]. It can be zero.
        mass
            Effective mass over the one of the electron.

        References
        ----------
        .. [1] R. Tsu and L. Esaki, "Tunneling in a finite superlattice", Applied Physics Letters
           22, 562 (1973).
        """
        thermal = BOLTZMANN * temperature

        def filled(e: Array, mu: float) -> Array:  # energy along the layers, below mu
            x = mu - e
            return np.maximum(x, 0) if thermal == 0 else thermal * np.logaddexp(0, x / thermal)

        def window(e: Array) -> Array:
            return filled(e, left) - filled(e, right)

        # All the energies count, from the lowest one with electrons in the contacts.
        integral = self._window(window, (left, right, self._bottom(min(left, right))), temperature)
        states = mass / (4 * np.pi * KINETIC) * 1e18  # of each spin, for each eV and m^2
        return float(self.spins * states * CHARGE / (2 * np.pi * HBAR) * integral[0])

    def conductance(self, mu: float, temperature: float = 0.0) -> float:
        """Return the current over a small voltage [S].

        Parameters
        ----------
        mu
            Chemical potential [eV].
        temperature
            Temperature [K].
        """
        if temperature == 0:
            return float(self.spins / 2 * CONDUCTANCE_QUANTUM * self.transmission(mu))
        return self.thermoelectric(mu, temperature).conductance

    def thermoelectric(self, mu: float, temperature: float) -> Thermoelectric:
        """Conductance, thermopower and thermal conductance of the electrons.

        Parameters
        ----------
        mu
            Chemical potential [eV].
        temperature
            Temperature [K], above zero.
        """
        thermal = BOLTZMANN * temperature

        def window(e: Array) -> Array:
            x = (e - mu) / thermal
            slope = 1 / (4 * thermal * np.cosh(np.clip(x / 2, -350, 350)) ** 2)
            return np.asarray(slope * x ** np.arange(3)[:, None])

        zero, one, two = self._window(window, (mu,), temperature)
        conductance = self.spins / 2 * CONDUCTANCE_QUANTUM * zero
        heat = self.spins / 2 * CONDUCTANCE_QUANTUM * BOLTZMANN**2 * temperature
        return Thermoelectric(
            float(conductance), float(-BOLTZMANN * one / zero), float(heat * (two - one**2 / zero))
        )

    # Where the electrons are.

    def local_density(self, energies: ArrayLike, side: Side | None = None) -> Array:
        """Density of states of each site [1/eV], with both spins, along a new last axis.

        Parameters
        ----------
        energies
            Energies [eV], of any shape.
        side
            Only the electrons that come from this contact.
        """
        if side not in ("left", "right", None):
            raise ValueError("side must be 'left' or 'right'")

        def density(e: Array) -> Array:
            total = np.zeros((len(e), self.size))
            if side != "right":
                total += np.concatenate(self._injected(e), axis=1)
            if side != "left":
                total += np.concatenate(self._mirror._injected(e)[::-1], axis=1)
            return self.spins / (2 * np.pi) * total

        return self._each(energies, density)

    def charge(self, left: float, right: float, temperature: float) -> Array:
        """Mean number of electrons in each site, with both spins.

        Bound states have the chemical potential of the right contact.

        Parameters
        ----------
        left, right
            Chemical potential of each contact [eV].
        temperature
            Temperature of the contacts [K]. It can be zero.
        """
        charge = self._equilibrium(right, temperature)
        if left != right:

            def extra(e: Array) -> Array:
                window = fermi(e, left, temperature) - fermi(e, right, temperature)
                return self.local_density(e, "left") * window[:, None]

            edges = _edges((left, right), temperature)
            # A resonance has one electron for each spin, even if it is very narrow.
            count = self._count if self._small else None
            charge = charge + integrate(extra, edges, 1e-9, count, np.inf)
        return charge

    def charged(
        self,
        energy: float,
        left: float,
        right: float,
        temperature: float,
        neutral: float | None = None,
    ) -> Device:
        """Return the device with its levels moved by the charge that it has.

        Each electron more than the neutral charge moves all the levels up. The charge depends
        on the levels, and both are found together. This is a mean field: it does not give the
        steps of the Coulomb blockade.

        Parameters
        ----------
        energy
            Shift for each electron, the square of the charge over the capacitance [eV].
        left, right
            Chemical potential of each contact [eV].
        temperature
            Temperature of the contacts [K]. It can be zero.
        neutral
            Number of electrons without a shift. By default, the ones without a voltage.
        """
        if neutral is None:
            middle = (left + right) / 2
            neutral = float(self.charge(middle, middle, temperature).sum())

        def excess(shift: float) -> float:
            charge = self.shifted(shift).charge(left, right, temperature).sum()
            return float(energy * (charge - neutral) - shift)

        if energy == 0:
            return self
        low, high = -energy * neutral, energy * (self.spins * self.size - neutral)
        # The number of electrons is between zero and two for each site.
        return self.shifted(brentq(excess, low - 1e-9, high + 1e-9, xtol=1e-11))

    def count(self, energies: ArrayLike) -> Array:
        """Count the states below each energy, for one spin.

        It grows by one at each bound state, and more slowly at a resonance.

        Parameters
        ----------
        energies
            Energies [eV], of any shape.
        """
        return self._each(energies, self._count)

    def levels(self, low: float, high: float) -> Levels:
        """Bound states and resonances between two energies.

        Each one is the shortest interval with half a state, among the ones close to it. The
        contacts also give levels, but they are as wide as the distance between them.

        Parameters
        ----------
        low, high
            Limits of the search [eV].

        Examples
        --------
        A well of 5 nm and 0.3 eV in gallium arsenide, with the two bound states below zero:

        >>> import numpy as np
        >>> from landauerkit import chain
        >>> x = np.arange(0, 15, 0.05)
        >>> well = chain(np.where(abs(x - 7.5) < 2.5, -0.3, 0), step=0.05, mass=0.067)
        >>> well.levels(-0.3, -0.001).energy.round(2)
        array([-0.21, -0.01])
        """
        first, last = self.count(np.array([low, high]))
        states = np.arange(first, last, 1 / 16)

        def edges(states: Array) -> tuple[Array, Array, Array]:
            """Energies with this number of states below, and the ones a quarter around."""
            targets = np.add.outer([-0.25, 0, 0.25], states)
            below, above = np.full(targets.shape, low), np.full(targets.shape, high)
            for _ in range(56):
                middle = (below + above) / 2
                under = self.count(middle) < targets
                below, above = np.where(under, middle, below), np.where(under, above, middle)
            start, centre, end = (below + above) / 2
            return start, centre, end

        states = states[(states - 0.25 > first) & (states + 0.25 < last)]
        start, _, end = edges(states)
        smallest = 64 * np.spacing(max(abs(low), abs(high)))
        narrow = np.pad(1 / np.maximum(end - start, smallest), 1)
        peaks, _ = find_peaks(narrow)
        before, top, after = narrow[peaks - 1], narrow[peaks], narrow[peaks + 1]
        bend = 2 * top - before - after
        move = np.divide(after - before, 2 * bend, out=np.zeros(len(peaks)), where=bend > 0)
        start, centre, end = edges(states[peaks - 1] + move / 16)
        return Levels(centre, end - start)

    # Green's functions.

    @cached_property
    def _mirror(self) -> Device:
        """The same device, seen from the other side."""
        hoppings = [hopping.conj().T for hopping in self.hoppings[::-1]]
        return replace(
            self, blocks=self.blocks[::-1], hoppings=hoppings, left=self.right, right=self.left
        )

    @property
    def _small(self) -> bool:
        """Whether counting the states is fast."""
        return max(len(block) for block in self.blocks) <= 8

    def _each(self, energies: ArrayLike, function: Callable[[Array], Array]) -> Array:
        """Call a function with a flat array of energies, in parts that fit in the memory."""
        energies = np.asarray(energies, dtype=float)
        flat = energies.ravel()
        part = max(1, int(3e7 / sum(len(block) ** 2 for block in self.blocks)))
        parts = [function(flat[k : k + part]) for k in range(0, max(len(flat), 1), part)]
        values = np.concatenate(parts)
        return values.reshape(energies.shape + values.shape[1:])

    def _contacts(self, energies: Matrix) -> tuple[Matrix | None, Matrix | None]:
        """Self-energies of the two contacts."""
        left, right = self.left, self.right
        return (
            None if left is None else left.self_energy(energies),
            None if right is None else right.self_energy(energies),
        )

    def _pivots(self, energies: Matrix, left: Matrix | None, right: Matrix | None) -> list[Matrix]:
        """Inverses of the Green's functions of each slice joined to the ones on its right."""
        last = len(self.blocks) - 1
        pivots: list[Matrix] = []
        for k in range(last, -1, -1):
            block = self.blocks[k]
            pivot: Matrix = energies[:, None, None] * np.eye(len(block)) - block
            if k == last and right is not None:
                pivot = pivot - right
            if k == 0 and left is not None:
                pivot = pivot - left
            if k < last:
                hopping = self.hoppings[k]
                pivot = pivot - _dot(_dot(hopping, _inverse(pivots[-1])), hopping.conj().T)
            pivots.append(pivot)
        return pivots[::-1]

    def _across(self, energies: Array) -> tuple[Matrix, Matrix, Matrix]:
        """Green's function from the first to the last slice, and broadening of the contacts."""
        left, right = self._contacts(energies)
        if left is None or right is None:
            raise ValueError("the device needs two contacts")
        pivots = self._pivots(energies, left, right)
        green = _inverse(pivots[0])
        for hopping, pivot in zip(self.hoppings, pivots[1:], strict=True):
            green = _dot(_dot(_inverse(pivot), hopping.conj().T), green)
        return green, _broadening(left), _broadening(right)

    def _crossing(self, energies: Array) -> Matrix:
        """Matrix with the transmission of the channels as eigenvalues."""
        green, left, right = self._across(energies)
        return _dot(_dot(_dot(right, green), left), green.conj().swapaxes(1, 2))

    def _injected(self, energies: Array) -> list[Array]:
        """Density in the sites of each slice of the electrons that come from the left."""
        left, right = self._contacts(energies)
        if left is None:
            return [np.zeros((len(energies), len(block))) for block in self.blocks]
        pivots = self._pivots(energies, left, right)
        wave = _dot(_inverse(pivots[0]), _root(_broadening(left)))
        density = [(np.abs(wave) ** 2).sum(axis=2)]
        for hopping, pivot in zip(self.hoppings, pivots[1:], strict=True):
            wave = _dot(_dot(_inverse(pivot), hopping.conj().T), wave)
            density.append((np.abs(wave) ** 2).sum(axis=2))
        return density

    def _diagonal(self, energies: Matrix) -> Matrix:
        """Diagonal of the Green's function."""
        pivots = self._pivots(energies, *self._contacts(energies))
        green = _inverse(pivots[0])
        diagonal = [np.diagonal(green, axis1=1, axis2=2)]
        for hopping, pivot in zip(self.hoppings, pivots[1:], strict=True):
            own = _inverse(pivot)
            green = own + _dot(_dot(_dot(_dot(own, hopping.conj().T), green), hopping), own)
            diagonal.append(np.diagonal(green, axis1=1, axis2=2))
        return np.concatenate(diagonal, axis=1)

    def _count(self, energies: Array) -> Array:
        total = np.zeros(len(energies))
        for pivot in self._pivots(energies, *self._contacts(energies)):
            values = pivot[:, 0] if pivot.shape[1] == 1 else np.linalg.eigvals(pivot)
            total += (1 - np.arctan2(np.abs(values.imag), values.real) / np.pi).sum(axis=1)
        return total

    # Integrals over the energy.

    def _window(
        self, window: Callable[[Array], Array], points: tuple[float, ...], temperature: float
    ) -> Array:
        """Integral of the transmission times one or several functions."""

        def function(e: Array) -> Array:
            return np.asarray((self.transmission(e) * window(e)).reshape(-1, len(e)).T)

        edges = _edges(points, temperature)
        bound = float(min(len(block) for block in self.blocks))
        return integrate(function, edges, 1e-9, self._count if self._small else None, bound)

    def _bottom(self, start: float) -> float:
        """Energy below all the states of the device and close to them."""
        reach = max(float(np.abs(hopping).sum()) for hopping in (*self.hoppings, np.zeros(1)))
        lowest = min(float(np.linalg.eigvalsh(block)[0]) for block in self.blocks)
        return min(start, lowest - 2 * reach)

    def _equilibrium(self, mu: float, temperature: float) -> Array:
        """Charge with the same chemical potential in the contacts.

        The Green's function has no poles above the real axis. The integral over the energy can
        then be a sum over some complex energies.
        """
        if temperature == 0:

            def vertical(u: Array) -> Array:  # energies mu + i u / (1 - u)
                return np.asarray(
                    self._diagonal(mu + 1j * u / (1 - u)).real / (1 - u[:, None]) ** 2
                )

            integral = integrate(vertical, np.array([0, 0.5, 1]), 1e-10)
            return np.asarray(self.spins * (0.5 + integral / np.pi))
        thermal = BOLTZMANN * temperature
        reach = max(float(np.linalg.norm(m, 2)) for m in (*self.blocks, *self.hoppings))
        size = max(3 * reach + abs(mu), 1e4 * thermal, 100.0) / thermal
        poles, residues = fermi_poles(5 + int(1.75 * np.sqrt(size)))
        diagonal = self._diagonal(mu + 1j * thermal * poles)
        return np.asarray(self.spins * (0.5 + 2 * thermal * residues @ diagonal.real))


def _edges(points: tuple[float, ...], temperature: float) -> Array:
    """First intervals for an integral around the chemical potentials."""
    steps = np.array([-37, -12, -4, 0, 4, 12, 37]) * BOLTZMANN * temperature
    return np.unique(np.add.outer(points, steps))


def _dot(first: Matrix, second: Matrix) -> Matrix:
    """Product of matrices, faster if they have one element."""
    if first.shape[-2:] == second.shape[-2:] == (1, 1):
        return np.asarray(first * second)
    return np.asarray(first @ second)


def _inverse(matrix: Matrix) -> Matrix:
    # A tiny imaginary part, for the energies that are exactly a level of a closed device.
    matrix = matrix + 1e-30j * np.eye(matrix.shape[-1])
    return np.asarray(1 / matrix if matrix.shape[-1] == 1 else np.linalg.inv(matrix))


def _broadening(sigma: Matrix) -> Matrix:
    """Rate of escape to a contact."""
    return np.asarray(1j * (sigma - sigma.conj().swapaxes(1, 2)))


def _root(gamma: Matrix) -> Matrix:
    """Square root of a broadening."""
    if gamma.shape[1] == 1:
        return np.asarray(np.sqrt(np.maximum(gamma.real, 0)), dtype=complex)
    values, vectors = np.linalg.eigh(gamma)
    root = np.sqrt(np.maximum(values, 0))
    return np.asarray((vectors * root[:, None, :]) @ vectors.conj().swapaxes(1, 2))
