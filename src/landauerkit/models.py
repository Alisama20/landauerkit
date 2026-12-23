"""The usual devices: layers, molecules, strips of a semiconductor and ribbons of graphene."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from landauerkit._integrate import Array
from landauerkit.constants import FLUX, KINETIC
from landauerkit.device import Device, Matrix
from landauerkit.leads import Periodic, WideBand

__all__ = ["chain", "graphene", "lattice", "molecule", "strip"]

Potential = Callable[[Array, Array], ArrayLike]


def chain(
    potential: ArrayLike, step: float, mass: ArrayLike = 1.0, *, closed: bool = False
) -> Device:
    """Make a line, or some flat layers that the electrons cross.

    Finite differences of the equation of Schrödinger with an effective mass. The potential goes
    on without a change in the contacts.

    Parameters
    ----------
    potential
        Potential at each point [eV].
    step
        Distance between points [nm].
    mass
        Effective mass over the one of the electron: a number, or one for each point.
    closed
        Put a wall at each end, one step after the last point, in place of the contacts.

    Examples
    --------
    A barrier of 1 nm and 0.3 eV:

    >>> import numpy as np
    >>> from landauerkit import chain
    >>> x = np.arange(0, 5, 0.05)
    >>> barrier = chain(np.where(abs(x - 2.5) < 0.5, 0.3, 0), step=0.05)
    >>> barrier.transmission([0.1, 0.4]).round(2)
    array([0.05, 0.64])
    """
    potential = np.atleast_1d(np.asarray(potential, dtype=float))
    masses = np.broadcast_to(np.asarray(mass, dtype=float), potential.shape)
    if potential.ndim != 1 or step <= 0 or np.any(masses <= 0):
        raise ValueError("the potential must be a line, and the step and the mass positive")
    between = np.concatenate([masses[:1], (masses[1:] + masses[:-1]) / 2, masses[-1:]])
    hopping = KINETIC / (between * step**2)
    onsite = potential + hopping[:-1] + hopping[1:]
    left, right = (Periodic(potential[k] + 2 * hopping[k], -hopping[k]) for k in (0, -1))
    return Device(
        list(onsite[:, None, None]),
        list(-hopping[1:-1, None, None]),
        None if closed else left,
        None if closed else right,
        sites=np.asarray(step * np.arange(len(potential))[:, None], dtype=float),
    )


def molecule(hamiltonian: ArrayLike, left: ArrayLike, right: ArrayLike) -> Device:
    """Make a few levels between two metals.

    Parameters
    ----------
    hamiltonian
        Energies of the levels, or orbitals, and what joins them [eV]. A number is one level.
    left, right
        Rate of escape from each orbital to each contact over the reduced constant of Planck
        [eV]: numbers, or a matrix.

    Examples
    --------
    One level is fully open at its energy if both contacts are the same:

    >>> from landauerkit import molecule
    >>> level = molecule(0.3, left=0.1, right=0.1)
    >>> level.transmission([0.3, 0.4]).round(12)
    array([1. , 0.5])
    """
    return Device(
        [np.atleast_2d(hamiltonian)], [], WideBand(np.asarray(left)), WideBand(np.asarray(right))
    )


def lattice(
    cell: ArrayLike,
    period: float,
    slices: int,
    bond: float,
    hopping: float,
    potential: Potential | None = None,
    field: float = 0.0,
) -> Device:
    """Make a lattice in a plane, with the sites joined to their nearest neighbours.

    Parameters
    ----------
    cell
        Positions ``x, y`` of the sites of one slice [nm].
    period
        Distance between slices along x [nm].
    slices
        Number of slices. The contacts are more slices like the first and the last one.
    bond
        Distance between neighbours [nm].
    hopping
        Hamiltonian between neighbours [eV].
    potential
        Function of the arrays ``x`` and ``y`` that gives the energy of the sites [eV]. Where it
        is infinite there is no site.
    field
        Magnetic field normal to the plane [T].
    """
    cell = np.atleast_2d(np.asarray(cell, dtype=float))
    x = cell[:, 0] + period * np.arange(slices)[:, None]
    y = np.broadcast_to(cell[:, 1], x.shape)
    energy = np.zeros(x.shape) if potential is None else np.asarray(potential(x, y), dtype=float)
    energy = np.broadcast_to(energy, x.shape)
    keep = np.isfinite(energy)
    if not keep.any(axis=1).all():
        raise ValueError("the potential cuts the device in two")

    def join(offset: float) -> Matrix:  # with the slice at this distance
        across = cell[:, None, 0] - cell[None, :, 0] - offset
        along = cell[:, None, 1] - cell[None, :, 1]
        near = np.abs(np.hypot(across, along) - bond) < 0.01 * bond
        if field == 0:
            return np.asarray(hopping * near)
        # The vector potential goes along x, so all the slices are equal.
        phase = FLUX * field * across * (cell[:, None, 1] + cell[None, :, 1]) / 2
        return np.asarray(hopping * near * np.exp(1j * phase))

    inside, onwards = join(0.0), join(period)
    blocks = [inside[np.ix_(k, k)] + np.diag(e[k]) for e, k in zip(energy, keep, strict=True)]
    hoppings = [onwards[np.ix_(a, b)] for a, b in pairwise(keep)]
    first, last = keep[0], keep[-1]
    return Device(
        blocks,
        hoppings,
        Periodic(blocks[0], onwards[np.ix_(first, first)].conj().T),
        Periodic(blocks[-1], onwards[np.ix_(last, last)]),
        sites=np.column_stack([x[keep], y[keep]]),
    )


def strip(
    length: float,
    width: float,
    step: float,
    mass: float = 1.0,
    potential: Potential | None = None,
    field: float = 0.0,
) -> Device:
    """Make a strip of a two-dimensional electron gas, between two walls.

    Parameters
    ----------
    length, width
        Size along x, from one contact to the other, and along y [nm]. The walls are at ``y = 0``
        and ``y = width``.
    step
        Distance between points [nm].
    mass
        Effective mass over the one of the electron.
    potential
        Function of the arrays ``x`` and ``y`` that gives the potential [eV]. It can be infinite.
    field
        Magnetic field normal to the plane [T].

    Examples
    --------
    Each channel that opens adds one to the transmission:

    >>> from landauerkit import strip
    >>> strip(length=20, width=50, step=2, mass=0.067).transmission([0.005, 0.015]).round(5)
    array([1., 2.])
    """
    rows = round(width / step) - 1
    if rows < 1:
        raise ValueError("the strip is too narrow for this step")
    hopping = KINETIC / (mass * step**2)

    def energy(x: Array, y: Array) -> Array:
        extra = np.zeros(x.shape) if potential is None else np.asarray(potential(x, y))
        return np.asarray(4 * hopping + extra)

    cell = np.column_stack([np.zeros(rows), step * np.arange(1, rows + 1)])
    return lattice(cell, step, round(length / step), step, -hopping, energy, field)


def graphene(
    length: float,
    width: float,
    edge: Literal["zigzag", "armchair"] = "zigzag",
    potential: Potential | None = None,
    field: float = 0.0,
    *,
    hopping: float = -2.7,
    bond: float = 0.142,
) -> Device:
    """Make a ribbon of graphene.

    Parameters
    ----------
    length, width
        Size along x, from one contact to the other, and along y [nm]. They are rounded to a
        whole number of cells.
    edge
        Shape of the two long sides.
    potential
        Function of the arrays ``x`` and ``y`` that gives the potential [eV]. The contacts have
        the one of the two ends.
    field
        Magnetic field normal to the plane [T].
    hopping
        Hamiltonian between neighbours [eV].
    bond
        Distance between neighbours [nm].

    Examples
    --------
    >>> from landauerkit import graphene
    >>> ribbon = graphene(length=5, width=3)
    >>> ribbon.transmission([0.01, 1.0]).round(3)
    array([1., 3.])
    """
    half = 3**0.5 / 2
    if edge == "zigzag":
        k = np.arange(max(round((width / bond + 1) / 1.5), 1))
        first = np.column_stack([half * (k % 2), 1.5 * k])
        second = np.column_stack([half * ((k + 1) % 2), 1.5 * k + 0.5])
        period = 2 * half
    elif edge == "armchair":
        k = np.arange(round(width / bond / half) + 1)
        first = np.column_stack([1.5 * (k % 2), half * k])
        second = first + np.array([1, 0])
        period = 3.0
    else:
        raise ValueError("edge must be 'zigzag' or 'armchair'")
    cell = bond * np.concatenate([first, second])
    slices = max(round(length / (period * bond)), 1)
    return lattice(cell, period * bond, slices, bond, hopping, potential, field)
