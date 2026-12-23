"""Contacts: what the device sees at its two ends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = ["Lead", "Periodic", "WideBand"]

Complex = NDArray[np.complex128]


class Lead(Protocol):
    """Anything with a self-energy can be a contact."""

    def self_energy(self, energies: NDArray[Any]) -> Complex:
        """Self-energy on the sites of the end slice.

        Parameters
        ----------
        energies
            One-dimensional array of ``n`` energies [eV]. A real one is the limit from above.
            The device also asks for complex ones, with a positive imaginary part.

        Returns
        -------
        array
            Shape ``(n, sites, sites)`` [eV].
        """


@dataclass(frozen=True)
class WideBand:
    """Metal with the same density of states at all energies.

    Parameters
    ----------
    broadening
        Rate of escape from the device over the reduced constant of Planck [eV]: one number for
        each site of the end slice, or a matrix.
    """

    broadening: NDArray[Any]

    def __post_init__(self) -> None:
        gamma = np.atleast_1d(np.asarray(self.broadening))
        gamma = np.diag(gamma) if gamma.ndim == 1 else gamma
        if not np.allclose(gamma, gamma.conj().T) or np.linalg.eigvalsh(gamma)[0] < -1e-12:
            raise ValueError("the broadening must be a Hermitian matrix without negative values")
        object.__setattr__(self, "broadening", gamma)

    def self_energy(self, energies: NDArray[Any]) -> Complex:
        """Self-energy, ``-0.5j * broadening``."""
        return np.broadcast_to(-0.5j * self.broadening, (len(energies), *self.broadening.shape))


@dataclass(frozen=True)
class Periodic:
    """Wire without end, made of equal slices.

    Parameters
    ----------
    onsite
        Hamiltonian of a slice [eV].
    hopping
        Element ``[i, j]`` joins the site ``i`` of a slice with the site ``j`` of the next one
        into the lead [eV]. It also joins the end of the device with the first slice.
    """

    onsite: NDArray[Any]
    hopping: NDArray[Any]

    def __post_init__(self) -> None:
        onsite, hopping = np.atleast_2d(self.onsite), np.atleast_2d(self.hopping)
        if onsite.shape != hopping.shape or onsite.shape[0] != onsite.shape[1]:
            raise ValueError("onsite and hopping must be square and of the same size")
        if not np.allclose(onsite, onsite.conj().T):
            raise ValueError("onsite must be Hermitian")
        object.__setattr__(self, "onsite", onsite)
        object.__setattr__(self, "hopping", hopping)

    def self_energy(self, energies: NDArray[Any]) -> Complex:
        """Self-energy of the wire.

        With one site it has a formula. With more, the wire is halved again and again until the
        two ends do not see each other [1]_.

        References
        ----------
        .. [1] M. P. López Sancho, J. M. López Sancho and J. Rubio, "Highly convergent schemes
           for the calculation of bulk and surface Green functions", Journal of Physics F 15,
           851 (1985).
        """
        size = float(np.linalg.norm(self.hopping, 2))
        if len(self.onsite) == 1:
            x = ((energies - self.onsite[0, 0].real) / (2 * size)).astype(complex)
            root = np.sqrt(x - 1) * np.sqrt(x + 1)
            return np.asarray(size * (x - root))[:, None, None]
        # The imaginary part makes the waves of the wire die out after some 1e8 slices.
        z = energies + np.where(np.imag(energies) == 0, 1e-8j * size, 0)
        sigma = self._halve(z)
        pivot = z[:, None, None] * np.eye(len(self.onsite)) - self.onsite - sigma
        error = sigma - self.hopping @ np.linalg.inv(pivot) @ self.hopping.conj().T
        wrong = np.abs(error).max(axis=(1, 2)) > 1e-7 * size
        if wrong.any():
            # The energy is a level of a piece of the wire, and the digits were lost. Four
            # energies around it give the value with an error of fourth order.
            around = z[wrong] + 4e-3 * size * np.array([[-2], [-1], [1], [2]])
            values = self._halve(around.ravel()).reshape(4, -1, *sigma.shape[1:])
            sigma[wrong] = np.einsum("k,k...->...", [-1 / 6, 2 / 3, 2 / 3, -1 / 6], values)
        return sigma

    def _halve(self, energies: Complex) -> Complex:
        z = energies[:, None, None] * np.eye(len(self.onsite))
        inwards: NDArray[Any] = self.hopping[None]
        outwards = inwards.conj().swapaxes(1, 2)
        surface = bulk = self.onsite[None]
        while (
            max(np.abs(inwards).max(), np.abs(outwards).max()) > 1e-14 * np.abs(self.hopping).max()
        ):
            green = np.linalg.inv(z - bulk)
            go, back = inwards @ green, outwards @ green
            step = go @ outwards
            surface = surface + step
            bulk = bulk + step + back @ inwards
            inwards, outwards = go @ inwards, back @ outwards
        return np.asarray(surface - self.onsite)
