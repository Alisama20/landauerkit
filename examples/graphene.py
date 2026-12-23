"""A wide and short sheet of graphene, with and without electrons.

At the energy where the two bands touch there are no states. The sheet still conducts, with a
conductivity of 4 e^2 / (pi h), and its noise is the one of a dirty metal: a Fano factor of 1/3.
J. Tworzydlo et al., Physical Review Letters 96, 246802 (2006).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from landauerkit import graphene

IMAGES = Path(__file__).parent.parent / "docs" / "images"
LENGTH, WIDTH = 3.0, 16.0  # nm


def main():
    def potential(x, y):  # contacts with many electrons
        return np.where((x < 1) | (x > LENGTH + 1), -1.6, 0.0)

    sheet = graphene(LENGTH + 2, WIDTH, "zigzag", potential)
    energies = np.linspace(-0.6, 0.6, 25)
    transmission, fano = sheet.transmission(energies), sheet.fano(energies)
    conductivity = transmission * LENGTH / np.ptp(sheet.sites[:, 1]) / (2 / np.pi)
    middle = len(energies) // 2
    print(f"conductivity {conductivity[middle]:.3f} x 4e^2/(pi h), Fano factor {fano[middle]:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot(energies, conductivity, color="#2a78d6")
    axes[0].axhline(1, color="0.5", lw=1, ls="--")
    axes[0].set(ylabel=r"Conductivity [$4e^2/\pi h$]", ylim=(0, None))
    axes[1].plot(energies, fano, color="#2a78d6")
    axes[1].axhline(1 / 3, color="0.5", lw=1, ls="--")
    axes[1].text(-0.59, 1 / 3 + 0.008, "1/3", color="0.4")
    axes[1].set(ylabel="Fano factor", ylim=(0, 0.5))
    for ax in axes:
        ax.set_xlabel("Energy from the point where the bands touch [eV]")
        ax.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "graphene.png", dpi=110)


if __name__ == "__main__":
    main()
