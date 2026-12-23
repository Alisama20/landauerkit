"""A ring of six atoms of carbon between two metals.

The electrons can go around on both sides. If the contacts are at opposite atoms, the two ways
have the same length. If they are not, the waves cancel in the middle of the gap.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from landauerkit import molecule

IMAGES = Path(__file__).parent.parent / "docs" / "images"
HOPPING = -2.5  # eV, between the orbitals of two neighbours


def main():
    ring = np.zeros((6, 6))
    atoms = np.arange(6)
    ring[atoms, atoms - 1] = ring[atoms - 1, atoms] = HOPPING

    energies = np.linspace(-6, 6, 1201)
    fig, (drawing, chart) = plt.subplots(
        1, 2, figsize=(9, 3.6), layout="constrained", width_ratios=(1, 2.4)
    )
    angles = np.pi / 2 - atoms * np.pi / 3
    x, y = np.cos(angles), np.sin(angles)
    drawing.plot(np.append(x, x[0]), np.append(y, y[0]), color="0.3", lw=2, zorder=0)
    drawing.scatter(x, y, s=130, color="0.3")
    drawing.annotate("left", (x[0], y[0]), (0, 14), textcoords="offset points", ha="center")
    for name, atom, colour in (("opposite", 3, "#2a78d6"), ("not opposite", 2, "#e34948")):
        left, right = np.zeros(6), np.zeros(6)
        left[0], right[atom] = 0.5, 0.5
        device = molecule(ring, left, right)
        chart.semilogy(energies, device.transmission(energies), color=colour, label=name)
        drawing.scatter(x[atom], y[atom], s=130, color=colour)
        print(f"{name}: {device.conductance(0.0, 300):.2e} S at 300 K")
    drawing.set(aspect="equal", xlim=(-1.4, 1.4), ylim=(-1.3, 1.5))
    drawing.set_axis_off()
    chart.set(xlabel="Energy from the middle of the gap [eV]", ylabel="Transmission")
    chart.set_ylim(1e-7, 2)
    chart.legend(title="Right contact", frameon=False, loc="lower right")
    chart.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "benzene.png", dpi=110)


if __name__ == "__main__":
    main()
