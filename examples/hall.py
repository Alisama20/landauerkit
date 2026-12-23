"""A strip in a strong magnetic field: the electrons go along the edges.

The conductance is a whole number of quanta, although there are impurities. The electrons that
enter on the left go along one side, and the impurities cannot send them back.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from landauerkit import strip

IMAGES = Path(__file__).parent.parent / "docs" / "images"
LENGTH, WIDTH, STEP = 400.0, 200.0, 4.0  # nm
ENERGY = 0.012  # eV


def main():
    impurities = np.random.default_rng(3).uniform((60, 20, -0.012), (340, 180, 0.012), (40, 3))

    def potential(x, y):
        hills = [e * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 15**2) for a, b, e in impurities]
        return sum(hills)

    def make(field):
        return strip(LENGTH, WIDTH, STEP, mass=0.067, potential=potential, field=field)

    fields = np.linspace(0, 6, 61)
    conductance = [float(make(field).transmission(ENERGY)) for field in fields]
    for field in (3.5, 5.5):
        print(f"{field} T: {make(field).transmission(ENERGY):.6f} quanta")

    fig, axes = plt.subplot_mosaic(
        [["steps", "none"], ["steps", "strong"]],
        figsize=(9.5, 4.6),
        layout="constrained",
        width_ratios=(1, 1.1),
    )
    axes["steps"].plot(fields, conductance, color="#2a78d6")
    axes["steps"].set(xlabel="Magnetic field [T]", ylabel=r"Conductance [$2e^2/h$]", ylim=(0, None))
    axes["steps"].grid(axis="y", color="0.9")
    axes["steps"].spines[["top", "right"]].set_visible(False)
    for name, field in (("none", 0.0), ("strong", 5.5)):
        device = make(field)
        density = device.local_density(ENERGY, side="left").reshape(round(LENGTH / STEP), -1)
        limit = np.percentile(density, 99.5)
        axes[name].imshow(
            density.T, origin="lower", extent=(0, LENGTH, 0, WIDTH), cmap="magma", vmax=limit
        )
        axes[name].set(title=f"{field:g} T", xlabel="x [nm]", ylabel="y [nm]")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "hall.png", dpi=110)


if __name__ == "__main__":
    main()
