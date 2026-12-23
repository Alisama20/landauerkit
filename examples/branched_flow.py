"""Electrons that leave a narrow gap and cross a semiconductor with some disorder.

The disorder is weak and smooth, but the electrons gather in branches. They were seen with the
tip of a microscope by M. A. Topinka et al., Nature 410, 183 (2001).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from landauerkit import strip

IMAGES = Path(__file__).parent.parent / "docs" / "images"
LENGTH, WIDTH, STEP = 1800.0, 1000.0, 5.0  # nm
ENERGY = 0.012  # eV


def main():
    noise = gaussian_filter(np.random.default_rng(5).normal(size=(400, 240)), 6)
    noise *= 0.09 * ENERGY / noise.std()

    def potential(x, y):
        hills = map_coordinates(noise, [x / STEP + 10, y / STEP + 10], order=1)
        hills = hills * np.clip((x - 100) / 100, 0, 1)
        wall = (np.abs(x - 60) < 15) & (np.abs(y - WIDTH / 2) > 32)
        return np.where(wall, np.inf, hills)

    device = strip(LENGTH, WIDTH, STEP, mass=0.067, potential=potential)
    print(f"{device.size} sites, open channels: {np.round(device.channels(ENERGY)[:4], 3)}")

    density = device.local_density(ENERGY, side="left")
    image = np.full((round(LENGTH / STEP), round(WIDTH / STEP) - 1), np.nan)
    column, row = np.round(device.sites.T / STEP).astype(int)
    image[column, row - 1] = density
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.set_facecolor("0.6")
    limit = np.nanpercentile(image[30:], 99.7)
    ax.imshow(np.sqrt(image.T), extent=(0, LENGTH, 0, WIDTH), cmap="magma", vmax=limit**0.5, vmin=0)
    ax.set_xlim(45, None)  # before the gap there are waves in both directions
    ax.set(xlabel="x [nm]", ylabel="y [nm]")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "branched_flow.png", dpi=110)


if __name__ == "__main__":
    main()
