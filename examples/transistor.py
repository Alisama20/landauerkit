"""Currents of a transistor without collisions, and of one level that fills with electrons."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from landauerkit import BallisticTransistor, molecule

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUES = ("#a9cbf0", "#6ea6e5", "#2a78d6", "#1c5399", "#0f3059")


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    transistor = BallisticTransistor(mass=0.19, oxide=1.5, threshold=0.3)
    drain = np.linspace(0, 0.6, 121)
    for gate, colour in zip((0.4, 0.5, 0.6, 0.7, 0.8), BLUES, strict=True):
        current = transistor.current(gate, drain)
        left.plot(drain, current / 1e3, color=colour)
        left.annotate(f"{gate} V", (0.6, current[-1] / 1e3), (4, -3), textcoords="offset points")
        print(f"gate at {gate} V: {current[-1]:.0f} uA/um")
    left.set(xlabel="Drain voltage [V]", ylabel=r"Current [mA/$\mu$m]", title="Transistor")
    left.set(xlim=(0, 0.6), ylim=(0, None))

    level = molecule(0.3, left=0.1, right=0.1)
    voltages = np.linspace(-4, 4, 161)
    for charging, colour in ((0.0, BLUES[1]), (0.5, BLUES[2]), (1.5, BLUES[4])):
        current = [
            level.charged(charging, v / 2, -v / 2, 298).current(v / 2, -v / 2, 298)
            for v in voltages
        ]
        right.plot(voltages, np.array(current) * 1e6, color=colour, label=f"{charging} eV")
    right.set(xlabel="Voltage [V]", ylabel=r"Current [$\mu$A]", title="One level")
    right.legend(title="Shift for each electron", frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "transistor.png", dpi=110)


if __name__ == "__main__":
    main()
