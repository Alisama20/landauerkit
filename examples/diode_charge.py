"""Resonant tunnelling diode where the potential follows the charge.

The electrons in the well raise its level, so the diode stays in resonance up to a higher voltage.
If the voltage then goes down, the well is empty and the resonance comes back later. Between the
two jumps the diode has two currents for the same voltage.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quansport import Layers

IMAGES = Path(__file__).parent.parent / "docs" / "images"
STEP = 0.5  # nm
TEMPERATURE = 77


def main():
    x = np.arange(0, 57, STEP) + STEP / 2
    barrier = 0.3 * (((x > 22) & (x < 24)) | ((x > 29) & (x < 34)))
    doping = np.where((x < 18) | (x > 39), 1e18, 1e15)
    layers = Layers(barrier, STEP, mass=0.067, doping=doping, reservoirs=(22, 18))

    voltages = np.concatenate([np.arange(0, 0.28, 0.04), np.arange(0.28, 0.6, 0.02)])
    up = list(layers.sweep(voltages, TEMPERATURE))
    down = [up[-1]]
    for voltage in voltages[-2::-1]:
        down.append(layers.solve(voltage, TEMPERATURE, down[-1]))
    down = down[::-1]
    currents = np.array([[state.current_density for state in states] for states in (up, down)])
    two = voltages[currents[0] > 1.5 * currents[1]]
    print(f"two currents from {two[0]:.2f} V to {two[-1]:.2f} V")
    peak = np.argmax(currents[0] / 1e7 * (voltages < 0.55))
    print(f"peak of {currents[0][peak] / 1e7:.0f} kA/cm2 at {voltages[peak]:.2f} V")

    fig, (chart, bands) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    here = int(np.argmin(abs(voltages - 0.4)))
    for current, states, colour, name in (
        (currents[0], up, "#2a78d6", "voltage up"),
        (currents[1], down, "#e34948", "voltage down"),
    ):
        chart.plot(voltages, current / 1e9, color=colour, label=name)
        bands.plot(x, states[here].potential, color=colour)
        well = (x > 24) & (x < 29)
        electrons = states[here].density[well].sum() * STEP * 1e-7
        print(f"{name}: {electrons:.1e} electrons/cm2 in the well at {voltages[here]:.2f} V")
    chart.axvline(voltages[here], color="0.8", lw=1, zorder=0)
    chart.set(xlabel="Voltage [V]", ylabel=r"Current [$10^5$ A/cm$^2$]", ylim=(0, None))
    chart.legend(frameon=False)
    bands.set(xlabel="x [nm]", ylabel="Energy [eV]", title=f"{voltages[here]:.2f} V")
    for axis in (chart, bands):
        axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "diode_charge.png", dpi=110)


if __name__ == "__main__":
    main()
