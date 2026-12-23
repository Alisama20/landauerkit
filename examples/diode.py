"""Resonant tunnelling diode: the current goes down when the voltage goes up.

Two barriers of AlGaAs in GaAs leave a well with one level. The electrons only cross with the
energy of that level, and the voltage moves it below the electrons of the contact.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from landauerkit import chain

IMAGES = Path(__file__).parent.parent / "docs" / "images"
STEP = 0.1  # nm
FERMI = 0.054  # eV, for 1e18 electrons per cubic centimetre at low temperature


def layers(voltage):
    """Contacts of 5 nm, barriers of 2.5 nm and a well of 5 nm. The voltage drops in the middle."""
    x = np.arange(0, 20, STEP) + STEP / 2
    barrier = ((x > 5) & (x < 7.5)) | ((x > 12.5) & (x < 15))
    drop = np.clip((x - 5) / 10, 0, 1)
    return (
        x,
        chain(0.3 * barrier - voltage * drop, STEP, mass=0.067),
        0.3 * barrier - voltage * drop,
    )


def main():
    voltages = np.linspace(0, 0.4, 41)
    fig, (bands, chart) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for temperature, colour in ((77, "#2a78d6"), (300, "#e34948")):
        current = np.array(
            [
                layers(v)[1].current_density(FERMI, FERMI - v, temperature, mass=0.067)
                for v in voltages
            ]
        )
        chart.plot(voltages, current / 1e9, color=colour, label=f"{temperature} K")
        peak = np.argmax(current[: len(voltages) * 3 // 4])
        print(
            f"{temperature} K: peak of {current[peak] / 1e7:.0f} kA/cm2 at {voltages[peak]:.2f} V,"
            f" {current[peak] / current[peak:].min():.1f} times the valley"
        )
    chart.set(xlabel="Voltage [V]", ylabel=r"Current [$10^5$ A/cm$^2$]", ylim=(0, None))
    chart.legend(frameon=False)
    chart.spines[["top", "right"]].set_visible(False)

    x, device, potential = layers(0.15)
    level = device.levels(-0.05, 0.12)
    sharp = np.argmin(level.width)
    print(f"0.15 V: level at {level.energy[sharp]:.4f} eV, {level.width[sharp] * 1e3:.2f} meV wide")
    bands.plot(x, potential, color="0.3")
    bands.plot((7.5, 12.5), [level.energy[sharp]] * 2, color="#1baf7a", lw=2)
    bands.fill_between((0, 5), 0, FERMI, color="#2a78d6", alpha=0.3, lw=0)
    bands.fill_between((15, 20), -0.15, FERMI - 0.15, color="#2a78d6", alpha=0.3, lw=0)
    bands.set(xlabel="x [nm]", ylabel="Energy [eV]", title="0.15 V")
    bands.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "diode.png", dpi=110)


if __name__ == "__main__":
    main()
