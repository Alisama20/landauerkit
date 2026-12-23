import numpy as np
import pytest
from scipy.integrate import quad

from landauerkit import BallisticTransistor
from landauerkit.constants import BOLTZMANN, CHARGE, KINETIC, VACUUM

PLANCK, ELECTRON = 1.054571817e-34, 9.1093837e-31  # J s, kg


def one_contact(mu, temperature, mass):
    """Current for each metre of the electrons of one contact, summed over their directions."""
    thermal = BOLTZMANN * temperature * CHARGE

    def flux(k):  # velocity times occupation; the integral of the cosine is 2
        energy = (PLANCK * k) ** 2 / (2 * mass * ELECTRON)
        return 2 * PLANCK * k**2 / (mass * ELECTRON) / (1 + np.exp(energy / thermal - mu))

    top = np.sqrt(2 * mass * ELECTRON * thermal * (max(mu, 0) + 40)) / PLANCK
    return 2 * CHARGE / (2 * np.pi) ** 2 * quad(flux, 0, top, limit=200)[0]


@pytest.mark.parametrize("temperature", [4.0, 300.0])
def test_current_by_hand(temperature):
    transistor = BallisticTransistor(mass=0.3, temperature=temperature, valleys=1)
    top = float(transistor.barrier(0.6, 0.05))
    thermal = BOLTZMANN * temperature
    exact = one_contact(-top / thermal, temperature, 0.3)
    exact -= one_contact((-top - 0.05) / thermal, temperature, 0.3)
    assert transistor.current(0.6, 0.05) == pytest.approx(exact, rel=1e-6)


def test_charge_and_barrier():
    transistor = BallisticTransistor(gate_control=0.9, drain_control=0.05)
    gate, drain = np.array([[0.2], [0.8]]), np.array([0.0, 0.1, 0.5])
    extra = transistor.density(gate, drain) - transistor.density(0, 0)
    exact = 0.3 - 0.9 * gate - 0.05 * drain + extra / transistor.capacitance
    np.testing.assert_allclose(transistor.barrier(gate, drain), exact, atol=1e-9)
    assert transistor.barrier(0, 0) == pytest.approx(0.3)


def test_cold_transistor():
    # At zero temperature the current of a full band is 8/3 of a product (Natori, 1994).
    transistor = BallisticTransistor(temperature=1.0)
    density = float(transistor.density(1.0, 0.5))
    fermi = density * 4 * np.pi * KINETIC / (transistor.valleys * transistor.mass)
    assert transistor.barrier(1.0, 0.5) == pytest.approx(-fermi, rel=1e-3)
    speed = np.sqrt(2 * fermi * CHARGE / (transistor.mass * ELECTRON))
    mean = 4 / (3 * np.pi) * speed  # of the half circle that moves to the drain
    assert transistor.current(1.0, 0.5) == pytest.approx(density * 1e18 * CHARGE * mean, rel=1e-3)


def test_below_threshold():
    # The current grows ten times for each 60 mV at 300 K.
    transistor = BallisticTransistor(threshold=0.6)
    first, second = transistor.current([0.1, 0.2], 0.5)
    slope = 0.1 / np.log10(second / first)
    assert slope == pytest.approx(BOLTZMANN * 300 * np.log(10), rel=1e-3)
    assert transistor.current(0.5, 0.0) == 0


def test_original_transistor():
    # Parameters of the coursework. Its current was 21.37 uA, without a factor of sqrt(2).
    capacitance = 0.1e-15 / CHARGE / (40 * 120)
    transistor = BallisticTransistor(
        mass=1.0, oxide=3.9 * VACUUM / capacitance, valleys=1, temperature=298
    )
    assert transistor.current(0.5, 0.5) * 0.12 == pytest.approx(21.37 * 2**0.5, rel=0.01)


def test_wrong_transistor():
    with pytest.raises(ValueError, match="positive"):
        BallisticTransistor(temperature=0)
