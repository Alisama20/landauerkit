"""Layers with doping, against bulk formulas, a classical gas and direct integrals."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_bvp
from scipy.optimize import brentq
from scipy.special import expit

from quansport import Layers
from quansport.constants import BOLTZMANN, KINETIC, VACUUM

CUBIC = 1e21


def bulk_level(doping: float, mass: float, temperature: float) -> float:
    """Chemical potential of a neutral semiconductor over the bottom of its band [eV]."""
    thermal = BOLTZMANN * temperature
    states = (mass / KINETIC) ** 1.5 / (2 * np.pi**2)

    def excess(mu: float) -> float:
        top = max(mu, 0) + 40 * thermal
        filled = quad(
            lambda e: np.sqrt(e) * expit((mu - e) / thermal), 0, top, points=[max(mu, 0)], limit=200
        )
        return states * filled[0] - doping / CUBIC

    return brentq(excess, -1, 1, xtol=1e-12)


def diode(**options) -> Layers:
    x = np.arange(100) * 0.5 + 0.25
    barriers = np.where((abs(x - 21) < 1) | (abs(x - 29) < 1), 0.3, 0)
    return Layers(barriers, 0.5, doping=np.where((x < 15) | (x > 35), 1e18, 1e15), **options)


@pytest.mark.parametrize("temperature", [4.0, 300.0])
def test_a_uniform_semiconductor_is_neutral(temperature):
    state = Layers(np.zeros(60), 0.25, mass=0.067, doping=1e18).solve(0, temperature)
    assert state.density == pytest.approx(1e18, rel=1e-3)
    assert np.ptp(state.potential) < 1e-5
    # The rest is the error of the finite differences.
    assert -state.potential[30] == pytest.approx(bulk_level(1e18, 0.067, temperature), abs=1e-4)


@pytest.mark.parametrize("temperature", [30.0, 300.0])
def test_a_junction_has_the_difference_of_the_chemical_potentials(temperature):
    doping = np.where(np.arange(200) < 60, 1e18, 3e16)
    state = Layers(np.zeros(200), 1.0, doping=doping).solve(0, temperature)
    levels = [bulk_level(donors, 0.067, temperature) for donors in (1e18, 3e16)]
    assert np.ptp(state.potential[[0, -1]]) == pytest.approx(levels[0] - levels[1], abs=1.5e-3)
    assert (state.density - doping).sum() == pytest.approx(0, abs=1e-3 * doping.sum())
    assert state.current_density == 0


def test_heavy_electrons_are_a_classical_gas():
    mass, step, thermal = 1.0, 0.25, BOLTZMANN * 300
    x = np.arange(400) * step
    doping = 1e17 - 0.9e17 * (expit((x - 35) / 2) - expit((x - 65) / 2))
    state = Layers(np.zeros(400), step, mass=mass, doping=doping).solve(0, 300)

    states = 2 * (mass * thermal / (4 * np.pi * KINETIC)) ** 1.5 * CUBIC

    def slopes(position, y):
        donors = np.interp(position, x, doping)
        return np.array([y[1], (donors - states * np.exp(-y[0] / thermal)) / CUBIC / VACUUM / 12.9])

    guess = np.array([thermal * np.log(states / doping), 0 * x])
    gas = solve_bvp(slopes, lambda a, b: np.array([a[1], b[1]]), x, guess, tol=1e-6)
    assert gas.success
    assert state.potential == pytest.approx(gas.sol(x)[0], abs=2e-4)


def test_the_charge_has_the_electrons_of_both_contacts():
    voltage, thermal = 0.15, BOLTZMANN * 300
    state = diode().solve(voltage, 300)
    energies = state.potential.min() + np.linspace(0, 1, 40_001)[1:] ** 2 * 1.2
    total = np.zeros(100)
    for side, mu in (("left", 0.0), ("right", -voltage)):
        # The motion along the layers is already in the logarithm.
        window = thermal * np.logaddexp(0, (mu - energies) / thermal)
        total += (np.gradient(energies) * window) @ state.device.local_density(energies, side) / 2
    states = 0.067 / (2 * np.pi * KINETIC * 0.5) * CUBIC
    assert state.density == pytest.approx(states * total, rel=2e-3)


@pytest.mark.parametrize("reservoirs", [(0.0, 0.0), (20.0, 15.0)])
def test_the_potential_is_the_one_of_the_charge(reservoirs):
    layers = diode(reservoirs=reservoirs)
    state = layers.solve(0.15, 300)
    field = np.diff(state.potential - layers.band) * VACUUM * 12.9 / 0.5**2
    charge = np.diff(np.concatenate([[0], field, [0]])) * CUBIC
    assert charge == pytest.approx(layers.doping - state.density, abs=2e-4 * 1e18)


def test_the_opposite_voltage_gives_the_opposite_current():
    ahead, back = (diode().solve(voltage, 300) for voltage in (0.1, -0.1))
    assert ahead.current_density > 0
    assert back.current_density == pytest.approx(-ahead.current_density, rel=1e-3)
    assert back.potential[::-1] + 0.1 == pytest.approx(ahead.potential + 0.2, abs=1e-4)


def test_the_well_before_the_barrier_fills_in_a_reservoir():
    low, high = diode(reservoirs=(20, 15)).sweep([0.2, 0.3], 77)
    assert 0 < high.current_density < 0.5 * low.current_density
    assert high.density[0] == pytest.approx(1e18, rel=0.05)
    assert high.density[30:40].max() > 1e17  # without donors there


def test_the_program_goes_through_a_lower_voltage_if_it_does_not_converge():
    doping = np.where(abs(np.arange(80) - 39.5) < 15, 1e15, 1e18)
    layers = Layers(np.zeros(80), 1.0, doping=doping)
    state = layers.solve(0.4, 77, iterations=11)
    assert state.potential == pytest.approx(layers.solve(0.4, 77).potential, abs=1e-3)
    with pytest.raises(RuntimeError, match="no solution after 2 steps"):
        layers.solve(0.01, 77, iterations=2)


def test_wrong_layers():
    with pytest.raises(ValueError, match="line of three points"):
        Layers([0, 0], 1.0)
    with pytest.raises(ValueError, match="must be positive"):
        Layers(np.zeros(5), 1.0, mass=0)
    with pytest.raises(ValueError, match="contacts need doping"):
        Layers(np.zeros(5), 1.0, doping=0)
    with pytest.raises(ValueError, match="inside the layers"):
        Layers(np.zeros(5), 1.0, reservoirs=(3, 3))
    with pytest.raises(ValueError, match="above zero"):
        Layers(np.zeros(5), 1.0).solve(0, 0)
