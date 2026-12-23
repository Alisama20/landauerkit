import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from landauerkit import CONDUCTANCE_QUANTUM, Device, Periodic, WideBand, chain, fermi, molecule
from landauerkit.constants import BOLTZMANN, CHARGE, HBAR, KINETIC


def lorentz(energy, level, left, right):
    """Density of states of one level, with one spin."""
    width = left + right
    return width / (2 * np.pi) / ((energy - level) ** 2 + (width / 2) ** 2)


def electrons(mu, temperature, level=0.3, left=0.1, right=0.05):
    def filled(energy):
        return 2 * lorentz(energy, level, left, right) * fermi(energy, mu, temperature)

    return sum(quad(filled, *ends, epsabs=1e-12)[0] for ends in ((-np.inf, 0.3), (0.3, np.inf)))


def double_barrier(thickness=3.0, step=0.05):
    """Barriers of 0.3 eV and a well of 4 nm in gallium arsenide."""
    length = 8 + 2 * thickness
    x = np.arange(0, length, step) + step / 2
    inside = np.abs(x - length / 2)
    return chain(np.where((inside > 2) & (inside < 2 + thickness), 0.3, 0), step, mass=0.067)


def test_breit_wigner():
    energies = np.linspace(-1, 1, 21)
    device = molecule(0.3, 0.1, 0.05)
    exact = 0.1 * 0.05 / ((energies - 0.3) ** 2 + 0.075**2)
    np.testing.assert_allclose(device.transmission(energies), exact, rtol=1e-13)
    np.testing.assert_allclose(device.channels(energies)[:, 0], exact, rtol=1e-13)
    np.testing.assert_allclose(device.fano(energies), 1 - exact, rtol=1e-13)
    np.testing.assert_allclose(
        device.local_density(energies)[:, 0], 2 * lorentz(energies, 0.3, 0.1, 0.05), rtol=1e-13
    )


@pytest.mark.parametrize(("height", "mass"), [(0.3, 0.5), (0.3, 0.067), (-0.4, 1.0)])
def test_barrier(height, mass):
    energies = np.array([0.05, 0.2, 0.29, 0.4, 1.0])
    decay = np.sqrt((height - energies + 0j) * mass / KINETIC)  # and the barrier has 1 nm
    exact = 1 / (1 + height**2 * np.sinh(decay) ** 2 / (4 * energies * (height - energies))).real
    errors = []
    for step in (0.1, 0.05):
        x = np.arange(-1, 2, step) + step / 2
        device = chain(np.where((x > 0) & (x < 1), height, 0), step, mass)
        errors.append(np.abs(device.transmission(energies) - exact).max())
    assert errors[1] < 0.005
    assert errors[0] / errors[1] == pytest.approx(4, abs=0.3)  # second order


def test_change_of_mass():
    # With a step in the potential and in the mass, the velocities decide.
    step, energy = 0.02, 0.5
    x = np.arange(-2, 2, step) + step / 2
    device = chain(np.where(x > 0, 0.2, 0), step, mass=np.where(x > 0, 0.1, 0.4))
    first, second = np.sqrt(0.5 / 0.4), np.sqrt(0.3 / 0.1)
    exact = 4 * first * second / (first + second) ** 2
    assert device.transmission(energy) == pytest.approx(exact, abs=1e-3)


def test_both_directions():
    potential = np.random.default_rng(1).uniform(-0.2, 0.2, 60)
    energies = np.linspace(0.3, 1, 7)
    device = chain(potential, 0.2)
    reverse = chain(potential[::-1], 0.2)
    np.testing.assert_allclose(device.transmission(energies), reverse.transmission(energies))
    np.testing.assert_allclose(
        device.local_density(energies, "left"),
        reverse.local_density(energies, "right")[:, ::-1],
        rtol=1e-10,
    )


def test_states():
    # The density of states is the derivative of the number of states.
    hamiltonian = [[0.1, -0.3, 0], [-0.3, 0, -0.2], [0, -0.2, 0.2]]
    device = molecule(hamiltonian, [0.1, 0, 0], [0, 0.02, 0.1])
    energies = np.linspace(-1, 1, 9)
    slope = (device.count(energies + 1e-5) - device.count(energies - 1e-5)) / 2e-5
    np.testing.assert_allclose(device.local_density(energies).sum(axis=1), 2 * slope, rtol=1e-7)
    assert device.count(-1e4) == pytest.approx(0, abs=1e-4)
    assert device.count(1e4) == pytest.approx(3, abs=1e-4)


def test_levels_of_a_box():
    device = chain(np.zeros(199), 0.05, closed=True)  # 10 nm between the walls
    n = np.arange(1, 7)
    levels = device.levels(0, 0.15)
    hopping = KINETIC / 0.05**2
    exact = 2 * hopping * (1 - np.cos(np.pi * n / 200))
    np.testing.assert_allclose(levels.energy, exact, rtol=1e-9)
    np.testing.assert_allclose(exact, KINETIC * (np.pi * n / 10) ** 2, rtol=1e-3)
    assert levels.width.max() < 1e-13
    with pytest.raises(ValueError, match="two contacts"):
        device.transmission(0.1)
    assert device.local_density(0.1).max() == 0


def test_resonance():
    device = double_barrier(5)
    levels = device.levels(0.01, 0.29)
    k = np.argmin(levels.width)
    centre, width = levels.energy[k], levels.width[k]
    assert width < 1e-3
    assert device.transmission(centre) > 0.9999
    sides = centre + np.array([-0.5, 0.5]) * width
    np.testing.assert_allclose(device.transmission(sides), 0.5, atol=0.02)


def test_two_wells():
    # The level of a well splits in two. The barrier between the wells decides how much.
    def splitting(thickness):
        x = np.arange(0, 6 + thickness, 0.05)[1:]
        middle = np.abs(x - (6 + thickness) / 2) < thickness / 2
        return np.diff(chain(np.where(middle, 1.0, 0), 0.05, closed=True).levels(0, 0.05).energy)[0]

    decay = np.sqrt((1 - 0.031) / KINETIC)  # of the wave inside the barrier
    assert splitting(0.5) / splitting(1.0) == pytest.approx(np.exp(0.5 * decay), rel=0.05)


@pytest.mark.parametrize("width", [1e-1, 1e-5, 1e-10])
def test_current_of_one_level(width):
    # All the electrons between the two chemical potentials cross at the same rate.
    device = molecule(0.1234567, width, width / 2)
    exact = 2 * CHARGE / HBAR * width / 3
    outside = 2 * width / np.pi  # what is out of the window, over the current
    assert device.current(5, -5, 0) == pytest.approx(exact, rel=1e-8 + outside)
    assert device.current(-5, 5, 0) == -device.current(5, -5, 0)


def test_current_of_a_narrow_resonance():
    device = double_barrier(8)
    levels = device.levels(0.01, 0.29)
    k = np.argmin(levels.width)
    mu = levels.energy[k]
    assert levels.width[k] < 1e-4
    exact = CONDUCTANCE_QUANTUM * np.pi / 2 * levels.width[k]
    assert device.current(mu + 0.01, mu - 0.01, 0) == pytest.approx(exact, rel=2e-3)
    thermal = 4 * BOLTZMANN * 30
    # The width over k T gives a correction of some parts in a thousand.
    assert device.conductance(mu, 30) == pytest.approx(exact / thermal, rel=5e-3)


def test_open_wire():
    wire = chain(np.zeros(5), 0.2)
    assert wire.current(0.5, 0.3, 0) == pytest.approx(0.2 * CONDUCTANCE_QUANTUM, rel=1e-12)
    assert wire.current(0.5, 0.3, 77) == pytest.approx(0.2 * CONDUCTANCE_QUANTUM, rel=1e-9)
    assert wire.conductance(0.5) == pytest.approx(CONDUCTANCE_QUANTUM)
    answer = wire.thermoelectric(0.5, 50)
    # Wiedemann and Franz.
    lorenz = answer.thermal_conductance / answer.conductance / 50
    assert lorenz == pytest.approx(np.pi**2 / 3 * BOLTZMANN**2, rel=1e-9)
    assert abs(answer.seebeck) < 1e-12


def test_thermopower_of_a_narrow_level():
    # Each electron carries the energy from the chemical potential to the level.
    seebeck = molecule(0.1, 1e-7, 1e-7).thermoelectric(0.0, 300).seebeck
    assert seebeck == pytest.approx(-0.1 / 300, rel=1e-4)


@pytest.mark.parametrize("temperature", [0, 77])
def test_current_density(temperature):
    # Without a barrier, all the electrons that arrive from the contacts cross.
    wire = chain(np.zeros(5), 0.05, mass=0.067)
    states = 0.067 / (2 * np.pi * KINETIC) * 1e18

    def arrive(mu):
        thermal = BOLTZMANN * temperature
        if thermal == 0:
            return mu**2 / 2
        return quad(lambda e: thermal * np.logaddexp(0, (mu - e) / thermal), 0, 1, limit=200)[0]

    exact = CHARGE / (2 * np.pi * HBAR) * states * (arrive(0.05) - arrive(0.02))
    result = wire.current_density(0.05, 0.02, temperature, mass=0.067)
    assert result == pytest.approx(exact, rel=1e-6)


@pytest.mark.parametrize("temperature", [0, 4, 300])
def test_charge_of_one_level(temperature):
    device = molecule(0.3, 0.1, 0.05)
    same = device.charge(0.35, 0.35, temperature)[0]
    assert same == pytest.approx(electrons(0.35, temperature), abs=1e-7)
    if temperature == 0:
        assert same == pytest.approx(1 + 2 / np.pi * np.arctan(0.05 / 0.075), abs=1e-12)
    # With a voltage, each contact counts as much as its broadening.
    exact = (0.1 * electrons(0.5, temperature) + 0.05 * electrons(0.1, temperature)) / 0.15
    assert device.charge(0.5, 0.1, temperature)[0] == pytest.approx(exact, abs=1e-7)


def test_charge_of_bound_states():
    device = chain(np.zeros(99), 0.1, closed=True)
    x = device.sites[:, 0] + 0.1
    waves = [np.sin(np.pi * n * x / 10) ** 2 / 50 for n in range(1, 7)]
    levels = device.levels(0, 0.15).energy
    np.testing.assert_allclose(device.charge(0.05, 0.05, 0), 2 * sum(waves[:3]), atol=1e-7)
    warm = [2 * fermi(e, 0.05, 20) * w for e, w in zip(levels, waves, strict=True)]
    np.testing.assert_allclose(device.charge(0.05, 0.05, 20), sum(warm), atol=1e-6)


def test_charge_of_a_wire():
    # The density of a wire at low temperature is 2 k / pi.
    wire = chain(np.zeros(3), 0.05)
    exact = 2 / np.pi * np.sqrt(0.3 / KINETIC) * 0.05
    np.testing.assert_allclose(wire.charge(0.3, 0.3, 0), exact, rtol=1e-3)
    np.testing.assert_allclose(wire.charge(0.3, 0.3, 10), exact, rtol=1e-3)


@pytest.mark.parametrize("voltage", [0.0, 1.0, 3.0])
def test_charged_level(voltage):
    left, right = voltage / 2, -voltage / 2
    device = molecule(0.3, 0.1, 0.1).charged(1.5, left, right, 298)
    neutral = electrons(0, 298, 0.3, 0.1, 0.1)

    def excess(shift):
        both = [electrons(mu, 298, 0.3 + shift, 0.1, 0.1) for mu in (left, right)]
        return 1.5 * (sum(both) / 2 - neutral) - shift

    shift = brentq(excess, -0.1, 3)
    assert device.blocks[0][0, 0].real - 0.3 == pytest.approx(shift, abs=1e-6)
    assert molecule(0.3, 0.1, 0.1).charged(0, left, right, 298).blocks[0][0, 0] == 0.3


def test_shapes():
    device = chain(np.zeros(30), 0.1)
    energies = np.linspace(0.1, 1, 12).reshape(3, 4)
    assert device.transmission(0.5).shape == ()
    assert device.transmission(energies).shape == (3, 4)
    assert device.channels(energies).shape == (3, 4, 1)
    assert device.local_density(energies).shape == (3, 4, 30)


def test_lead_with_several_sites():
    # Two wires that do not touch, and the same ones after a rotation that mixes them.
    turn = np.array([[0.6, 0.8], [-0.8, 0.6]])
    onsite, hopping = turn @ np.diag([0.0, 0.5]) @ turn.T, turn @ np.diag([-1.0, -0.4]) @ turn.T
    lead = Periodic(onsite, hopping)
    device = Device([onsite] * 4, [hopping] * 3, lead, lead)
    energies = np.array([-1.5, 0.0, 0.5, 1.0, 1.8])  # two are the middle of a band
    np.testing.assert_allclose(device.transmission(energies), [1, 2, 2, 2, 1], atol=1e-6)
    exact = Periodic(0.0, -1.0).self_energy(energies)[:, 0, 0]
    mixed = np.einsum("i,eij,j->e", turn[:, 0], lead.self_energy(energies), turn[:, 0])
    np.testing.assert_allclose(mixed, exact, atol=1e-6)


def test_wrong_devices():
    metal = WideBand(0.1)
    with pytest.raises(ValueError, match="square"):
        Device([np.zeros((1, 2))], [], metal, metal)
    with pytest.raises(ValueError, match="hoppings"):
        Device([[[0.0]], [[0.0]]], [], metal, metal)
    with pytest.raises(ValueError, match="Hermitian"):
        Device([[[0, 1], [2, 0]]], [], None, None)
    with pytest.raises(ValueError, match="broadening"):
        WideBand([-0.1, 0.1])
    with pytest.raises(ValueError, match="same size"):
        Periodic(np.zeros((2, 2)), 1.0)
    with pytest.raises(ValueError, match="Hermitian"):
        Periodic([[0, 1], [2, 0]], np.eye(2))
    with pytest.raises(ValueError, match="side"):
        molecule(0, 0.1, 0.1).local_density(0.0, "top")
    with pytest.raises(ValueError, match="positive"):
        chain([0, 0], step=-1)
