import numpy as np
import pytest

from landauerkit import graphene, lattice, strip
from landauerkit.constants import FLUX, HBAR, KINETIC


def test_channels_of_a_strip():
    # Each channel opens at the energy of a wave between the walls.
    device = strip(20, 60, 2, mass=0.067)
    hopping = KINETIC / (0.067 * 4)
    opens = 2 * hopping * (1 - np.cos(np.pi * np.arange(1, 7) / 30))
    middles = (opens[1:] + opens[:-1]) / 2
    np.testing.assert_allclose(device.transmission(middles), np.arange(1, 6), atol=1e-6)
    np.testing.assert_allclose(device.channels(middles[1])[:3], [1, 1, 0], atol=1e-6)
    np.testing.assert_allclose(device.fano(middles), 0, atol=1e-6)


def test_landau_levels():
    # In a strong field the channels open at (n + 1/2) times the energy of the cyclotron.
    field = 8.0
    cyclotron = 2 * KINETIC * FLUX * field / 0.067
    device = strip(12, 150, 3, mass=0.067, field=field)
    energies = cyclotron * np.array([0.4, 0.6, 1.4, 1.6, 2.4])
    np.testing.assert_allclose(device.transmission(energies), [0, 1, 1, 2, 2], atol=1e-3)
    assert cyclotron == pytest.approx(HBAR * 1.75882001e11 * field / 0.067, rel=1e-6)


def test_field_backwards():
    def potential(x, y):
        return 0.02 * np.exp(-((x - 20) ** 2 + (y - 10) ** 2) / 50)

    forwards, backwards = (
        strip(40, 40, 4, 0.067, potential, field).transmission([0.02, 0.05]) for field in (3, -3)
    )
    np.testing.assert_allclose(forwards, backwards, rtol=1e-6)
    assert np.abs(forwards - np.round(forwards)).max() > 0.01


def test_edge_state():
    # The electrons from each contact go along a different side.
    device = strip(60, 100, 4, mass=0.067, field=8)
    y = device.sites[:, 1]
    left, right = (device.local_density(0.012, side) for side in ("left", "right"))
    up, down = (left @ y / left.sum(), right @ y / right.sum())
    assert abs(up - down) > 70
    assert up + down == pytest.approx(100, abs=1e-3)


def test_aharonov_bohm():
    # A ring with arms of one site: the conductance repeats with each quantum of flux.
    def ring(x, y):
        inside = (x > 1.5) & (x < 6.5)
        return np.where(inside, np.where(np.abs(y) == 1, 0, np.inf), np.where(y == 0, 0, np.inf))

    def hole(x, y):  # the slices at the two ends of the arms have three sites
        return np.where((x == 2) | (x == 6), 0, ring(x, y))

    cell = [[0, -1], [0, 0], [0, 1]]
    period = 2 * np.pi / (FLUX * 8)  # the arms go around 4 x 2 nm

    def transmission(field):
        device = lattice(cell, 1, 9, 1, -1, hole, field)
        assert device.size == 3 + 3 + 6 + 2 + 2
        return device.transmission([0.3, 0.7])

    np.testing.assert_allclose(transmission(100), transmission(100 + period), atol=1e-9)
    assert np.abs(transmission(100) - transmission(100 + period / 2)).max() > 0.1


def test_wide_graphene():
    # J. Tworzydlo et al., Physical Review Letters 96, 246802 (2006).
    length = 3.0

    def contacts(x, y):
        return np.where((x < 1) | (x > length + 1), -1.6, 0.0)

    sheet = graphene(length + 2, 18, "zigzag", contacts)
    conductivity = sheet.transmission(1e-6) * length / np.ptp(sheet.sites[:, 1])
    assert conductivity == pytest.approx(2 / np.pi, rel=0.03)
    assert sheet.fano(1e-6) == pytest.approx(1 / 3, abs=0.01)


def test_ribbons_of_graphene():
    # With 3 p + 1 lines of atoms an armchair ribbon has a gap, and with 3 p + 2 it does not.
    lines = 0.142 * 3**0.5 / 2
    semiconductor = graphene(3, 9 * lines, "armchair")
    metal = graphene(3, 10 * lines, "armchair")
    assert len(np.unique(semiconductor.sites[:, 1].round(6))) == 10
    np.testing.assert_allclose(semiconductor.transmission([0.05]), [0], atol=1e-6)
    np.testing.assert_allclose(metal.transmission([0.05]), [1], atol=1e-6)
    # Each atom has three bonds, and each edge lacks one for each period.
    zigzag = graphene(1, 2)
    bonds = np.count_nonzero(zigzag.blocks[0]) + 2 * np.count_nonzero(zigzag.hoppings[0])
    assert bonds == 3 * len(zigzag.blocks[0]) - 2


def test_wrong_models():
    with pytest.raises(ValueError, match="narrow"):
        strip(10, 1, 1)
    with pytest.raises(ValueError, match="edge"):
        graphene(1, 1, "round")
    with pytest.raises(ValueError, match="cuts"):
        strip(10, 10, 1, potential=lambda x, y: np.where(np.abs(x - 5) < 1, np.inf, 0))
