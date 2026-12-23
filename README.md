# landauerkit

[![CI](https://github.com/Alisama20/landauerkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/landauerkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/landauerkit)](https://pypi.org/project/landauerkit/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A small Python library for quantum transport: how electrons cross a structure that is smaller than the distance between collisions, such as a barrier, a molecule, a strip of a semiconductor or a ribbon of graphene.

- **Transmission** of each channel, with the shot noise.
- **Currents** at any voltage and temperature, conductance and thermopower.
- **Charge** and density of states in each site, for the electrons of each contact.
- **Bound states and resonances**, with their width. The integrals do not miss them, even if they are very narrow.
- **Magnetic fields**, and potentials of any shape.

It only needs NumPy and SciPy, and there is nothing to compile.

<img width="860" alt="Electrons leave a narrow gap on the left and gather in branches as they cross a semiconductor with weak disorder" src="docs/images/branched_flow.png">

## Installation

```bash
pip install landauerkit
```

## Quick start

Two barriers of 0.3 eV in gallium arsenide, with a well between them:

```python
import numpy as np
from landauerkit import chain

step = 0.1  # nm
x = np.arange(0, 20, step)
barriers = (abs(x - 6) < 1.5) | (abs(x - 14) < 1.5)
device = chain(np.where(barriers, 0.3, 0), step, mass=0.067)

device.transmission([0.05, 0.0862, 0.12])  # 0.001, 0.998 and 0.018, at these energies [eV]

levels = device.levels(0.05, 0.15)
levels.energy  # 0.0862 eV
levels.width  # 0.0044 eV

device.current(left=0.09, right=0.08, temperature=4)  # 4.15e-07 A
device.charge(left=0.09, right=0.08, temperature=4)  # electrons in each of the 200 points
```

Energies are in eV, lengths in nm, temperatures in K and currents in A. The current has both spins. `current_density` gives A/m² for layers that are wide in the other two directions.

A molecule with one level, whose energy goes up as it fills:

```python
from landauerkit import molecule

level = molecule(0.3, left=0.1, right=0.1)  # energy and rate of escape to each metal [eV]
level.current(0.5, -0.5, temperature=298)  # 1.96e-05 A
level.charged(1.5, 0.5, -0.5, temperature=298).current(0.5, -0.5, temperature=298)  # 7.81e-06 A
```

A strip in a magnetic field. The electrons go along the edges, and the conductance is a whole number:

```python
from landauerkit import strip


def impurity(x, y):
    return 0.05 * np.exp(-((x - 100) ** 2 + (y - 70) ** 2) / 200)


hall = strip(length=200, width=150, step=5, mass=0.067, potential=impurity, field=6)
hall.transmission(0.012)  # 1.000
hall.local_density(0.012, side="left")  # at the points hall.sites
```

## Devices

| Function | Device |
|---|---|
| `chain(potential, step, mass)` | a line, or flat layers; the mass can change |
| `molecule(hamiltonian, left, right)` | levels or orbitals between two metals |
| `strip(length, width, step, mass, potential, field)` | two-dimensional gas between two walls |
| `graphene(length, width, edge, potential, field)` | ribbon with zigzag or armchair edges |
| `lattice(cell, period, slices, bond, hopping, ...)` | any lattice with neighbours at the same distance |
| `Device(blocks, hoppings, left, right)` | your own Hamiltonian |
| `BallisticTransistor(mass, oxide, ...)` | transistor without collisions |

A potential is a function of `x` and `y`. Where it is infinite there are no sites, so it can also cut the shape of the device. A contact is any object with a method `self_energy(energies)`.

## Examples

The picture above is [`branched_flow.py`](examples/branched_flow.py), with 70 000 points.

[`hall.py`](examples/hall.py): conductance of a strip with impurities, and the electrons that enter on the left.

<img width="820" alt="Conductance against the magnetic field, with steps at two and one quanta, and maps of the electrons without a field and at 5.5 tesla, where they go along one edge" src="docs/images/hall.png">

[`benzene.py`](examples/benzene.py): the electrons go around the ring on both sides, and the waves cancel if the contacts are not opposite.

<img width="780" alt="Transmission of a ring of six atoms with the right contact at two different atoms" src="docs/images/benzene.png">

[`diode.py`](examples/diode.py): resonant tunnelling diode, where the current goes down when the voltage goes up.

<img width="780" alt="Bands of two barriers with a level in the well, and current against voltage at 77 and 300 kelvin" src="docs/images/diode.png">

[`graphene.py`](examples/graphene.py): the conductivity of graphene without electrons. [`transistor.py`](examples/transistor.py): transistor without collisions, and a level that fills.

## Accuracy

| Quantity | Reference | Difference |
|---|---|---|
| Transmission of one level | formula of Breit and Wigner | 1e-15 |
| Barrier of 1 nm and 0.3 eV | formula | 2e-4 with a step of 0.025 nm, second order |
| Channels of a strip or a ribbon | whole numbers | 1e-6 |
| Heat over charge in an open wire | Wiedemann and Franz | 1e-13 |
| Current through a level of 1e-10 eV | formula | 1e-8 |
| Conductivity of graphene without electrons | $`4e^2/\pi h`$, for a very wide sheet [1] | 1% |
| Fano factor of graphene without electrons | 1/3, for a very wide sheet [1] | 3% |

The transmission of a line of 1000 points at 1000 energies takes 0.04 s, and a strip of 100 × 99 points takes 0.35 s for each energy.

How it works is in [`docs/method.md`](docs/method.md).

## Limits

- The electrons do not lose energy or phase inside the device.
- The electrons only see each other through `charged`, which moves all the levels together. It does not give the steps of the Coulomb blockade. The potential does not follow the charge point by point yet ([#6](https://github.com/Alisama20/landauerkit/issues/6)).
- There are two contacts, at the ends.
- Very narrow resonances can be missed in the integrals if a slice has more than eight sites.

For large systems with any shape and many contacts, see [Kwant](https://kwant-project.org/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The original coursework is in the tag [`coursework`](https://github.com/Alisama20/landauerkit/tree/coursework).

## Reference

1. J. Tworzydło, B. Trauzettel, M. Titov, A. Rycerz and C. W. J. Beenakker, *Physical Review Letters* **96**, 246802 (2006).

The coursework followed *Nanoelectronics* by M. Baldo and *Quantum Transport: Atom to Transistor* by S. Datta.

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Characterization, Simulation and Modeling of Electronic Nanodevices* — Master's Degree in Physics: Radiation, Nanotechnology, Particles and Astrophysics, University of Granada, Spain.

## License

[MIT](LICENSE)
