# Changelog

The format is the one of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-23

### Added

- `Layers`: semiconductors with doping, where the potential follows the charge at each point. `solve` finds both for a voltage and `sweep` for several (#6).
- Example of a diode with two currents for the same voltage.

## [0.1.0] - 2026-12-23

First version as a package. The original coursework is in the tag [`coursework`](https://github.com/Alisama20/quansport/tree/coursework).

### Added

- `Device`: a Hamiltonian in slices between two contacts, with its transmission, channels, Fano factor, current, conductance, thermopower, density of states, charge, bound states and resonances (#5).
- `chain`, `molecule`, `strip`, `graphene` and `lattice` make the usual devices, also in a magnetic field.
- `WideBand` and `Periodic` contacts, or any object with a self-energy.
- `BallisticTransistor`, with an insulator of any thickness.
- Tests, types, examples and an explanation of the method.

### Fixed

- The current of the transistor was a factor of sqrt(2) too small (#1).
- The shift of the levels with the charge stopped before the end, with errors of 1% in the current (#2).
- The code failed with the present versions of NumPy (#3).
- The splitting of the double well was the distance between levels of two different wells (#4).

[0.2.0]: https://github.com/Alisama20/quansport/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/quansport/releases/tag/v0.1.0
