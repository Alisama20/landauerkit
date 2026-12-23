# Method

## The device

The Hamiltonian is divided into slices. Each one is only joined to the next one and to the one before, so the matrix has blocks $`H_i`$ in the diagonal and $`V_i`$ next to it. A line has one site in each slice, a molecule is a single slice, and a strip has a slice for each column of points.

A contact is a wire without end. Its effect on the device is a self-energy $`\Sigma(E)`$ in the first or the last slice, and its broadening is $`\Gamma = i(\Sigma - \Sigma^\dagger)`$. The Green's function of the device is then

```math
G(E) = \left(E - H - \Sigma_L - \Sigma_R\right)^{-1}.
```

`WideBand` has $`\Sigma = -i\Gamma/2`$ at all energies. `Periodic` is made of equal slices, and its self-energy solves $`\Sigma = V\,(E - H_0 - \Sigma)^{-1}\,V^\dagger`$. With one site there is a formula. With more, the wire is halved again and again until its two ends do not see each other [1]. This fails if the energy is a level of one of the pieces. The program checks the equation, and there it uses four energies around that one.

## The slices

The program goes from the last slice to the first one. The Green's function of the slice $`i`$ joined only to the ones on its right is

```math
g_i = \left(E - H_i - V_i\, g_{i+1}\, V_i^\dagger\right)^{-1},
```

with the self-energies in the first and the last slice. After this, $`G_{11} = g_1`$ and $`G_{i+1,1} = g_{i+1} V_i^\dagger G_{i1}`$. The time grows with the number of slices and with the cube of the sites in each one. All the energies go through these steps together.

- **Transmission:** $`T(E) = \mathrm{Tr}\left[\Gamma_R\, G_{N1}\, \Gamma_L\, G_{N1}^\dagger\right]`$. The singular values of $`\Gamma_R^{1/2} G_{N1} \Gamma_L^{1/2}`$ are the amplitudes of the channels.
- **Electrons from the left:** their density of states in each site is the diagonal of $`G\,\Gamma_L\,G^\dagger / 2\pi`$. The ones from the right are the same problem, seen from the other side.

## Number of states

The eigenvalues of each $`g_i^{-1}`$ have a positive or zero imaginary part. The number of states below an energy is

```math
N(E) = \sum_i \sum_k \left(1 - \frac{\arg \lambda_{ik}}{\pi}\right).
```

Without contacts this is the sequence of Sturm, which counts eigenvalues. With them, $`N`$ grows by one around each resonance, as an arctangent. The program uses it in two ways:

- `levels` looks for the shortest intervals with half a state. For a resonance, this is its width.
- The integrals over the energy divide an interval until it has less than half a state. A resonance of 1e-10 eV is then not missed. Slices with more than eight sites do not use this, because it would be slow.

## Integrals over the energy

The current is

```math
I = \frac{2e}{h} \int T(E) \left[f_L(E) - f_R(E)\right] dE.
```

The rule is the one of Gauss and Kronrod with 15 points, and the intervals adapt to the function. The conductance, the thermopower and the heat need the same integral with $`-\partial f/\partial E`$ and the powers of $`E - \mu`$.

For layers that are wide in the other two directions, the electrons also move along them. The integral over that motion has a formula, and $`f`$ changes to $`k_BT \ln\left(1 + e^{(\mu - E)/k_BT}\right)`$ [2].

## Charge

In equilibrium the charge of a site is an integral over all the energies, from the bottom of the band:

```math
n = -\frac{2}{\pi} \int \mathrm{Im}\, G(E)\, f(E)\, dE.
```

$`G`$ has no poles above the real axis. If $`f`$ is written as a sum of poles, the integral is a sum of values of $`G`$ at complex energies, where it is smooth. The poles come from a continued fraction [3], and with $`M`$ of them the error is below 1e-10 up to an energy of $`0.34\,M^2\,k_BT`$. Bound states are included.

With a voltage, the program adds the electrons from the left contact between the two chemical potentials.

`charged` moves all the levels by $`U = U_0\,(N - N_0)`$, where $`N`$ depends on $`U`$. As $`N`$ goes down when $`U`$ goes up, there is only one solution, and the method of Brent finds it.

## Layers with doping

The potential $`\phi`$ of the charge follows the equation of Poisson,

```math
\frac{d}{dx}\left(\varepsilon \frac{d\phi}{dx}\right) = e^2 (N_D - n),
```

as an energy of the electrons. It is flat at the ends, and its value there is the one that makes the charge zero. The density $`n`$ is the one of `chain` with the band plus $`\phi`$, and with the logarithm of the section on integrals for the motion along the layers.

- **Equilibrium.** The logarithm is a sum over the poles of $`f`$. Each term is an integral of $`G`$ above the pole, where it is smooth, and the weights of all of them are joined in the same energies.
- **Voltage.** Each point starts in equilibrium with the contact at its side of the barrier. An integral over real energies adds the electrons that come from the other side.
- **Reservoirs.** Without collisions, nothing fills a level under the bottom of the band of the contact. Such levels appear in the well that a voltage makes before a barrier, and the charge there is then wrong. The points of a reservoir stay in equilibrium with its contact, as in [7].

The density depends on the potential as an exponential, so the method of Newton takes many steps. The program uses the idea of [8]: until the next step, the density of each point follows the potential as in a classical gas, with the slope of the quantum one. When the changes are below $`k_BT/2`$, it also uses the last steps, with the method of Anderson [9]. The diode of the example takes about five steps for each voltage.

There can be two solutions. `solve` finds the one next to its start, and `sweep` starts each voltage from the one before.

## Models

`chain` uses finite differences with a mass that can change: the hopping between two points is $`-\hbar^2 / 2 m a^2`$ with the mean of the two masses. The error is of second order in the step $`a`$. `strip` is the same in two dimensions. A magnetic field multiplies each hopping along x by a phase, with the vector potential $`(-By, 0)`$, so all the slices of the contacts are equal.

## Transistor

The current of a very short transistor only depends on the top of the barrier between the contacts [4, 5]. The states that go to the drain are filled by the source, and the others by the drain:

```math
\frac{I}{W} = \frac{e\, g_v \sqrt{2m}}{\pi^2 \hbar^2} \int_0^\infty \sqrt{\varepsilon}\, \left[f(\varepsilon + U) - f(\varepsilon + U + eV_D)\right] d\varepsilon.
```

$`U`$ is the top of the barrier over the chemical potential of the source. The gate and the drain move it, and so does the charge of the electrons over the capacitance of the insulator.

## Tests

- Formulas: one level, a rectangular barrier, a step in the mass, a box, the levels of Landau and the waves between two walls.
- Laws: Wiedemann and Franz, the symmetry with the field reversed, the period of a ring with the magnetic flux, and 60 mV for each decade in the transistor.
- The conductivity and the Fano factor of a wide sheet of graphene [6].
- Currents through resonances of 1e-1 to 1e-10 eV.
- The charge, against the sum over the wave functions of a closed box and against direct integrals.
- Layers with doping: the chemical potential of a uniform one, the potential between two dopings, and a classical gas solved with another method.

## References

1. M. P. López Sancho, J. M. López Sancho and J. Rubio, *Journal of Physics F* **15**, 851 (1985).
2. R. Tsu and L. Esaki, *Applied Physics Letters* **22**, 562 (1973).
3. T. Ozaki, *Physical Review B* **75**, 035123 (2007).
4. K. Natori, *Journal of Applied Physics* **76**, 4879 (1994).
5. A. Rahman, J. Guo, S. Datta and M. Lundstrom, *IEEE Transactions on Electron Devices* **50**, 1853 (2003).
6. J. Tworzydło, B. Trauzettel, M. Titov, A. Rycerz and C. W. J. Beenakker, *Physical Review Letters* **96**, 246802 (2006).
7. G. Klimeck, R. Lake, R. C. Bowen, W. R. Frensley and T. S. Moise, *Applied Physics Letters* **67**, 2539 (1995).
8. A. Trellakis, A. T. Galick, A. Pacelli and U. Ravaioli, *Journal of Applied Physics* **81**, 7880 (1997).
9. D. G. Anderson, *Journal of the ACM* **12**, 547 (1965).
