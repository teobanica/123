# Sound speeds in a supersolid gas of dysprosium atoms

**Banica 2.2 and Opus 5.6** (December 2026)

## Summary

A gas of dysprosium atoms in a tube can become a supersolid, that is, a crystal and a
superfluid at the same time. We study the crystals which are born when the roton minimum
of the uniform gas touches 0, in the extended Gross-Pitaevskii model. We denote by n the
density, by a the scattering length, and by a_c(n) its critical value. The main results
are as follows:

- When the birth is continuous and stable, one of the 2 speeds of sound of the crystal
  tends to the slope V of the cone formed by the spectrum around the roton.
- The other speed is the old sound of the uniform gas, after a jump from c_0 to c_+, with
  c_0^2 - c_+^2 = C a_c'(n)^2. So the jump is 0 exactly when a_c'(n) = 0.
- The law of the 3 low branches near the birth, for the phase, the translations and the
  amplitude. The coupling is given by the same jump, and the law is uniform in the wave
  number.
- An exact identity for the 2 speeds, for every stable crystal, which shows how they repel
  each other. The coupling contains only the number of atoms in one period.
- On a line everything is explicit. The birth is continuous for G(2k_0) > 9k_0^2/8, and
  not for G(2k_0) < 9k_0^2/8, where G comes from the spectrum of the uniform gas.
- For dysprosium 164 in a tube of 150 Hz, all the constants. For densities between 810 and
  966 atoms per micrometer the birth is continuous for a crystal with fixed density, but
  this crystal is unstable. Just above 966 the slow sound becomes faster when the crystal
  grows, and this changes at the density 1003.

## Contents

- `123.pdf`, `123.tex`: the paper.
- Python programs, listed below, with their results in the folder `data`.

## Programs

| File | Content | Section |
|------|---------|---------|
| `transverse.py` | module: the uniform gas in the tube, and the operators L(p) and M(p) | 1, 2 |
| `spectrum.py` | the spectrum of the uniform gas, for 3 scattering lengths | 2 |
| `parity.py` | the lowest eigenvalues of M(p) in the other symmetry classes | 2, 10 |
| `birth.py` | the roton point, the constants of the paper, and the convergence in the grid | 2, 3, 10 |
| `table.py` | the curve a_c(n) and the constants, for many densities | 7, 10 |
| `density.py` | the special densities | 10 |
| `crystal.py` | the crystals in the tube, with the best period, the 4 numbers and the 2 speeds | 3, 6, 10 |
| `unstable.py` | the crystals which are born unstable | 10 |
| `turn.py` | the derivatives of the speeds at the birth, and the density 1003 | 10 |
| `branches.py` | the spectrum of a weak crystal, compared with the law of the 3 branches | 8 |
| `line.py` | the crystals on a line, with their spectrum, compared with the formulas | 4, 9 |
| `order.py` | the identities for the 2 speeds | 5 |
| `figures.py` | the coordinates of the points in the pictures | |

## Running the code

The programs run with Python 3, from the folder which contains them, and they print their
results:

```sh
python3 birth.py
python3 table.py
python3 crystal.py 1500
python3 unstable.py 900
python3 line.py
```

The argument of `crystal.py` is the density, 970, 1500 or 2500, and the argument of
`unstable.py` is 900 or 4490. The programs need numpy and scipy. In the programs `w4` is
the number beta of the paper, and `cp2` is the square of c_+. A negative speed or frequency
in the results means that the square is negative, so that the mode is unstable. All the
programs are numerical, without rigorous error bounds, and the proofs of the theorems do
not depend on them.
