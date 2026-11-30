# PotentialDensityK3

Computations for the paper

> François Charles, *Potential density of rational points on K3 surfaces of Picard number one*.

The script `check_k3_data.py` carries out the computations of Appendix A of the paper.
They prove Proposition 3.7 and give the computational input of Lemma 3.8.
All arithmetic is exact, over 𝔽₂₉ and over 𝔽₂₉[[s]]/(s²²).

## Running

Requirements: Python 3.8 or later and NumPy (see `requirements.txt`).

```
python3 check_k3_data.py
```

The script runs in a few seconds. Its output should coincide with `expected_output.txt`:

```
python3 check_k3_data.py | diff - expected_output.txt
```

It has been run with Python 3.11 and NumPy 1.26.4, and with Python 3.13 and NumPy 2.5.3, with identical output.

## What is checked

**Part 1 (Proposition 3.7, Appendix A.2): the point o over 𝔽₂₉.**
On E₉ : y² = x³ + 9x² + x, with b = (4, 3) and the displayed triple q and section h, the script checks
the equations (A.2) at the affine points of C, the smoothness of the branch sextic,
the identity F|_C = x((q₀ − ξq₂)h/2ν)² used in Lemma 3.6, and condition (O3) at u₀ = (16, 6).

**Part 2 (Lemma 3.8, Appendix A.3): the period computation.**
The Jacobian matrix of the 25 local equations of the parameter scheme at o has rank 25,
so the parameter scheme is étale over the a-line at o.
The script computes the formal branch through o along a = 9 + s modulo (29, s²²),
the Jacobian ring of the branch sextic, and the Gauss–Manin derivatives v₀, …, v₂₁
of the holomorphic two-form in a basis of residues.
At s = 0, the vectors v₀, …, v₂₀ have rank 20, and det(v₀, …, v₁₉, v₂₁) = 19 mod 29.

**Part 3: control families.**
The same procedure, applied to two families with isomorphic fibres, returns the expected derivatives. This simply tests the implementation.

## Citation

Please cite the paper above. Citation metadata is in `CITATION.cff`.

## License

MIT, see `LICENSE`.
