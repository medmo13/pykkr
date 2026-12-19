---
numbering:
  enumerator: "C.%s"
  heading_1: false
---

(app-c-atoms)=
# Appendix C: Detailed Derivations for Real Atoms — Kohn–Sham LDA, Muffin-Tin, Dirac Equation, Thermal Damping, and R-Factors

<div class="chapter-badges">
  <span class="badge-advanced">Appendix C · Real-Atom Theory &amp; Metrics · Chapters 2–3</span>
</div>

This appendix derives every equation used in the real-atom, relativistic, thermal, and data-comparison modules of `pykkr`. Each derivation follows the exact signs, factors of two, unit boundaries, and discretization rules implemented in `src/pykkr/atoms/lda.py`, `src/pykkr/potential/xc.py`, `src/pykkr/potential/cluster.py`, `src/pykkr/atoms/dirac.py`, `src/pykkr/observables/thermal.py`, `src/pykkr/observables/metrics.py`, and `src/pykkr/observables/phd.py`.

:::{important} Unit Boundary Between Bound-Atom LDA and Scattering
`pykkr` uses two atomic unit systems with a single explicit boundary:

| Module group | Unit system | Defining constants | Energy unit | Speed of light $c$ |
|---|---|---|---|---|
| `atoms/lda.py` | **Hartree** a.u. | $\hbar = m_e = e^2 / (4\pi\varepsilon_0) = 1$ | $1\text{ Ha} = 2\text{ Ry} = 27.211386\text{ eV}$ | $c_{\mathrm{Ha}} = 1/\alpha \approx 137.036$ |
| `cluster.py`, `xc.py`, `dirac.py`, `operator/`, `observables/` | **Rydberg** a.u. | $\hbar = 1,\; 2m_e = 1,\; e^2 / (4\pi\varepsilon_0) = 2$ | $1\text{ Ry} = 13.605693\text{ eV}$ | $c_{\mathrm{Ry}} = 2/\alpha \approx 274.072$ |

`lda.py` works in Hartree units so eigenvalues and total energies compare directly with the NIST SRD 141 atomic database [@Kotochigova1997]. Whenever LDA outputs enter the scattering layer (`result.potential_ry` or `cluster.py`), `pykkr` multiplies energies and potentials by `HA_TO_RY = 2.0`. Distances remain in bohr ($a_0 = 0.529177210903\text{ \AA}$) on both sides of the boundary.
:::

---

## Radial Kohn–Sham LDA on a Logarithmic Grid

To compute realistic scattering potentials for any element ($Z = 1$ to $86$), `src/pykkr/atoms/lda.py` solves the spherical, non-spin-polarized Kohn–Sham equations [@KohnSham1965] for an isolated neutral atom. The self-consistent potential contains the nuclear Coulomb attraction, the classical Hartree repulsion, and a local-density approximation (LDA) exchange–correlation potential.

### Coordinate Transformation Removing the First Derivative

In Hartree atomic units, a bound orbital $\psi_{n\ell m}(\mathbf{r}) = R_{n\ell}(r) Y_{\ell m}(\hat{\mathbf{r}})$ with reduced radial wavefunction $P_{n\ell}(r) = r R_{n\ell}(r)$ satisfies the radial Kohn–Sham equation:

$$
-\frac{1}{2} \frac{d^2 P}{dr^2} + \left[\frac{\ell(\ell + 1)}{2 r^2} + V_{\mathrm{KS}}(r)\right] P(r) = \varepsilon P(r).
$$ (eq-app-c-ks-radial)

A uniform radial grid wastes points far from the nucleus and under-resolves the steep $1s$ cusp near $r = 0$. Define the logarithmic coordinate:

$$
x = \ln r, \qquad r = e^x, \qquad dr = r\,dx.
$$ (eq-app-c-log-coord)

By the chain rule, $\frac{d}{dr} = \frac{1}{r}\frac{d}{dx}$. Apply this operator twice:

$$
\frac{d^2 P}{dr^2}
= \frac{1}{r}\frac{d}{dx}\!\left(\frac{1}{r}\frac{dP}{dx}\right)
= \frac{1}{r}\left(-\frac{1}{r}\frac{dP}{dx} + \frac{1}{r}\frac{d^2 P}{dx^2}\right)
= \frac{1}{r^2}\left(\frac{d^2 P}{dx^2} - \frac{dP}{dx}\right).
$$ (eq-app-c-d2r)

The first derivative $\frac{dP}{dx}$ makes a finite-difference matrix non-symmetric. Remove it with the substitution:

$$
P(r) = r^{1/2} y(x) = e^{x/2} y(x) \iff y(x) = r^{-1/2} P(r).
$$ (eq-app-c-y-sub)

Differentiate $P(x) = e^{x/2} y(x)$ with respect to $x$:

$$
\frac{dP}{dx} = e^{x/2}\!\left(y' + \frac{1}{2} y\right),
$$ (eq-app-c-dpdx)

$$
\frac{d^2 P}{dx^2} = e^{x/2}\!\left(y'' + y' + \frac{1}{4} y\right).
$$ (eq-app-c-d2pdx2)

Subtract equation {eq}`eq-app-c-dpdx` from equation {eq}`eq-app-c-d2pdx2`. The $y'$ terms cancel identically:

$$
\frac{d^2 P}{dx^2} - \frac{dP}{dx} = e^{x/2}\!\left(y'' - \frac{1}{4} y\right) = r^{1/2}\!\left(y'' - \frac{1}{4} y\right).
$$ (eq-app-c-cancel-first)

Substitute equations {eq}`eq-app-c-d2r`, {eq}`eq-app-c-y-sub`, and {eq}`eq-app-c-cancel-first` into equation {eq}`eq-app-c-ks-radial`:

$$
-\frac{1}{2} r^{-3/2}\!\left(y'' - \frac{1}{4} y\right) + r^{1/2}\!\left[\frac{\ell(\ell + 1)}{2 r^2} + V_{\mathrm{KS}}(r)\right] y = \varepsilon r^{1/2} y.
$$ (eq-app-c-ks-mid)

Multiply both sides by $2 r^{3/2}$ and apply the identity $\ell(\ell + 1) + \frac{1}{4} = \left(\ell + \frac{1}{2}\right)^2$ (the Langer shift):

$$
-y''(x) + \left[\left(\ell + \frac{1}{2}\right)^2 + 2 r^2 V_{\mathrm{KS}}(r)\right] y(x) = 2 \varepsilon r^2 y(x).
$$ (eq-app-c-sturm-liouville)

This is a symmetric Sturm–Liouville generalized eigenproblem on a uniform grid $x_i = x_0 + i h$ with $x_0 = \ln(r_{\min,\text{scaled}}/Z)$, $x_1 = \ln(r_{\max})$, and zero Dirichlet endpoints $y(x_0) = y(x_1) = 0$.

### Reduction to a Standard Symmetric Tridiagonal Eigenproblem

Discretize $-y''(x_i)$ with the second-order central difference $\frac{-y_{i-1} + 2 y_i - y_{i+1}}{h^2}$:

$$
\frac{-y_{i-1} + 2 y_i - y_{i+1}}{h^2} + \left[\left(\ell + \frac{1}{2}\right)^2 + 2 r_i^2 V_i\right] y_i = 2 \varepsilon r_i^2 y_i.
$$ (eq-app-c-fd-gen)

To invoke a standard symmetric tridiagonal eigensolver (`scipy.linalg.eigh_tridiagonal`), define the rescaled amplitude:

$$
w(x) = r(x) y(x) = r^{1/2} P(r), \qquad y_j = \frac{w_j}{r_j}.
$$ (eq-app-c-w-sub)

Divide equation {eq}`eq-app-c-fd-gen` by $2 r_i$ and replace $y_j$ by $w_j / r_j$. The result is a standard symmetric tridiagonal eigenproblem $\mathbf{H}\mathbf{w} = \varepsilon\mathbf{w}$:

$$
-\frac{1}{2 h^2 r_{i-1} r_i} w_{i-1}
+ \frac{2/h^2 + (\ell + 1/2)^2 + 2 r_i^2 V_i}{2 r_i^2} w_i
- \frac{1}{2 h^2 r_i r_{i+1}} w_{i+1}
= \varepsilon w_i.
$$ (eq-app-c-tridiag)

The diagonal entries $d_i$ and off-diagonal entries $e_i$ match lines 381–382 of `src/pykkr/atoms/lda.py` verbatim.

The eigensolver returns Euclidean-normalized eigenvectors $\mathbf{z}$ satisfying $\sum_i z_i^2 = 1$. Meanwhile, the radial normalization condition is:

$$
\int_0^\infty R_{n\ell}(r)^2 r^2\,dr
= \int_0^\infty P_{n\ell}(r)^2\,dr
= \int_{x_0}^{x_1} P_{n\ell}(r)^2 r\,dx
= \int_{x_0}^{x_1} w_{n\ell}(x)^2\,dx
\approx h \sum_i w_i^2 = 1.
$$ (eq-app-c-norm)

Therefore $w_i = z_i / \sqrt{h}$ and the reduced orbital stored in `AtomResult.orbitals` is:

$$
P_{n\ell}(r_i) = \frac{w_i}{\sqrt{r_i}} = \frac{z_i}{\sqrt{h r_i}},
$$ (eq-app-c-p-recover)

matching line 487 of `lda.py`. Because $f_{n\ell}$ denotes the shell occupation number ($\sum_{n,\ell} f_{n\ell} = Z$), the logarithmic radial electron density variable `n_x` is:

$$
n_x(x) \equiv 4\pi r^3 \rho(r)
= r \sum_{n,\ell} f_{n\ell} P_{n\ell}(r)^2
= \sum_{n,\ell} f_{n\ell} w_{n\ell}(x)^2
= \frac{1}{h} \sum_{n,\ell} f_{n\ell} z_{n\ell, i}^2,
$$ (eq-app-c-nx)

which satisfies the exact electron-count sum rule $\int_{x_0}^{x_1} n_x(x)\,dx = \sum_{n,\ell} f_{n\ell} = Z$.

### Hartree Potential Integral

The classical electrostatic repulsion of the spherical electron cloud satisfies Poisson's equation $\nabla^2 V_H(r) = -4\pi\rho(r)$ in Hartree units, with formal solution:

$$
V_H(r) = \int \frac{\rho(\mathbf{r}')}{|\mathbf{r} - \mathbf{r}'|}\,d^3r'.
$$ (eq-app-c-vh-3d)

Expand $|\mathbf{r} - \mathbf{r}'|^{-1}$ in Legendre polynomials:

$$
\frac{1}{|\mathbf{r} - \mathbf{r}'|} = \sum_{\ell=0}^\infty \frac{r_<^\ell}{r_>^{\ell+1}} P_\ell(\hat{\mathbf{r}}\cdot\hat{\mathbf{r}}'),
$$ (eq-app-c-laplace-exp)

where $r_< = \min(r, r')$ and $r_> = \max(r, r')$. For a spherical density $\rho(r')$, orthogonality of $P_\ell$ leaves only the $\ell = 0$ term ($P_0 = 1$, $\int d\Omega' = 4\pi$):

$$
V_H(r)
= \frac{1}{r}\int_0^r 4\pi r'^2 \rho(r')\,dr'
+ \int_r^\infty 4\pi r' \rho(r')\,dr'.
$$ (eq-app-c-vh-r)

Change the integration variable to $x' = \ln r'$ ($dr' = r'\,dx'$) and insert $n_x(x') = 4\pi r'^3 \rho(r')$:

$$
V_H(x)
= \frac{1}{r(x)} \underbrace{\int_{x_0}^{x} n_x(x')\,dx'}_{q(x)}
+ \underbrace{\int_{x}^{x_1} \frac{n_x(x')}{r(x')}\,dx'}_{\text{outer}(x)}.
$$ (eq-app-c-vh-x)

Because $n_x(x_0) = n_x(x_1) = 0$, the cumulative trapezoid rule evaluated at interior nodes $x_i$ reduces to:

$$
q(x_i) = h \left(\sum_{j=1}^{i} n_{x,j} - \frac{1}{2} n_{x,i}\right),
\qquad
\text{outer}(x_i) = h \left(\sum_{j=i}^{N-1} \frac{n_{x,j}}{r_j} - \frac{1}{2}\frac{n_{x,i}}{r_i}\right).
$$ (eq-app-c-vh-quad)

Note the exact asymptotic behavior: as $r \to \infty$, $q(x) \to Z$ and $\text{outer}(x) \to 0$, so $V_H(r) \to Z/r$ cancels the nuclear attraction $-Z/r$.

### Dirac–Slater Exchange, VWN5, and PZ81 Correlation Potentials

In LDA, the exchange–correlation energy functional is:

$$
E_{\mathrm{xc}}[\rho] = \int \rho(\mathbf{r})\,\varepsilon_{\mathrm{xc}}(\rho(\mathbf{r}))\,d^3r
= \int_{x_0}^{x_1} n_x(x)\,\varepsilon_{\mathrm{xc}}(\rho(x))\,dx,
$$ (eq-app-c-exc-func)

where $\varepsilon_{\mathrm{xc}} = \varepsilon_x + \varepsilon_c$ is the exchange–correlation energy per electron of the uniform electron gas at local density $\rho$. Its functional derivative gives the Kohn–Sham potential:

$$
v_{\mathrm{xc}}(\rho) = \frac{\delta E_{\mathrm{xc}}}{\delta \rho(\mathbf{r})}
= \frac{d}{d\rho}\!\left[\rho\,\varepsilon_{\mathrm{xc}}(\rho)\right]
= \varepsilon_{\mathrm{xc}}(\rho) + \rho\frac{d\varepsilon_{\mathrm{xc}}}{d\rho}.
$$ (eq-app-c-vxc-def)

**Dirac–Slater exchange.** For an unpolarized homogeneous gas in Hartree units,

$$
\varepsilon_x(\rho) = -\frac{3}{4}\left(\frac{3\rho}{\pi}\right)^{1/3}
\propto \rho^{1/3}.
$$ (eq-app-c-ex)

Applying equation {eq}`eq-app-c-vxc-def` immediately gives:

$$
v_x(\rho) = \varepsilon_x + \rho\left(\frac{1}{3}\frac{\varepsilon_x}{\rho}\right) = \frac{4}{3}\varepsilon_x(\rho) = -\left(\frac{3\rho}{\pi}\right)^{1/3}.
$$ (eq-app-c-vx)

**Conversion to Wigner–Seitz radius $r_s$.** Define the local Wigner–Seitz radius by $\frac{4\pi}{3} r_s^3 \rho = 1$:

$$
r_s = \left(\frac{3}{4\pi\rho}\right)^{1/3} \implies \rho\frac{dr_s}{d\rho} = -\frac{r_s}{3}.
$$ (eq-app-c-rs-deriv)

Substitute into equation {eq}`eq-app-c-vxc-def`:

$$
v_c(r_s) = \varepsilon_c(r_s) - \frac{r_s}{3}\frac{d\varepsilon_c}{dr_s}.
$$ (eq-app-c-vc-rs)

With $x \equiv \sqrt{r_s}$ (used by VWN5), we have $dr_s = 2x\,dx$ and $\frac{r_s}{3}\frac{d}{dr_s} = \frac{x^2}{3}\frac{1}{2x}\frac{d}{dx} = \frac{x}{6}\frac{d}{dx}$, so:

$$
v_c(x) = \varepsilon_c(x) - \frac{x}{6}\frac{d\varepsilon_c}{dx}.
$$ (eq-app-c-vc-x)

**VWN5 correlation [@Vosko1980].** With paramagnetic constants $A = 0.0310907$, $x_0 = -0.10498$, $b = 3.72744$, $c = 12.9352$, $Q = \sqrt{4c - b^2}$, and $X(x) = x^2 + bx + c$:

$$
\varepsilon_c^{\mathrm{VWN5}}(x)
= A\left[
\ln\frac{x^2}{X(x)}
+ \frac{2b}{Q}\arctan\!\frac{Q}{2x + b}
- \frac{b x_0}{X(x_0)}\!\left(
\ln\frac{(x - x_0)^2}{X(x)}
+ \frac{2(b + 2x_0)}{Q}\arctan\!\frac{Q}{2x + b}
\right)\right].
$$ (eq-app-c-vwn5-ec)

Using $\frac{d}{dx}\arctan\!\left(\frac{Q}{2x+b}\right) = \frac{-2Q}{Q^2 + (2x+b)^2}$ and $\frac{d}{dx}\ln X(x) = \frac{2x+b}{X(x)}$, the exact derivative is:

$$
\frac{d\varepsilon_c^{\mathrm{VWN5}}}{dx}
= A\left[
\frac{2}{x} - \frac{2x+b}{X(x)} - \frac{4b}{Q^2 + (2x+b)^2}
- \frac{b x_0}{X(x_0)}\!\left(
\frac{2}{x - x_0} - \frac{2x+b}{X(x)} - \frac{4(b + 2x_0)}{Q^2 + (2x+b)^2}
\right)\right],
$$ (eq-app-c-vwn5-dec)

and $v_c^{\mathrm{VWN5}}$ follows directly from equation {eq}`eq-app-c-vc-x`.

**PZ81 correlation [@PerdewZunger1981].** For the unpolarized gas, Perdew and Zunger split the fit at $r_s = 1$:

- High density ($r_s < 1$), with $A = 0.0311$, $B = -0.048$, $C = 0.0020$, $D = -0.0116$:

  $$
  \varepsilon_c = A\ln r_s + B + C r_s\ln r_s + D r_s.
  $$ (eq-app-c-pz-hi-ec)

  Since $r_s \frac{d\varepsilon_c}{dr_s} = A + C r_s(\ln r_s + 1) + D r_s$, equation {eq}`eq-app-c-vc-rs` yields:

  $$
  v_c = \varepsilon_c - \frac{1}{3}\left[A + C r_s(\ln r_s + 1) + D r_s\right].
  $$ (eq-app-c-pz-hi-vc)

- Low density ($r_s \ge 1$), with $\gamma = -0.1423$, $\beta_1 = 1.0529$, $\beta_2 = 0.3334$, and denominator $\Delta(r_s) = 1 + \beta_1\sqrt{r_s} + \beta_2 r_s$:

  $$
  \varepsilon_c = \frac{\gamma}{\Delta}, \qquad
  \frac{d\varepsilon_c}{dr_s} = -\frac{\gamma}{\Delta^2}\left(\frac{\beta_1}{2\sqrt{r_s}} + \beta_2\right).
  $$ (eq-app-c-pz-lo-ec)

  Substituting into equation {eq}`eq-app-c-vc-rs`:

  $$
  v_c = \frac{\varepsilon_c}{\Delta}\left(\Delta + \frac{\beta_1}{6}\sqrt{r_s} + \frac{\beta_2}{3} r_s\right)
  = \varepsilon_c\,\frac{1 + \frac{7}{6}\beta_1\sqrt{r_s} + \frac{4}{3}\beta_2 r_s}{1 + \beta_1\sqrt{r_s} + \beta_2 r_s}.
  $$ (eq-app-c-pz-lo-vc)

Both parametrizations match `lda_xc()` in `src/pykkr/atoms/lda.py` lines 223–271 exactly.

### Total Energy Functional and the Virial Relation

The converged Kohn–Sham potential is $V_{\mathrm{KS}}(r) = -\frac{Z}{r} + V_H(r) + v_{\mathrm{xc}}(\rho(r))$. Summing the occupied orbital eigenvalues double-counts the Hartree energy and includes $\int \rho v_{\mathrm{xc}}\,d^3r$ instead of $E_{\mathrm{xc}}$. Extract the non-interacting kinetic energy $T_s$ by subtracting $\int \rho V_{\mathrm{KS}}\,d^3r$:

$$
T_s = \sum_{n,\ell} f_{n\ell}\varepsilon_{n\ell} - \int_{x_0}^{x_1} n_x(x)\,V_{\mathrm{KS}}(x)\,dx.
$$ (eq-app-c-ts)

The remaining energy components are:

$$
E_{\mathrm{en}} = -Z \int_{x_0}^{x_1} \frac{n_x(x)}{r(x)}\,dx,
\qquad
E_H = \frac{1}{2}\int_{x_0}^{x_1} n_x(x)\,V_H(x)\,dx,
\qquad
E_{\mathrm{xc}} = \int_{x_0}^{x_1} n_x(x)\,\varepsilon_{\mathrm{xc}}(\rho(x))\,dx,
$$ (eq-app-c-e-parts)

giving total electronic energy:

$$
E_{\mathrm{tot}} = T_s + E_{\mathrm{en}} + E_H + E_{\mathrm{xc}}.
$$ (eq-app-c-etot)

To verify self-consistency via the virial theorem, apply the norm-preserving coordinate scaling $\rho_\lambda(\mathbf{r}) = \lambda^3 \rho(\lambda\mathbf{r})$. Under scaling, $T_s[\rho_\lambda] = \lambda^2 T_s$, $E_{\mathrm{en}}[\rho_\lambda] = \lambda E_{\mathrm{en}}$, $E_H[\rho_\lambda] = \lambda E_H$, and $\left.\frac{d}{d\lambda} E_{\mathrm{xc}}[\rho_\lambda]\right|_{\lambda=1} = 3\int \rho(v_{\mathrm{xc}} - \varepsilon_{\mathrm{xc}})\,d^3r$. Stationarity of $E_{\mathrm{tot}}[\rho_\lambda]$ at $\lambda = 1$ yields the LDA virial theorem:

$$
2 T_s + E_{\mathrm{en}} + E_H + 3\int \rho(\mathbf{r})\left[v_{\mathrm{xc}}(\rho) - \varepsilon_{\mathrm{xc}}(\rho)\right] d^3r = 0.
$$ (eq-app-c-virial)

For pure Dirac exchange, $v_x - \varepsilon_x = \frac{1}{3}\varepsilon_x$, so the last term reduces to $E_x$ and recovers the familiar Coulombic virial identity $2 T_s + V_{\mathrm{tot}} = 0$.

### Anderson Mixing for Self-Consistent Field Convergence

Simple linear mixing $V_{\mathrm{in}}^{(k+1)} = (1 - \beta) V_{\mathrm{in}}^{(k)} + \beta V_{\mathrm{out}}^{(k)}$ converges slowly because long-wavelength charge sloshing gives large negative eigenvalues in the dielectric Jacobian. `solve_atom()` accelerates convergence with Anderson (Pulay DIIS) mixing weighted by $r$, which removes the $Z/r$ nuclear singularity from the Euclidean inner product.

Define the state vector and residual at iteration $m$:

$$
\mathbf{u}_m = r\,\mathbf{V}_{\mathrm{in}}^{(m)},
\qquad
\mathbf{g}_m = r\left(\mathbf{V}_{\mathrm{out}}[\mathbf{V}_{\mathrm{in}}^{(m)}] - \mathbf{V}_{\mathrm{in}}^{(m)}\right).
$$ (eq-app-c-anderson-def)

Keeping the last $M + 1$ iterates (default window `anderson = 6`), define backward differences for $k = 0, \dots, M - 1$:

$$
\Delta\mathbf{u}_k = \mathbf{u}_M - \mathbf{u}_k,
\qquad
\Delta\mathbf{g}_k = \mathbf{g}_M - \mathbf{g}_k.
$$ (eq-app-c-anderson-diff)

Seek coefficients $\mathbf{c} = (c_0, \dots, c_{M-1})^T$ that minimize the linearized residual norm squared:

$$
J(\mathbf{c}) = \left\|\mathbf{g}_M - \sum_{k=0}^{M-1} c_k \Delta\mathbf{g}_k\right\|_2^2.
$$ (eq-app-c-anderson-obj)

Setting $\frac{\partial J}{\partial c_j} = 0$ produces the normal equations with small Tikhonov regularization ($\lambda_{\mathrm{reg}} = 10^{-12}\operatorname{tr}(\mathbf{G})$ in `lda.py` line 470) to prevent singular Gram matrices near convergence:

$$
\left(\mathbf{G} + \lambda_{\mathrm{reg}}\mathbf{I}\right)\mathbf{c} = \Delta\mathbf{g}^T \mathbf{g}_M,
\qquad
G_{kj} = \Delta\mathbf{g}_k \cdot \Delta\mathbf{g}_j.
$$ (eq-app-c-anderson-gram)

Form the optimal extrapolated input and residual, then apply damped linear mixing ($\beta = 0.25$):

$$
\bar{\mathbf{u}} = \mathbf{u}_M - \sum_{k=0}^{M-1} c_k \Delta\mathbf{u}_k,
\qquad
\bar{\mathbf{g}} = \mathbf{g}_M - \sum_{k=0}^{M-1} c_k \Delta\mathbf{g}_k,
\qquad
\mathbf{V}_{\mathrm{in}}^{(M+1)} = \frac{\bar{\mathbf{u}} + \beta\bar{\mathbf{g}}}{r}.
$$ (eq-app-c-anderson-update)

### Richardson Extrapolation to $h \to 0$

Both the central finite difference in equation {eq}`eq-app-c-tridiag` and the trapezoid rule in equation {eq}`eq-app-c-vh-quad` (with zero Dirichlet boundary values) are symmetric under $h \to -h$. By the Euler–Maclaurin formula, every computed eigenvalue or energy expands purely in even powers of the grid spacing $h$:

$$
Q(h) = Q(0) + c_2 h^2 + c_4 h^4 + c_6 h^6 + \cdots.
$$ (eq-app-c-em-exp)

Evaluate $Q$ on nested grids with spacings $h$, $h/2$, and $h/4$ (corresponding to $N$, $2N$, and $4N$ intervals):

$$
Q(h/2) = Q(0) + \frac{c_2}{4} h^2 + \frac{c_4}{16} h^4 + O(h^6),
$$ (eq-app-c-q-h2)

$$
Q(h/4) = Q(0) + \frac{c_2}{16} h^2 + \frac{c_4}{256} h^4 + O(h^6).
$$ (eq-app-c-q-h4)

First eliminate the $O(h^2)$ error using two consecutive levels:

$$
R_1 = \frac{4 Q(h/2) - Q(h)}{3} = Q(0) - \frac{c_4}{4} h^4 + O(h^6),
$$ (eq-app-c-rich-1)

$$
R_2 = \frac{4 Q(h/4) - Q(h/2)}{3} = Q(0) - \frac{c_4}{64} h^4 + O(h^6).
$$ (eq-app-c-rich-2)

Since the $h^4$ coefficient decreases by a factor of $2^4 = 16$ from $R_1$ to $R_2$, eliminate $O(h^4)$ in one more step:

$$
R^{(4)} = \frac{16 R_2 - R_1}{15} = Q(0) + O(h^6).
$$ (eq-app-c-rich-4)

This exact formula is implemented in `richardson()` (`src/pykkr/atoms/lda.py` lines 512–521) and routinely yields sub-$\mu\mathrm{Ha}$ agreement with NIST SRD 141 [@Kotochigova1997].

---

## Mattheiss Muffin-Tin Superposition and Hedin–Lundqvist Optical Potential

An atom embedded in a solid does not see an isolated atomic tail. Its electron density and Coulomb potential overlap with neighboring atoms. `src/pykkr/potential/cluster.py` builds this crystal potential with the Mattheiss superposition construction [@Mattheiss1964] and pairs it with the energy-dependent Hedin–Lundqvist self-energy [@HedinLundqvist1971] in `src/pykkr/potential/xc.py`. All quantities in this section are in **Rydberg atomic units** ($V_{C,\mathrm{Ry}} = 2 V_{C,\mathrm{Ha}}$).

### Löwdin $\alpha$-Expansion Spherical Averaging

Consider atom $i$ at the local origin and a neighbor atom $j$ displaced by $\mathbf{d} = \mathbf{R}_j - \mathbf{R}_i$ with $d = |\mathbf{d}| > 0$. The neighbor contributes a spherical function $f(|\mathbf{r} - \mathbf{d}|)$ (either density $\rho_j$ or Coulomb potential $V_{C,j}$). In Löwdin's $\alpha$-expansion, any displaced spherical function expands around the origin as:

$$
f(|\mathbf{r} - \mathbf{d}|) = \sum_{\ell=0}^\infty \alpha_\ell(f \mid d, r)\,P_\ell(\hat{\mathbf{r}}\cdot\hat{\mathbf{d}}).
$$ (eq-app-c-lowdin)

The muffin-tin approximation keeps only the spherically symmetric $\ell = 0$ component, obtained by averaging over all solid angles $\Omega$ of $\hat{\mathbf{r}}$ at fixed radius $r = |\mathbf{r}|$. Choose the polar axis along $\hat{\mathbf{d}}$ so $|\mathbf{r} - \mathbf{d}| = \sqrt{r^2 + d^2 - 2rd\cos\theta}$:

$$
\langle f(|\mathbf{r} - \mathbf{d}|) \rangle_\Omega
= \alpha_0(f \mid d, r)
= \frac{1}{4\pi}\int_0^{2\pi} d\phi \int_0^\pi f\!\left(\sqrt{r^2 + d^2 - 2rd\cos\theta}\right)\sin\theta\,d\theta.
$$ (eq-app-c-sph-avg-start)

The azimuthal integral gives $2\pi$. Substitute $s = \sqrt{r^2 + d^2 - 2rd\cos\theta}$, so $s^2 = r^2 + d^2 - 2rd\cos\theta$ and:

$$
2s\,ds = 2rd\sin\theta\,d\theta \implies \sin\theta\,d\theta = \frac{s\,ds}{rd}.
$$ (eq-app-c-s-sub)

The limits $\theta = 0$ and $\theta = \pi$ map to $s = |d - r|$ and $s = d + r$. Therefore:

$$
\langle f(|\mathbf{r} - \mathbf{d}|) \rangle_\Omega
= \frac{1}{2 r d}\int_{|d - r|}^{d + r} f(s)\,s\,ds
= \frac{F(d + r) - F(|d - r|)}{2 r d},
\qquad
F(s) \equiv \int_0^s f(t)\,t\,dt.
$$ (eq-app-c-mattheiss-avg)

On a logarithmic grid $x = \ln t$ ($dt = t\,dx$), the antiderivative is $F(s) = \int_{-\infty}^{\ln s} f(t)\,t^2\,dx$, cached as a cubic spline in `AtomicFunctions` (`cluster.py` lines 56–62).

:::{tip} Sanity Check at $r \to 0$
For $0 < r < d$, $|d - r| = d - r$. By the fundamental theorem of calculus, $F(d + r) - F(d - r) = 2 r F'(d) + O(r^3) = 2 r d\,f(d) + O(r^3)$. Dividing by $2 r d$ gives $\lim_{r \to 0}\langle f(|\mathbf{r} - \mathbf{d}|)\rangle_\Omega = f(d)$, the exact value of the neighbor's tail at the nucleus of atom $i$.
:::

Summing over all neighbors yields the superposed density and Coulomb potential inside sphere $i$:

$$
\rho_i^{\mathrm{MT}}(r) = \rho_i(r) + \sum_{j \ne i} \langle \rho_j(|\mathbf{r} - \mathbf{R}_{ji}|) \rangle_\Omega,
\qquad
V_{C,i}^{\mathrm{MT}}(r) = V_{C,i}(r) + \sum_{j \ne i} \langle V_{C,j}(|\mathbf{r} - \mathbf{R}_{ji}|) \rangle_\Omega.
$$ (eq-app-c-superpose)

### Norman and Touching Muffin-Tin Sphere Radii

To partition space into non-overlapping spheres plus a flat interstitial region, `build_muffin_tin_cluster()` applies a two-step rule:

1. **Norman radius $R_N(i)$:** find the radius enclosing exactly $Z_i$ electrons of the superposed density $\rho_i^{\mathrm{MT}}(r)$:

   $$
   \int_0^{R_N(i)} 4\pi r^2 \rho_i^{\mathrm{MT}}(r)\,dr = Z_i.
   $$ (eq-app-c-norman)

2. **Touching (or overlapped) radius $r_{\mathrm{MT}}(i)$:** let $j = \mathrm{nn}(i)$ be the nearest neighbor of atom $i$ at distance $d_{\mathrm{nn}}(i) = |\mathbf{R}_j - \mathbf{R}_i|$. Scale the Norman ratio to touch along the bond (with optional fractional overlap $\eta_{\mathrm{ov}}$, default $0.0$):

   $$
   r_{\mathrm{MT}}(i) = (1 + \eta_{\mathrm{ov}})\,d_{\mathrm{nn}}(i)\,\frac{R_N(i)}{R_N(i) + R_N(\mathrm{nn}(i))}.
   $$ (eq-app-c-rmt)

For a homonuclear nearest-neighbor pair ($R_N(i) = R_N(j)$), equation {eq}`eq-app-c-rmt` reduces to $r_{\mathrm{MT}} = (1 + \eta_{\mathrm{ov}}) d_{\mathrm{nn}}/2$. For heteronuclear pairs (such as C–O or Mo–S), the atom with the larger Norman radius receives proportionally more volume.

### Interstitial Constant $V_{\text{con}}$ and Fermi Level

Outside all muffin-tin spheres (yet inside the bounding sphere of radius $R_{\mathrm{out}} = \max_i(|\mathbf{R}_i - \mathbf{R}_0| + r_{\mathrm{MT}}(i))$ around the cluster centroid $\mathbf{R}_0$), the potential is replaced by its volume average. `cluster.py` estimates this average by Monte Carlo sampling $N_{\mathrm{MC}}$ uniform points inside the bounding sphere, keeping only interstitial points satisfying $|\mathbf{r} - \mathbf{R}_i| > r_{\mathrm{MT}}(i)$ for all $i$:

$$
\bar{\rho}_{\mathrm{int}} = \left\langle \sum_{j=1}^{N} \rho_j(|\mathbf{r} - \mathbf{R}_j|) \right\rangle_{\mathrm{int}},
\qquad
\bar{V}_{C,\mathrm{int}} = \left\langle \sum_{j=1}^{N} V_{C,j}(|\mathbf{r} - \mathbf{R}_j|) \right\rangle_{\mathrm{int}},
\qquad
r_{s,\mathrm{int}} = \left(\frac{3}{4\pi\bar{\rho}_{\mathrm{int}}}\right)^{1/3}.
$$ (eq-app-c-interstitial)

In Rydberg units, the free-electron Fermi wavevector and kinetic Fermi energy are:

$$
k_F = \frac{1}{\alpha_{\mathrm{HL}} r_s},
\qquad
E_F^{\mathrm{free}} = k_F^2,
\qquad
\alpha_{\mathrm{HL}} = \left(\frac{4}{9\pi}\right)^{1/3} \approx 0.52106.
$$ (eq-app-c-kf)

`fermi_level()` in `src/pykkr/potential/xc.py` adds the exchange–correlation shift at the Fermi surface to the interstitial baseline $V_{0,\mathrm{int}} = \bar{V}_{C,\mathrm{int}} - 6\alpha_{X\alpha}\langle(3\rho/8\pi)^{1/3}\rangle_{\mathrm{int}}$:

$$
E_F = V_{0,\mathrm{int}} + k_F\left(k_F - \frac{2.16}{\pi}\right).
$$ (eq-app-c-ef)

Inside each sphere and in the interstitial region, the energy-dependent real potential uses the local-density Hedin–Lundqvist shift:

$$
V_i(r; E) = V_{C,i}^{\mathrm{MT}}(r) + V_{X\alpha}(r) + \operatorname{Re}\Sigma_{\mathrm{HL}}\!\left(r_{s,i}(r), E - E_F\right),
$$ (eq-app-c-v-total)

$$
V_{\mathrm{con}}(E) = V_{0,\mathrm{int}} + \operatorname{Re}\Sigma_{\mathrm{HL}}\!\left(r_{s,\mathrm{int}}, E - E_F\right).
$$ (eq-app-c-vcon)

Subtracting $V_{\mathrm{con}}(E)$ sets the muffin-tin zero to zero in the interstitial region, matching the scattering convention $k^2 = E - V_{\mathrm{opt}}$.

### Complex Hedin–Lundqvist Plasmon-Pole Self-Energy

The photoexcited electron interacts dynamically with the valence electron gas via screening, described in the GW approximation by the Hedin–Lundqvist plasmon-pole self-energy $\Sigma_{\mathrm{HL}}(E, r_s)$ [@HedinLundqvist1971]. Express momenta in units of $k_F$ and energies in units of $2 E_F$:

$$
x_k = \frac{k}{k_F} = \sqrt{1 + \frac{E_{\mathrm{kin}}}{E_F}},
\qquad
\tilde{e} = \frac{x_k^2}{2},
\qquad
\tilde{\omega}_p^2 = \frac{\omega_p^2}{(2 E_F)^2} = \frac{4\alpha_{\mathrm{HL}} r_s}{3\pi},
$$ (eq-app-c-hl-dimless)

where $\tilde{\omega}_p^2$ follows from $\omega_p^2 = 16\pi\rho = 12/r_s^3$ in Rydberg energy units divided by $4 E_F^2 = 4 k_F^4 = 4/(\alpha_{\mathrm{HL}} r_s)^4$ with $\alpha_{\mathrm{HL}}^3 = 4/(9\pi)$.

The single-plasmon-pole model approximates the inverse dielectric function by a single collective mode of dimensionless dispersion:

$$
\tilde{\omega}_q = \sqrt{\tilde{\omega}_p^2 + \frac{1}{3} q^2 + \frac{1}{4} q^4}.
$$ (eq-app-c-plasmon-pole)

This dispersion interpolates smoothly between the optical plasmon $\tilde{\omega}_p$ ($q \to 0$), the Bohm–Gross collective branch ($\sim \tilde{\omega}_p + \frac{q^2}{6\tilde{\omega}_p}$), and free electron–hole excitations $\frac{1}{2}q^2$ ($q \to \infty$).

**Real part (attractive inner potential).** Split the GW self-energy into bare Dirac–Hara exchange plus dynamically screened exchange and Coulomb-hole correlation:

$$
\operatorname{Re}\Sigma_{\mathrm{HL}}(r_s, E_{\mathrm{kin}}) = -E_F\left(v_{\mathrm{ex}}^{\mathrm{DH}} + v_{\mathrm{sex}} + v_{\mathrm{ch}}\right) < 0.
$$ (eq-app-c-re-sigma)

The bare exchange term is analytic:

$$
v_{\mathrm{ex}}^{\mathrm{DH}} = \frac{3}{2}\tilde{\omega}_p^2\left[1 + \frac{1 - x_k^2}{2 x_k}\ln\left|\frac{x_k + 1}{x_k - 1}\right|\right].
$$ (eq-app-c-dh)

The screened exchange ($v_{\mathrm{sex}}$) and Coulomb-hole ($v_{\mathrm{ch}}$) terms reduce to 1D principal-value integrals (regularized by $\eta^2 = 10^{-6}$ in `xc.py` lines 34–58):

$$
v_{\mathrm{sex}} = \frac{3\tilde{\omega}_p^4}{4 x_k} \int_{x_k - 1}^{x_k + 1} f_2(q)\,dq,
\qquad
v_{\mathrm{ch}} = \frac{3\tilde{\omega}_p^4}{4 x_k}\left[\int_0^{x_k + 1} f_3(q)\,dq + \int_0^{1/(x_k + 1)} f_1(y)\,dy\right],
$$ (eq-app-c-vsex-vch)

where $y = 1/q$ maps the semi-infinite tail $[x_k + 1, \infty)$ onto the finite interval $(0, 1/(x_k + 1)]$, and the kernels are:

$$
f_2(q) = \frac{1}{2 q \tilde{\omega}_q}\ln\frac{\left(\frac{1}{2} - \tilde{e} - \tilde{\omega}_q\right)^2\left(\frac{1}{2}(x_k - q)^2 - \tilde{e} + \tilde{\omega}_q\right)^2}{\left(\frac{1}{2}(x_k - q)^2 - \tilde{e} - \tilde{\omega}_q\right)^2\left(\frac{1}{2} - \tilde{e} + \tilde{\omega}_q\right)^2},
\qquad
f_3(q) = \frac{1}{2 q \tilde{\omega}_q}\ln\frac{\left(\frac{1}{2}(x_k + q)^2 - \tilde{e} + \tilde{\omega}_q\right)^2}{\left(\frac{1}{2}(x_k - q)^2 - \tilde{e} + \tilde{\omega}_q\right)^2},
$$ (eq-app-c-hl-kernels)

with $f_1(y) = y^{-2} f_3(y^{-1})$. Because $\operatorname{Re}\Sigma_{\mathrm{HL}} < 0$, the solid pulls the continuum down relative to vacuum and accelerates the photoelectron inside the crystal.

**Imaginary part (plasmon emission damping).** Energy conservation allows a photoelectron with dimensionless momentum $x_k > 1$ to emit a real plasmon of momentum $q$ and energy $\tilde{\omega}_q$ only when:

$$
\tilde{\omega}_q \le \tilde{\omega}_{\max} = \frac{1}{2}(x_k^2 - 1)
\qquad\text{and}\qquad
x_k^2 - (x_k - q)^2 - 2\tilde{\omega}_q > 0.
$$ (eq-app-c-plasmon-kin)

The first inequality requires $\tilde{\omega}_{\max} > \tilde{\omega}_p$ (plasmon emission threshold). The second selects the allowed momentum interval $q \in [q_{\mathrm{lo}}, q_{\mathrm{hi}}]$. Integrating the delta function from the imaginary part of the retarded Green's function yields:

$$
\operatorname{Im}\Sigma_{\mathrm{HL}}(r_s, E_{\mathrm{kin}})
= -\frac{k_F}{x_k}\,\tilde{\omega}_p^2 \int_{q_{\mathrm{lo}}}^{q_{\mathrm{hi}}} \frac{dq}{q\,\tilde{\omega}_q}
= -\frac{k_F}{x_k}\,\tilde{\omega}_p^2 \int_{\ln q_{\mathrm{lo}}}^{\ln q_{\mathrm{hi}}} \frac{dt}{\tilde{\omega}_{e^t}} \le 0,
$$ (eq-app-c-im-sigma)

using the logarithmic substitution $t = \ln q$ ($dt = dq/q$) implemented in `im_sigma_hl()` (`xc.py` lines 155–161). Notice the sign convention: $\operatorname{Im}\Sigma_{\mathrm{HL}} \le 0$.

### Inelastic Mean Free Path Derivation and Seah–Dench Curve

In the optical potential $V_{\mathrm{opt}} = V_0 + \operatorname{Re}\Sigma + i\operatorname{Im}\Sigma$, the complex wavenumber $k = k_r + i k_i$ satisfies:

$$
k^2 = (k_r + i k_i)^2 = (k_r^2 - k_i^2) + 2 i k_r k_i = \left(E - V_0 - \operatorname{Re}\Sigma\right) - i\operatorname{Im}\Sigma.
$$ (eq-app-c-k-cplx)

Since $\operatorname{Im}\Sigma \le 0$, the imaginary part of $k^2$ is $-\operatorname{Im}\Sigma = |\operatorname{Im}\Sigma| \ge 0$. Equating imaginary parts gives:

$$
2 k_r k_i = |\operatorname{Im}\Sigma| \implies k_i = \frac{|\operatorname{Im}\Sigma|}{2 k_r} \ge 0.
$$ (eq-app-c-ki)

Because $k_i \ge 0$, an outgoing spherical wave decays exponentially with distance: $\psi(r) \propto e^{ikr} = e^{i k_r r} e^{-k_i r}$. The **intensity** decays as:

$$
|\psi(r)|^2 \propto e^{-2 k_i r} \equiv e^{-r/\lambda}.
$$ (eq-app-c-beer-lambert)

Therefore, the inelastic mean free path (IMFP) in bohr is given exactly by:

$$
\lambda = \frac{1}{2 k_i} = \frac{k_r}{|\operatorname{Im}\Sigma|} = \frac{\operatorname{Re}(k)}{|\operatorname{Im}\Sigma|},
$$ (eq-app-c-imfp-exact)

matching `imfp_bohr(..., model="hl")` (`xc.py` lines 240–241) with no weak-damping approximation required.

For quick estimates or materials without an explicit $r_s$, `pykkr` provides the empirical Seah–Dench universal curve for elements [@SeahDench1979] (and compares closely with TPP-2M calculations [@Tanuma1994]):

$$
\lambda_{\mathrm{nm}}(E) = \frac{143}{E^2} + 0.054\sqrt{E}
\qquad\Longleftrightarrow\qquad
\lambda_{\text{\AA}}(E) = \frac{1430}{E^2} + 0.54\sqrt{E}
\qquad (E\text{ in eV}),
$$ (eq-app-c-seah-dench)

converted to bohr via $\lambda_{\mathrm{bohr}} = \lambda_{\text{\AA}} / a_0$. Differentiating equation {eq}`eq-app-c-seah-dench` sets the minimum:

$$
\frac{d\lambda_{\mathrm{nm}}}{dE} = -\frac{286}{E^3} + \frac{0.027}{E^{1/2}} = 0
\implies E_{\min}^{5/2} = \frac{286}{0.027} \approx 1.059\times 10^4
\implies E_{\min} \approx 40.7\text{ eV},
\quad \lambda_{\min} \approx 4.3\text{ \AA}.
$$ (eq-app-c-universal-min)

This universal minimum of roughly $2$–$3$ atomic layers explains why photoemission and PED at $40$–$150\text{ eV}$ are strongly surface sensitive.

---

## Coupled Radial Dirac Equation and Non-Relativistic Limit

For heavy elements such as Ag ($Z = 47$), Sn ($Z = 50$), W ($Z = 74$), or Au ($Z = 79$), core-region electron velocities become a significant fraction of $c$, producing spin-orbit splitting between $j = \ell + 1/2$ and $j = \ell - 1/2$ channels [@Rose1961; @Strange1998]. `src/pykkr/atoms/dirac.py` solves the radial Dirac equation directly in **Rydberg atomic units**.

### Dirac Hamiltonian and Spin-Orbit Quantum Number $\kappa$

Because the fine-structure constant $\alpha = \frac{e^2}{4\pi\varepsilon_0\hbar c}$ is dimensionless and invariant, setting $\hbar = 1$, $2m_e = 1$ ($m_e = 1/2$), and $e^2/(4\pi\varepsilon_0) = 2$ fixes the speed of light in Rydberg units to:

$$
c_{\mathrm{Ry}} = \frac{2}{\alpha} = 2 c_{\mathrm{Ha}} \approx 274.071998168.
$$ (eq-app-c-c-ry)

The rest energy is $m_e c^2 = \frac{1}{2} c^2$ (twice the Hartree value, since $1\text{ Ha} = 2\text{ Ry}$). Subtracting $m_e c^2$ so that $E$ measures kinetic energy above the continuum threshold, the Dirac Hamiltonian for a central potential $V(r)$ is:

$$
H_D = c\,\boldsymbol{\alpha}\cdot\mathbf{p} + \frac{1}{2} c^2(\beta - I) + V(r),
\qquad
\boldsymbol{\alpha} = \begin{pmatrix} 0 & \boldsymbol{\sigma} \\ \boldsymbol{\sigma} & 0 \end{pmatrix},
\qquad
\beta = \begin{pmatrix} I & 0 \\ 0 & -I \end{pmatrix}.
$$ (eq-app-c-dirac-h)

The operator $K = \beta(\boldsymbol{\Sigma}\cdot\mathbf{L} + 1)$ commutes with $H_D$ and with $\mathbf{J}^2, J_z$, having nonzero integer eigenvalues $-\kappa$. For each orbital angular momentum $\ell$ and total angular momentum $j = \ell \pm \frac{1}{2}$:

$$
\kappa = \begin{cases}
-(\ell + 1), & j = \ell + \frac{1}{2} \quad (\bar{\ell} = \ell + 1,\; S_\kappa = -1), \\
+\ell,       & j = \ell - \frac{1}{2} \quad (\ell \ge 1,\; \bar{\ell} = \ell - 1,\; S_\kappa = +1),
\end{cases}
$$ (eq-app-c-kappa)

where $S_\kappa = \operatorname{sgn}(\kappa)$ and $\bar{\ell}$ is the orbital angular momentum of the small component. Note the exact algebraic identities:

$$
\kappa(\kappa + 1) = \ell(\ell + 1),
\qquad
\kappa(\kappa - 1) = \bar{\ell}(\bar{\ell} + 1),
\qquad
\langle\boldsymbol{\sigma}\cdot\mathbf{L}\rangle_{\chi_{\kappa m}} = -(1 + \kappa).
$$ (eq-app-c-kappa-id)

### Coupled First-Order Radial ODEs

Expand the four-component Dirac bispinor in spin-angular harmonics $\chi_{\kappa m}(\hat{\mathbf{r}})$ (which satisfy $(\boldsymbol{\sigma}\cdot\hat{\mathbf{r}})\chi_{\kappa m} = -\chi_{-\kappa m}$ and $(\boldsymbol{\sigma}\cdot\mathbf{L} + 1)\chi_{\kappa m} = -\kappa\chi_{\kappa m}$):

$$
\Psi_{\kappa m}(\mathbf{r}) = \frac{1}{r}\begin{pmatrix} g_\kappa(r)\,\chi_{\kappa m}(\hat{\mathbf{r}}) \\ i f_\kappa(r)\,\chi_{-\kappa m}(\hat{\mathbf{r}}) \end{pmatrix},
$$ (eq-app-c-bispinor)

where $g_\kappa(r) = r G_\kappa(r)$ is the large component and $f_\kappa(r) = r F_\kappa(r)$ is the small component. Apply the radial identity $\boldsymbol{\sigma}\cdot\mathbf{p} = -i(\boldsymbol{\sigma}\cdot\hat{\mathbf{r}})\left(\frac{\partial}{\partial r} - \frac{\boldsymbol{\sigma}\cdot\mathbf{L}}{r}\right)$ to $\frac{g}{r}\chi_{\kappa m}$:

$$
(\boldsymbol{\sigma}\cdot\mathbf{p})\!\left(\frac{g}{r}\chi_{\kappa m}\right)
= -i(\boldsymbol{\sigma}\cdot\hat{\mathbf{r}})\left(\frac{g'}{r} - \frac{g}{r^2} + \frac{1 + \kappa}{r^2} g\right)\chi_{\kappa m}
= \frac{i}{r}\left(\frac{dg}{dr} + \frac{\kappa}{r} g\right)\chi_{-\kappa m}.
$$ (eq-app-c-sigmap-g)

Similarly, replacing $\kappa \to -\kappa$ acts on $\frac{i f}{r}\chi_{-\kappa m}$:

$$
(\boldsymbol{\sigma}\cdot\mathbf{p})\!\left(\frac{i f}{r}\chi_{-\kappa m}\right)
= -\frac{1}{r}\left(\frac{df}{dr} - \frac{\kappa}{r} f\right)\chi_{\kappa m}.
$$ (eq-app-c-sigmap-f)

Insert equations {eq}`eq-app-c-sigmap-g` and {eq}`eq-app-c-sigmap-f` into $H_D\Psi = E\Psi$. Note that on the lower component, $\frac{1}{2} c^2(\beta - I)$ contributes $-c^2$ (since $2m c^2 = c^2$ in Rydberg units):

- Upper component: $-c\left(\frac{df}{dr} - \frac{\kappa}{r} f\right) + [V(r) - E] g = 0$.
- Lower component: $c\left(\frac{dg}{dr} + \frac{\kappa}{r} g\right) - [c^2 + E - V(r)] f = 0$.

Rearranging gives the exact coupled radial Dirac equations solved in `src/pykkr/atoms/dirac.py`:

$$
\frac{dg}{dr} + \frac{\kappa}{r} g = c\left[1 + \frac{E - V(r)}{c^2}\right] f,
\qquad
\frac{df}{dr} - \frac{\kappa}{r} f = -\frac{E - V(r)}{c} g.
$$ (eq-app-c-dirac-ode)

Multiply both equations by $r$ and set $x = \ln r$ ($r\frac{d}{dr} = \frac{d}{dx}$) to obtain the logarithmic-grid form integrated by `DOP853` in `solve_dirac_radial()` (`dirac.py` lines 193–201):

$$
\frac{dg}{dx} = -\kappa g + \left(c r + \frac{r E - r V(r)}{c}\right) f,
\qquad
\frac{df}{dx} = \kappa f - \frac{r E - r V(r)}{c} g.
$$ (eq-app-c-dirac-log)

In the flat muffin-tin exterior ($V = 0$), defining the relativistic mass enhancement $M_{\mathrm{rel}} = 1 + E/c^2$, the free wavenumber satisfies:

$$
k_{\mathrm{rel}}^2 = E\left(1 + \frac{E}{c^2}\right) = E M_{\mathrm{rel}},
\qquad
\eta \equiv \frac{k_{\mathrm{rel}}}{c M_{\mathrm{rel}}}.
$$ (eq-app-c-k-rel)

### Frobenius Cusp Exponent $\gamma = \sqrt{\kappa^2 - (Z\alpha)^2}$

Near a point nucleus in Rydberg units, $r V(r) \to -2Z$, so $-\frac{r V(r)}{c} \to +\frac{2Z}{c} = Z\alpha$. Keeping only the leading $O(1)$ terms as $r \to 0$ in equation {eq}`eq-app-c-dirac-log` and substituting the Frobenius ansatz $g(r) = a r^\gamma$, $f(r) = b r^\gamma$ gives:

$$
\begin{pmatrix} \gamma + \kappa & -Z\alpha \\ Z\alpha & \gamma - \kappa \end{pmatrix}
\begin{pmatrix} a \\ b \end{pmatrix} = \mathbf{0}.
$$ (eq-app-c-frobenius-mat)

A nontrivial solution exists only when the determinant vanishes:

$$
(\gamma + \kappa)(\gamma - \kappa) + (Z\alpha)^2 = 0
\implies \gamma^2 = \kappa^2 - (Z\alpha)^2
\implies \gamma = \sqrt{\kappa^2 - (Z\alpha)^2}.
$$ (eq-app-c-gamma)

Regularity at the origin requires the positive root $\gamma > 0$, hence $|Z\alpha| < |\kappa|$ (for $s_{1/2}$ or $p_{1/2}$, $|\kappa| = 1$, giving the famous point-nucleus limit $Z < 1/\alpha \approx 137$). Note that because $\gamma < |\kappa|$, the relativistic wavefunction exhibits a mild cusp that diverges if $G = g/r$ is evaluated at $r = 0$, though $g(r) = r^\gamma \to 0$.

To avoid subtractive cancellation when $\gamma \approx |\kappa|$, choose the null-space ratio from the row with the largest sum (`dirac.py` lines 148–151):

$$
(a, b) = \begin{cases}
\left(1,\; -\dfrac{Z\alpha}{\gamma - \kappa}\right), & \kappa < 0, \\[10pt]
\left(\dfrac{Z\alpha}{\gamma + \kappa},\; 1\right), & \kappa > 0.
\end{cases}
$$ (eq-app-c-ab-init)

The nuclear Coulomb coupling $2Z/(cr_0)$ dominates the rest-mass term $c$ inside the cusp radius $r_{\mathrm{cusp}} = 2Z/c^2$. When computing the artificial non-relativistic limit $c \to \infty$, $r_0 \gg r_{\mathrm{cusp}}$, and `_dirac_initial_state()` switches cleanly to the Schrödinger series start.

### Relativistic Phase-Shift Matching and Spin-Averaged $t_\ell$

In the force-free exterior ($r \ge r_{\mathrm{MT}}$, $V = 0$), spherical Bessel and Neumann functions $z_\ell \in \{j_\ell, y_\ell\}$ obey the unified recurrence identity:

$$
\left(\frac{d}{dr} + \frac{\kappa}{r}\right)\left[r z_\ell(k_{\mathrm{rel}} r)\right]
= S_\kappa k_{\mathrm{rel}}\,r z_{\bar{\ell}}(k_{\mathrm{rel}} r).
$$ (eq-app-c-bessel-rec)

Verify both branches directly from standard Bessel recurrences:

- $\kappa = -(\ell + 1)$ ($S_\kappa = -1$, $\bar{\ell} = \ell + 1$): $r\left(k z_\ell' - \frac{\ell}{r} z_\ell\right) = -k r z_{\ell+1} = S_\kappa k r z_{\bar{\ell}}$.
- $\kappa = +\ell$ ($S_\kappa = +1$, $\bar{\ell} = \ell - 1$): $r\left(k z_\ell' + \frac{\ell+1}{r} z_\ell\right) = +k r z_{\ell-1} = S_\kappa k r z_{\bar{\ell}}$.

By the first Dirac equation {eq}`eq-app-c-dirac-ode`, $f = \frac{1}{c M_{\mathrm{rel}}}\left(\frac{d}{dr} + \frac{\kappa}{r}\right) g = S_\kappa \eta\,r z_{\bar{\ell}}(k_{\mathrm{rel}} r)$. Hence the general phase-shifted exterior solution is:

$$
g(r) = A r\left[\cos\delta_\kappa\,j_\ell(k_{\mathrm{rel}} r) - \sin\delta_\kappa\,y_\ell(k_{\mathrm{rel}} r)\right],
$$ (eq-app-c-dirac-ext-g)

$$
f(r) = A S_\kappa \eta r\left[\cos\delta_\kappa\,j_{\bar{\ell}}(k_{\mathrm{rel}} r) - \sin\delta_\kappa\,y_{\bar{\ell}}(k_{\mathrm{rel}} r)\right].
$$ (eq-app-c-dirac-ext-f)

Cross-multiply at $R = r_{\mathrm{MT}}$ to eliminate $A$ without dividing by $g$ or $f$ (safe even if a radial node lands exactly on $r_{\mathrm{MT}}$):

$$
\tan\delta_\kappa = \frac{g(R)\,S_\kappa \eta\,j_{\bar{\ell}}(k_{\mathrm{rel}} R) - f(R)\,j_\ell(k_{\mathrm{rel}} R)}{g(R)\,S_\kappa \eta\,y_{\bar{\ell}}(k_{\mathrm{rel}} R) - f(R)\,y_\ell(k_{\mathrm{rel}} R)},
\qquad
t_\kappa = \sin\delta_\kappa\,e^{i\delta_\kappa}.
$$ (eq-app-c-dirac-match)

In a spin-unpolarized PED calculation, each partial wave $\ell$ carries degeneracy $2j + 1 = 2\ell + 2$ for $j = \ell + \frac{1}{2}$ ($\kappa = -(\ell+1)$) and $2j + 1 = 2\ell$ for $j = \ell - \frac{1}{2}$ ($\kappa = +\ell$), summing to $2(2\ell + 1)$. Dividing by this total weight gives the spin-averaged $t$-matrix (`spin_averaged_tl()` in `dirac.py` line 267):

$$
t_\ell^{\mathrm{avg}} = \frac{(\ell + 1)\,t_{\ell,+} + \ell\,t_{\ell,-}}{2\ell + 1},
\qquad
\delta_\ell^{\mathrm{avg}} = \frac{(\ell + 1)\,\delta_{\ell,+} + \ell\,\delta_{\ell,-}}{2\ell + 1}.
$$ (eq-app-c-t-avg)

### Second-Order Reduction, $Z^4$ Spin-Orbit Scaling, and $c \to \infty$ Limit

Eliminate the small component $f$ directly from equation {eq}`eq-app-c-dirac-ode`. Define the position-dependent relativistic mass $M(r) = 1 + \frac{E - V(r)}{c^2}$, so $M'(r) = -\frac{V'(r)}{c^2}$. From the first equation:

$$
f(r) = \frac{1}{c M(r)}\left(\frac{d}{dr} + \frac{\kappa}{r}\right) g(r).
$$ (eq-app-c-f-elim)

Substitute into the second equation, use $\frac{d}{dr}(M^{-1}) = \frac{V'(r)}{c^2 M^2}$, and multiply through by $c M(r)$:

$$
\left(\frac{d}{dr} - \frac{\kappa}{r}\right)\left(\frac{d}{dr} + \frac{\kappa}{r}\right) g
+ \frac{V'(r)}{c^2 M(r)}\left(\frac{d}{dr} + \frac{\kappa}{r}\right) g
+ M(r)(E - V(r))\,g = 0.
$$ (eq-app-c-2nd-order-raw)

Expand the differential product:

$$
\left(\frac{d}{dr} - \frac{\kappa}{r}\right)\left(\frac{d}{dr} + \frac{\kappa}{r}\right) g
= g'' - \frac{\kappa(\kappa + 1)}{r^2} g
= g'' - \frac{\ell(\ell + 1)}{r^2} g.
$$ (eq-app-c-diff-prod)

Substituting $M(r) = 1 + \frac{E - V(r)}{c^2}$ and rearranging gives an **exact** Schrödinger-like equation for $g_\kappa(r)$:

$$
-g'' + \left[
\frac{\ell(\ell + 1)}{r^2} + V(r)
\underbrace{-\frac{(E - V)^2}{c^2}}_{\text{mass-velocity}}
\underbrace{-\frac{V'(r)}{c^2 M(r)}\frac{d}{dr}}_{\text{Darwin + derivative}}
\underbrace{-\frac{\kappa}{c^2 M(r)}\frac{1}{r}\frac{dV}{dr}}_{\text{spin-orbit } V_{\mathrm{SO}}}
\right] g = E g.
$$ (eq-app-c-exact-pauli)

Two profound results follow immediately from equation {eq}`eq-app-c-exact-pauli`:

1. **Spin-orbit splitting scales as $Z^4$.** Using $-\kappa = 1 + \boldsymbol{\sigma}\cdot\mathbf{L} = 1 + 2\mathbf{L}\cdot\mathbf{S}$, the $\kappa$-dependent spin-orbit potential is:

   $$
   V_{\mathrm{SO}}(r) = \frac{2}{c^2 M(r)}\frac{1}{r}\frac{dV}{dr}\,\mathbf{L}\cdot\mathbf{S}.
   $$ (eq-app-c-vso)

   (The prefactor is $2/c^2 = \alpha^2/2$ in Rydberg units because $\hbar = 1$ and $m = 1/2$, matching $\frac{\hbar^2}{2 m^2 c^2}$.) For a hydrogenic Coulomb potential $V(r) = -2Z/r$, we have $\frac{1}{r}\frac{dV}{dr} = \frac{2Z}{r^3}$ and $\langle r^{-3}\rangle_{n\ell} = \frac{Z^3}{n^3\ell(\ell + 1/2)(\ell + 1)}$. Since $\Delta(\mathbf{L}\cdot\mathbf{S}) = \frac{2\ell + 1}{2}$, first-order perturbation theory gives:

   $$
   \Delta E_{\mathrm{SO}}(n, \ell)
   = \frac{\alpha^2}{2}\,(2Z)\,\frac{Z^3}{n^3\ell(\ell + 1/2)(\ell + 1)}\left(\frac{2\ell + 1}{2}\right)
   = \frac{Z^4 \alpha^2}{n^3\ell(\ell + 1)}\text{ Ry}.
   $$ (eq-app-c-z4)

   Heavy scatterers therefore show strong spin-orbit splitting between $\delta_{\ell,+}$ and $\delta_{\ell,-}$, whereas light atoms like C ($Z = 6$) and O ($Z = 8$) behave nearly non-relativistically.

2. **Exact non-relativistic limit as $c \to \infty$.** Take $c \to \infty$ at fixed $E$, $V(r)$, and $\ell$:
   - $M(r) = 1 + \frac{E - V(r)}{c^2} \to 1$,
   - the mass-velocity, Darwin, and spin-orbit terms all vanish as $O(c^{-2})$,
   - equation {eq}`eq-app-c-exact-pauli` reduces identically to $-g'' + \left[\frac{\ell(\ell+1)}{r^2} + V(r)\right] g = E g$ for **both** $\kappa = -(\ell + 1)$ and $\kappa = +\ell$.
   - In the matching formula {eq}`eq-app-c-dirac-match`, $k_{\mathrm{rel}} \to k = \sqrt{E}$, $\eta \to k/c$, and $f \to \frac{1}{c}(g' + \frac{\kappa}{r} g)$. Canceling the common $1/c$ factor and applying the identity $S_\kappa k z_{\bar{\ell}}(kR) - \frac{\kappa}{R} z_\ell(kR) = k z_\ell'(kR) + \frac{1}{R} z_\ell(kR)$ recovers the exact non-relativistic matching condition:

   $$
   \lim_{c \to \infty}\tan\delta_\kappa
   = \frac{g(R)\left[k j_\ell'(kR) + j_\ell(kR)/R\right] - g'(R)\,j_\ell(kR)}{g(R)\left[k y_\ell'(kR) + y_\ell(kR)/R\right] - g'(R)\,y_\ell(kR)}
   = \tan\delta_\ell^{\mathrm{NR}}.
   $$ (eq-app-c-nr-match)

   `tests/test_v04_v09_atoms.py` verifies this exact convergence numerically by raising `c_au` to $10^4 c_{\mathrm{Ry}}$.

---

## Correlated Debye–Waller Thermal Damping

At finite temperature $T$, crystal atoms vibrate around their equilibrium sites $\mathbf{R}_j$. Because the photoelectron transit time across a cluster ($\sim 10^{-16}\text{ s}$) is three orders of magnitude shorter than a phonon period ($\sim 10^{-13}\text{ s}$), each photoelectron sees a static snapshot of displaced atoms. Averaging the measured intensity over the thermal ensemble damps high-energy and backscattering interference fringes.

### Harmonic Phonon Quantization and 1D Debye Integral

In a 3D harmonic crystal of $N$ identical atoms of mass $M$, expand the atomic displacement along a Cartesian axis $\hat{\mathbf{e}}$ in normal modes $(\mathbf{q}, \nu)$ of angular frequency $\omega_{\mathbf{q}\nu}$. Quantizing each harmonic oscillator gives mean phonon occupation $\langle n_{\mathbf{q}\nu}\rangle = \left[\exp(\hbar\omega_{\mathbf{q}\nu}/k_B T) - 1\right]^{-1}$ and energy $\hbar\omega_{\mathbf{q}\nu}\left(\langle n_{\mathbf{q}\nu}\rangle + \frac{1}{2}\right)$. By the virial theorem, half this energy is potential energy, so the 1D mean-square displacement (MSD) is:

$$
\langle u_x^2(T) \rangle
= \frac{1}{3N}\sum_{\mathbf{q},\nu} \frac{\hbar}{M\omega_{\mathbf{q}\nu}}\left(\frac{1}{e^{\hbar\omega_{\mathbf{q}\nu}/(k_B T)} - 1} + \frac{1}{2}\right).
$$ (eq-app-c-phonon-msd)

The Debye model replaces the true phonon spectrum by an isotropic linear dispersion $\omega = v_s q$ cut off at $\omega_D = k_B \Theta_D / \hbar$, where $\Theta_D$ is the Debye temperature. The normalized density of states for $3N$ modes is $g(\omega) = \frac{9N\omega^2}{\omega_D^3}$ on $0 \le \omega \le \omega_D$ (check: $\int_0^{\omega_D} g(\omega)\,d\omega = 3N$). Converting the sum to an integral:

$$
\langle u_x^2(T) \rangle
= \frac{1}{3N}\int_0^{\omega_D} \frac{9N\omega^2}{\omega_D^3}\frac{\hbar}{M\omega}\left(\frac{1}{e^{\hbar\omega/(k_B T)} - 1} + \frac{1}{2}\right) d\omega
= \frac{3\hbar}{M\omega_D^3}\int_0^{\omega_D} \omega\left(\frac{1}{e^{\hbar\omega/(k_B T)} - 1} + \frac{1}{2}\right) d\omega.
$$ (eq-app-c-debye-raw)

Evaluate the zero-point term directly: $\int_0^{\omega_D} \frac{1}{2}\omega\,d\omega = \frac{1}{4}\omega_D^2$, giving $\frac{3\hbar}{4 M \omega_D} = \frac{3\hbar^2}{4 M k_B \Theta_D}$. For the thermal term, substitute $x = \hbar\omega/(k_B T)$, $\omega = (k_B T/\hbar) x$, and upper limit $x_D = \Theta_D / T$:

$$
\langle u_x^2(T) \rangle
= \frac{3\hbar^2}{M k_B \Theta_D}\left[\frac{1}{4} + \left(\frac{T}{\Theta_D}\right)^2 \int_0^{\Theta_D/T} \frac{x}{e^x - 1}\,dx\right].
$$ (eq-app-c-debye-msd)

Equation {eq}`eq-app-c-debye-msd` matches `debye_waller_msd()` in `src/pykkr/observables/thermal.py` verbatim. Check both limits:

- **Zero-temperature limit ($T = 0\text{ K}$):** the integral vanishes and $\langle u_x^2(0)\rangle = \frac{3\hbar^2}{4 M k_B \Theta_D} > 0$, capturing quantum zero-point motion.
- **High-temperature classical limit ($T \gg \Theta_D$):** expanding $\frac{x}{e^x - 1} \approx 1 - \frac{x}{2}$ gives $\int_0^{x_D}(1 - x/2)\,dx = x_D - x_D^2/4$. The $-1/4$ cancels the zero-point $+1/4$, leaving:

  $$
  \langle u_x^2(T)\rangle \xrightarrow{T \gg \Theta_D} \frac{3\hbar^2 T}{M k_B \Theta_D^2} = \frac{3 k_B T}{M\omega_D^2}.
  $$ (eq-app-c-debye-classical)

Note that for an isotropic 3D solid, the total 3D displacement variance is $\langle|\mathbf{u}|^2\rangle = 3\langle u_x^2\rangle$, while the Debye–Waller amplitude factor along momentum transfer $\Delta\mathbf{k}$ is $\exp\!\left(-\frac{1}{2}|\Delta\mathbf{k}|^2\langle u_x^2\rangle\right)$.

### Beni–Platzman Correlated Pair Displacement

In scattering between neighboring atoms $i$ and $j$ separated by $\mathbf{R}_{ij}$, the path-length fluctuation depends on the **relative** displacement projected onto the bond axis:

$$
\sigma_{ij}^2(T)
\equiv \left\langle\left[(\mathbf{u}_i - \mathbf{u}_j)\cdot\hat{\mathbf{R}}_{ij}\right]^2\right\rangle
= \langle u_{i,\parallel}^2\rangle + \langle u_{j,\parallel}^2\rangle - 2\langle u_{i,\parallel} u_{j,\parallel}\rangle.
$$ (eq-app-c-msd-pair-def)

Beni and Platzman [@BeniPlatzman1976] showed that acoustic phonons move nearest neighbors partly in phase, so $\langle u_{i,\parallel} u_{j,\parallel}\rangle > 0$ suppresses $\sigma_{ij}^2(T)$ well below the uncorrelated limit $2\langle u_x^2(T)\rangle$. For a Debye sphere with cutoff wavevector $q_D$, the correlation factor decays as $\sim \frac{1 - \cos(q_D r_{ij})}{(q_D r_{ij})^2}$ with increasing bond length $r_{ij}$.

To interpolate smoothly between the exact limits without introducing artificial $q_D$ cutoff oscillations on finite clusters, `correlated_msd_pair()` (`thermal.py` lines 80–102) uses:

$$
\sigma_{ij}^2(T) = 2\langle u_x^2(T)\rangle\left(1 - e^{-r_{ij}/r_c}\right),
$$ (eq-app-c-msd-pair-model)

with default correlation length $r_c = 4.5\text{ bohr}$. This model vanishes identically at $r_{ij} = 0$ (perfectly correlated motion), suppresses nearest-neighbor thermal damping, and converges to the exact uncorrelated limit $2\langle u_x^2(T)\rangle$ as $r_{ij} \to \infty$.

### Pendry / Brouder Temperature-Damped $t$-Matrix

For a Gaussian isotropic atomic displacement $\mathbf{u}$ with variance $\langle u_x^2\rangle$ per Cartesian component, the thermal average of a scattering phase factor with elastic momentum transfer $\Delta\mathbf{k} = \mathbf{k}' - \mathbf{k}$ ($|\mathbf{k}'| = |\mathbf{k}| = \operatorname{Re} k$) is:

$$
\left\langle e^{i\Delta\mathbf{k}\cdot\mathbf{u}} \right\rangle
= \exp\!\left(-\frac{1}{2}|\Delta\mathbf{k}|^2\langle u_x^2\rangle\right).
$$ (eq-app-c-dw-gauss)

Write $\mu = \cos\theta = \hat{\mathbf{k}}\cdot\hat{\mathbf{k}}'$. Then $|\Delta\mathbf{k}|^2 = k^2 + k^2 - 2 k^2\cos\theta = 2(\operatorname{Re} k)^2(1 - \mu)$. The factors of $\frac{1}{2}$ and $2$ cancel:

$$
\left\langle e^{i\Delta\mathbf{k}\cdot\mathbf{u}} \right\rangle
= \exp\!\left[-(\operatorname{Re} k)^2\langle u_x^2\rangle (1 - \mu)\right].
$$ (eq-app-c-dw-mu)

Following Pendry [@Pendry1974] and Brouder [@Brouder1988], multiply the dimensionless scattering amplitude $f(\mu) = \sum_{\ell=0}^{\ell_{\max}}(2\ell + 1) t_\ell P_\ell(\mu)$ by equation {eq}`eq-app-c-dw-mu`:

$$
f_T(\mu) = f(\mu)\,\exp\!\left[-(\operatorname{Re} k)^2\langle u_x^2\rangle (1 - \mu)\right].
$$ (eq-app-c-fT)

Notice the crucial physics: for forward scattering ($\theta = 0$, $\mu = 1$), $1 - \mu = 0$ and the damping factor equals $1$! Forward-focusing peaks therefore survive at elevated temperature, whereas backscattering ($\theta = 180^\circ$, $\mu = -1$) suffers the maximum attenuation $e^{-2(\operatorname{Re} k)^2\langle u_x^2\rangle}$.

Project $f_T(\mu)$ back onto the partial-wave basis using Legendre orthogonality $\int_{-1}^{1} P_\ell(\mu) P_{\ell'}(\mu)\,d\mu = \frac{2}{2\ell + 1}\delta_{\ell\ell'}$:

$$
t_\ell(T)
= \frac{1}{2}\int_{-1}^{1} f(\mu)\,\exp\!\left[-(\operatorname{Re} k)^2\langle u_x^2\rangle (1 - \mu)\right] P_\ell(\mu)\,d\mu.
$$ (eq-app-c-tl-temp)

`damp_t_matrix()` (`thermal.py` lines 105–134) evaluates equation {eq}`eq-app-c-tl-temp` with $96$-point Gauss–Legendre quadrature, which is exact to machine precision for all relevant $\ell_{\max}$. Equivalently, expanding $e^{\alpha\mu} = \sum_L (2L + 1) i_L(\alpha) P_L(\mu)$ in modified spherical Bessel functions $i_L(\alpha)$ with $\alpha = (\operatorname{Re} k)^2\langle u_x^2\rangle$ gives the algebraic Brouder form:

$$
t_\ell(T) = e^{-\alpha}\sum_{\ell'=0}^{\ell_{\max}}\sum_{L=0}^{\infty} (2\ell' + 1)(2L + 1)\,i_L(\alpha)
\begin{pmatrix} \ell & \ell' & L \\ 0 & 0 & 0 \end{pmatrix}^2 t_{\ell'}.
$$ (eq-app-c-brouder)

Because thermal averaging drops coherent amplitude into phonon sidebands, the damped $t$-matrix becomes sub-unitary ($|1 + 2i t_\ell(T)| \le 1$) for $T > 0$, transferring spectral weight from large-angle scattering channels into forward scattering.

---

## Quantitative Reliability Factors ($R_a$, $R_\chi$, and Pendry's $R_P$)

Visual comparison of simulated and experimental PED/PhD curves cannot objectively determine atomic positions to $0.02\text{ \AA}$. Structure determination requires quantitative reliability factors ($R$-factors) implemented in `src/pykkr/observables/metrics.py` and `src/pykkr/observables/phd.py`.

### Optimal-Scale Minimization and $R_a$

Experimental intensities carry arbitrary detector gain units. Given simulated intensities $\mathbf{I}_s \in \mathbb{R}^N$ and experimental intensities $\mathbf{I}_e \in \mathbb{R}^N$, choose the optimal scale factor $c^*$ that minimizes the squared residual:

$$
J(c) = \sum_{n=1}^{N}\left(c\,I_s[n] - I_e[n]\right)^2.
$$ (eq-app-c-ra-obj)

Differentiate with respect to $c$ and set the result to zero:

$$
\frac{dJ}{dc} = 2\sum_{n=1}^{N} I_s[n]\left(c\,I_s[n] - I_e[n]\right) = 0
\implies
c^* = \frac{\mathbf{I}_s \cdot \mathbf{I}_e}{\mathbf{I}_s \cdot \mathbf{I}_s}.
$$ (eq-app-c-ra-cstar)

Substituting $c^*$ into the normalized $L_1$ deviation defines $R_a$ (`r_factor_ra()` in `metrics.py` lines 8–25):

$$
R_a = \frac{\sum_{n=1}^{N} |c^*\,I_s[n] - I_e[n]|}{\sum_{n=1}^{N} |I_e[n]|}.
$$ (eq-app-c-ra)

$R_a$ is strictly invariant under positive rescaling of $\mathbf{I}_s$, vanishes identically for $\mathbf{I}_s \propto \mathbf{I}_e$, and weights high- and low-intensity points linearly rather than quadratically.

### Normalized Modulation Reliability Factor $R_\chi$

In energy-scanned photoelectron diffraction (PhD) [@Woodruff2007; @Fadley2010], smooth variations from photon flux and atomic cross-sections are removed by defining the modulation function:

$$
\chi(E) = \frac{I(E) - I_0(E)}{I_0(E)},
$$ (eq-app-c-chi-def)

where $I_0(E)$ is a smooth background obtained by Gaussian convolution or low-order polynomial fitting (`compute_chi()` in `phd.py` lines 13–65). The Woodruff / Van Hove $R_\chi$ factor is:

$$
R_\chi = \frac{\sum_{n=1}^{N}\left(\chi_s[n] - \chi_e[n]\right)^2}{\sum_{n=1}^{N}\left(\chi_s[n]^2 + \chi_e[n]^2\right)}.
$$ (eq-app-c-rchi)

Expand $(a - b)^2 = a^2 + b^2 - 2ab$. Since $|2ab| \le a^2 + b^2$ for all real $a, b$, we have $0 \le (a - b)^2 \le 2(a^2 + b^2)$. Summing over $n$ proves the exact bounds:

- $R_\chi = 0$: identical modulation curves ($\chi_s = \chi_e$),
- $R_\chi = 1$: uncorrelated curves ($\chi_s \cdot \chi_e = 0$),
- $R_\chi = 2$: exact anti-correlation ($\chi_s = -\chi_e$).

### Logarithmic Derivative, $Y$-Function, and Pendry's $R_P$

Peak **positions** in energy depend directly on interatomic path differences $\Delta R$, while peak **heights** depend sensitively on poorly known damping parameters and surface roughness. Pendry [@Pendry1980] constructed $R_P$ to emphasize peak positions and widths while suppressing overall amplitude errors.

Start from the logarithmic derivative of the intensity:

$$
L(E) = \frac{I'(E)}{I(E)}.
$$ (eq-app-c-log-deriv)

Any constant multiplicative scale factor cancels automatically: $(cI)'/(cI) = I'/I$. However, near a deep minimum where $I(E) \to 0$, $L(E)$ diverges as a pole. Pendry regularizes $L(E)$ using the imaginary part of the optical potential $V_i > 0$ (typically $4.0\text{ eV}$, corresponding to the minimum Lorentzian half-width of a diffraction peak):

$$
Y(E) = \frac{L(E)}{1 + V_i^2 L(E)^2}.
$$ (eq-app-c-pendry-y)

Apply the AM–GM inequality $1 + V_i^2 L^2 \ge 2 V_i |L|$ to prove that $Y(E)$ is globally bounded for every real $L \in (-\infty, +\infty)$:

$$
|Y(E)| \le \frac{1}{2 V_i},
$$ (eq-app-c-y-bound)

attaining its extrema $\pm 1/(2 V_i)$ at the inflection flanks $L = \pm 1/V_i$ of a Lorentzian peak $I(E) = \left[(E - E_0)^2 + V_i^2\right]^{-1}$. Pendry's reliability factor compares the $Y$-functions across the energy window:

$$
R_P = \frac{\int \left[Y_s(E) - Y_e(E)\right]^2 dE}{\int \left[Y_s(E)^2 + Y_e(E)^2\right] dE},
$$ (eq-app-c-rp)

evaluated by the trapezoid rule in `r_factor_pendry()` (`metrics.py` lines 55–87). By the same algebraic inequality as $R_\chi$, $0 \le R_P \le 2$, with $R_P = 0$ for an exact match and $R_P = 1$ for uncorrelated spectra. In practice, $R_P \lesssim 0.2$ indicates strong structural agreement, and Pendry's variance factor $\mathrm{RR} = \sqrt{8 V_i / \Delta E}$ quantifies the statistical uncertainty over an energy scan of width $\Delta E$ [@Pendry1980].

### Proof: Why $R_P$ Requires Strictly Positive Intensity $1 + \chi(E) > 0$

:::{caution} Never Pass Raw $\chi(E)$ into `r_factor_pendry`!
Because $\chi(E)$ oscillates around **zero**, feeding raw $\chi(E)$ directly to Pendry's logarithmic derivative creates spurious full-amplitude poles at every zero crossing and destroys slope sign information. `height_fit_sweep()` (`phd.py` line 118) therefore converts $\chi(E)$ to the strictly positive pseudo-intensity $I_{\mathrm{ps}}(E) = 1 + \chi(E) > 0$ before calling `r_factor_pendry`.
:::

**Proof.** Suppose $\chi(E)$ crosses zero transversely at $E = E_0$ with nonzero slope $\alpha = \chi'(E_0) \ne 0$:

$$
\chi(E) = \alpha(E - E_0) + O\!\left((E - E_0)^2\right).
$$ (eq-app-c-chi-cross)

Compute the logarithmic derivative directly on $\chi(E)$:

$$
L_\chi(E) = \frac{\chi'(E)}{\chi(E)} = \frac{\alpha + O(E - E_0)}{\alpha(E - E_0) + O((E - E_0)^2)} = \frac{1}{E - E_0} + O(1).
$$ (eq-app-c-L-pole)

The slope factor $\alpha$ **cancels completely**, leaving a simple pole $1/(E - E_0)$ whose sign depends only on $\operatorname{sgn}(E - E_0)$, **not** on whether $\chi$ is rising ($\alpha > 0$) or falling ($\alpha < 0$). Substituting equation {eq}`eq-app-c-L-pole` into Pendry's $Y$-function yields:

$$
Y_\chi(E)
= \frac{L_\chi(E)}{1 + V_i^2 L_\chi(E)^2}
= \frac{(E - E_0)^{-1}}{1 + V_i^2 (E - E_0)^{-2}} + O\!\left((E - E_0)^2\right)
= \frac{E - E_0}{(E - E_0)^2 + V_i^2} + O\!\left((E - E_0)^2\right).
$$ (eq-app-c-Y-artifact)

Equation {eq}`eq-app-c-Y-artifact` reveals three severe artifacts:

1. **Identical fake features on opposite slopes:** a rising zero crossing and a falling zero crossing generate the exact same antisymmetric curve $\frac{E - E_0}{(E - E_0)^2 + V_i^2}$ with $Y_\chi'(E_0) = +1/V_i^2 > 0$.
2. **Maximum-amplitude distortion:** at $E = E_0 \pm V_i$, this spurious feature hits the global ceiling $\pm \frac{1}{2 V_i}$ even when the physical diffraction modulation is tiny.
3. **Discrete sign instability:** on a finite energy grid, if a sample point $E_n$ lands close to $E_0$, the numerical quotient $\Delta\chi / \chi_n$ snaps arbitrarily between $+L_{\max}$ and $-L_{\max}$ depending on machine rounding or the zero-guard floor in `_pendry_y()`.

Now compare with the strictly positive pseudo-intensity $I_{\mathrm{ps}}(E) = 1 + \chi(E) = I(E)/I_0(E)$. Because both the measured intensity $I(E)$ and smooth background $I_0(E)$ are strictly positive, we have $1 + \chi(E) > 0$ ($\chi(E) > -1$) everywhere. Its logarithmic derivative is:

$$
L_{\mathrm{ps}}(E)
= \frac{\frac{d}{dE}[1 + \chi(E)]}{1 + \chi(E)}
= \frac{\chi'(E)}{1 + \chi(E)}
= \frac{I'(E)}{I(E)} - \frac{I_0'(E)}{I_0(E)}.
$$ (eq-app-c-L-ps)

This function is **smooth and pole-free** across the entire spectrum, preserves the exact sign of $\chi'(E)$, vanishes cleanly at every true peak and trough, and reproduces the true intensity logarithmic derivative $I'(E)/I(E)$ up to the slowly varying background term $I_0'(E)/I_0(E)$. $\blacksquare$

:::{note} Connection to `pykkr` Code
Verify every equation in this appendix directly in the package source:
- **Radial LDA, VWN5/PZ81, Anderson mixing, Richardson:** [`src/pykkr/atoms/lda.py`](../../src/pykkr/atoms/lda.py)
- **Hedin–Lundqvist self-energy, IMFP, Seah–Dench:** [`src/pykkr/potential/xc.py`](../../src/pykkr/potential/xc.py)
- **Mattheiss superposition, Norman/MT radii, $V_{\text{con}}$:** [`src/pykkr/potential/cluster.py`](../../src/pykkr/potential/cluster.py)
- **Coupled radial Dirac equation, cusp $\gamma$, spin-averaged $t_\ell$:** [`src/pykkr/atoms/dirac.py`](../../src/pykkr/atoms/dirac.py)
- **Debye–Waller MSD, correlated pairs, damped $t_\ell(T)$:** [`src/pykkr/observables/thermal.py`](../../src/pykkr/observables/thermal.py)
- **$R_a$, $R_\chi$, Pendry $R_P$, and $1 + \chi(E)$:** [`src/pykkr/observables/metrics.py`](../../src/pykkr/observables/metrics.py), [`src/pykkr/observables/phd.py`](../../src/pykkr/observables/phd.py)
:::
