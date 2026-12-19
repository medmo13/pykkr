---
numbering:
  enumerator: "A.%s"
  heading_1: false
---

(app-a-radial)=
# Appendix A: Detailed Derivations for Chapter 1 — Radial Solver, Phase Shifts, and Dipole Integrals

<div class="chapter-badges">
  <span class="badge-beginner">Appendix A · Derivations · Chapter 1</span>
</div>

This appendix fills in every algebraic step behind the Chapter 1 single-atom physics and numerical code. You can read each section on its own whenever you want to verify a sign, a factor of $2$, a series coefficient, or a truncation-error exponent in `src/pykkr/`.

:::{note} How to Read This Appendix
Every derivation matches the exact conventions and variable names in the repository:

- Units and constants: `src/pykkr/conventions.py`
- Radial ODE solvers: `src/pykkr/atoms/radial.py`
- Phase shifts, $t$-matrices, and dipole integrals: `src/pykkr/potential/phases.py`
- Analytic atomic potentials: `src/pykkr/potential/models.py`

We follow the standard textbook conventions of low-energy electron diffraction and photoelectron diffraction [@Pendry1974; @Sebilleau2018]. Each section ends with the exact formula that appears in Python.
:::

---

## Separation of the 3D Schrödinger Equation

A photoelectron leaves the core atom and moves through a spherically symmetric atomic potential $V(r)$ inside the muffin-tin sphere. Our first goal is to turn the 3D partial differential equation into a 1D ordinary differential equation (ODE) with no first-derivative term.

### Starting Point and Spherical Laplacian

In SI units, the stationary 3D Schrödinger equation for an electron of mass $m_e$ and energy $E$ reads

$$
\left[ -\frac{\hbar^2}{2 m_e} \nabla^2 + V(r) \right] \psi(r, \theta, \phi) = E \, \psi(r, \theta, \phi).
$$ (eq-app-a-tdse-si)

Here $r = |\mathbf{r}| \ge 0$ is the radial distance from the nucleus, $\theta \in [0, \pi]$ is the polar angle from the $+z$ axis, and $\phi \in [0, 2\pi)$ is the azimuthal angle.

In orthogonal curvilinear coordinates $(q_1, q_2, q_3)$ with scale factors $(h_1, h_2, h_3)$, the Laplacian takes the universal form

$$
\nabla^2 \psi = \frac{1}{h_1 h_2 h_3} \sum_{i=1}^{3} \frac{\partial}{\partial q_i} \left( \frac{h_1 h_2 h_3}{h_i^2} \frac{\partial \psi}{\partial q_i} \right).
$$ (eq-app-a-curvilinear-lap)

For spherical coordinates $(q_1, q_2, q_3) = (r, \theta, \phi)$, the Cartesian position vector is

$$
x = r \sin\theta \cos\phi, \qquad y = r \sin\theta \sin\phi, \qquad z = r \cos\theta.
$$ (eq-app-a-sph-coords)

Computing the lengths of the three coordinate tangent vectors $\partial \mathbf{r} / \partial q_i$ gives the scale factors:

$$
\begin{aligned}
h_r &= \left| \frac{\partial \mathbf{r}}{\partial r} \right| = \sqrt{\sin^2\theta \cos^2\phi + \sin^2\theta \sin^2\phi + \cos^2\theta} = 1, \\
h_\theta &= \left| \frac{\partial \mathbf{r}}{\partial \theta} \right| = r \sqrt{\cos^2\theta \cos^2\phi + \cos^2\theta \sin^2\phi + \sin^2\theta} = r, \\
h_\phi &= \left| \frac{\partial \mathbf{r}}{\partial \phi} \right| = r \sin\theta \sqrt{\sin^2\phi + \cos^2\phi} = r \sin\theta.
\end{aligned}
$$ (eq-app-a-scale-factors)

Their product is the Jacobian factor $h_r h_\theta h_\phi = r^2 \sin\theta$. Substituting these three scale factors into {eq}`eq-app-a-curvilinear-lap` term by term produces

$$
\begin{aligned}
\nabla^2 \psi &= \frac{1}{r^2 \sin\theta} \left[
\frac{\partial}{\partial r} \left( r^2 \sin\theta \frac{\partial \psi}{\partial r} \right)
+ \frac{\partial}{\partial \theta} \left( \sin\theta \frac{\partial \psi}{\partial \theta} \right)
+ \frac{\partial}{\partial \phi} \left( \frac{1}{\sin\theta} \frac{\partial \psi}{\partial \phi} \right)
\right] \\
&= \frac{1}{r^2} \frac{\partial}{\partial r} \left( r^2 \frac{\partial \psi}{\partial r} \right)
+ \frac{1}{r^2} \left[ \frac{1}{\sin\theta} \frac{\partial}{\partial \theta} \left( \sin\theta \frac{\partial \psi}{\partial \theta} \right)
+ \frac{1}{\sin^2\theta} \frac{\partial^2 \psi}{\partial \phi^2} \right].
\end{aligned}
$$ (eq-app-a-sph-lap)

The bracketed angular operator equals $-\hat{L}^2 / \hbar^2$, where $\hat{L} = \mathbf{r} \times \hat{\mathbf{p}}$ is the orbital angular momentum operator. Thus,

$$
\nabla^2 \psi = \frac{1}{r^2} \frac{\partial}{\partial r} \left( r^2 \frac{\partial \psi}{\partial r} \right) - \frac{\hat{L}^2}{\hbar^2 r^2} \psi.
$$ (eq-app-a-lap-L2)

### Separating Radius and Angles

Because $V(r)$ depends only on $r$, the Hamiltonian commutes with both $\hat{L}^2$ and $\hat{L}_z$. We seek separable solutions of the form

$$
\psi(r, \theta, \phi) = R_\ell(r) \, Y_{\ell m}(\theta, \phi),
$$ (eq-app-a-sep-ansatz)

where $Y_{\ell m}(\theta, \phi)$ are the complex spherical harmonics (with Condon–Shortley phase convention [@Edmonds1957]) obeying the eigenvalue equations

$$
\hat{L}^2 Y_{\ell m}(\theta, \phi) = \hbar^2 \ell(\ell + 1) Y_{\ell m}(\theta, \phi), \qquad
\hat{L}_z Y_{\ell m}(\theta, \phi) = \hbar m Y_{\ell m}(\theta, \phi),
$$ (eq-app-a-ylm-eig)

for integer quantum numbers $\ell = 0, 1, 2, \dots$ and $m = -\ell, -\ell + 1, \dots, +\ell$.

Substitute {eq}`eq-app-a-lap-L2`, {eq}`eq-app-a-sep-ansatz`, and {eq}`eq-app-a-ylm-eig` into {eq}`eq-app-a-tdse-si`:

$$
\left[ -\frac{\hbar^2}{2 m_e} \frac{1}{r^2} \frac{d}{dr} \left( r^2 \frac{d R_\ell}{dr} \right)
+ \frac{\hbar^2 \ell(\ell + 1)}{2 m_e r^2} R_\ell(r)
+ V(r) R_\ell(r) \right] Y_{\ell m}(\theta, \phi)
= E \, R_\ell(r) Y_{\ell m}(\theta, \phi).
$$ (eq-app-a-radial-sep-step)

The angular factor $Y_{\ell m}(\theta, \phi)$ is identical on both sides and cancels (since it is not identically zero). We obtain the radial equation for $R_\ell(r)$:

$$
-\frac{\hbar^2}{2 m_e} \left( \frac{d^2 R_\ell}{dr^2} + \frac{2}{r} \frac{d R_\ell}{dr} \right)
+ \left[ \frac{\hbar^2 \ell(\ell + 1)}{2 m_e r^2} + V(r) - E \right] R_\ell(r) = 0.
$$ (eq-app-a-R-ode)

### Introducing the Reduced Radial Wavefunction $u_\ell(r) = r R_\ell(r)$

Notice that {eq}`eq-app-a-R-ode` contains a first-derivative term $(2/r) R'_\ell$. We remove it by defining the reduced radial wavefunction

$$
u_\ell(r) = r R_\ell(r) \qquad \Longleftrightarrow \qquad R_\ell(r) = \frac{u_\ell(r)}{r}.
$$ (eq-app-a-u-def)

Differentiate $R_\ell(r) = u_\ell(r) / r$ twice using the product and quotient rules:

$$
\begin{aligned}
\frac{d R_\ell}{dr} &= \frac{u'_\ell}{r} - \frac{u_\ell}{r^2}, \\
\frac{d^2 R_\ell}{dr^2} &= \left( \frac{u''_\ell}{r} - \frac{u'_\ell}{r^2} \right) - \left( \frac{u'_\ell}{r^2} - \frac{2 u_\ell}{r^3} \right)
= \frac{u''_\ell}{r} - \frac{2 u'_\ell}{r^2} + \frac{2 u_\ell}{r^3}.
\end{aligned}
$$ (eq-app-a-R-derivs)

Now form the radial Laplacian combination:

$$
\frac{d^2 R_\ell}{dr^2} + \frac{2}{r} \frac{d R_\ell}{dr}
= \left( \frac{u''_\ell}{r} - \frac{2 u'_\ell}{r^2} + \frac{2 u_\ell}{r^3} \right)
+ \left( \frac{2 u'_\ell}{r^2} - \frac{2 u_\ell}{r^3} \right)
= \frac{u''_\ell(r)}{r}.
$$ (eq-app-a-first-deriv-cancel)

Both the $u'_\ell / r^2$ and $u_\ell / r^3$ terms cancel identically. Multiplying {eq}`eq-app-a-R-ode` by $-2 m_e r / \hbar^2$ gives the clean 1D Schrödinger equation:

$$
u''_\ell(r) = \left[ \frac{\ell(\ell + 1)}{r^2} + \frac{2 m_e}{\hbar^2} \bigl( V(r) - E \bigr) \right] u_\ell(r).
$$ (eq-app-a-u-ode-si)

:::{tip} Why Removing $u'_\ell$ Matters
Because {eq}`eq-app-a-u-ode-si` has the canonical form $u''(r) = f(r) u(r)$ with **no first derivative**, we can integrate it with Numerov's method [@Numerov1924], achieving fourth-order global accuracy $O(h^4)$ with only one function evaluation per grid step.
:::

Finally, physical regularity at the origin requires $R_\ell(r)$ to remain finite (or at worst square-integrable, $\int_0^\epsilon |u_\ell(r)|^2 \, dr < \infty$, with finite kinetic energy). Substituting $u_\ell(r) \sim r^s$ as $r \to 0$ into the dominant centrifugal balance $u''_\ell \approx \ell(\ell+1) r^{-2} u_\ell$ gives the indicial equation

$$
s(s - 1) = \ell(\ell + 1) \quad \Longrightarrow \quad s^2 - s - \ell(\ell + 1) = 0 \quad \Longrightarrow \quad (s - \ell - 1)(s + \ell) = 0.
$$ (eq-app-a-indicial)

The two roots are $s = \ell + 1$ (regular) and $s = -\ell$ (irregular). For every $\ell \ge 0$, the irregular root violates regularity (even for $\ell = 0$, $u_0(0) \neq 0$ produces a $\delta^{(3)}(\mathbf{r})$ spike in $\nabla^2(1/r) = -4\pi\delta^{(3)}(\mathbf{r})$). Therefore we select $s = \ell + 1$, which enforces

$$
u_\ell(0) = 0 \qquad \text{and} \qquad u_\ell(r) \propto r^{\ell + 1} \quad \text{as } r \to 0.
$$ (eq-app-a-u-bc)

In addition, the radial probability density is $P(r) \, dr = |R_\ell(r)|^2 r^2 \, dr = |u_\ell(r)|^2 \, dr$.

---

## Rydberg Atomic Units

SI constants like $\hbar$, $m_e$, $e$, and $\varepsilon_0$ clutter scattering formulas without adding physical insight. Throughout `pykkr`, we work in **Rydberg atomic units**, defined by three exact unit choices:

$$
\hbar = 1, \qquad 2 m_e = 1 \quad \left(\text{so } m_e = \frac{1}{2}\right), \qquad \frac{e^2}{4\pi\varepsilon_0} = 2.
$$ (eq-app-a-ry-def)

:::{important} Frozen Unit Convention in `pykkr`
Rydberg atomic units are **not** the same as Hartree atomic units (where $m_e = 1$ and $e^2/(4\pi\varepsilon_0) = 1$). Every factor of $2$ in a Coulomb potential or speed of light comes directly from $2 m_e = 1$ and $e^2/(4\pi\varepsilon_0) = 2$.
:::

### Deriving the Unit of Length (Bohr Radius $a_0$)

To convert from SI length $r_{\text{SI}}$ to dimensionless length $r = r_{\text{SI}} / a_0$, demand that the ratio of kinetic energy to Coulomb energy stays unchanged:

$$
\frac{\hbar^2}{2 m_e a_0^2} = \frac{e^2}{4\pi\varepsilon_0} \cdot \frac{1}{2 a_0}.
$$ (eq-app-a-a0-balance)

Multiply both sides by $2 a_0^2$ and solve for $a_0$:

$$
a_0 = \frac{4\pi\varepsilon_0 \hbar^2}{m_e e^2}.
$$ (eq-app-a-bohr-si)

Substituting the CODATA 2018 values ($\hbar = 1.054571817 \times 10^{-34}\,\text{J}\cdot\text{s}$, $m_e = 9.1093837015 \times 10^{-31}\,\text{kg}$, $e = 1.602176634 \times 10^{-19}\,\text{C}$, $\varepsilon_0 = 8.8541878128 \times 10^{-12}\,\text{F}\cdot\text{m}^{-1}$) gives

$$
a_0 = 0.529177210903\,\text{\AA}.
$$ (eq-app-a-bohr-ang)

This is the exact constant `BOHR_TO_ANG = 0.529177210903` (and `ANG_TO_BOHR = 1.0 / BOHR_TO_ANG`) defined in `src/pykkr/conventions.py`.

### Deriving the Unit of Energy (Rydberg, $\text{Ry}$)

In Rydberg units, the kinetic operator is $-\frac{\hbar^2}{2m_e}\nabla^2 = -\nabla^2$. Therefore the unit of energy must be

$$
1\,\text{Ry} = \frac{\hbar^2}{2 m_e a_0^2}.
$$ (eq-app-a-ry-from-a0)

Substituting {eq}`eq-app-a-bohr-si` into {eq}`eq-app-a-ry-from-a0` yields

$$
1\,\text{Ry} = \frac{\hbar^2}{2 m_e} \left( \frac{m_e e^2}{4\pi\varepsilon_0 \hbar^2} \right)^2
= \frac{m_e e^4}{2 (4\pi\varepsilon_0)^2 \hbar^2}
= \frac{1}{2} \left( \frac{e^2}{4\pi\varepsilon_0 a_0} \right).
$$ (eq-app-a-ry-si)

Dividing by the exact SI value of the elementary charge $e = 1.602176634 \times 10^{-19}\,\text{J}/\text{eV}$ converts $1\,\text{Ry}$ to electron-volts (CODATA 2018 recommended value, incorporating higher-precision $\alpha$ and $R_\infty$ determinations):

$$
1\,\text{Ry} = 13.605693122994\,\text{eV}.
$$ (eq-app-a-ry-ev)

This matches `RY_TO_EV = 13.605693122994` (and `EV_TO_RY = 1.0 / RY_TO_EV`) in `src/pykkr/conventions.py`.

### Checking Every Operator and Dispersion Relation

Let us verify how the fundamental equations look once we measure lengths in $a_0$ and energies in $\text{Ry}$:

1. **Coulomb potential of nuclear charge $Z$:**

   $$
   V_{\text{Coul}}(r) = \frac{1}{1\,\text{Ry}} \left( -\frac{Z e^2}{4\pi\varepsilon_0 \, (r a_0)} \right)
   = -\frac{Z}{r} \left( \frac{e^2 / (4\pi\varepsilon_0 a_0)}{\frac{1}{2} e^2 / (4\pi\varepsilon_0 a_0)} \right)
   = -\frac{2 Z}{r}.
   $$ (eq-app-a-coulomb-ry)

   In `src/pykkr/potential/models.py`, this is why `screened_coulomb_potential` returns `r * V(r) = -2.0 * z_eff * exp(-alpha * r)`.

2. **Radial Schrödinger ODE:**
   Setting $2 m_e / \hbar^2 = 1$ in {eq}`eq-app-a-u-ode-si` yields

   $$
   u''_\ell(r) = \left[ \frac{\ell(\ell + 1)}{r^2} + V(r) - E \right] u_\ell(r) \equiv f(r) \, u_\ell(r).
   $$ (eq-app-a-u-ode-ry)

   This matches line 45 of `src/pykkr/atoms/radial.py` verbatim.

3. **Free-electron dispersion relation inside the interstitial potential $V_{\text{con}}$:**
   In the constant region between muffin-tin spheres, $V(\mathbf{r}) = V_{\text{con}}$. A plane wave $e^{i\mathbf{k}\cdot\mathbf{r}}$ satisfies $(-\nabla^2 + V_{\text{con}}) e^{i\mathbf{k}\cdot\mathbf{r}} = E e^{i\mathbf{k}\cdot\mathbf{r}}$, so

   $$
   k^2 = E - V_{\text{con}} \quad \Longrightarrow \quad k = \sqrt{E - V_{\text{con}}} \quad (\text{in } \text{bohr}^{-1}).
   $$ (eq-app-a-k-ry)

   When $E$ and $V_{\text{con}}$ are given in eV, `ev_to_k` computes `k = sqrt((E_eV - V_con_eV) * EV_TO_RY + 0j)`. The `+ 0j` ensures that if $V_{\text{con}}$ is complex (an absorptive optical potential) or if $E < V_{\text{con}}$, Python returns the principal complex square root with $\operatorname{Im} k \ge 0$ (exponentially damped waves).

| Quantity | SI expression | Hartree units | Rydberg units (`pykkr`) |
| --- | --- | --- | --- |
| Reduced Planck constant | $\hbar$ | $1$ | $1$ |
| Electron mass | $m_e$ | $1$ | $1/2$ ($2 m_e = 1$) |
| Coulomb constant | $e^2 / (4\pi\varepsilon_0)$ | $1$ | $2$ |
| Length unit | $1\,\text{m}$ | $1\,\text{bohr} = 0.529177\,\text{\AA}$ | $1\,\text{bohr} = 0.529177\,\text{\AA}$ |
| Energy unit | $1\,\text{J}$ | $1\,\text{Ha} = 27.211386\,\text{eV}$ | $1\,\text{Ry} = 13.605693\,\text{eV}$ |
| Kinetic operator $\hat{T}$ | $-\frac{\hbar^2}{2 m_e}\nabla^2$ | $-\frac{1}{2}\nabla^2$ | $-\nabla^2$ |
| Coulomb potential | $-\frac{Z e^2}{4\pi\varepsilon_0 r}$ | $-\frac{Z}{r}$ | $-\frac{2Z}{r}$ |
| Dispersion ($V = V_{\text{con}}$) | $\frac{\hbar^2 k^2}{2m_e} = E - V_{\text{con}}$ | $\frac{k^2}{2} = E - V_{\text{con}}$ | $k^2 = E - V_{\text{con}}$ |
| Speed of light $c$ | $c$ | $1/\alpha \approx 137.036$ | $2/\alpha \approx 274.072$ |

:::{tip} Quick Numerical Sanity Check ($E = 100\,\text{eV}$)
At vacuum kinetic energy $E = 100\,\text{eV}$:
- Outside the solid ($V_{\text{con}} = 0$): $E_{\text{Ry}} = 100 / 13.605693 = 7.349864\,\text{Ry}$, so $k = \sqrt{7.349864} = 2.711063\,\text{bohr}^{-1} = 5.123167\,\text{\AA}^{-1}$, and the de Broglie wavelength is $\lambda = 2\pi / k = 1.226426\,\text{\AA}$.
- Inside a crystal with inner potential $V_{\text{con}} = -14\,\text{eV}$: $E - V_{\text{con}} = 114\,\text{eV} = 8.378845\,\text{Ry}$, so $k = 2.894624\,\text{bohr}^{-1} = 5.470046\,\text{\AA}^{-1}$, and $\lambda = 1.148653\,\text{\AA}$. That $\sim 1\,\text{\AA}$ wavelength matches interatomic spacings, which is why photoelectron diffraction is so sensitive to local crystal structure.
:::

---

## Taylor Proof of Numerov's $O(h^4)$ Formula

Consider any linear second-order ODE lacking a first derivative:

$$
u''(r) = f(r) \, u(r).
$$ (eq-app-a-numerov-ode)

Discretize the interval $[0, r_{\mathrm{MT}}]$ into $N$ uniform steps of width $h = r_{\mathrm{MT}} / N$, with grid points $r_j = j h$ ($j = 0, 1, \dots, N$). Write $u_j \equiv u(r_j)$ and $f_j \equiv f(r_j)$.

### Forward and Backward Taylor Expansions Through $O(h^6)$

Assume $u(r)$ is sufficiently smooth around $r_j$ and expand $u_{j+1} = u(r_j + h)$ and $u_{j-1} = u(r_j - h)$ through sixth order (with $O(h^7)$ remainders):

$$
\begin{aligned}
u_{j+1} &= u_j + h u'_j + \frac{h^2}{2!} u''_j + \frac{h^3}{3!} u'''_j + \frac{h^4}{4!} u^{(4)}_j + \frac{h^5}{5!} u^{(5)}_j + \frac{h^6}{6!} u^{(6)}_j + O(h^7), \\
u_{j-1} &= u_j - h u'_j + \frac{h^2}{2!} u''_j - \frac{h^3}{3!} u'''_j + \frac{h^4}{4!} u^{(4)}_j - \frac{h^5}{5!} u^{(5)}_j + \frac{h^6}{6!} u^{(6)}_j + O(h^7).
\end{aligned}
$$ (eq-app-a-taylor-u)

Add these two equations. Every odd-order derivative ($u'_j$, $u'''_j$, $u^{(5)}_j$, and $u^{(7)}_j$) cancels exactly by symmetry:

$$
u_{j+1} + u_{j-1} = 2 u_j + h^2 u''_j + \frac{h^4}{12} u^{(4)}_j + \frac{h^6}{360} u^{(6)}_j + O(h^8).
$$ (eq-app-a-central-diff-u)

Subtract $2 u_j$ to form the standard central second difference:

$$
u_{j+1} - 2 u_j + u_{j-1} = h^2 u''_j + \frac{h^4}{12} u^{(4)}_j + \frac{h^6}{360} u^{(6)}_j + O(h^8).
$$ (eq-app-a-d2-u)

If we dropped the $u^{(4)}_j$ term here, we would get the basic Verlet / central-difference scheme with local error $O(h^4)$ and global error $O(h^2)$. Numerov's trick is to eliminate $u^{(4)}_j$ **without** computing extra derivatives of $f(r)$.

### Eliminating $u^{(4)}_j$ Using the ODE Itself

Let $w(r) \equiv u''(r) = f(r) u(r)$. Because $w''(r) = u^{(4)}(r)$ and $w^{(4)}(r) = u^{(6)}(r)$, applying the exact same central second-difference identity {eq}`eq-app-a-d2-u` to the function $w(r)$ gives

$$
w_{j+1} - 2 w_j + w_{j-1} = h^2 w''_j + \frac{h^4}{12} w^{(4)}_j + O(h^6)
= h^2 u^{(4)}_j + \frac{h^4}{12} u^{(6)}_j + O(h^6).
$$ (eq-app-a-d2-w)

Multiply {eq}`eq-app-a-d2-w` by $\frac{h^2}{12}$ and solve for $\frac{h^4}{12} u^{(4)}_j$:

$$
\frac{h^4}{12} u^{(4)}_j = \frac{h^2}{12} \bigl( w_{j+1} - 2 w_j + w_{j-1} \bigr) - \frac{h^6}{144} u^{(6)}_j + O(h^8).
$$ (eq-app-a-u4-elim)

Substitute {eq}`eq-app-a-u4-elim` into {eq}`eq-app-a-d2-u`:

$$
u_{j+1} - 2 u_j + u_{j-1} = h^2 w_j + \frac{h^2}{12} \bigl( w_{j+1} - 2 w_j + w_{j-1} \bigr)
+ \left( \frac{1}{360} - \frac{1}{144} \right) h^6 u^{(6)}_j + O(h^8).
$$ (eq-app-a-numerov-sub)

Compute the exact fraction in front of $h^6 u^{(6)}_j$ over the least common denominator $720$:

$$
\frac{1}{360} - \frac{1}{144} = \frac{2}{720} - \frac{5}{720} = -\frac{3}{720} = -\frac{1}{240}.
$$ (eq-app-a-numerov-err-frac)

Now collect all terms with $w_{j+1}$, $w_j$, and $w_{j-1}$ on the right-hand side:

$$
h^2 w_j + \frac{h^2}{12} (w_{j+1} - 2 w_j + w_{j-1})
= \frac{h^2}{12} w_{j+1} + \frac{10 h^2}{12} w_j + \frac{h^2}{12} w_{j-1}.
$$ (eq-app-a-collect-w)

Replace $w_k = f_k u_k$ and move every term involving $u_{j+1}$, $u_j$, and $u_{j-1}$ to its own side:

$$
\left( 1 - \frac{h^2}{12} f_{j+1} \right) u_{j+1}
= 2 \left( 1 + \frac{5 h^2}{12} f_j \right) u_j
- \left( 1 - \frac{h^2}{12} f_{j-1} \right) u_{j-1}
- \frac{h^6}{240} u^{(6)}_j + O(h^8).
$$ (eq-app-a-numerov-final)

Dropping the local truncation error $\tau_j = -\frac{h^6}{240} u^{(6)}_j + O(h^8)$ gives the explicit three-term recurrence implemented in `src/pykkr/atoms/radial.py` (lines 57–62):

$$
u_{j+1} = \frac{2 \left( 1 + \frac{5 h^2}{12} f_j \right) u_j - \left( 1 - \frac{h^2}{12} f_{j-1} \right) u_{j-1}}{1 - \frac{h^2}{12} f_{j+1}}.
$$ (eq-app-a-numerov-step)

Compare the three coefficients directly with Python:
- `c_prev = 1.0 - h2_12 * f[j - 1]`
- `c_curr = 2.0 * (1.0 + 5.0 * h2_12 * f[j])`
- `c_next = 1.0 - h2_12 * f[j + 1]`
- `u[j + 1] = (c_curr * u[j] - c_prev * u[j - 1]) / c_next`

### Why Local $O(h^6)$ Gives Global $O(h^4)$

It is easy to confuse the local truncation error $\tau_j = O(h^6)$ with the global error $e_j = u_j^{\text{num}} - u(r_j)$. In a **second-order** recurrence, the local error adds an acceleration kick $\tau_j \approx h^2 \delta u''$ at every step.

To see the exact power of $h$, look at the constant-coefficient prototype $u_{j+1} - 2 u_j + u_{j-1} = \tau_j$ with $e_0 = e_1 = 0$. Summing once gives the slope error

$$
e_{k+1} - e_k = \sum_{j=1}^{k} \tau_j = O(k \, h^6).
$$ (eq-app-a-err-sum1)

Summing a second time up to step $N = r_{\mathrm{MT}} / h$ yields the position error

$$
e_N = \sum_{k=1}^{N-1} (e_{k+1} - e_k) = O(N^2 h^6) = O\!\left( \frac{r_{\mathrm{MT}}^2}{h^2} \cdot h^6 \right) = O(h^4).
$$ (eq-app-a-err-sum2)

Thus halving the step size $h$ reduces the global error by a factor of $2^4 = 16$ (until floating-point roundoff or the accuracy of the starting values takes over).

:::{note} Why `pykkr` Rescales When $|u_{j+1}| > 10^{100}$
For high angular momentum $\ell$ at small $r$, the centrifugal barrier $\ell(\ell+1)/r^2$ is huge, so $u_\ell(r)$ grows exponentially across the classically forbidden region before oscillating. Multiplying the entire array `u[:j+2]` by $10^{-100}$ prevents IEEE-754 overflow (`1.8e308`). Because {eq}`eq-app-a-u-ode-ry` is linear and homogeneous, and because the phase-shift matching formula depends only on the logarithmic derivative $u'/u$, this constant rescaling leaves $\delta_\ell$ completely unchanged.
:::

---

## Frobenius Series Start at $r = 0$ and One-Sided Boundary Derivative

To launch the three-term recurrence {eq}`eq-app-a-numerov-step` at $j = 2$, we need $u_1 = u(h)$ and $u_2 = u(2h)$ (note that $u_0 = 0$ is known, and for $j = 1$ we would have to evaluate $f_0 = f(0)$, which diverges). Starting from a Frobenius power series completely avoids $r = 0$.

### Deriving the Coefficients $a_1$ and $a_2$

Near the nucleus ($r \to 0$), a physical atomic potential consists of the bare nuclear Coulomb attraction plus a finite screening/constant shift:

$$
V(r) = -\frac{2 Z}{r} + v_0 + v_1 r + O(r^2),
$$ (eq-app-a-V-near0)

where $Z$ is the nuclear charge and $v_0$ is the finite intercept:

$$
v_0 = \lim_{r \to 0} \left( V(r) + \frac{2 Z}{r} \right) = \lim_{r \to 0} \frac{r V(r) + 2 Z}{r}.
$$ (eq-app-a-v0-limit)

In `src/pykkr/atoms/radial.py` (line 49), the code approximates this limit at the first nonzero grid point $r_1 = h$ using the callable `rv_func(r) = r * V(r)`:

```python
v0 = (rv_pos[0] + 2.0 * float(z_nuc)) / r_pos[0]
```

Now substitute the regular Frobenius ansatz with $a_0 = 1$ (since overall normalization cancels in $\delta_\ell$):

$$
u_\ell(r) = r^{\ell + 1} \left( 1 + a_1 r + a_2 r^2 + O(r^3) \right)
= r^{\ell + 1} + a_1 r^{\ell + 2} + a_2 r^{\ell + 3} + O(r^{\ell + 4}).
$$ (eq-app-a-frob-ansatz)

Differentiate twice term by term:

$$
\begin{aligned}
u'_\ell(r) &= (\ell + 1) r^\ell + (\ell + 2) a_1 r^{\ell + 1} + (\ell + 3) a_2 r^{\ell + 2} + O(r^{\ell + 3}), \\
u''_\ell(r) &= (\ell + 1)\ell \, r^{\ell - 1} + (\ell + 2)(\ell + 1) a_1 r^\ell + (\ell + 3)(\ell + 2) a_2 r^{\ell + 1} + O(r^{\ell + 2}).
\end{aligned}
$$ (eq-app-a-frob-derivs)

Now compute the right-hand side $\left[ \frac{\ell(\ell+1)}{r^2} - \frac{2Z}{r} + (v_0 - E) + O(r) \right] u_\ell(r)$ and group terms by powers of $r$:

$$
\begin{aligned}
\text{coeff. of } r^{\ell - 1}: &\quad \ell(\ell + 1) \cdot 1, \\
\text{coeff. of } r^{\ell}: &\quad \ell(\ell + 1) a_1 - 2 Z \cdot 1, \\
\text{coeff. of } r^{\ell + 1}: &\quad \ell(\ell + 1) a_2 - 2 Z a_1 + (v_0 - E) \cdot 1.
\end{aligned}
$$ (eq-app-a-frob-rhs)

Equate each power of $r$ between {eq}`eq-app-a-frob-derivs` and {eq}`eq-app-a-frob-rhs`:

1. **Order $r^{\ell - 1}$ (indicial check):**

   $$
   (\ell + 1)\ell = \ell(\ell + 1).
   $$ (eq-app-a-frob-ord0)

   Satisfied identically for every $a_0 = 1$.

2. **Order $r^{\ell}$ (solving for $a_1$):**

   $$
   \bigl[ (\ell + 2)(\ell + 1) - \ell(\ell + 1) \bigr] a_1 = -2 Z.
   $$ (eq-app-a-frob-ord1-step)

   Factor out $(\ell + 1)$ on the left:

   $$
   (\ell + 1)\bigl[ (\ell + 2) - \ell \bigr] a_1 = 2(\ell + 1) a_1 = -2 Z
   \quad \Longrightarrow \quad
   a_1 = -\frac{Z}{\ell + 1}.
   $$ (eq-app-a-a1)

   This is Kato's cusp condition: for an $s$-wave ($\ell = 0$), $R'_0(0) / R_0(0) = a_1 = -Z$. For example, the hydrogenic $1s$ wavefunction $R_{1s}(r) \propto e^{-Zr} = 1 - Zr + \cdots$ indeed has $a_1 = -Z$.

3. **Order $r^{\ell + 1}$ (solving for $a_2$):**

   $$
   \bigl[ (\ell + 3)(\ell + 2) - \ell(\ell + 1) \bigr] a_2 = -2 Z a_1 + v_0 - E.
   $$ (eq-app-a-frob-ord2-step)

   Expand the bracket carefully:

   $$
   (\ell + 3)(\ell + 2) - \ell(\ell + 1) = (\ell^2 + 5\ell + 6) - (\ell^2 + \ell) = 4\ell + 6.
   $$ (eq-app-a-a2-denom)

   Divide both sides by $4\ell + 6$:

   $$
   a_2 = \frac{-2 Z a_1 + v_0 - E}{4\ell + 6}.
   $$ (eq-app-a-a2)

Both {eq}`eq-app-a-a1` and {eq}`eq-app-a-a2` match lines 48–50 of `src/pykkr/atoms/radial.py` exactly!

:::{tip} Check Two Special Cases
- **Pure Coulomb ($v_0 = 0$, $Z = 1$, $E = -1\,\text{Ry}$, $\ell = 0$):**
  $a_1 = -1$ and $a_2 = (-2(-1) + 0 - (-1)) / 6 = 3/6 = 1/2$.
  That gives $u_0(r) = r(1 - r + \frac{1}{2} r^2 + \cdots) = r e^{-r}$, the exact hydrogen $1s$ ground state!
- **Attractive square well ($Z = 0$, $v_0 = -V_0$):**
  $a_1 = 0$ and $a_2 = -(E + V_0) / (4\ell + 6) = -\kappa^2 / (4\ell + 6)$, where $\kappa = \sqrt{E + V_0}$.
  Check the small-$x$ expansion of the spherical Bessel function: $j_\ell(\kappa r) \propto (\kappa r)^\ell \bigl[ 1 - \frac{(\kappa r)^2}{2(2\ell+3)} + \cdots \bigr]$. Since $2(2\ell+3) = 4\ell + 6$, it matches identically!
:::

For the adaptive reference solver `solve_radial_ivp` (lines 92–94 of `src/pykkr/atoms/radial.py`), the code starts at $r_0 = 10^{-5}\,\text{bohr}$ using the first two terms $u_0 = r_0^{\ell+1}(1 + a_1 r_0)$ and its exact derivative:

$$
u'_0 = (\ell + 1) r_0^\ell + (\ell + 2) a_1 r_0^{\ell + 1} = (\ell + 1) r_0^\ell \left( 1 + a_1 r_0 \frac{\ell + 2}{\ell + 1} \right).
$$ (eq-app-a-ivp-start)

### Deriving the 5-Point 4th-Order Backward Derivative Stencil

At the muffin-tin boundary $r_N = r_{\mathrm{MT}}$, matching requires both $u(r_{\mathrm{MT}})$ and $u'(r_{\mathrm{MT}})$. A standard centered difference $\frac{u_{N+1} - u_{N-1}}{2h}$ would step **outside** the muffin-tin radius (where the potential may jump discontinuously) and is only $O(h^2)$. Instead, we construct a one-sided backward stencil that stays strictly inside $[0, r_{\mathrm{MT}}]$ and preserves Numerov's $O(h^4)$ accuracy.

Write a linear combination of the last five grid values $u_{N-k} = u(r_N - kh)$ for $k = 0, 1, 2, 3, 4$:

$$
D_h u_N \equiv \frac{1}{h} \sum_{k=0}^{4} c_k \, u(r_N - k h).
$$ (eq-app-a-stencil-ansatz)

Expand each $u(r_N - kh)$ in a Taylor series around $r_N$ through order $h^5$:

$$
u(r_N - k h) = \sum_{m=0}^{5} \frac{(-k)^m}{m!} h^m u^{(m)}(r_N) + O(h^6).
$$ (eq-app-a-stencil-taylor)

Substitute into {eq}`eq-app-a-stencil-ansatz` and exchange the sums:

$$
D_h u_N = \sum_{m=0}^{5} \left[ \frac{1}{m!} \sum_{k=0}^{4} c_k (-k)^m \right] h^{m-1} u^{(m)}(r_N) + O(h^5).
$$ (eq-app-a-stencil-moments)

To reproduce $u'(r_N)$ exactly for all polynomials up to degree $4$ (leaving an $O(h^4)$ error proportional to $u^{(5)}(r_N)$), impose the five moment conditions:

$$
\begin{aligned}
m = 0: &\quad c_0 + c_1 + c_2 + c_3 + c_4 = 0, \\
m = 1: &\quad 0 - c_1 - 2 c_2 - 3 c_3 - 4 c_4 = 1, \\
m = 2: &\quad 0 + c_1 + 4 c_2 + 9 c_3 + 16 c_4 = 0, \\
m = 3: &\quad 0 - c_1 - 8 c_2 - 27 c_3 - 64 c_4 = 0, \\
m = 4: &\quad 0 + c_1 + 16 c_2 + 81 c_3 + 256 c_4 = 0.
\end{aligned}
$$ (eq-app-a-stencil-system)

#### Explicit Solution via Lagrange Interpolation

A clean, error-free way to solve {eq}`eq-app-a-stencil-system` is to differentiate the degree-4 Lagrange polynomial interpolating $u(r_N + t h)$ at the five nodes $t_k = -k$ ($k = 0, 1, 2, 3, 4$), evaluated at $t = 0$. The basis polynomials are

$$
L_k(t) = \prod_{\substack{j=0 \\ j \neq k}}^{4} \frac{t - t_j}{t_k - t_j} = \prod_{\substack{j=0 \\ j \neq k}}^{4} \frac{t + j}{j - k}.
$$ (eq-app-a-lagrange-basis)

Then $c_k = L'_k(0)$. For $k = 1, 2, 3, 4$, the product contains the factor $t$ (from $j = 0$). By the product rule, evaluating $L'_k(t)$ at $t = 0$ deletes that factor $t$ and sets $t = 0$ everywhere else:

$$
c_k = \frac{\prod_{j \neq 0, k} j}{\prod_{j \neq k} (j - k)} = \frac{4! / k}{(-1)^k \, k! \, (4 - k)!} \qquad (k = 1, 2, 3, 4).
$$ (eq-app-a-ck-formula)

Evaluate each $k$ explicitly:

$$
\begin{aligned}
c_1 &= \frac{24 / 1}{(-1)^1 \cdot 1! \cdot 3!} = \frac{24}{-6} = -4 = -\frac{48}{12}, \\
c_2 &= \frac{24 / 2}{(-1)^2 \cdot 2! \cdot 2!} = \frac{12}{+4} = +3 = +\frac{36}{12}, \\
c_3 &= \frac{24 / 3}{(-1)^3 \cdot 3! \cdot 1!} = \frac{8}{-6} = -\frac{4}{3} = -\frac{16}{12}, \\
c_4 &= \frac{24 / 4}{(-1)^4 \cdot 4! \cdot 0!} = \frac{6}{+24} = +\frac{1}{4} = +\frac{3}{12}.
\end{aligned}
$$ (eq-app-a-ck-values)

Finally, find $c_0$ from the $m = 0$ condition $c_0 = -(c_1 + c_2 + c_3 + c_4)$:

$$
c_0 = -\frac{-48 + 36 - 16 + 3}{12} = -\frac{-25}{12} = +\frac{25}{12}.
$$ (eq-app-a-c0-value)

#### Checking the Leading Truncation Error

Substitute the weights into the $m = 5$ moment term in {eq}`eq-app-a-stencil-moments`:

$$
\frac{1}{5!} \sum_{k=0}^{4} c_k (-k)^5
= \frac{1}{120 \cdot 12} \Bigl[ 0 + (-48)(-1) + 36(-32) + (-16)(-243) + 3(-1024) \Bigr].
$$ (eq-app-a-err-check-step)

Evaluate the integer bracket carefully:

$$
48 - 1152 + 3888 - 3072 = -288.
$$ (eq-app-a-err-check-num)

Divide by $120 \times 12 = 1440$:

$$
\frac{-288}{1440} = -\frac{1}{5}.
$$ (eq-app-a-err-check-frac)

Therefore $D_h u_N = u'(r_N) - \frac{h^4}{5} u^{(5)}(r_N) + O(h^5)$, or equivalently:

$$
u'(r_{\mathrm{MT}}) = \frac{25 u_N - 48 u_{N-1} + 36 u_{N-2} - 16 u_{N-3} + 3 u_{N-4}}{12 h}
+ \frac{h^4}{5} u^{(5)}(r_{\mathrm{MT}}) + O(h^5).
$$ (eq-app-a-stencil-final)

This matches lines 67–70 of `src/pykkr/atoms/radial.py` verbatim.

---

## Muffin-Tin Matching, Square-Well Exact Solution, Unitarity, and the Optical Theorem

Outside the muffin-tin sphere ($r > r_{\mathrm{MT}}$), the potential is flat ($V(r) = 0$ relative to the interstitial zero), so the photoelectron propagates as a free wave with wavenumber $k = \sqrt{E} > 0$.

### Free-Space Solutions and Sign Convention for $\delta_\ell$

For $r > r_{\mathrm{MT}}$, the radial equation {eq}`eq-app-a-R-ode` (in Rydberg units) becomes the spherical Bessel equation in the dimensionless variable $x = kr$:

$$
\frac{d^2 R_\ell}{dx^2} + \frac{2}{x} \frac{d R_\ell}{dx} + \left[ 1 - \frac{\ell(\ell + 1)}{x^2} \right] R_\ell = 0.
$$ (eq-app-a-sph-bessel-ode)

Its two linearly independent real solutions are the spherical Bessel function of the first kind $j_\ell(kr)$ (regular at $r = 0$) and the spherical Neumann function (spherical Bessel function of the second kind) $y_\ell(kr)$ (irregular at $r = 0$). Their large-$kr$ asymptotic forms are

$$
j_\ell(kr) \xrightarrow{kr \to \infty} \frac{1}{kr} \sin\!\left( kr - \frac{\ell \pi}{2} \right), \qquad
y_\ell(kr) \xrightarrow{kr \to \infty} -\frac{1}{kr} \cos\!\left( kr - \frac{\ell \pi}{2} \right).
$$ (eq-app-a-jy-asymp)

In `src/pykkr/potential/phases.py` (line 105), the exterior continuum radial wavefunction is written as

$$
R_{k\ell}(r) = \cos\delta_\ell \, j_\ell(kr) - \sin\delta_\ell \, y_\ell(kr) \qquad (r \ge r_{\mathrm{MT}}).
$$ (eq-app-a-R-exterior)

Using {eq}`eq-app-a-jy-asymp` and the angle-addition identity $\sin(\alpha + \delta) = \sin\alpha \cos\delta + \cos\alpha \sin\delta$, we check the asymptotic phase:

$$
R_{k\ell}(r) \xrightarrow{kr \to \infty} \frac{1}{kr} \left[ \cos\delta_\ell \sin\!\left( kr - \frac{\ell\pi}{2} \right) + \sin\delta_\ell \cos\!\left( kr - \frac{\ell\pi}{2} \right) \right]
= \frac{1}{kr} \sin\!\left( kr - \frac{\ell\pi}{2} + \delta_\ell \right).
$$ (eq-app-a-R-asymp)

Thus $\delta_\ell > 0$ shifts the wave crest **inward** (toward smaller $r$), exactly as expected when an attractive potential speeds up the electron locally and accumulates extra phase inside $r_{\mathrm{MT}}$.

### Node-Safe Muffin-Tin Matching Formula

The wavefunction and its first radial derivative must be continuous across $r = r_{\mathrm{MT}}$ (up to an arbitrary nonzero overall normalization constant $C$ on the interior solution $R_{\text{in}}(r) = u(r)/r$):

$$
C \, R_{\text{in}}(r_{\mathrm{MT}}) = \cos\delta_\ell \, j_\ell(k r_{\mathrm{MT}}) - \sin\delta_\ell \, y_\ell(k r_{\mathrm{MT}}),
$$ (eq-app-a-match-val)

$$
C \, R'_{\text{in}}(r_{\mathrm{MT}}) = \cos\delta_\ell \, j'_\ell(k r_{\mathrm{MT}}) - \sin\delta_\ell \, y'_\ell(k r_{\mathrm{MT}}).
$$ (eq-app-a-match-der)

Here primes denote derivatives with respect to $r$:

$$
j'_\ell(kr) \equiv \frac{d}{dr} j_\ell(kr) = k \left. \frac{d j_\ell(x)}{dx} \right|_{x = kr}, \qquad
y'_\ell(kr) \equiv \frac{d}{dr} y_\ell(kr) = k \left. \frac{d y_\ell(x)}{dx} \right|_{x = kr}.
$$ (eq-app-a-jpyp-chain)

This explains why `src/pykkr/potential/phases.py` multiplies SciPy's derivative argument `spherical_jn(l, x, True)` by `k_val`.

To eliminate the unknown amplitude $C$ **without** dividing by $R_{\text{in}}$ or $u$ (which vanish whenever a radial node sits at $r_{\mathrm{MT}}$), cross-multiply {eq}`eq-app-a-match-val` by $R'_{\text{in}}$ and {eq}`eq-app-a-match-der` by $R_{\text{in}}$, then subtract:

$$
R_{\text{in}} \bigl( \cos\delta_\ell \, j'_\ell - \sin\delta_\ell \, y'_\ell \bigr)
- R'_{\text{in}} \bigl( \cos\delta_\ell \, j_\ell - \sin\delta_\ell \, y_\ell \bigr) = 0,
$$ (eq-app-a-cross-mult)

where all functions are evaluated at $r = r_{\mathrm{MT}}$. Group the $\cos\delta_\ell$ and $\sin\delta_\ell$ terms:

$$
\cos\delta_\ell \bigl( R_{\text{in}} j'_\ell - R'_{\text{in}} j_\ell \bigr)
= \sin\delta_\ell \bigl( R_{\text{in}} y'_\ell - R'_{\text{in}} y_\ell \bigr).
$$ (eq-app-a-sin-cos-match)

Therefore:

$$
\tan\delta_\ell = \frac{R_{\text{in}}(r_{\mathrm{MT}}) j'_\ell(k r_{\mathrm{MT}}) - R'_{\text{in}}(r_{\mathrm{MT}}) j_\ell(k r_{\mathrm{MT}})}{R_{\text{in}}(r_{\mathrm{MT}}) y'_\ell(k r_{\mathrm{MT}}) - R'_{\text{in}}(r_{\mathrm{MT}}) y_\ell(k r_{\mathrm{MT}})}.
$$ (eq-app-a-tandelta-R)

Now rewrite {eq}`eq-app-a-tandelta-R` directly in terms of the Numerov output $u$ and $u'$. Using $R_{\text{in}} = u / r$ and $R'_{\text{in}} = u' / r - u / r^2$ from {eq}`eq-app-a-R-derivs`:

$$
R_{\text{in}} j'_\ell - R'_{\text{in}} j_\ell
= \frac{u}{r} j'_\ell - \left( \frac{u'}{r} - \frac{u}{r^2} \right) j_\ell
= \frac{1}{r} \left[ u \left( j'_\ell + \frac{j_\ell}{r} \right) - u' j_\ell \right].
$$ (eq-app-a-wronskian-u)

The exact same algebra holds for $y_\ell$ in the denominator, and the common factor $1 / r_{\mathrm{MT}}$ cancels! We obtain the node-safe formula implemented in `src/pykkr/potential/phases.py` (lines 56–60):

$$
\tan\delta_\ell = \frac{u(r_{\mathrm{MT}}) \bigl[ j'_\ell(k r_{\mathrm{MT}}) + j_\ell(k r_{\mathrm{MT}}) / r_{\mathrm{MT}} \bigr] - u'(r_{\mathrm{MT}}) j_\ell(k r_{\mathrm{MT}})}{u(r_{\mathrm{MT}}) \bigl[ y'_\ell(k r_{\mathrm{MT}}) + y_\ell(k r_{\mathrm{MT}}) / r_{\mathrm{MT}} \bigr] - u'(r_{\mathrm{MT}}) y_\ell(k r_{\mathrm{MT}})}.
$$ (eq-app-a-tandelta-u)

:::{note} Why `math.atan` Leaves $t_\ell$ Unchanged
`phase_shift` returns $\delta_\ell = \arctan(\text{num} / \text{den}) \in (-\pi/2, \pi/2]$ (with $\text{den} = 0$ handled explicitly as $\pm \pi/2$). The true unwrapped phase shift can differ by an integer multiple of $\pi$, say $\delta_\ell + n\pi$. However, the single-site $t$-matrix is completely invariant under shifts by $\pi$:

$$
\sin(\delta_\ell + n\pi) \, e^{i(\delta_\ell + n\pi)} = (-1)^n \sin\delta_\ell \cdot (-1)^n e^{i\delta_\ell} = \sin\delta_\ell \, e^{i\delta_\ell}.
$$

Hence `atan` gives the exact scattering amplitude and cross section without requiring branch tracking.
:::

When `solve_continuum_wave` rescales $R_{\text{in}}$ to match $R_{\text{free}} = \cos\delta_\ell j_\ell - \sin\delta_\ell y_\ell$ at $r_{\mathrm{MT}}$, it avoids dividing by $R_{\text{in}}$ alone by minimizing the squared mismatch of the pair $(R, R'/k)$:

$$
s = \frac{R_{\text{free}} R_{\text{in}} + (R'_{\text{free}}/k)(R'_{\text{in}}/k)}{R_{\text{in}}^2 + (R'_{\text{in}}/k)^2}.
$$ (eq-app-a-wave-scale)

Because a nontrivial solution of a second-order ODE cannot have $R_{\text{in}} = 0$ and $R'_{\text{in}} = 0$ simultaneously, the denominator in {eq}`eq-app-a-wave-scale` is strictly positive everywhere.

### Analytical Spherical Square-Well Solution

For an attractive spherical square well of depth $V_0 > 0$ and radius $r_{\mathrm{MT}}$,

$$
V(r) = \begin{cases} -V_0, & 0 \le r \le r_{\mathrm{MT}}, \\ 0, & r > r_{\mathrm{MT}}, \end{cases}
$$ (eq-app-a-sqwell-V)

the interior ODE has constant wavenumber $\kappa = \sqrt{E + V_0}$ (in Rydberg units). Its unique regular solution is the spherical Bessel function

$$
R_{\text{in}}(r) = j_\ell(\kappa r), \qquad R'_{\text{in}}(r) = \kappa \left. \frac{d j_\ell(x)}{dx} \right|_{x = \kappa r}.
$$ (eq-app-a-sqwell-in)

Substituting {eq}`eq-app-a-sqwell-in` straight into {eq}`eq-app-a-tandelta-R` gives the exact analytical phase shift implemented in `square_well_exact_phase_shift` (`src/pykkr/potential/phases.py`, lines 179–198):

$$
\tan\delta_\ell = \frac{j_\ell(\kappa r_{\mathrm{MT}}) j'_\ell(k r_{\mathrm{MT}}) - j'_\ell(\kappa r_{\mathrm{MT}}) j_\ell(k r_{\mathrm{MT}})}{j_\ell(\kappa r_{\mathrm{MT}}) y'_\ell(k r_{\mathrm{MT}}) - j'_\ell(\kappa r_{\mathrm{MT}}) y_\ell(k r_{\mathrm{MT}})}.
$$ (eq-app-a-sqwell-exact)

As a rewardingly simple check, evaluate {eq}`eq-app-a-sqwell-exact` for the $s$-wave ($\ell = 0$), where $j_0(x) = \frac{\sin x}{x}$ and $y_0(x) = -\frac{\cos x}{x}$. Equivalently, match the logarithmic derivative of $u_0(r) = r R_0(r)$, where $u_{\text{in}}(r) = \sin(\kappa r)$ and $u_{\text{out}}(r) = \sin(kr + \delta_0)$:

$$
\kappa \cot(\kappa r_{\mathrm{MT}}) = k \cot(k r_{\mathrm{MT}} + \delta_0)
\quad \Longrightarrow \quad
\tan(k r_{\mathrm{MT}} + \delta_0) = \frac{k}{\kappa} \tan(\kappa r_{\mathrm{MT}}),
$$ (eq-app-a-sqwell-l0-step)

and therefore

$$
\delta_0 = \arctan\!\left( \frac{k}{\kappa} \tan(\kappa r_{\mathrm{MT}}) \right) - k r_{\mathrm{MT}} \pmod{\pi}.
$$ (eq-app-a-sqwell-l0)

For $V_0 = 4.0\,\text{Ry}$, $r_{\mathrm{MT}} = 2.0\,\text{bohr}$, and $E = 2.5\,\text{Ry}$, both {eq}`eq-app-a-sqwell-exact` and {eq}`eq-app-a-sqwell-l0` give $\delta_0 = -1.0105755652\,\text{rad}$ (mod $\pi$), and Numerov with `n_grid = 2000` agrees to $7.58 \times 10^{-12}\,\text{rad}$.

### Partial-Wave $S$-Matrix, $t$-Matrix, and Unitarity

To connect $\delta_\ell$ to the scattered wave measured at a detector, introduce the spherical Hankel functions of the first and second kind:

$$
h_\ell^{(1)}(x) = j_\ell(x) + i y_\ell(x), \qquad h_\ell^{(2)}(x) = j_\ell(x) - i y_\ell(x).
$$ (eq-app-a-hankel-def)

Their large-$x$ asymptotics follow directly from {eq}`eq-app-a-jy-asymp`:

$$
h_\ell^{(1)}(x) \xrightarrow{x \to \infty} \frac{(-i)^{\ell + 1} e^{i x}}{x}, \qquad
h_\ell^{(2)}(x) \xrightarrow{x \to \infty} \frac{(+i)^{\ell + 1} e^{-i x}}{x}.
$$ (eq-app-a-hankel-asymp)

Thus $h_\ell^{(1)}(kr)$ represents a purely **outgoing** spherical wave and $h_\ell^{(2)}(kr)$ a purely **incoming** spherical wave. Rewrite our exterior radial wave {eq}`eq-app-a-R-exterior` in terms of $j_\ell$ and $h_\ell^{(1)}$ by substituting $y_\ell = -i(h_\ell^{(1)} - j_\ell)$:

$$
\begin{aligned}
R_{k\ell}(r) &= \cos\delta_\ell \, j_\ell(kr) + i \sin\delta_\ell \bigl[ h_\ell^{(1)}(kr) - j_\ell(kr) \bigr] \\
&= \bigl( \cos\delta_\ell - i \sin\delta_\ell \bigr) j_\ell(kr) + i \sin\delta_\ell \, h_\ell^{(1)}(kr) \\
&= e^{-i\delta_\ell} \Bigl[ j_\ell(kr) + i \sin\delta_\ell \, e^{i\delta_\ell} \, h_\ell^{(1)}(kr) \Bigr].
\end{aligned}
$$ (eq-app-a-R-to-tl)

Multiplying by the overall phase factor $e^{i\delta_\ell}$ leaves the physics unchanged and cleanly splits the radial wave into an unscattered part $j_\ell(kr)$ plus a scattered outgoing part:

$$
e^{i\delta_\ell} R_{k\ell}(r) = j_\ell(kr) + i t_\ell \, h_\ell^{(1)}(kr), \qquad
t_\ell \equiv \sin\delta_\ell \, e^{i\delta_\ell} = \frac{e^{2i\delta_\ell} - 1}{2i}.
$$ (eq-app-a-tl-def)

Check that last equality:

$$
\frac{e^{2i\delta_\ell} - 1}{2i} = e^{i\delta_\ell} \frac{e^{i\delta_\ell} - e^{-i\delta_\ell}}{2i} = e^{i\delta_\ell} \sin\delta_\ell = t_\ell.
$$ (eq-app-a-tl-check)

Equivalently, defining the partial-wave $S$-matrix element $S_\ell \equiv e^{2i\delta_\ell}$, we have

$$
S_\ell = 1 + 2 i t_\ell = e^{2i\delta_\ell}.
$$ (eq-app-a-Sl-def)

For any **real** (elastic, flux-conserving) potential, $\delta_\ell \in \mathbb{R}$, so probability-current conservation immediately gives the unitarity law checked by `assert_t_unitarity` in `src/pykkr/conventions.py` (lines 54–63):

$$
|1 + 2 i t_\ell| = |e^{2i\delta_\ell}| = 1.
$$ (eq-app-a-unitarity)

Expanding $|1 + 2 i t_\ell|^2 = 1$ in terms of $t_\ell = x_\ell + i y_\ell$ yields the geometric **unitarity circle** in the complex plane:

$$
(1 - 2 y_\ell)^2 + (2 x_\ell)^2 = 1
\quad \Longleftrightarrow \quad
x_\ell^2 + \left( y_\ell - \frac{1}{2} \right)^2 = \frac{1}{4},
$$ (eq-app-a-unitarity-circle)

a circle of radius $1/2$ centered at $(0, 1/2)$. Crucially, {eq}`eq-app-a-unitarity-circle` expands to $x_\ell^2 + y_\ell^2 = y_\ell$, which gives the optical-theorem identity for every real partial wave:

$$
\operatorname{Im} t_\ell = |t_\ell|^2 = \sin^2\delta_\ell.
$$ (eq-app-a-im-tl)

(For a complex, absorptive optical potential, $\operatorname{Im}\delta_\ell > 0$, so $|S_\ell| = e^{-2\operatorname{Im}\delta_\ell} < 1$: the $t_\ell$ point moves strictly **inside** the unitarity circle, representing flux lost to inelastic scattering.)

### Partial-Wave Expansion of $f(\theta)$ and Proof of the Optical Theorem

An incident plane wave along $+z$ expands in partial waves via the Rayleigh formula:

$$
e^{i k z} = e^{i k r \cos\theta} = \sum_{\ell = 0}^{\infty} (2\ell + 1) i^\ell j_\ell(kr) P_\ell(\cos\theta),
$$ (eq-app-a-rayleigh)

where $P_\ell(\cos\theta)$ are the Legendre polynomials. Replace each radial wave $j_\ell(kr)$ by the scattered radial wave {eq}`eq-app-a-R-to-tl` to construct the full axisymmetric scattering state:

$$
\psi_{\mathbf{k}}(\mathbf{r}) = \sum_{\ell = 0}^{\infty} (2\ell + 1) i^\ell \bigl[ j_\ell(kr) + i t_\ell \, h_\ell^{(1)}(kr) \bigr] P_\ell(\cos\theta)
= e^{i k z} + \sum_{\ell = 0}^{\infty} (2\ell + 1) i^{\ell + 1} t_\ell \, h_\ell^{(1)}(kr) P_\ell(\cos\theta).
$$ (eq-app-a-psi-scat)

Substitute the outgoing Hankel asymptotic {eq}`eq-app-a-hankel-asymp`, noting that $i^{\ell+1} (-i)^{\ell+1} = (i \cdot (-i))^{\ell+1} = 1^{\ell+1} = 1$:

$$
\psi_{\mathbf{k}}(\mathbf{r}) \xrightarrow{kr \to \infty} e^{i k z} + f(\theta) \frac{e^{i k r}}{r},
$$ (eq-app-a-psi-asymp)

where the atomic scattering amplitude $f(\theta)$ is

$$
f(\theta) = \frac{1}{k} \sum_{\ell = 0}^{\infty} (2\ell + 1) t_\ell \, P_\ell(\cos\theta).
$$ (eq-app-a-f-theta)

This matches `scattering_amplitude` in `src/pykkr/potential/phases.py` (lines 162–169) verbatim.

The differential elastic cross section is $\frac{d\sigma}{d\Omega} = |f(\theta)|^2$. Integrate over the full solid angle $d\Omega = \sin\theta \, d\theta \, d\phi = 2\pi \, dx$ (with $x = \cos\theta \in [-1, 1]$ after integrating over $\phi \in [0, 2\pi)$):

$$
\begin{aligned}
\sigma_{\text{tot}} &= \int |f(\theta)|^2 \, d\Omega
= \frac{2\pi}{k^2} \int_{-1}^{1} \left| \sum_{\ell=0}^{\infty} (2\ell + 1) t_\ell P_\ell(x) \right|^2 dx \\
&= \frac{2\pi}{k^2} \sum_{\ell=0}^{\infty} \sum_{\ell'=0}^{\infty} (2\ell + 1)(2\ell' + 1) t_\ell t_{\ell'}^* \int_{-1}^{1} P_\ell(x) P_{\ell'}(x) \, dx.
\end{aligned}
$$ (eq-app-a-sigma-expand)

Now apply the exact orthogonality relation of the Legendre polynomials:

$$
\int_{-1}^{1} P_\ell(x) P_{\ell'}(x) \, dx = \frac{2}{2\ell + 1} \delta_{\ell \ell'}.
$$ (eq-app-a-legendre-orth)

The Kronecker delta $\delta_{\ell \ell'}$ collapses the double sum to $\ell' = \ell$, and one factor of $(2\ell + 1)$ cancels:

$$
\sigma_{\text{tot}} = \frac{2\pi}{k^2} \sum_{\ell=0}^{\infty} (2\ell + 1)^2 |t_\ell|^2 \cdot \frac{2}{2\ell + 1}
= \frac{4\pi}{k^2} \sum_{\ell=0}^{\infty} (2\ell + 1) |t_\ell|^2
= \frac{4\pi}{k^2} \sum_{\ell=0}^{\infty} (2\ell + 1) \sin^2\delta_\ell.
$$ (eq-app-a-sigma-tot)

This matches `total_cross_section` in `src/pykkr/potential/phases.py` (lines 172–176).

Finally, evaluate the forward scattering amplitude $f(0)$ using $P_\ell(\cos 0) = P_\ell(1) = 1$, and take its imaginary part using {eq}`eq-app-a-im-tl` ($\operatorname{Im} t_\ell = \sin^2\delta_\ell$):

$$
\operatorname{Im} f(0) = \frac{1}{k} \sum_{\ell=0}^{\infty} (2\ell + 1) \operatorname{Im} t_\ell
= \frac{1}{k} \sum_{\ell=0}^{\infty} (2\ell + 1) \sin^2\delta_\ell
= \frac{k}{4\pi} \left[ \frac{4\pi}{k^2} \sum_{\ell=0}^{\infty} (2\ell + 1) \sin^2\delta_\ell \right].
$$ (eq-app-a-optical-step)

Recognizing $\sigma_{\text{tot}}$ inside the brackets proves the **Optical Theorem**:

$$
\operatorname{Im} f(0) = \frac{k}{4\pi} \, \sigma_{\text{tot}}.
$$ (eq-app-a-optical-theorem)

Physically, the forward-scattered wave destructively interferes with the incident plane wave by the exact amount needed to remove the total scattered flux $\sigma_{\text{tot}}$.

---

## Exact Hydrogenic $1s \to kp$ Radial Dipole Integral

In electric-dipole photoemission from a $1s$ core level ($\ell_c = 0$), the selection rule $\Delta\ell = \pm 1$ allows only a $p$-wave continuum final state ($\ell = 1$). The radial dipole matrix element pairs the continuum wavefunction $R_{k1}(r)$ with the core orbital $R_{1s}(r)$ across the dipole length operator $r$ and the spherical volume factor $r^2 \, dr$, giving $r^3 \, dr$:

$$
I(k, Z) \equiv \int_0^\infty j_1(kr) \, r^3 \, R_{1s}(r) \, dr.
$$ (eq-app-a-dipole-def)

Here we treat the continuum wave in the plane-wave (Born) limit $R_{k1}(r) = j_1(kr)$ and take the hydrogenic $1s$ orbital with effective nuclear charge $Z > 0$ (as in `hydrogenic_1s_radial` and `hydrogenic_1s_to_kp_exact`).

### Checking the $1s$ Normalization and Explicit $j_1(kr)$

In Rydberg units (where the length unit is $a_0$), the hydrogenic $1s$ radial wavefunction is

$$
R_{1s}(r) = 2 Z^{3/2} e^{-Z r}.
$$ (eq-app-a-R1s)

Verify normalization using $\int_0^\infty r^n e^{-\alpha r} \, dr = n! / \alpha^{n+1}$:

$$
\int_0^\infty |R_{1s}(r)|^2 r^2 \, dr = 4 Z^3 \int_0^\infty r^2 e^{-2 Z r} \, dr = 4 Z^3 \cdot \frac{2!}{(2Z)^3} = \frac{8 Z^3}{8 Z^3} = 1.
$$ (eq-app-a-R1s-norm)

Next, recall the explicit formula for $j_1(x)$ from $j_1(x) = -j'_0(x)$ with $j_0(x) = \frac{\sin x}{x}$:

$$
j_1(x) = -\frac{d}{dx} \left( \frac{\sin x}{x} \right) = -\frac{x \cos x - \sin x}{x^2} = \frac{\sin x}{x^2} - \frac{\cos x}{x}.
$$ (eq-app-a-j1-explicit)

### Step-by-Step Laplace-Transform Integration

Substitute {eq}`eq-app-a-R1s` and {eq}`eq-app-a-j1-explicit` into {eq}`eq-app-a-dipole-def` and cancel powers of $r$:

$$
\begin{aligned}
I(k, Z) &= 2 Z^{3/2} \int_0^\infty \left[ \frac{\sin(kr)}{k^2 r^2} - \frac{\cos(kr)}{k r} \right] r^3 e^{-Z r} \, dr \\
&= \frac{2 Z^{3/2}}{k^2} \Bigl[ I_1(k, Z) - k \, I_2(k, Z) \Bigr],
\end{aligned}
$$ (eq-app-a-dipole-split)

where we define the two elementary Laplace-transform integrals

$$
I_1(k, Z) = \int_0^\infty r e^{-Z r} \sin(kr) \, dr, \qquad
I_2(k, Z) = \int_0^\infty r^2 e^{-Z r} \cos(kr) \, dr.
$$ (eq-app-a-I1-I2-def)

Both follow immediately from differentiating one single complex Laplace transform (valid for all $s > 0$ and $k \in \mathbb{R}$):

$$
F(s) \equiv \int_0^\infty e^{-s r} e^{i k r} \, dr = \int_0^\infty e^{-(s - ik) r} \, dr
= \left[ -\frac{e^{-(s - ik) r}}{s - ik} \right]_{0}^{\infty} = \frac{1}{s - ik}.
$$ (eq-app-a-laplace-F)

(Because $\operatorname{Re}(s - ik) = s > 0$, the upper boundary decays exponentially to zero.)

1. **First derivative with respect to $s$ (gives $I_1$):**
   Differentiating under the integral sign gives $F'(s) = -\int_0^\infty r e^{-sr} e^{ikr} \, dr$, while differentiating $(s - ik)^{-1}$ gives $-(s - ik)^{-2}$. Cancel the minus signs and rationalize the denominator by multiplying top and bottom by $(s + ik)^2$:

   $$
   \int_0^\infty r e^{-s r} e^{i k r} \, dr = \frac{1}{(s - ik)^2} = \frac{(s + ik)^2}{(s^2 + k^2)^2}
   = \frac{(s^2 - k^2) + i (2 s k)}{(s^2 + k^2)^2}.
   $$ (eq-app-a-laplace-d1)

   Take the imaginary part and set $s = Z$:

   $$
   I_1(k, Z) = \operatorname{Im}\!\left[ \frac{(Z^2 - k^2) + 2 i Z k}{(Z^2 + k^2)^2} \right] = \frac{2 Z k}{(Z^2 + k^2)^2}.
   $$ (eq-app-a-I1-val)

2. **Second derivative with respect to $s$ (gives $I_2$):**
   Differentiating {eq}`eq-app-a-laplace-d1` once more gives $-\int_0^\infty r^2 e^{-sr} e^{ikr} \, dr = -2(s - ik)^{-3}$. Cancel the minus signs and rationalize with $(s + ik)^3$:

   $$
   \int_0^\infty r^2 e^{-s r} e^{i k r} \, dr = \frac{2}{(s - ik)^3} = \frac{2 (s + ik)^3}{(s^2 + k^2)^3}
   = \frac{2 \bigl[ (s^3 - 3 s k^2) + i (3 s^2 k - k^3) \bigr]}{(s^2 + k^2)^3}.
   $$ (eq-app-a-laplace-d2)

   Take the real part and set $s = Z$:

   $$
   I_2(k, Z) = \frac{2 (Z^3 - 3 Z k^2)}{(Z^2 + k^2)^3}.
   $$ (eq-app-a-I2-val)

3. **Combine $I_1 - k I_2$ over the common denominator $(Z^2 + k^2)^3$:**

   $$
   \begin{aligned}
   I_1 - k I_2 &= \frac{2 Z k (Z^2 + k^2)}{(Z^2 + k^2)^3} - \frac{2 k (Z^3 - 3 Z k^2)}{(Z^2 + k^2)^3} \\
   &= \frac{(2 Z^3 k + 2 Z k^3) - (2 Z^3 k - 6 Z k^3)}{(Z^2 + k^2)^3} \\
   &= \frac{8 Z k^3}{(Z^2 + k^2)^3}.
   \end{aligned}
   $$ (eq-app-a-I1-minus-kI2)

   Notice how the $2 Z^3 k$ terms cancel cleanly, leaving a factor of $k^3$ that cancels the $1/k^2$ prefactor in {eq}`eq-app-a-dipole-split`!

4. **Multiply by the prefactor $2 Z^{3/2} / k^2$:**

   $$
   I(k, Z) = \frac{2 Z^{3/2}}{k^2} \cdot \frac{8 Z k^3}{(Z^2 + k^2)^3}
   = \frac{16 Z^{5/2} k}{(Z^2 + k^2)^3}.
   $$ (eq-app-a-dipole-final)

This matches `hydrogenic_1s_to_kp_exact` in `src/pykkr/potential/phases.py` (lines 207–212) exactly.

**Dimensional check:** Both $Z$ (inverse Bohr radius) and $k$ (wavenumber) have units of $\text{bohr}^{-1}$. Thus $[I(k, Z)] = \text{bohr}^{-5/2} \cdot \text{bohr}^{-1} / \text{bohr}^{-6} = \text{bohr}^{5/2}$, which matches $[R_{1s} r^3 \, dr] = \text{bohr}^{-3/2} \cdot \text{bohr}^3 \cdot \text{bohr} = \text{bohr}^{5/2}$.

:::{tip} Faster Cross-Check via Integration by Parts
Since $j_1(kr) = -\frac{1}{k} \frac{d}{dr} j_0(kr)$, integrating {eq}`eq-app-a-dipole-def` by parts once (the boundary terms vanish at $r = 0$ and $r = \infty$) immediately gives

$$
I(k, Z) = \frac{2 Z^{3/2}}{k} \int_0^\infty j_0(kr) \frac{d}{dr}\bigl( r^3 e^{-Zr} \bigr) \, dr
= \frac{2 Z^{3/2}}{k^2} \int_0^\infty \sin(kr) \bigl( 3r - Z r^2 \bigr) e^{-Zr} \, dr.
$$

Evaluating via {eq}`eq-app-a-laplace-d1` and {eq}`eq-app-a-laplace-d2` gives $\frac{2 Z^{3/2}}{k^2} \left[ \frac{6Zk}{(Z^2+k^2)^2} - \frac{2Z(3Z^2k - k^3)}{(Z^2+k^2)^3} \right] = \frac{16 Z^{5/2} k}{(Z^2+k^2)^3}$ in two lines!
:::

### Proof of the Peak Position $k_{\max} = Z / \sqrt{5}$

Because $16 Z^{5/2} > 0$ is constant with respect to $k$, maximizing $I(k, Z)$ for $k > 0$ is equivalent to maximizing $g(k) = \frac{k}{(Z^2 + k^2)^3}$. Apply the quotient rule:

$$
\begin{aligned}
\frac{d g}{dk} &= \frac{1 \cdot (Z^2 + k^2)^3 - k \cdot 3 (Z^2 + k^2)^2 (2 k)}{(Z^2 + k^2)^6} \\
&= \frac{(Z^2 + k^2) - 6 k^2}{(Z^2 + k^2)^4} \\
&= \frac{Z^2 - 5 k^2}{(Z^2 + k^2)^4}.
\end{aligned}
$$ (eq-app-a-dipole-deriv)

Because the denominator $(Z^2 + k^2)^4$ is strictly positive for all real $k$, the only stationary point on $(0, \infty)$ satisfies

$$
Z^2 - 5 k_{\max}^2 = 0 \quad \Longrightarrow \quad k_{\max} = \frac{Z}{\sqrt{5}}.
$$ (eq-app-a-kmax)

Check the sign of $g'(k)$ around $k_{\max}$:
- For $0 < k < Z/\sqrt{5}$, $Z^2 - 5k^2 > 0$, so $I(k, Z)$ is strictly increasing.
- For $k > Z/\sqrt{5}$, $Z^2 - 5k^2 < 0$, so $I(k, Z)$ is strictly decreasing.

Hence $k_{\max} = Z / \sqrt{5}$ is the **unique global maximum** on $(0, \infty)$. Evaluating $I(k_{\max}, Z)$ gives the exact peak height:

$$
I(k_{\max}, Z) = \frac{16 Z^{5/2} (Z / \sqrt{5})}{\left( Z^2 + Z^2 / 5 \right)^3}
= \frac{16 Z^{7/2}}{\sqrt{5}} \cdot \frac{125}{216 Z^6}
= \frac{50 \sqrt{5}}{27 \, Z^{5/2}}.
$$ (eq-app-a-Imax)

For hydrogen ($Z = 1$), $k_{\max} = 1/\sqrt{5} \approx 0.447214\,\text{bohr}^{-1}$ ($E_{\max} = k_{\max}^2 = 1/5\,\text{Ry} \approx 2.72\,\text{eV}$) and $I(k_{\max}, 1) = 50\sqrt{5}/27 \approx 4.140867\,\text{bohr}^{5/2}$. For a tighter carbon-like core ($Z_{\text{eff}} = 6$), the peak shifts to $k_{\max} = 6/\sqrt{5} \approx 2.683282\,\text{bohr}^{-1}$ ($E_{\max} = 36/5 = 7.2\,\text{Ry} \approx 98.0\,\text{eV}$), reflecting the spatial overlap rule that the dipole matrix element peaks when the continuum wave oscillates on the same length scale as the bound orbital ($1/r_{1s} \sim Z$).

At high kinetic energy ($k \gg Z$), the dipole amplitude falls off rapidly as

$$
I(k, Z) \sim \frac{16 Z^{5/2}}{k^5}.
$$ (eq-app-a-dipole-tail)

With the Rydberg energy-normalization factor $\sqrt{k/\pi}$ on $R_{Ep}(r) = \sqrt{k/\pi} \, j_1(kr)$ and the photon-energy factor $\omega = k^2 + Z^2$, the Born-approximation photoionization cross section scales as $\sigma_{1s} \propto \omega \cdot k \cdot |I(k, Z)|^2 \propto k^3 / (Z^2 + k^2)^5 \sim k^{-7} = E^{-7/2}$ — explaining why core-level photoemission intensity drops sharply at high X-ray energies [@Adachi2012].

---

## Summary of Exact Formula-to-Code Mappings

| Result | Equation | Implementation in `src/pykkr/` |
| --- | --- | --- |
| Rydberg energy & length constants | {eq}`eq-app-a-bohr-ang`, {eq}`eq-app-a-ry-ev` | `conventions.py` (`BOHR_TO_ANG`, `RY_TO_EV`) |
| Complex wavenumber $k = \sqrt{E - V_{\text{con}}}$ | {eq}`eq-app-a-k-ry` | `conventions.py` (`ev_to_k`) |
| Unitarity check $\|1 + 2 i t_\ell\| = 1$ | {eq}`eq-app-a-unitarity` | `conventions.py` (`assert_t_unitarity`) |
| Reduced radial ODE $u'' = f(r) u$ | {eq}`eq-app-a-u-ode-ry` | `atoms/radial.py:45` |
| Frobenius start $a_1, a_2$ | {eq}`eq-app-a-a1`, {eq}`eq-app-a-a2` | `atoms/radial.py:48-50` |
| Numerov recurrence ($O(h^4)$ global) | {eq}`eq-app-a-numerov-step` | `atoms/radial.py:57-62` |
| 5-point backward stencil $(25, -48, 36, -16, 3)/(12h)$ | {eq}`eq-app-a-stencil-final` | `atoms/radial.py:67-70` |
| Node-safe muffin-tin $\tan\delta_\ell$ | {eq}`eq-app-a-tandelta-u` | `potential/phases.py:56-60` |
| Exact spherical square-well $\tan\delta_\ell$ | {eq}`eq-app-a-sqwell-exact` | `potential/phases.py:179-198` |
| Single-site $t_\ell = \sin\delta_\ell e^{i\delta_\ell}$ | {eq}`eq-app-a-tl-def` | `potential/phases.py:155-159` |
| Scattering amplitude $f(\theta)$ | {eq}`eq-app-a-f-theta` | `potential/phases.py:162-169` |
| Total elastic cross section $\sigma_{\text{tot}}$ | {eq}`eq-app-a-sigma-tot` | `potential/phases.py:172-176` |
| Screened Coulomb $rV(r) = -2 Z_{\text{eff}} e^{-\alpha r}$ | {eq}`eq-app-a-coulomb-ry` | `potential/models.py:32-43` |
| Exact $1s \to kp$ dipole integral | {eq}`eq-app-a-dipole-final` | `potential/phases.py:207-212` |
