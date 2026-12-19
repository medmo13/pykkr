---
numbering:
  enumerator: "B.%s"
  heading_1: false
---

(app-b-propagator)=
# Appendix B: Detailed Derivations for Multiple Scattering — Propagators, Dyson Equation, Axial R-T-R, and Rehr–Albers

<div class="chapter-badges">
  <span class="badge-advanced">Appendix B · Derivations · Chapters 2–3</span>
</div>

This appendix collects the complete, step-by-step derivations behind the multiple-scattering engine in `pykkr`: the free-space Green's function and its two-center angular-momentum expansion, the Dyson/KKR master equation and emitter-column locality, iterative Krylov convergence, the exact $O(\ell_{\max}^3)$ axial rotation–translation (`R-T-R`) factorization, the separable Rehr–Albers propagator, and the far-field photoemission limit with inner-potential refraction. Every sign, phase, normalization, and index convention matches the frozen contract in `docs/ARCHITECTURE_CONTRACT.md` and the reference implementations in `src/pykkr/operator/{gfun,dense,rtr,rehr_albers}.py`, `src/pykkr/solver/solvers.py`, `src/pykkr/backends/{cpu,gpu}.py`, and `src/pykkr/observables/ped.py`.

:::{important} Frozen `pykkr` conventions used throughout this appendix
- **Units:** Rydberg atomic units ($\hbar = 1$, $2m_e = 1$, lengths in bohr $a_0$, energies and potentials in Ry, with $k = \sqrt{(E - V_{\text{con}}) + i\gamma}$ and $\operatorname{Im} k \ge 0$).
- **Composite index:** 0-based $L = \ell(\ell + 1) + m$, for $0 \le L < n_L = (\ell_{\max} + 1)^2$ and $-\ell \le m \le \ell$.
- **Spherical harmonics:** Complex Condon–Shortley convention $Y_{\ell m}(\hat{\mathbf{r}})$ with $Y_{00} = 1/\sqrt{4\pi}$ and $Y_{\ell, -m}(\hat{\mathbf{r}}) = (-1)^m Y_{\ell m}^*(\hat{\mathbf{r}})$.
- **Spherical Hankel functions:** Outgoing $h_\ell^{(1)}(z) = j_\ell(z) + i y_\ell(z)$, with $h_0^{(1)}(z) = -i e^{iz}/z$.
- **Single-site $t$-matrix:** Dimensionless $t_\ell = \sin\delta_\ell\, e^{i\delta_\ell}$, satisfying unitarity $|1 + 2i t_\ell| = 1$ for real potentials.
- **Bond vector direction:** For propagator block $G_{iL, jL'}(\mathbf{R})$ carrying waves from source atom $j$ to target atom $i$, $\mathbf{R} = \mathbf{R}_i - \mathbf{R}_j$ and $r = |\mathbf{R}| > 0$ (with $G_{ii} = 0$).
:::

---

## Free-Space Helmholtz Green's Function and Two-Center Expansion

Between atomic muffin-tin spheres, the photoelectron propagates freely in the constant interstitial potential $V_{\text{con}}$ at wavevector magnitude $k = \sqrt{E - V_{\text{con}} + i0^+}$ (or with finite inelastic damping $\operatorname{Im} k = 1/(2\lambda) > 0$). In Rydberg units ($-\nabla^2 + V_{\text{con}} = E$), the outgoing free-space Green's function $G_0^+(\mathbf{r})$ satisfies the inhomogeneous Helmholtz equation:

$$
(\nabla^2 + k^2)\, G_0^+(\mathbf{r}) = \delta^{(3)}(\mathbf{r}).
$$ (eq-app-b-helmholtz)

### Solving the Helmholtz Equation in Momentum Space

Taking the three-dimensional Fourier transform,

$$
G_0^+(\mathbf{r}) = \int \frac{d^3 q}{(2\pi)^3}\, e^{i\mathbf{q}\cdot\mathbf{r}}\, \tilde{G}_0^+(\mathbf{q}),
\qquad
\delta^{(3)}(\mathbf{r}) = \int \frac{d^3 q}{(2\pi)^3}\, e^{i\mathbf{q}\cdot\mathbf{r}},
$$ (eq-app-b-ft-def)

and substituting into Eq. {eq}`eq-app-b-helmholtz` yields $(-q^2 + k^2)\tilde{G}_0^+(\mathbf{q}) = 1$. To select the **outgoing** spherical wave (the retarded causal solution consistent with $e^{-iEt}$ time dependence), we shift the real wavenumber upward by an infinitesimal positive imaginary part $k \to k + i\eta$ ($\eta \to 0^+$), so $k^2 \to k^2 + i0^+$:

$$
G_0^+(\mathbf{r}) = \lim_{\eta \to 0^+} \int \frac{d^3 q}{(2\pi)^3}\, \frac{e^{i\mathbf{q}\cdot\mathbf{r}}}{(k + i\eta)^2 - q^2}.
$$ (eq-app-b-g0-fourier)

Align the polar axis of $\mathbf{q}$ along $\mathbf{r}$ ($r = |\mathbf{r}| > 0$, $\mathbf{q}\cdot\mathbf{r} = qr\cos\theta_q$) and evaluate the angular integral directly:

$$
\int_0^{2\pi} d\phi_q \int_{-1}^{1} d(\cos\theta_q)\, e^{iqr\cos\theta_q}
= 2\pi \left[\frac{e^{iqr} - e^{-iqr}}{iqr}\right]
= \frac{4\pi \sin(qr)}{qr}.
$$ (eq-app-b-ang-int)

Inserting Eq. {eq}`eq-app-b-ang-int` into Eq. {eq}`eq-app-b-g0-fourier` and noting that the integrand is an even function of $q$, we extend the integration range from $[0, \infty)$ to $(-\infty, \infty)$:

$$
\begin{aligned}
G_0^+(\mathbf{r})
&= \frac{1}{2\pi^2 r} \int_0^\infty dq\, \frac{q \sin(qr)}{(k + i\eta)^2 - q^2} \\
&= \frac{1}{4\pi^2 i r} \int_{-\infty}^{\infty} dq\, \frac{q\, e^{iqr}}{(k + i\eta)^2 - q^2} \\
&= -\frac{1}{4\pi^2 i r} \int_{-\infty}^{\infty} dq\, \frac{q\, e^{iqr}}{(q - k - i\eta)(q + k + i\eta)}.
\end{aligned}
$$ (eq-app-b-g0-contour)

Since $r > 0$, $e^{iqr} = e^{i(\operatorname{Re} q)r} e^{-(\operatorname{Im} q)r}$ decays exponentially in the **upper** half of the complex $q$-plane ($\operatorname{Im} q > 0$). Closing the contour with an infinite semicircle in the upper half-plane captures the simple pole at $q = k + i\eta$ (while $q = -k - i\eta$ lies outside in the lower half-plane). By Cauchy's residue theorem:

$$
G_0^+(\mathbf{r})
= -\frac{1}{4\pi^2 i r} \cdot (2\pi i) \cdot \frac{k\, e^{ikr}}{2k}
= -\frac{e^{ikr}}{4\pi r}
= \frac{k}{4\pi i}\, h_0^{(1)}(kr),
$$ (eq-app-b-g0-exact)

where we used $h_0^{(1)}(z) = -i e^{iz}/z$. Notice that for complex wavenumber $k = \operatorname{Re} k + i\gamma$ with $\gamma > 0$, the pole already sits safely in the upper half-plane and the wave decays exponentially as $e^{-\gamma r}/r$.

:::{note} Outgoing spherical Hankel recurrence in `pykkr`
All higher-order outgoing Hankel functions follow the exact upward recurrence implemented in `pykkr.operator.gfun.hankel1`:
$$
h_0^{(1)}(z) = -i\frac{e^{iz}}{z},
\qquad
h_1^{(1)}(z) = -\frac{z + i}{z^2}\, e^{iz},
\qquad
h_{\ell+1}^{(1)}(z) = \frac{2\ell+1}{z}\, h_\ell^{(1)}(z) - h_{\ell-1}^{(1)}(z).
$$
Unlike the regular spherical Bessel function $j_\ell(z)$ (which decays with $\ell$ and loses precision in upward recurrence for $\ell > |z|$), $|h_\ell^{(1)}(z)|$ *grows* monotonically with $\ell$ for fixed $|z|$, making upward recurrence numerically stable for all complex $z$ with $\operatorname{Im} z \ge 0$.
:::

### Rayleigh Plane-Wave Expansion

To couple $G_0^+$ to spherical muffin-tin potentials centered on atoms $i$ and $j$, we need the Rayleigh expansion of a plane wave in spherical harmonics:

$$
e^{i\mathbf{q}\cdot\mathbf{r}} = 4\pi \sum_{\ell=0}^{\infty} \sum_{m=-\ell}^{\ell} i^\ell\, j_\ell(qr)\, Y_{\ell m}(\hat{\mathbf{r}})\, Y_{\ell m}^*(\hat{\mathbf{q}})
= 4\pi \sum_{L} i^\ell\, j_\ell(qr)\, Y_L(\hat{\mathbf{r}})\, Y_L^*(\hat{\mathbf{q}}).
$$ (eq-app-b-rayleigh)

This follows directly from the Legendre expansion $e^{iqr\cos\gamma} = \sum_{\ell=0}^\infty (2\ell+1) i^\ell j_\ell(qr) P_\ell(\cos\gamma)$ (where $\cos\gamma = \hat{\mathbf{q}}\cdot\hat{\mathbf{r}}$) combined with the spherical-harmonic addition theorem:

$$
P_\ell(\hat{\mathbf{q}}\cdot\hat{\mathbf{r}}) = \frac{4\pi}{2\ell+1} \sum_{m=-\ell}^{\ell} Y_{\ell m}(\hat{\mathbf{r}})\, Y_{\ell m}^*(\hat{\mathbf{q}}).
$$ (eq-app-b-addition)

Taking the complex conjugate of Eq. {eq}`eq-app-b-rayleigh` immediately gives the companion expansion for an inverted sign in the exponent:

$$
e^{-i\mathbf{q}\cdot\mathbf{r}} = 4\pi \sum_{L} (-i)^\ell\, j_\ell(qr)\, Y_L^*(\hat{\mathbf{r}})\, Y_L(\hat{\mathbf{q}}).
$$ (eq-app-b-rayleigh-conj)

### Gaunt Integrals and Exact Wigner $3j$ Evaluation

Products of three spherical harmonics integrated over the unit sphere define the **Gaunt integral** [@Gaunt1929; @Edmonds1957]:

$$
\begin{aligned}
\mathcal{G}(L_1, L_2, L_3)
&\equiv \int_{S^2} Y_{\ell_1 m_1}(\hat{\mathbf{u}})\, Y_{\ell_2 m_2}(\hat{\mathbf{u}})\, Y_{\ell_3 m_3}(\hat{\mathbf{u}})\, d\Omega \\
&= \sqrt{\frac{(2\ell_1+1)(2\ell_2+1)(2\ell_3+1)}{4\pi}}
\begin{pmatrix} \ell_1 & \ell_2 & \ell_3 \\ 0 & 0 & 0 \end{pmatrix}
\begin{pmatrix} \ell_1 & \ell_2 & \ell_3 \\ m_1 & m_2 & m_3 \end{pmatrix}.
\end{aligned}
$$ (eq-app-b-gaunt)

Here the Wigner $3j$ symbol is computed in **exact rational arithmetic** in `pykkr.operator.gfun._w3j_exact` using Racah's finite sum [@Edmonds1957]:

$$
\begin{pmatrix} j_1 & j_2 & j_3 \\ m_1 & m_2 & m_3 \end{pmatrix}
= (-1)^{j_1 - j_2 - m_3}\, \sqrt{\Delta(j_1, j_2, j_3)\prod_{a=1}^3 (j_a + m_a)!(j_a - m_a)!}\,
\sum_{s=s_{\min}}^{s_{\max}} \frac{(-1)^s}{D_s},
$$ (eq-app-b-w3j)

where the triangle coefficient and denominator are

$$
\Delta(j_1, j_2, j_3) = \frac{(j_1 + j_2 - j_3)!\,(j_1 - j_2 + j_3)!\,(-j_1 + j_2 + j_3)!}{(j_1 + j_2 + j_3 + 1)!},
$$ (eq-app-b-w3j-tri)

$$
D_s = s!\,(j_1 + j_2 - j_3 - s)!\,(j_1 - m_1 - s)!\,(j_2 + m_2 - s)!\,(j_3 - j_2 + m_1 + s)!\,(j_3 - j_1 - m_2 + s)!,
$$ (eq-app-b-w3j-denom)

with summation limits $s_{\min} = \max(0,\, j_2 - j_3 - m_1,\, j_1 - j_3 + m_2)$ and $s_{\max} = \min(j_1 + j_2 - j_3,\, j_1 - m_1,\, j_2 + m_2)$. Exact `fractions.Fraction` arithmetic eliminates the catastrophic floating-point cancellation that otherwise plagues Racah's alternating sum at large $\ell_{\max}$.

From Eq. {eq}`eq-app-b-gaunt` and the properties of Wigner $3j$ symbols, $\mathcal{G}(L_1, L_2, L_3)$ is **strictly real** and vanishes unless all three selection rules hold:

1. **Azimuthal rule:** $m_1 + m_2 + m_3 = 0$.
2. **Parity rule:** $\ell_1 + \ell_2 + \ell_3$ is even (from the $m_a = 0$ symbol).
3. **Triangle inequality:** $|\ell_1 - \ell_2| \le \ell_3 \le \ell_1 + \ell_2$ (and $|m_a| \le \ell_a$).

Because the Condon–Shortley phase gives $Y_{\ell m}^* = (-1)^m Y_{\ell, -m}$, the conjugated Gaunt integral needed by the propagator converts immediately to a real Gaunt call:

$$
\int_{S^2} Y_{L'}\, Y_L^*\, Y_{L''}^*\, d\Omega
= (-1)^{m + m''} \mathcal{G}(\ell', m';\, \ell, -m;\, \ell'', -m''),
\qquad m'' = m' - m.
$$ (eq-app-b-gaunt-conj)

Note that since $m'' = m' - m$, the sign factor satisfies $(-1)^{m + m''} = (-1)^{m'}$. Equation {eq}`eq-app-b-gaunt-conj` matches line 220 of `src/pykkr/operator/gfun.py` exactly.

### Two-Center Expansion of $G_0^+(\mathbf{R} + \mathbf{r}_i - \mathbf{r}_j)$

Consider two non-overlapping muffin-tin spheres centered at $\mathbf{R}_i$ and $\mathbf{R}_j$ ($i \ne j$), with local position vectors $\mathbf{r}_i$ (measured from $\mathbf{R}_i$) and $\mathbf{r}_j$ (measured from $\mathbf{R}_j$). Set the bond vector $\mathbf{R} = \mathbf{R}_i - \mathbf{R}_j$ with $R = |\mathbf{R}| > |\mathbf{r}_i| + |\mathbf{r}_j|$. The displacement between the two local points is $\mathbf{r}_1 - \mathbf{r}_2 = \mathbf{R} + \mathbf{r}_i - \mathbf{r}_j$.

Substitute Eqs. {eq}`eq-app-b-rayleigh` and {eq}`eq-app-b-rayleigh-conj` into the momentum-space Green's function {eq}`eq-app-b-g0-fourier` for all three exponentials $e^{i\mathbf{q}\cdot\mathbf{r}_i}$, $e^{-i\mathbf{q}\cdot\mathbf{r}_j}$, and $e^{i\mathbf{q}\cdot\mathbf{R}}$:

$$
\begin{aligned}
G_0^+(\mathbf{R} + \mathbf{r}_i - \mathbf{r}_j)
&= \frac{(4\pi)^3}{(2\pi)^3} \sum_{L, L', L''} i^{\ell - \ell' + \ell''}\, Y_L(\hat{\mathbf{r}}_i)\, Y_{L'}^*(\hat{\mathbf{r}}_j)\, Y_{L''}(\hat{\mathbf{R}}) \\
&\quad \times \left[\int_{S^2} d\Omega_{\hat{\mathbf{q}}}\, Y_{L'}(\hat{\mathbf{q}})\, Y_L^*(\hat{\mathbf{q}})\, Y_{L''}^*(\hat{\mathbf{q}})\right]
\int_0^\infty dq\, \frac{q^2\, j_\ell(qr_i)\, j_{\ell'}(qr_j)\, j_{\ell''}(qR)}{(k + i\eta)^2 - q^2}.
\end{aligned}
$$ (eq-app-b-twocenter-1)

Note that $(4\pi)^3 / (2\pi)^3 = 8 = 4\pi \cdot (2/\pi)$. Call the radial integral $I_{\ell\ell'\ell''}$:

$$
I_{\ell\ell'\ell''} \equiv \frac{2}{\pi} \int_0^\infty dq\, \frac{q^2\, j_\ell(qr_i)\, j_{\ell'}(qr_j)\, j_{\ell''}(qR)}{(k + i\eta)^2 - q^2}.
$$ (eq-app-b-radial-int)

Because the Gaunt integral forces $\ell + \ell' + \ell''$ to be even and $j_\ell(-x) = (-1)^\ell j_\ell(x)$, the integrand of Eq. {eq}`eq-app-b-radial-int` is strictly **even** in $q$. We extend the integral to $(-\infty, \infty)$ (dividing by $2$) and decompose $j_{\ell''}(qR) = \frac{1}{2}\big[h_{\ell''}^{(1)}(qR) + h_{\ell''}^{(2)}(qR)\big]$:

$$
I_{\ell\ell'\ell''}
= \frac{1}{2\pi} \int_{-\infty}^{\infty} dq\, \frac{q^2\, j_\ell(qr_i)\, j_{\ell'}(qr_j)\, h_{\ell''}^{(1)}(qR)}{(k + i\eta)^2 - q^2}
+ \frac{1}{2\pi} \int_{-\infty}^{\infty} dq\, \frac{q^2\, j_\ell(qr_i)\, j_{\ell'}(qr_j)\, h_{\ell''}^{(2)}(qR)}{(k + i\eta)^2 - q^2}.
$$ (eq-app-b-radial-split)

Because $R > r_i + r_j$, the first integrand decays exponentially in the **upper** half-plane (from $e^{iqR}$ inside $h_{\ell''}^{(1)}(qR)$ dominating $e^{\pm iq(r_i + r_j)}$), capturing the simple pole at $q = +(k + i\eta)$ counterclockwise. The second integrand decays exponentially in the **lower** half-plane (from $e^{-iqR}$ inside $h_{\ell''}^{(2)}(qR)$), capturing $q = -(k + i\eta)$ clockwise. Evaluating both residues:

- At $q = +k$ (upper half-plane, $+2\pi i$):
  $$
  \frac{1}{2\pi} (2\pi i)\, \frac{k^2}{-2k}\, j_\ell(kr_i)\, j_{\ell'}(kr_j)\, h_{\ell''}^{(1)}(kR)
  = -\frac{ik}{2}\, j_\ell(kr_i)\, j_{\ell'}(kr_j)\, h_{\ell''}^{(1)}(kR).
  $$
- At $q = -k$ (lower half-plane, $-2\pi i$), using $h_{\ell''}^{(2)}(-z) = (-1)^{\ell''} h_{\ell''}^{(1)}(z)$ and $j_\ell(-z) = (-1)^\ell j_\ell(z)$:
  $$
  \frac{1}{2\pi} (-2\pi i)\, \frac{(-k)^2}{+2k}\, (-1)^{\ell + \ell' + \ell''}\, j_\ell(kr_i)\, j_{\ell'}(kr_j)\, h_{\ell''}^{(1)}(kR)
  = -\frac{ik}{2}\, j_\ell(kr_i)\, j_{\ell'}(kr_j)\, h_{\ell''}^{(1)}(kR),
  $$
  since $(-1)^{\ell + \ell' + \ell''} = +1$.

The two residues are equal and add cleanly to:

$$
I_{\ell\ell'\ell''} = -ik\, j_\ell(kr_i)\, j_{\ell'}(kr_j)\, h_{\ell''}^{(1)}(kR).
$$ (eq-app-b-radial-eval)

Substituting Eq. {eq}`eq-app-b-radial-eval` back into Eq. {eq}`eq-app-b-twocenter-1` and grouping the $i^\ell$ and $(-i)^{\ell'}$ phase factors with the local regular basis functions $J_L(\mathbf{r}) \equiv i^\ell j_\ell(kr) Y_L(\hat{\mathbf{r}})$ yields the exact two-center addition theorem [@Korringa1947; @KohnRostoker1954; @Pendry1974]:

$$
G_0^+(\mathbf{R} + \mathbf{r}_i - \mathbf{r}_j)
= -k \sum_{L, L'} \big[i^\ell j_\ell(kr_i)\, Y_L(\hat{\mathbf{r}}_i)\big]\,
G_{iL, jL'}(\mathbf{R})\,
\big[(-i)^{\ell'} j_{\ell'}(kr_j)\, Y_{L'}^*(\hat{\mathbf{r}}_j)\big],
$$ (eq-app-b-twocenter-final)

where the dimensionless **`pykkr` free-electron propagator block** is

$$
\begin{aligned}
G_{iL, jL'}(\mathbf{R})
&= 4\pi i \sum_{L''} i^{\ell''}\, h_{\ell''}^{(1)}(kr)\, Y_{L''}(\hat{\mathbf{R}})
\int_{S^2} Y_{L'}\, Y_L^*\, Y_{L''}^*\, d\Omega, \\
&\qquad \mathbf{R} = \mathbf{R}_i - \mathbf{R}_j,
\quad r = |\mathbf{R}|,
\quad m'' = m' - m.
\end{aligned}
$$ (eq-app-b-G-block)

:::{tip} Instant sanity checks on Eq. {eq}`eq-app-b-G-block`
1. **Monopole ($s$–$s$) channel:** Setting $L = L' = (0,0)$ forces $L'' = (0,0)$, where $\int Y_{00} Y_{00}^* Y_{00}^*\, d\Omega = 1/\sqrt{4\pi}$ and $Y_{00}(\hat{\mathbf{R}}) = 1/\sqrt{4\pi}$:
   $$
   G_{00, 00}(\mathbf{R}) = 4\pi i \cdot i^0 \cdot \left(-i\frac{e^{ikr}}{kr}\right) \cdot \frac{1}{4\pi} = \frac{e^{ikr}}{kr} = i\, h_0^{(1)}(kr).
   $$
   Evaluating Eq. {eq}`eq-app-b-twocenter-final` at $\mathbf{r}_i = \mathbf{r}_j = \mathbf{0}$ recovers $-k \cdot \frac{1}{\sqrt{4\pi}} \cdot \frac{e^{ikr}}{kr} \cdot \frac{1}{\sqrt{4\pi}} = -\frac{e^{ikr}}{4\pi r} = G_0^+(\mathbf{R})$.
2. **Comparison to the standard KKR convention:** Some textbooks leave the $i^{\ell - \ell'}$ phase inside the propagator, defining $\tilde{G}_{L, L'}(\mathbf{R}) = i^{\ell - \ell'} G_{L, L'}(\mathbf{R})$. Absorbing $i^\ell$ into the basis $J_L(\mathbf{r}) = i^\ell j_\ell(kr) Y_L(\hat{\mathbf{r}})$ removes $i^{\ell - \ell'}$ from both $G(\mathbf{R})$ and the far-field sum (see the last section of this appendix).
3. **Damping modes in `pykkr.operator.dense.g_blocks`:** Mode `"complex"` evaluates $h_{\ell''}^{(1)}(kr)$ directly at complex $k = \operatorname{Re} k + i\gamma$ (exact). Mode `"msspec"` evaluates $h_{\ell''}^{(1)}((\operatorname{Re} k)\, r)\, e^{-\gamma r}$ to match the MsSpec reference convention [@Sebilleau2011].
:::

---

## From Lippmann–Schwinger to the Dyson/KKR Equation and Emitter Column Locality

Let the total scattering potential of an $N$-atom cluster be a sum of non-overlapping spherical muffin-tin potentials centered at $\mathbf{R}_1, \dots, \mathbf{R}_N$:

$$
V(\mathbf{r}) = \sum_{i=1}^{N} v_i(\mathbf{r} - \mathbf{R}_i),
$$ (eq-app-b-mt-sum)

where $v_i(\mathbf{r}_i) = 0$ for $|\mathbf{r}_i| > R_{\text{MT}, i}$ (measured relative to the constant interstitial potential $V_{\text{con}}$).

### Derivation of the Scattering-Path Operator $\tau$

The full outgoing Green's function $G^+ = (E - H_0 - V + i0^+)^{-1}$ satisfies the **Dyson equation** with respect to the free-space Green's function $G_0^+ = (E - H_0 + i0^+)^{-1}$:

$$
G^+ = G_0^+ + G_0^+ V G^+ = G_0^+ + G_0^+ \mathcal{T} G_0^+,
$$ (eq-app-b-dyson-op)

where the cluster transition operator $\mathcal{T}$ obeys the **Lippmann–Schwinger equation** [@Pendry1974; @Natoli1990; @Sebilleau2018]:

$$
\mathcal{T} = V + V G_0^+ \mathcal{T} = V + V G_0^+ V + V G_0^+ V G_0^+ V + \cdots.
$$ (eq-app-b-ls-op)

For each isolated atom $i$, define the **single-site $t$-operator** $t_i = v_i + v_i G_0^+ t_i$. Substitute $V = \sum_{i=1}^N v_i$ into the Born series of Eq. {eq}`eq-app-b-ls-op` and group consecutive scatterings occurring on the *same* atom $i$ into $t_i$:

$$
\mathcal{T}
= \sum_i \underbrace{(v_i + v_i G_0^+ v_i + \cdots)}_{t_i}
+ \sum_{i \ne j} t_i G_0^+ t_j
+ \sum_{\substack{i \ne j \\ j \ne m}} t_i G_0^+ t_j G_0^+ t_m + \cdots.
$$ (eq-app-b-path-series)

Defining the **scattering-path operator** $\tau_{ij}$ as the sum of all paths that *start* at atom $j$ and *end* at atom $i$ (with no consecutive returns to the same site), we have $\mathcal{T} = \sum_{i, j} \tau_{ij}$ and the exact algebraic recursion:

$$
\tau_{ij} = t_i\, \delta_{ij} + t_i \sum_{m \ne i} G_0^+\, \tau_{mj}
= t_i\, \delta_{ij} + \sum_{m \ne j} \tau_{im}\, G_0^+\, t_j.
$$ (eq-app-b-tau-rec)

Projecting onto the site-centered angular-momentum basis $\{i^\ell j_\ell(kr_i) Y_L(\hat{\mathbf{r}}_i)\}$ turns $t_i$ into a diagonal block $T_{iL, jL'} = \delta_{ij}\delta_{LL'}\, t_\ell^{(i)}$ (with dimensionless $t_\ell^{(i)} = \sin\delta_\ell^{(i)} e^{i\delta_\ell^{(i)}}$ for spherical potentials) and turns the inter-site operator $G_0^+$ (with $i \ne j$) into the off-diagonal block matrix $G_{iL, jL'}(\mathbf{R}_i - \mathbf{R}_j)$ of Eq. {eq}`eq-app-b-G-block`. Collecting all $N$ atoms into supermatrices of dimension $N n_L \times N n_L$ gives the **KKR / multiple-scattering Dyson equation** [@Korringa1947; @KohnRostoker1954; @Natoli1990]:

$$
\tau = T + T G \tau = T + \tau G T.
$$ (eq-app-b-tau-matrix)

Rearranging immediately yields the two equivalent closed-form expressions:

$$
(I - TG)\tau = T \implies \tau = (I - TG)^{-1} T,
\qquad
\tau(I - GT) = T \implies \tau = T(I - GT)^{-1}.
$$ (eq-app-b-tau-closed)

### Proof of the Push-Through Identity

The equality $(I - TG)^{-1} T = T(I - GT)^{-1}$ is the matrix **push-through identity**. It holds algebraically whenever $(I - TG)$ is invertible (regardless of whether $T$ itself is invertible or whether the Neumann series converges!):

1. Start from the trivial associative identity:
   $$
   T(I - GT) = T - TGT = (I - TG)T.
   $$
2. Note first that $(I - TG)$ is invertible if and only if $(I - GT)$ is invertible (because $TG$ and $GT$ have the exact same nonzero eigenvalues: if $TGv = \lambda v$ with $\lambda \ne 0$, then $Gv \ne 0$ and $GT(Gv) = \lambda(Gv)$).
3. Left-multiply $T(I - GT) = (I - TG)T$ by $(I - TG)^{-1}$ and right-multiply by $(I - GT)^{-1}$:
   $$
   (I - TG)^{-1} T = T(I - GT)^{-1}.
   $$ (eq-app-b-pushthrough)

Notice also the alternative **KKR matrix form** used when $T$ is nonsingular: multiplying $(I - TG)\tau = T$ on the left by $T^{-1}$ gives $(T^{-1} - G)\tau = I$, or $\tau = (T^{-1} - G)^{-1}$. In `pykkr`, we solve $(I - TG)X = E_{\text{emit}}$ directly rather than forming $T^{-1} - G$, because:

- $T^{-1}$ blows up whenever a phase shift vanishes ($\delta_\ell \to 0 \implies t_\ell \to 0$, which always happens at high $\ell$ or low energy at the Ramsauer–Townsend minimum!).
- The matrix $A = I - TG$ stays bounded, approaches the identity $I$ as scattering weakens, and is naturally well-conditioned for both direct LU and iterative Krylov solvers!

### Exact Reduction from $N n_L$ Columns to $q \le 4\ell_c + 2$ Emitter Columns

Computing the full scattering-path matrix $\tau = (I - TG)^{-1} T$ requires solving $N n_L$ linear systems — one for every atom $j$ and every angular-momentum channel $L'$! For a cluster of $N = 100$ atoms with $\ell_{\max} = 10$ ($n_L = 121$), that is $12{,}100$ right-hand sides.

In core-level photoelectron diffraction, however, the photoelectron is created **exclusively** on a single emitter atom $i_{\text{em}}$ by an electric-dipole transition ($\mathbf{r}\cdot\boldsymbol{\varepsilon}$, rank $\ell = 1$) from a core orbital with angular momentum $\ell_c$ (e.g., $1s \to \ell_c = 0$, $2p \to \ell_c = 1$, $3d \to \ell_c = 2$, $4f \to \ell_c = 3$). By the dipole selection rule $\ell_f = \ell_c \pm 1$ (with $0 \le \ell_f \le \ell_{\max}$), only the final channels $L_F = (\ell_f, m_f)$ are excited. Count the number of such channels $q$:

- For $\ell_c = 0$ ($s$ core): only $\ell_f = 1$ exists, giving $q = 2(1) + 1 = 3$ channels (the formula $4\ell_c + 2$ applies for $\ell_c \ge 1$).
- For $\ell_c \ge 1$ ($p, d, f, \dots$ core): both $\ell_f = \ell_c - 1$ and $\ell_f = \ell_c + 1$ exist $\implies$
  $$
  q = \big[2(\ell_c - 1) + 1\big] + \big[2(\ell_c + 1) + 1\big] = 4\ell_c + 2.
  $$ (eq-app-b-qcount)
  Specifically: $p$ core ($\ell_c = 1$) has $q = 1 + 5 = 6$; $d$ core ($\ell_c = 2$) has $q = 3 + 7 = 10$; $f$ core ($\ell_c = 3$) has $q = 5 + 9 = 14$. If $\ell_{\max} < \ell_c + 1$, the upper channel is truncated and $q$ is smaller.

Let $E_{\text{emit}} \in \mathbb{C}^{N n_L \times q}$ be the sparse matrix whose $c$-th column is the unit vector $\mathbf{e}_{(i_{\text{em}}, L_{F,c})}$. Define the **emitter-column wavefield matrix** $X \in \mathbb{C}^{N n_L \times q}$ as the solution of the `pykkr` master equation:

$$
(I - TG)\, X = E_{\text{emit}}.
$$ (eq-app-b-master)

Comparing with Eq. {eq}`eq-app-b-tau-closed`, notice that because $E_{\text{emit}}$ selects unit entries on $(i_{\text{em}}, L_F)$ and $T$ is diagonal, $T E_{\text{emit}} = E_{\text{emit}}\, \operatorname{diag}\!\big(t_{\ell_f}^{(i_{\text{em}})}\big)$. Therefore, the exact emitter columns of the scattering-path operator are simply:

$$
\tau_{jL,\, i_{\text{em}} L_F}
= \big[(I - TG)^{-1} T\, E_{\text{emit}}\big]_{jL,\, L_F}
= X_{jL,\, L_F}\, t_{\ell_f}^{(i_{\text{em}})}.
$$ (eq-app-b-tau-emit-col)

That is **exactly** why `pykkr.observables.ped.amplitudes_to_intensity` multiplies `X_atoms` by `t0_lf` right before projecting to the detector direction! Instead of solving $N n_L = 12{,}100$ right-hand sides, we solve only $q = 3$–$14$ columns — a speedup of **$1{,}000\times$ or more** with **zero approximation**.

:::{tip} Reusing $X$ across detector grids and polarizations
Because $E_{\text{emit}}$ does not depend on the photon polarization vector $\boldsymbol{\varepsilon}$, the light incidence angle, or the detector direction $\hat{\mathbf{k}}$, the master solve $(I - TG)X = E_{\text{emit}}$ runs **only once** per `(cluster geometry, energy, potential)`. Changing polarization (linear, unpolarized, circular $\pm$ for CDAD) or evaluating a 20,000-pixel stereogram only re-contracts $X$ with cheap source weights $S(m_i, L_F, \boldsymbol{\varepsilon})$ and spherical harmonics $Y_L(\hat{\mathbf{k}})$!
:::

### Proof of Parity and Reciprocity Symmetries of $G(\mathbf{R})$

The `pykkr` propagator block {eq}`eq-app-b-G-block` obeys three exact discrete symmetries, all verified to machine precision ($\le 1.2 \times 10^{-16}$) against `pykkr.operator.dense.g_blocks`. Let $\bar{L} \equiv (\ell, -m)$.

**1. Parity (bond inversion $\mathbf{R} \to -\mathbf{R}$):**
Under inversion, $Y_{\ell'' m''}(-\hat{\mathbf{R}}) = (-1)^{\ell''} Y_{\ell'' m''}(\hat{\mathbf{R}})$, while $r = |-\mathbf{R}| = |\mathbf{R}|$ is unchanged. Because the Gaunt integral vanishes unless $\ell + \ell' + \ell''$ is even, we have $(-1)^{\ell''} = (-1)^{\ell + \ell'}$ for every nonzero term in Eq. {eq}`eq-app-b-G-block`. Pulling $(-1)^{\ell + \ell'}$ outside the sum yields:

$$
G_{L, L'}(-\mathbf{R}) = (-1)^{\ell + \ell'}\, G_{L, L'}(\mathbf{R}).
$$ (eq-app-b-sym-parity)

**2. Time-reversal / transpose reciprocity:**
Replace $(L, L') \to (\bar{L}', \bar{L}) = ((\ell', -m'),\, (\ell, -m))$ in Eq. {eq}`eq-app-b-G-block`. The azimuthal selection rule gives $\tilde{m}'' = (-m) - (-m') = m' - m = m''$ — the *exact same* $L''$ sum! Only the Gaunt factor changes:

$$
\begin{aligned}
\int_{S^2} Y_{\ell, -m}\, Y_{\ell', -m'}^*\, Y_{\ell'', m''}^*\, d\Omega
&= (-1)^{m' + m''} \mathcal{G}(\ell, -m;\, \ell', m';\, \ell'', -m'') \\
&= (-1)^{m' + m''} (-1)^{m + m''} \int_{S^2} Y_{L'}\, Y_L^*\, Y_{L''}^*\, d\Omega \\
&= (-1)^{m + m'} \int_{S^2} Y_{L'}\, Y_L^*\, Y_{L''}^*\, d\Omega,
\end{aligned}
$$ (eq-app-b-sym-recip-proof)

where we used the symmetry of the real Gaunt integral under permutation of its three pairs and $(-1)^{2m''} = 1$. Therefore, for arbitrary complex wavenumber $k$:

$$
G_{\bar{L}', \bar{L}}(\mathbf{R}) = (-1)^{m + m'}\, G_{L, L'}(\mathbf{R}).
$$ (eq-app-b-sym-recip)

**3. Combined inversion-reciprocity:**
Combining Eqs. {eq}`eq-app-b-sym-parity` and {eq}`eq-app-b-sym-recip` gives:

$$
G_{\bar{L}', \bar{L}}(-\mathbf{R}) = (-1)^{\ell + \ell' + m + m'}\, G_{L, L'}(\mathbf{R}).
$$ (eq-app-b-sym-combo)

Note that for an axial bond $\mathbf{R} = r\hat{\mathbf{z}}$, $m = m'$ forces $(-1)^{m+m'} = +1$ and $A^{-m} = A^m$, so Eq. {eq}`eq-app-b-sym-recip` collapses to ordinary matrix symmetry: $G(r\hat{\mathbf{z}})^T = G(r\hat{\mathbf{z}})$.

---

## Spectral Radius $\rho(TG)$ and Iterative Krylov Convergence

To solve the master equation $(I - TG)X = E_{\text{emit}}$, `pykkr.solver.solvers` provides three complementary strategies: the truncated Born/Neumann series (`solve_series`), direct LU factorization (`solve_dense_lu`), and restarted Arnoldi GMRES (`solve_gmres`). Understanding when the path series converges — and when it diverges — is central to photoelectron diffraction [@NatoliBenfatto1986; @Sebilleau2018].

### Banach Fixed-Point / Neumann Series Convergence Theorem

Define the **spectral radius** of the one-step scattering-and-propagation operator $M \equiv TG \in \mathbb{C}^{n \times n}$ ($n = N n_L$) as

$$
\rho(TG) \equiv \max_{1 \le a \le n} |\lambda_a(TG)|,
$$ (eq-app-b-spec-rad)

where $\lambda_a(TG)$ are the eigenvalues of $TG$. Consider the partial Neumann (multiple-scattering path) sum:

$$
X_K = \sum_{m=0}^{K} (TG)^m B,
$$ (eq-app-b-neumann)

where $m = 0$ is direct emission ($X_0 = B$), $m = 1$ is single scattering ($X_1 = B + TGB$), $m = 2$ is double scattering, and so on.

**Theorem (Neumann Series Convergence).** *The matrix series $\sum_{m=0}^\infty (TG)^m$ converges to $(I - TG)^{-1}$ if and only if $\rho(TG) < 1$.*

**Proof.**
- **($\Leftarrow$) Sufficiency:** Let $\rho(TG) < 1$. Choose any $\varepsilon > 0$ such that $\rho(TG) + \varepsilon < 1$. By Gelfand's spectral radius formula, $\rho(M) = \lim_{m \to \infty} \|M^m\|^{1/m}$, or equivalently there exists an induced operator norm $\|\cdot\|_*$ on $\mathbb{C}^{n \times n}$ such that $\|M\|_* < \rho(M) + \varepsilon < 1$. Then the partial sums satisfy the Cauchy bound:
  $$
  \|X_{K+p} - X_K\|_* \le \sum_{m=K+1}^{K+p} \|M\|_*^m \|B\|_*
  \le \frac{\|M\|_*^{K+1}}{1 - \|M\|_*}\, \|B\|_* \xrightarrow{K \to \infty} 0.
  $$
  Equivalently, the map $\Phi(X) = B + TG X$ is a strict contraction under $\|\cdot\|_*$, so Banach's fixed-point theorem guarantees a unique fixed point $X = \lim_{K \to \infty} X_K$ satisfying $(I - TG)X = B$. (The finite-sum telescoping identity $(I - M)\sum_{m=0}^K M^m = I - M^{K+1}$ confirms the limit is $(I - M)^{-1}$ because $M^{K+1} \to 0$.)
- **($\Rightarrow$) Necessity:** Suppose $\sum_{m=0}^\infty M^m$ converges. Then its general term must vanish: $M^m \to 0$ as $m \to \infty$. If $M$ had any eigenvalue $\lambda$ with eigenvector $\mathbf{v} \ne \mathbf{0}$ and $|\lambda| \ge 1$, then $\|M^m \mathbf{v}\|_2 = |\lambda|^m \|\mathbf{v}\|_2 \ge \|\mathbf{v}\|_2 > 0$, contradicting $M^m \to 0$. Hence $|\lambda| < 1$ for every eigenvalue, so $\rho(TG) < 1$. $\square$

In `pykkr.solver.solvers.estimate_spectral_radius`, $\rho(TG)$ is estimated matrix-free by deterministic complex power iteration: $\mathbf{w}_t = TG\mathbf{v}_t$, tracking the maximum of the Rayleigh-quotient modulus $|\mathbf{v}_t^\dagger \mathbf{w}_t|$ and final operator growth norm $\|\mathbf{w}_t\|_2$ (guarding against complex conjugate eigenvalue cancellation).

### Why Strong Low-Energy Scattering Violates $\rho(TG) < 1$

For a single scatterer, unitarity gives $|t_\ell| = |\sin\delta_\ell| \le 1$, reaching its maximum $|t_\ell| = 1$ at scattering resonances ($\delta_\ell = \pi/2$). Meanwhile, the propagator block scales roughly as $|G_{00,00}(R)| = e^{-\gamma R}/(kR)$. At **low kinetic energy** (typically $E \lesssim 100$–$200\text{ eV}$), three effects simultaneously inflate $\rho(TG)$:

1. **Small $kR$:** The factor $1/(kR)$ is large (often $\sim 0.3$–$0.8$ for nearest neighbors at $E = 20$–$50\text{ eV}$).
2. **Large inelastic mean free path $\lambda$:** Near the minimum of the universal curve ($E \approx 50\text{ eV}$), $\lambda$ is short, but below $\sim 30\text{ eV}$, $\lambda$ rises sharply so $e^{-\gamma R} \to 1$.
3. **Constructive forward/back-scattering resonances and high coordination:** In a dense solid with $12$ nearest neighbors (fcc Cu/Ag/Au) or along close-packed atomic chains, cooperative multiple-scattering paths amplify the leading eigenvalue well past unity ($\rho(TG) \gtrsim 1$–$3$).

When $\rho(TG) \ge 1$, adding more orders $m$ in the Born/Neumann series **makes the error exponentially worse** — a dramatic behavior observed directly in the Au$_2$Sn/Au(111) benchmark in Chapter 3. Direct LU handles this automatically via Gaussian elimination, while matrix-free large clusters rely on **GMRES**, which converges even when $\rho(TG) > 1$ as long as eigenvalues of $A = I - TG$ stay bounded away from $0$ [@SaadSchultz1986]!

### Restarted Arnoldi GMRES with `MGS2` Orthogonalization and Givens Least Squares

The **Generalized Minimal Residual** (GMRES) method [@SaadSchultz1986] solves $A\mathbf{x} = \mathbf{b}$ (with $A = I - TG$) by finding, at step $k$ of each restart cycle, the approximate solution $\mathbf{x}_k = \mathbf{x}_0 + \mathbf{z}_k$ in the $k$-dimensional Krylov subspace

$$
\mathcal{K}_k(A, \mathbf{r}_0) = \operatorname{span}\{\mathbf{r}_0,\, A\mathbf{r}_0,\, \dots,\, A^{k-1}\mathbf{r}_0\},
\qquad \mathbf{r}_0 = \mathbf{b} - A\mathbf{x}_0,
$$ (eq-app-b-krylov)

that **minimizes the exact residual norm** $\|\mathbf{b} - A\mathbf{x}_k\|_2$.

**Step 1: Arnoldi process with selective `MGS2` (DGKS) re-orthogonalization.**
Set $\beta = \|\mathbf{r}_0\|_2$ and $\mathbf{v}_1 = \mathbf{r}_0/\beta$. For $j = 1, \dots, m$ (restart length $m$):

1. Compute $\mathbf{w} = A\mathbf{v}_j$ and record $\|\mathbf{w}\|_0 = \|\mathbf{w}\|_2$.
2. Pass 1 (vectorized Modified Gram–Schmidt against $V_j = [\mathbf{v}_1, \dots, \mathbf{v}_j]$):
   $$
   \mathbf{h}^{(1)} = V_j^\dagger \mathbf{w},
   \qquad \mathbf{H}_{1:j,\, j} \leftarrow \mathbf{h}^{(1)},
   \qquad \mathbf{w} \leftarrow \mathbf{w} - V_j \mathbf{h}^{(1)}.
   $$
3. Pass 2 (selective Daniel–Gragg–Kaufman–Stewart / `MGS2` re-orthogonalization, matching `src/pykkr/backends/cpu.py` line 114 and `gpu.py` line 171): if cancellation shrinks $\|\mathbf{w}\|_2 < \frac{1}{2}\|\mathbf{w}\|_0$, perform one correction pass:
   $$
   \mathbf{h}^{(2)} = V_j^\dagger \mathbf{w},
   \qquad \mathbf{H}_{1:j,\, j} \leftarrow \mathbf{H}_{1:j,\, j} + \mathbf{h}^{(2)},
   \qquad \mathbf{w} \leftarrow \mathbf{w} - V_j \mathbf{h}^{(2)}.
   $$
   This restores orthogonality to machine precision ($\|V_{j+1}^\dagger V_{j+1} - I\| \approx \epsilon_{\text{mach}}$) even when $A$ is strongly non-normal (such as at low kinetic energy or in `complex64` precision on GPU).
4. Set $h_{j+1, j} = \|\mathbf{w}\|_2$. If $h_{j+1, j} > \epsilon_{\text{brk}}\max(\|\mathbf{w}\|_0, 1)$, normalize $\mathbf{v}_{j+1} = \mathbf{w}/h_{j+1, j}$; otherwise, a *lucky breakdown* has reached an exact $A$-invariant subspace and the cycle terminates.

After $k$ steps, the orthonormal columns of $V_k \in \mathbb{C}^{n \times k}$ and upper Hessenberg matrix $\bar{H}_k \in \mathbb{C}^{(k+1)\times k}$ satisfy the exact **Arnoldi relation**:

$$
A V_k = V_{k+1} \bar{H}_k.
$$ (eq-app-b-arnoldi)

**Step 2: Transformation to a small $(k+1) \times k$ least-squares problem.**
Write $\mathbf{x}_k = \mathbf{x}_0 + V_k \mathbf{y}$ for $\mathbf{y} \in \mathbb{C}^k$. Because $V_{k+1}$ has orthonormal columns and $\mathbf{r}_0 = \beta \mathbf{v}_1 = V_{k+1}(\beta \mathbf{e}_1)$, the residual norm satisfies:

$$
\|\mathbf{b} - A\mathbf{x}_k\|_2
= \|\mathbf{r}_0 - A V_k \mathbf{y}\|_2
= \|V_{k+1}(\beta \mathbf{e}_1 - \bar{H}_k \mathbf{y})\|_2
= \|\beta \mathbf{e}_1 - \bar{H}_k \mathbf{y}\|_2.
$$ (eq-app-b-gmres-ls)

**Step 3: Incremental complex Givens QR factorization.**
To minimize $\|\beta \mathbf{e}_1 - \bar{H}_k \mathbf{y}\|_2$ cheaply at *every* step $j$ without recomputing a full QR factorization, apply unitary $2 \times 2$ complex Givens rotations acting on rows $(i, i+1)$:

$$
\Omega_i =
\begin{pmatrix} c_i & s_i \\ -s_i^* & c_i \end{pmatrix},
\qquad c_i \in \mathbb{R}, \quad s_i \in \mathbb{C}, \quad c_i^2 + |s_i|^2 = 1.
$$ (eq-app-b-givens-mat)

First apply all previous rotations $\Omega_1, \dots, \Omega_{j-1}$ to the new column $\bar{\mathbf{h}}_j$. Then choose $(c_j, s_j)$ to annihilate the subdiagonal entry $b = \bar{H}_{j+1, j}$ against $a = \bar{H}_{j, j}$ (exact formula from `_generate_givens` in `src/pykkr/backends/cpu.py`):

$$
\begin{aligned}
r &= \sqrt{|a|^2 + |b|^2}, \qquad c_j = \frac{|a|}{r}, \qquad s_j = \frac{a}{|a|}\,\frac{b^*}{r} \\
  &\quad \Big(c_j = 1,\; s_j = 0 \text{ if } b = 0;\quad c_j = 0,\; s_j = \tfrac{b^*}{|b|} \text{ if } a = 0\Big).
\end{aligned}
$$ (eq-app-b-givens-cs)

Direct multiplication verifies that the bottom entry cancels identically:

$$
-s_j^* a + c_j b = -\left(\frac{a^*}{|a|}\frac{b}{r}\right)a + \frac{|a|}{r}b = -\frac{|a|^2 b}{|a|r} + \frac{|a|b}{r} = 0.
$$ (eq-app-b-givens-check)

Applying the same rotations to the right-hand side vector $\mathbf{g}$ (initialized to $\mathbf{g} = \beta\mathbf{e}_1$) updates:

$$
g_j \leftarrow c_j g_j,
\qquad g_{j+1} \leftarrow -s_j^* g_j.
$$ (eq-app-b-givens-rhs)

After step $k$, $\bar{H}_k$ has been reduced to an upper-triangular block $R_k \in \mathbb{C}^{k \times k}$ over a row of zeros, so $\|\beta\mathbf{e}_1 - \bar{H}_k \mathbf{y}\|_2^2 = \|R_k \mathbf{y} - \mathbf{g}_{1:k}\|_2^2 + |g_{k+1}|^2$. Thus:

- The **exact minimal residual norm** is available for free at every iteration as $|g_{k+1}| / \|\mathbf{b}\|_2$ without forming $\mathbf{x}_k$.
- At convergence or restart $k = m$, back-substitution solves the tiny triangular system $R_k \mathbf{y} = \mathbf{g}_{1:k}$, updates $\mathbf{x} \leftarrow \mathbf{x} + V_k \mathbf{y}$, and checks the true residual $\|\mathbf{b} - A\mathbf{x}\|_2 / \|\mathbf{b}\|_2$ to guard against floating-point drift.

---

## Exact Axial Rotation–Translation (`R-T-R`) Factorization

Applying the dense propagator matrix $G$ directly requires storing $N(N-1)$ blocks of size $n_L \times n_L$, costing $O(N^2 \ell_{\max}^4)$ memory and FLOPs per matrix-vector product — and assembling those blocks directly via Eq. {eq}`eq-app-b-G-block` costs $O(N^2 \ell_{\max}^5)$! For $\ell_{\max} = 12$ ($n_L = 169$) and $N = 100$, one dense $G$ matrix alone would consume over $4.5\text{ GB}$ of complex128 memory. The exact **axial rotation–translation (`R-T-R`) factorization** breaks this wall completely.

### Wigner Rotation Matrices and Equivariance of $G(\mathbf{R})$

A proper 3D rotation $\mathbf{Q} \in SO(3)$ acts on spherical harmonics linearly within each fixed-$\ell$ shell (since rotations preserve the Laplacian and angular momentum $\ell^2$):

$$
Y_{\ell m'}(\mathbf{Q}^{-1}\hat{\mathbf{v}}) = \sum_{m=-\ell}^{\ell} W_{m m'}^{(\ell)}(\mathbf{Q})\, Y_{\ell m}(\hat{\mathbf{v}}),
\qquad
W_{m m'}^{(\ell)}(\mathbf{Q}) = \int_{S^2} Y_{\ell m}^*(\hat{\mathbf{v}})\, Y_{\ell m'}(\mathbf{Q}^{-1}\hat{\mathbf{v}})\, d\Omega.
$$ (eq-app-b-wigner-def)

The matrices $W^{(\ell)}(\mathbf{Q})$ are unitary representations of $SO(3)$ (Wigner $D$-matrices in the active rotation convention [@Edmonds1957]) and satisfy the group homomorphism $W(\mathbf{Q}_1 \mathbf{Q}_2) = W(\mathbf{Q}_1) W(\mathbf{Q}_2)$.

In `pykkr.operator.rtr.wigner_quad`, $W^{(\ell)}(\mathbf{Q})$ is evaluated to machine precision by tensor-product **Gauss–Legendre ($\cos\theta$) and uniform trapezoidal ($\phi$)** quadrature with $n = 2\ell_{\max} + 2$ polar nodes and $2n$ azimuthal nodes. Because the integrand $Y_{\ell m}^* Y_{\ell m'}$ is a polynomial of degree at most $2\ell_{\max}$ in $\cos\theta$ and trigonometric degree at most $2\ell_{\max}$ in $\phi$, this quadrature is **mathematically exact** up to rounding error.

Substituting Eq. {eq}`eq-app-b-wigner-def` into the propagator block {eq}`eq-app-b-G-block` and changing the Gaunt integration variable to $\hat{\mathbf{u}}' = \mathbf{Q}\hat{\mathbf{u}}$ (using rotational invariance of $d\Omega$) yields the exact **rotational equivariance law**:

$$
G(\mathbf{Q}\mathbf{R}) = W(\mathbf{Q})\, G(\mathbf{R})\, W(\mathbf{Q})^\dagger.
$$ (eq-app-b-G-equiv)

In particular, for a rotation about the $z$-axis by angle $\alpha$, $R_z(\alpha)^{-1}$ shifts $\phi \to \phi - \alpha$, so $W^{(\ell)}(R_z(\alpha))$ is strictly **diagonal**:

$$
W_{m m'}^{(\ell)}(R_z(\alpha)) = e^{-im\alpha}\, \delta_{m m'}.
$$ (eq-app-b-Rz-diag)

### Aligning a Bond with $\hat{\mathbf{z}}$ and the $\Delta m = 0$ Selection Rule

Let a bond vector $\mathbf{R}$ have spherical length $r = |\mathbf{R}|$, polar angle $\beta \in [0, \pi]$, and azimuthal angle $\alpha \in (-\pi, \pi]$, so that:

$$
\mathbf{R} = R_z(\alpha)\, R_y(\beta)\, (r\hat{\mathbf{z}}).
$$ (eq-app-b-bond-euler)

Define the bond-alignment unitary matrix $U \equiv W(R_z(\alpha) R_y(\beta))$. Applying Eq. {eq}`eq-app-b-G-equiv` factors the full propagator block into **rotate–translate–rotate**:

$$
G(\mathbf{R}) = U\, A(r)\, U^\dagger,
\qquad\text{where}\qquad
A(r) \equiv G(r\hat{\mathbf{z}}).
$$ (eq-app-b-rtr-factor)

Now evaluate $A(r) = G(r\hat{\mathbf{z}})$ directly from Eq. {eq}`eq-app-b-G-block`! Along the $+z$ axis ($\theta = 0$), every spherical harmonic with $m'' \ne 0$ vanishes identically because $P_{\ell''}^{m''}(1) = 0$ for $m'' \ne 0$:

$$
Y_{\ell'' m''}(\hat{\mathbf{z}}) = \sqrt{\frac{2\ell''+1}{4\pi}}\, \delta_{m'', 0}.
$$ (eq-app-b-Y-zhat)

By the Gaunt azimuthal rule $m'' = m' - m$, setting $m'' = 0$ forces the **exact $\Delta m = 0$ selection rule**: $m' = m$! Thus $A(r)$ is **strictly block-diagonal in $m$**:

$$
A_{\ell m,\, \ell' m'}(r) = \delta_{m m'}\, A_{\ell \ell'}^m(r),
\qquad
A_{\ell \ell'}^m(r) = \sum_{\ell'' = |\ell - \ell'|}^{\ell + \ell'} C_{\ell \ell' \ell''}^m\, h_{\ell''}^{(1)}(kr),
$$ (eq-app-b-axial-block)

where the geometry-independent coupling table (`pykkr.operator.rtr.axial_table`) is:

$$
C_{\ell \ell' \ell''}^m = 4\pi i\, i^{\ell''}\, \sqrt{\frac{2\ell''+1}{4\pi}}\, (-1)^m\, \mathcal{G}(\ell', m;\, \ell, -m;\, \ell'', 0).
$$ (eq-app-b-axial-table)

Furthermore, because $R_y(\beta) = R_x(-\pi/2)\, R_z(\beta)\, R_x(+\pi/2)$ (verified on the basis vectors: $\hat{\mathbf{x}} \mapsto \hat{\mathbf{x}} \mapsto \cos\beta\hat{\mathbf{x}} + \sin\beta\hat{\mathbf{y}} \mapsto \cos\beta\hat{\mathbf{x}} - \sin\beta\hat{\mathbf{z}}$), the group homomorphism turns the polar Wigner $d$-rotation into a **constant** matrix $W_0 \equiv W(R_x(-\pi/2))$ sandwiching a diagonal phase matrix:

$$
W(R_y(\beta)) = W_0\, \operatorname{diag}\!\big(e^{-im\beta}\big)\, W_0^\dagger,
\qquad
U = \operatorname{diag}\!\big(e^{-im\alpha}\big)\, W_0\, \operatorname{diag}\!\big(e^{-im\beta}\big)\, W_0^\dagger.
$$ (eq-app-b-Ry-factor)

This avoids computing $\beta$-dependent Wigner $d$-matrices for every bond! Every single bond uses the same tiny constant matrix $W_0$ and cheap 1D phase arrays $e^{-im\alpha}$ and $e^{-im\beta}$ (`ea` and `eb` in `rtr.py`).

### Proof of the $A^{-m} = A^m$ Symmetry

Replace $m \to -m$ in Eq. {eq}`eq-app-b-axial-table`. Using the Wigner $3j$ sign-flip identity $\begin{pmatrix} j_1 & j_2 & j_3 \\ -m_1 & -m_2 & -m_3 \end{pmatrix} = (-1)^{j_1 + j_2 + j_3} \begin{pmatrix} j_1 & j_2 & j_3 \\ m_1 & m_2 & m_3 \end{pmatrix}$ together with parity ($\ell + \ell' + \ell''$ even) and $(-1)^{-m} = (-1)^m$:

$$
C_{\ell \ell' \ell''}^{-m}
= 4\pi i\, i^{\ell''}\, \sqrt{\frac{2\ell''+1}{4\pi}}\, (-1)^{-m}\, \mathcal{G}(\ell', -m;\, \ell, m;\, \ell'', 0)
= C_{\ell \ell' \ell''}^m.
$$ (eq-app-b-Am-sym)

Hence $A_{\ell \ell'}^{-m}(r) = A_{\ell \ell'}^m(r)$ identically for every $\ell, \ell', m, r, k$! Storing and applying only $m \ge 0$ (folding $+m$ and $-m$ together into the same batched `einsum`/`torch.bmm` call, as in `src/pykkr/operator/rtr.py` lines 346–354 and `gpu.py` lines 315–317) **halves** both memory and axial translation FLOPs.

### Operation-Count Reduction: $O(\ell_{\max}^5) \to O(\ell_{\max}^3)$

Compare the cost per directed atom pair $(i, j)$ (with $p = N(N-1)$ total pairs):

| Step / Formulation | Dominant Scaling per Pair | Notes |
|---|---|---|
| Dense Gaunt-sum assembly | $O(\ell_{\max}^5)$ | $(\ell_{\max}+1)^4$ entries $\times$ $O(\ell_{\max})$ sum over $\ell''$ |
| Dense block matvec $G_{ij} x_j$ | $O(\ell_{\max}^4)$ | $n_L^2 = (\ell_{\max}+1)^4$ multiply-adds; $O(N^2 \ell_{\max}^4)$ storage |
| `R-T-R` constant $W_0$ rotations ($4\times$) | $4 \sum_{\ell=0}^{\ell_{\max}} (2\ell+1)^2 = O(\ell_{\max}^3)$ | Exact: $\frac{4}{3}(\ell_{\max}+1)(2\ell_{\max}+1)(2\ell_{\max}+3)$ |
| `R-T-R` axial $A^{|m|}$ (folded $\pm m$) | $2 \sum_{m=0}^{\ell_{\max}} (\ell_{\max}-m+1)^2 = O(\ell_{\max}^3)$ | Exact: $\frac{1}{3}(\ell_{\max}+1)(\ell_{\max}+2)(2\ell_{\max}+3)$ |
| `R-T-R` frame $W(\mathbf{Q}), W(\mathbf{Q})^\dagger$ | $O(\ell_{\max}^3 / N)$ per pair | Applied **once per atom**, not per pair! |

Thus `R-T-R` lowers the per-pair matvec complexity from $O(\ell_{\max}^4)$ (and $O(\ell_{\max}^5)$ assembly) to **$O(\ell_{\max}^3)$** — while remaining **algebraically exact** to machine precision!

### Why the Fixed Generic Frame $\mathbf{Q}$ Eliminates Polar Singularities

In spherical coordinates, the azimuth $\alpha = \operatorname{atan2}(R_y, R_x)$ becomes singular whenever a bond vector points along the $\pm z$ axis ($R_x = R_y = 0$, $\beta = 0$ or $\pi$) — which happens constantly in real crystals (e.g., interlayer bonds in fcc(001), hcp, CO adsorbates, and vertical chains!). While $\alpha$ is undefined at $\beta = 0$ and $\pi$, numerical rounding of $R_x, R_y \sim 10^{-16}$ can introduce arbitrary phase jumps or `NaN` gradients in automatic differentiation.

The fix in `pykkr.operator.rtr` is mathematically effortless. Choose a single fixed generic orthogonal matrix $\mathbf{Q} \in SO(3)$ whose poles do not align with any high-symmetry crystallographic axis:

$$
\mathbf{Q} = R_z(0.4123)\, R_x(0.7311)\, R_z(1.1291).
$$ (eq-app-b-frame-Q)

By equivariance {eq}`eq-app-b-G-equiv`, pre-rotating every bond vector into this frame $\mathbf{R}_q = \mathbf{Q}\mathbf{R}$ gives the exact global identity:

$$
G(\mathbf{R}) = W(\mathbf{Q})^\dagger\, G(\mathbf{Q}\mathbf{R})\, W(\mathbf{Q})
= W(\mathbf{Q})^\dagger\, U_q\, A(r)\, U_q^\dagger\, W(\mathbf{Q}),
$$ (eq-app-b-rtr-safe)

where $U_q = W(R_z(\alpha_q) R_y(\beta_q))$ uses the rotated bond's smooth angles $(\beta_q, \alpha_q)$. Because $W(\mathbf{Q})$ is independent of bond index, it is applied **once per atom** before gathering pairs, and $W(\mathbf{Q})^\dagger$ is applied **once per atom** after scatter-adding across pairs — keeping every bond cleanly away from the poles with essentially zero overhead and zero special-case branching!

---

## Separable Rehr–Albers Propagator

Even at $O(\ell_{\max}^3)$ per pair, exact `R-T-R` scales with $\ell_{\max}$ as the cube. At high kinetic energies ($E \gtrsim 500$–$1500\text{ eV}$), $\ell_{\max} \approx k R_{\text{MT}}$ grows to $15$–$30$, making exact path-by-path sums expensive. Rehr and Albers [@RehrAlbers1990; @RehrAlbers2000] observed that in the axial frame along $\mathbf{R} = r\hat{\mathbf{z}}$, the dimensionless parameter

$$
z \equiv \frac{i}{\rho} = \frac{i}{kr}
$$ (eq-app-b-ra-z)

is small whenever $|kr| \gg 1$, allowing the axial propagator $A_{\ell\ell'}^m(\rho)$ to be expanded in a **separable sum of low-rank modes** whose count depends only on the truncation order $N_{\text{RA}}$, *not* on $\ell_{\max}$.

### Polynomial Representation of Outgoing Spherical Hankel Functions

Every outgoing spherical Hankel function $h_\ell^{(1)}(\rho)$ is an exact finite polynomial in $z = i/\rho$ multiplying the outgoing spherical wave $e^{i\rho}/\rho$:

$$
h_\ell^{(1)}(\rho) = (-i)^{\ell+1}\, \frac{e^{i\rho}}{\rho}\, c_\ell(z),
\qquad
c_\ell(z) = \sum_{k=0}^{\ell} \frac{(\ell + k)!}{k!\,(\ell - k)!\, 2^k}\, z^k.
$$ (eq-app-b-bessel-poly)

**Proof by induction.**
- Base cases: $c_0(z) = 1$ gives $h_0^{(1)}(\rho) = -i e^{i\rho}/\rho$; $c_1(z) = 1 + z = 1 + i/\rho$ gives $(-i)^2 \frac{e^{i\rho}}{\rho}(1 + i/\rho) = -\frac{\rho + i}{\rho^2} e^{i\rho} = h_1^{(1)}(\rho)$. Exact!
- Inductive step: substitute Eq. {eq}`eq-app-b-bessel-poly` into the upward recurrence $h_{\ell+1}^{(1)} = \frac{2\ell+1}{\rho} h_\ell^{(1)} - h_{\ell-1}^{(1)}$. Dividing by $(-i)^{\ell+2} e^{i\rho}/\rho$ and using $i/\rho = z$ and $(-i)^{-2} = -1$ gives the reverse Bessel polynomial recurrence:
  $$
  c_{\ell+1}(z) = (2\ell + 1) z\, c_\ell(z) + c_{\ell-1}(z).
  $$ (eq-app-b-cl-rec)
  Comparing the coefficient of $z^k$ ($1 \le k \le \ell$) on the right-hand side:
  $$
  \frac{(2\ell+1)(\ell+k-1)!}{(k-1)!\,(\ell-k+1)!\,2^{k-1}} + \frac{(\ell-1+k)!}{k!\,(\ell-1-k)!\,2^k}
  = \frac{(\ell+k-1)!}{k!\,(\ell-k+1)!\,2^k}\Big[2k(2\ell+1) + (\ell-k)(\ell-k+1)\Big].
  $$
  Simplifying the bracket: $4k\ell + 2k + \ell^2 - 2k\ell + k^2 + \ell - k = (\ell + k)^2 + (\ell + k) = (\ell + k)(\ell + k + 1)$, which yields $\frac{(\ell + 1 + k)!}{k!\,(\ell + 1 - k)!\,2^k}$, matching $c_{\ell+1}(z)$ identically. $\square$

The first few polynomials (`pykkr.operator.rehr_albers.ra_bessel_poly`) are $c_0(z) = 1$, $c_1(z) = 1 + z$, $c_2(z) = 1 + 3z + 3z^2$, and $c_3(z) = 1 + 6z + 15z^2 + 15z^3$.

### Exact Closed-Form $m = 0$ Identity

We now prove the remarkable exact bilinear factorization of Rehr and Albers [@RehrAlbers1990] for the $m = 0$ axial block:

$$
A_{\ell \ell'}^0(\rho)
= \sqrt{(2\ell+1)(2\ell'+1)}\, \frac{e^{i\rho}}{\rho}
\sum_{\nu=0}^{\min(\ell, \ell')} \gamma_{\ell, \nu}^0(z)\, \gamma_{\ell', \nu}^0(z),
\qquad
\gamma_{\ell, \nu}^0(z) \equiv \frac{z^\nu}{\nu!}\, \frac{d^\nu c_\ell(z)}{dz^\nu}.
$$ (eq-app-b-ra-m0)

**Proof.**
1. Set $m = 0$ in Eq. {eq}`eq-app-b-axial-block` and substitute $h_{\ell''}^{(1)}(\rho) = (-i)^{\ell''+1} \frac{e^{i\rho}}{\rho} c_{\ell''}(z)$. Notice that $i \cdot i^{\ell''} \cdot (-i)^{\ell''+1} = i^{\ell''+1}(-i)^{\ell''+1} = +1$ identically for every $\ell''$!
2. Express the $m = 0$ spherical harmonics in terms of Legendre polynomials, $Y_{\ell 0}(\theta) = \sqrt{\frac{2\ell+1}{4\pi}} P_\ell(\cos\theta)$, giving:
   $$
   A_{\ell\ell'}^0(\rho)
   = \sqrt{(2\ell+1)(2\ell'+1)}\, \frac{e^{i\rho}}{\rho}
   \sum_{\ell''} a_{\ell\ell'}^{\ell''}\, c_{\ell''}(z),
   \qquad
   a_{\ell\ell'}^{\ell''} \equiv \frac{2\ell''+1}{2} \int_{-1}^{1} P_\ell(x) P_{\ell'}(x) P_{\ell''}(x)\, dx,
   $$
   where $P_\ell(x) P_{\ell'}(x) = \sum_{\ell''} a_{\ell\ell'}^{\ell''} P_{\ell''}(x)$ is the exact Legendre expansion of the product.
3. Observe that $c_\ell(z)$ is the **Laplace transform** of $P_\ell(1 + u)$! Using $P_\ell(1 + u) = \sum_{k=0}^\ell \frac{(\ell+k)!}{(k!)^2(\ell-k)!\,2^k} u^k$ and $\frac{1}{z}\int_0^\infty e^{-u/z} u^k\, du = k!\, z^k$ (for $\operatorname{Re} z > 0$, then analytically continued):
   $$
   \frac{1}{z} \int_0^\infty e^{-u/z}\, P_\ell(1 + u)\, du
   = \sum_{k=0}^\ell \frac{(\ell+k)!}{k!\,(\ell-k)!\,2^k}\, z^k = c_\ell(z).
   $$ (eq-app-b-ra-laplace)
4. Therefore, $\sum_{\ell''} a_{\ell\ell'}^{\ell''} c_{\ell''}(z) = \frac{1}{z} \int_0^\infty e^{-u/z} P_\ell(1+u) P_{\ell'}(1+u)\, du$.
5. For *any* two polynomials $f(u) = \sum_a f_a u^a$ and $g(u) = \sum_b g_b u^b$ with Laplace transforms $\tilde{f}(z) = \sum_a a! f_a z^a$ and $\tilde{g}(z) = \sum_b b! g_b z^b$, differentiate term by term:
   $$
   \frac{z^\nu}{\nu!} \frac{d^\nu \tilde{f}(z)}{dz^\nu} = \sum_{a \ge \nu} \binom{a}{\nu} a!\, f_a\, z^a.
   $$
   Multiply and sum over $\nu \ge 0$, then apply the **Chu–Vandermonde identity** $\sum_{\nu=0}^{\min(a,b)} \binom{a}{\nu}\binom{b}{\nu} = \binom{a+b}{a}$:
   $$
   \begin{aligned}
   \sum_{\nu=0}^{\infty} \left[\frac{z^\nu}{\nu!}\frac{d^\nu \tilde{f}}{dz^\nu}\right] \left[\frac{z^\nu}{\nu!}\frac{d^\nu \tilde{g}}{dz^\nu}\right]
   &= \sum_{a, b} f_a g_b\, z^{a+b}\, a!\, b!\, \binom{a+b}{a} \\
   &= \sum_{a, b} f_a g_b\, (a+b)!\, z^{a+b}
   = \frac{1}{z} \int_0^\infty e^{-u/z}\, f(u)\, g(u)\, du.
   \end{aligned}
   $$ (eq-app-b-ra-chu)
6. Setting $f = P_\ell(1+u)$ and $g = P_{\ell'}(1+u)$ (whose Laplace transforms are $c_\ell(z)$ and $c_{\ell'}(z)$) immediately yields Eq. {eq}`eq-app-b-ra-m0`! Notice the sum terminates automatically at $\nu = \min(\ell, \ell')$ because $c_\ell(z)$ has degree $\ell$. $\square$

In `src/pykkr/operator/rehr_albers.py`, `ra_m0_gamma(l, nu, z)` implements the exact polynomial sum $\gamma_{\ell,\nu}^0(z) = \sum_{k=\nu}^\ell \binom{k}{\nu} \frac{(\ell+k)!}{k!(\ell-k)!2^k} z^k$, matching `axial_table` to $5.5 \times 10^{-16}$.

### Triangular $(m, \nu)$ Mode Count and $O((kr)^{-N_{\text{RA}}})$ Truncation Scaling

In the general Rehr–Albers factorization for all azimuthal orders $m$, the axial block takes the exact separable form [@RehrAlbers1990]:

$$
A_{\ell\ell'}^m(\rho)
= \sqrt{(2\ell+1)(2\ell'+1)}\, \frac{e^{i\rho}}{\rho}
\sum_{\nu=0}^{\min(\ell,\ell') - |m|} \gamma_{\ell,\nu}^m(z)\, \gamma_{\ell',\nu}^m(z),
$$ (eq-app-b-ra-general)

where the leading asymptotic behavior of the factor $\gamma_{\ell,\nu}^m(z)$ as $|kr| \to \infty$ ($|z| = 1/|kr| \to 0$) is:

$$
\gamma_{\ell, \nu}^m(z) = O\!\big(z^{|m|/2 + \nu}\big)
\implies
\gamma_{\ell,\nu}^m(z)\, \gamma_{\ell',\nu}^m(z) = O\!\big(z^{|m| + 2\nu}\big) = O\!\big((kr)^{-(|m| + 2\nu)}\big).
$$ (eq-app-b-ra-scaling)

Truncating the expansion at **Rehr–Albers order** $N_{\text{RA}} \ge 1$ retains precisely the triangular set of modes satisfying:

$$
|m| + 2\nu < N_{\text{RA}}.
$$ (eq-app-b-ra-triangle)

Every omitted mode satisfies $|m| + 2\nu \ge N_{\text{RA}}$, so the leading truncation error scales strictly as **$O\big((kr)^{-N_{\text{RA}}}\big)$** (independent of $\ell_{\max}$!). For each $m \in \{-(N_{\text{RA}}-1), \dots, N_{\text{RA}}-1\}$, the number of retained $\nu$ terms is $K_m = \lfloor(N_{\text{RA}} - 1 - |m|)/2\rfloor + 1$. Summing over all $m$ gives the closed-form **triangular mode count**:

$$
Q(N_{\text{RA}}) = \sum_{|m| < N_{\text{RA}}} \left(\left\lfloor\frac{N_{\text{RA}} - 1 - |m|}{2}\right\rfloor + 1\right)
= \frac{N_{\text{RA}}(N_{\text{RA}} + 1)}{2}.
$$ (eq-app-b-ra-Q)

- Notice the exact **sum-of-modes** proof: each integer $s = |m| + 2\nu \in \{0, 1, \dots, N_{\text{RA}} - 1\}$ contributes exactly $s + 1$ pairs $(m, \nu)$ (for even $s$, $m = 0, \pm 2, \dots, \pm s$; for odd $s$, $m = \pm 1, \pm 3, \dots, \pm s$). Thus $Q = \sum_{s=0}^{N_{\text{RA}}-1} (s+1) = N_{\text{RA}}(N_{\text{RA}}+1)/2$.

| $N_{\text{RA}}$ | Modes added at $s = N_{\text{RA}} - 1$ | Total $Q = N_{\text{RA}}(N_{\text{RA}}+1)/2$ | Truncation error |
|---:|---|---:|---|
| $1$ | $(0, 0)$ | $1$ | $O((kr)^{-1})$ — curved-wave monopole |
| $2$ | $(\pm 1, 0)$ | $3$ | $O((kr)^{-2})$ |
| $3$ | $(0, 1),\, (\pm 2, 0)$ | $6$ | $O((kr)^{-3})$ — FEFF/MsSpec workhorse |
| $4$ | $(\pm 1, 1),\, (\pm 3, 0)$ | $10$ | $O((kr)^{-4})$ |
| $5$ | $(0, 2),\, (\pm 2, 1),\, (\pm 4, 0)$ | $15$ | $O((kr)^{-5})$ |
| $6$ | $(\pm 1, 2),\, (\pm 3, 1),\, (\pm 5, 0)$ | $21$ | $O((kr)^{-6})$ |

In `pykkr.operator.rehr_albers._truncate_axial_blocks`, for general $m \ge 0$ and complex $k$, each axial subblock $A^{m}[m:, m:]$ is truncated to its leading $K_m$ singular modes via SVD — achieving the optimal low-rank approximation at the exact triangular rank $Q(N_{\text{RA}})$ and becoming exact to machine precision once $N_{\text{RA}} \ge 2\ell_{\max} + 1$.

:::{note} Verified convergence scaling in `pykkr`
Evaluating `rehr_albers_block` against `g_blocks` for bond $\mathbf{R} = (2.2, 1.5, 3.1)\text{ bohr}$ at $\ell_{\max} = 4$ demonstrates the exact $(kr)^{-N_{\text{RA}}}$ slope when $|kr|$ doubles from $12$ to $24$:

| $|kr|$ | $N_{\text{RA}}=1$ | $N_{\text{RA}}=2$ | $N_{\text{RA}}=3$ | $N_{\text{RA}}=4$ | $N_{\text{RA}}=5$ |
|---:|---:|---:|---:|---:|---:|
| $3.0$ | $7.99\times 10^{-1}$ | $3.92\times 10^{-1}$ | $1.23\times 10^{-1}$ | $1.94\times 10^{-2}$ | $1.22\times 10^{-3}$ |
| $6.0$ | $8.74\times 10^{-1}$ | $6.07\times 10^{-1}$ | $2.52\times 10^{-1}$ | $4.28\times 10^{-2}$ | $3.27\times 10^{-3}$ |
| $12.0$ | $6.33\times 10^{-1}$ | $2.16\times 10^{-1}$ | $3.91\times 10^{-2}$ | $3.40\times 10^{-3}$ | $1.40\times 10^{-4}$ |
| $24.0$ | $3.44\times 10^{-1}$ | $5.52\times 10^{-2}$ | $4.82\times 10^{-3}$ | $2.07\times 10^{-4}$ | $4.20\times 10^{-6}$ |
| Ratio ($12\to 24$) | $1.84$ ($\approx 2^1$) | $3.91$ ($\approx 2^2$) | $8.11$ ($\approx 2^3$) | $16.4$ ($\approx 2^4$) | $33.3$ ($\approx 2^5$) |
:::

---

## Far-Field Asymptotic Limit and Surface Inner-Potential Refraction

Once the emitter-column wavefield $X$ has been solved from Eq. {eq}`eq-app-b-master`, we propagate the scattered outgoing partial waves from every atom $j$ to a macroscopic detector at position $\mathbf{r} = r\hat{\mathbf{k}}$ ($r \gg |\mathbf{R}_j|$) and account for refraction across the surface inner potential step $V_0$ [@Fadley2010; @Westphal2003; @Woodruff2007].

### Far-Field Asymptotic Expansion of $h_\ell^{(1)}(k|\mathbf{r} - \mathbf{R}_j|)$

Let $\mathbf{R}_j$ be measured relative to the emitter atom ($\mathbf{R}_{\text{em}} = \mathbf{0}$). Expanding the detector distance for $r \gg |\mathbf{R}_j|$:

$$
|\mathbf{r} - \mathbf{R}_j|
= r\sqrt{1 - \frac{2\hat{\mathbf{k}}\cdot\mathbf{R}_j}{r} + \frac{|\mathbf{R}_j|^2}{r^2}}
= r - \hat{\mathbf{k}}\cdot\mathbf{R}_j + O(r^{-1}),
\qquad
\widehat{\mathbf{r} - \mathbf{R}_j} = \hat{\mathbf{k}} + O(r^{-1}).
$$ (eq-app-b-far-dist)

From Eq. {eq}`eq-app-b-bessel-poly`, since $c_\ell(i/\rho) = 1 + O(\rho^{-1})$ as $|\rho| \to \infty$, the outgoing spherical Hankel function obeys the asymptotic limit:

$$
h_\ell^{(1)}(k|\mathbf{r} - \mathbf{R}_j|)
\xrightarrow{r \to \infty} (-i)^{\ell+1}\, \frac{e^{ikr}}{kr}\, e^{-ik\,\hat{\mathbf{k}}\cdot\mathbf{R}_j}.
$$ (eq-app-b-hankel-far)

In the $i^\ell$-absorbed basis of `pykkr`, each outgoing partial wave leaving atom $j$ carries the factor $i^{\ell+1} h_\ell^{(1)}(k|\mathbf{r} - \mathbf{R}_j|) Y_L(\widehat{\mathbf{r} - \mathbf{R}_j})$. Multiplying by Eq. {eq}`eq-app-b-hankel-far` cancels the phase factors $i^{\ell+1}(-i)^{\ell+1} = +1$ identically:

$$
i^{\ell+1}\, h_\ell^{(1)}(k|\mathbf{r} - \mathbf{R}_j|)\, Y_L(\widehat{\mathbf{r} - \mathbf{R}_j})
\xrightarrow{r \to \infty} \frac{e^{ikr}}{kr}\, e^{-ik\,\hat{\mathbf{k}}\cdot\mathbf{R}_j}\, Y_L(\hat{\mathbf{k}}).
$$ (eq-app-b-wave-far)

Summing coherently over all atoms $j$, all scattered angular momenta $L$, and all dipole-allowed emitter channels $L_F$ (using $\tau_{jL,\, i_{\text{em}} L_F} = X_{jL, L_F} t_{\ell_f}^{(i_{\text{em}})}$ from Eq. {eq}`eq-app-b-tau-emit-col`), and stripping the common spherical detector factor $e^{ikr}/(kr)$, we obtain the exact coherent **photoelectron diffraction amplitude** implemented in `pykkr.observables.ped.amplitudes_to_intensity`:

$$
f(m_i, \boldsymbol{\varepsilon}, \hat{\mathbf{k}})
= \sum_{L_F} S(m_i, L_F, \boldsymbol{\varepsilon})
\sum_{j=1}^{N} \mathrm{att}_j(\hat{\mathbf{k}})\, e^{-ik\,\hat{\mathbf{k}}\cdot(\mathbf{R}_j - \mathbf{R}_{\text{em}})}
\sum_{L} Y_L(\hat{\mathbf{k}})\, X_{jL, L_F}\, t_{\ell_f}^{0},
$$ (eq-app-b-ped-amp)

with incoherent summation over the degenerate initial core magnetic sublevels $m_i \in \{-\ell_i, \dots, \ell_i\}$ and orthogonal polarization states $\boldsymbol{\varepsilon}$ (e.g., two states for unpolarized light, one for linear or circular $\pm$ light):

$$
I(\hat{\mathbf{k}}) = \sum_{m_i, \boldsymbol{\varepsilon}} \big|f(m_i, \boldsymbol{\varepsilon}, \hat{\mathbf{k}})\big|^2.
$$ (eq-app-b-ped-int)

Here the surface escape-depth attenuation factor for an atom at depth $d_j \ge 0$ below the surface plane is $\mathrm{att}_j(\hat{\mathbf{k}}) = \exp(-\gamma d_j / \cos\theta)$ for $\cos\theta > 0$ (and $0$ for buried atoms at or below the horizon, $\cos\theta \le 0$), where $\gamma = \operatorname{Im} k = 1/(2\lambda)$.

### Dipole Source Weights with Complex Polarization and Condon–Shortley Phase

In the electric-dipole approximation, the photoemission matrix element from a core state $\phi_{n_i \ell_i m_i}(\mathbf{r}) = R_{n_i \ell_i}(r) Y_{\ell_i m_i}(\hat{\mathbf{r}})$ into an outgoing continuum partial wave $i^{\ell_f} R_{k \ell_f}(r) Y_{\ell_f m_f}(\hat{\mathbf{r}})$ under photon polarization vector $\boldsymbol{\varepsilon} \in \mathbb{C}^3$ is proportional to $\langle \ell_f m_f | \boldsymbol{\varepsilon}\cdot\mathbf{r} | \ell_i m_i \rangle$. Expanding $\boldsymbol{\varepsilon}\cdot\hat{\mathbf{r}}$ in rank-$1$ Condon–Shortley spherical harmonics:

$$
Y_{1, -1}(\hat{\mathbf{r}}) = \sqrt{\frac{3}{8\pi}}\,(x - iy),
\qquad
Y_{1, 0}(\hat{\mathbf{r}}) = \sqrt{\frac{3}{4\pi}}\,z,
\qquad
Y_{1, +1}(\hat{\mathbf{r}}) = -\sqrt{\frac{3}{8\pi}}\,(x + iy).
$$ (eq-app-b-y1)

Direct expansion verifies the **exact complex-linear dipole identity**:

$$
\boldsymbol{\varepsilon}\cdot\hat{\mathbf{r}}
= \varepsilon_x x + \varepsilon_y y + \varepsilon_z z
= \frac{4\pi}{3} \sum_{M=-1}^{1} Y_{1, M}(\hat{\mathbf{r}})\, \tilde{Y}_{1, M}(\boldsymbol{\varepsilon}),
$$ (eq-app-b-dipole-exp)

where the **linear** spherical polarization components (`_spherical_dipole_components` in `src/pykkr/observables/ped.py`) are:

$$
\tilde{Y}_{1, -1}(\boldsymbol{\varepsilon}) = \sqrt{\frac{3}{8\pi}}\,(\varepsilon_x + i\varepsilon_y),
\qquad
\tilde{Y}_{1, 0}(\boldsymbol{\varepsilon}) = \sqrt{\frac{3}{4\pi}}\,\varepsilon_z,
\qquad
\tilde{Y}_{1, +1}(\boldsymbol{\varepsilon}) = -\sqrt{\frac{3}{8\pi}}\,(\varepsilon_x - i\varepsilon_y).
$$ (eq-app-b-ytilde)

:::{warning} Why $\tilde{Y}_{1, M}(\boldsymbol{\varepsilon})$ is **not** $Y_{1, M}^*(\boldsymbol{\varepsilon})$ for circular light!
For **real** linear polarization vectors $\boldsymbol{\varepsilon} \in \mathbb{R}^3$, $\tilde{Y}_{1, M}(\boldsymbol{\varepsilon}) = Y_{1, M}^*(\boldsymbol{\varepsilon})$ identically. However, for **circular** polarization $\boldsymbol{\varepsilon}_\pm = (\mathbf{e}_1 \pm i\mathbf{e}_2)/\sqrt{2}$ (used in circular dichroism, CDAD), the dipole operator $\boldsymbol{\varepsilon}\cdot\mathbf{r}$ is **linear** (not antilinear) in $\boldsymbol{\varepsilon}$! Applying complex conjugation would swap the helicity of the $y$-component ($\varepsilon_y^* = -\varepsilon_y$) and invert the sign of the CDAD asymmetry. Defining $\tilde{Y}_{1, M}(\boldsymbol{\varepsilon})$ explicitly via Eq. {eq}`eq-app-b-ytilde` keeps Eq. {eq}`eq-app-b-dipole-exp` exact for both real and complex polarizations!
:::

Evaluating the angular integral with the Condon–Shortley conversion $Y_{\ell_f m_f}^* = (-1)^{m_f} Y_{\ell_f, -m_f}$ and dropping the overall $4\pi/3$ constant yields the exact `pykkr` dipole source weights (`source_weights` in `src/pykkr/observables/ped.py`):

$$
S(m_i, L_F, \boldsymbol{\varepsilon})
= i^{\ell_f}\, R_{\ell_f}\, (-1)^{m_f}\,
\mathcal{G}(\ell_f, -m_f;\, 1, M;\, \ell_i, m_i)\,
\tilde{Y}_{1, M}(\boldsymbol{\varepsilon}),
\qquad M = m_f - m_i, \quad |M| \le 1,
$$ (eq-app-b-source-weights)

where $R_{\ell_f} = \int_0^\infty r^3 R_{k \ell_f}(r) R_{n_i \ell_i}(r)\, dr$ is the radial dipole matrix element (derived analytically for the hydrogenic $1s \to kp$ case in Appendix {ref}`app-a-radial`).

### Exact Snell's Law Refraction Across the Surface Inner Potential $V_0$

As the photoelectron leaves the crystal into vacuum, it crosses an attractive surface potential step of height $V_0 > 0$ (typically $V_0 \approx 8$–$15\text{ eV}$ for metals, corresponding to $V_{\text{con}} = -V_0$ relative to the vacuum level). Assuming the surface is planar and translationally invariant in the $(x, y)$ plane (surface normal along $\hat{\mathbf{z}}$):

**1. Conservation of parallel wavevector.** Because the potential step $V(z)$ depends only on $z$, Noether's theorem enforces exact conservation of the lateral momentum component $\mathbf{k}_\parallel = (k_x, k_y)$:

$$
k_{\text{int}}\, \sin\theta_{\text{int}} = k_{\text{ext}}\, \sin\theta_{\text{ext}}.
$$ (eq-app-b-kpar)

**2. Conservation of total energy.** The kinetic energy outside the crystal is $E_{\text{ext}} = k_{\text{ext}}^2$ (in Ry, with $\hbar = 1, 2m_e = 1$), while inside the attractive well it is larger by $V_0$:

$$
E_{\text{int}} = E_{\text{ext}} + V_0 = k_{\text{int}}^2
\implies k_{\text{int}} = \sqrt{E_{\text{ext}} + V_0},
\qquad k_{\text{ext}} = \sqrt{E_{\text{ext}}}.
$$ (eq-app-b-e-int)

**3. Snell's law for photoelectrons.** Substituting Eq. {eq}`eq-app-b-e-int` into Eq. {eq}`eq-app-b-kpar` yields:

$$
\sin\theta_{\text{int}}
= \sin\theta_{\text{ext}}\, \sqrt{\frac{E_{\text{ext}}}{E_{\text{ext}} + V_0}},
$$ (eq-app-b-snell)

which matches `pykkr.observables.ped.refract_angles` identically (with any unit ratio $E_{\text{ext}}/(E_{\text{ext}} + V_0)$ invariant between Ry and eV).

Since $V_0 > 0$, we have $\sqrt{E_{\text{ext}}/(E_{\text{ext}} + V_0)} < 1$, so $\theta_{\text{int}} < \theta_{\text{ext}}$: electrons bend *away* from the normal as they exit the crystal (equivalently, when tracing a detector direction $\theta_{\text{ext}}$ back into the solid, $\theta_{\text{int}}$ tilts closer to the surface normal). Conversely, electrons emerging inside the solid at polar angles beyond the critical angle $\theta_c = \arcsin\!\sqrt{E_{\text{ext}}/(E_{\text{ext}} + V_0)}$ undergo total internal reflection and cannot escape into vacuum.
