"""
Kolmogorov Forward Equation (Fokker-Planck Equation) — Three Solution Methods
==============================================================================

For an Itô diffusion:  dX_t = μ(X_t, t) dt + σ(X_t, t) dW_t

The KFE for the probability density p(x, t) is:

    ∂p/∂t = -∂/∂x [μ(x,t) · p] + (1/2) ∂²/∂x² [σ²(x,t) · p]

We demonstrate three approaches:
  1. Finite Difference Method (explicit scheme)
  2. Analytical solution (Ornstein-Uhlenbeck process)
  3. Monte Carlo histogram estimation
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


# ============================================================================
# Define the SDE: Ornstein-Uhlenbeck process
#   dX_t = θ(μ_ou - X_t) dt + σ dW_t
#
# This has a known analytical transition density (Gaussian), making it
# ideal for validating numerical methods.
# ============================================================================

THETA = 1.0      # mean-reversion speed
MU_OU = 0.0      # long-run mean
SIGMA = 0.5      # volatility
X0 = 1.0         # initial condition  p(x, 0) = δ(x - X0)
T_FINAL = 2.0    # final time


def drift(x):
    """Drift coefficient μ(x) = θ(μ_ou - x)."""
    return THETA * (MU_OU - x)


def diffusion_coeff():
    """Diffusion coefficient σ (constant for O-U)."""
    return SIGMA


# ============================================================================
# METHOD 1: Finite Difference (Explicit Scheme)
# ============================================================================

def solve_kfe_finite_difference(x_min=-4, x_max=4, Nx=400, Nt=10000):
    """
    Solve the KFE using an explicit finite difference scheme.
    
    Discretises:
      ∂p/∂t = -∂/∂x [μ(x) p] + (1/2) ∂²/∂x² [σ² p]
    
    on a uniform grid with forward Euler in time, central differences in space.
    
    Returns
    -------
    x : spatial grid
    p : probability density at t = T_FINAL
    """
    dx = (x_max - x_min) / Nx
    dt = T_FINAL / Nt
    x = np.linspace(x_min, x_max, Nx + 1)

    # Stability check (CFL-like condition for parabolic PDE)
    D = 0.5 * SIGMA**2
    cfl = D * dt / dx**2
    if cfl > 0.5:
        raise ValueError(
            f"Scheme unstable: D·dt/dx² = {cfl:.3f} > 0.5. "
            "Increase Nt or Nx."
        )

    # Initial condition: approximate delta function as narrow Gaussian
    sigma_ic = 2 * dx   # width of the initial bump
    p = np.exp(-0.5 * ((x - X0) / sigma_ic)**2) / (sigma_ic * np.sqrt(2 * np.pi))
    p /= np.trapezoid(p, x)  # normalise

    # Pre-compute drift on grid
    mu = drift(x)

    # Time-stepping (explicit Euler)
    for _ in range(Nt):
        # Advection term: -∂/∂x [μ p]  using central differences
        flux = mu * p
        advection = np.zeros_like(p)
        advection[1:-1] = -(flux[2:] - flux[:-2]) / (2 * dx)

        # Diffusion term: (1/2) ∂²/∂x² [σ² p]  using central differences
        Dp = D * p
        diffusion = np.zeros_like(p)
        diffusion[1:-1] = (Dp[2:] - 2 * Dp[1:-1] + Dp[:-2]) / dx**2

        p = p + dt * (advection + diffusion)

        # Absorbing boundary conditions
        p[0] = 0.0
        p[-1] = 0.0

        # Re-normalise to prevent drift (optional but improves accuracy)
        total = np.trapezoid(p, x)
        if total > 0:
            p /= total

    return x, p


# ============================================================================
# METHOD 2: Analytical Solution (Ornstein-Uhlenbeck transition density)
# ============================================================================

def solve_kfe_analytical(x_grid):
    """
    Exact transition density for the O-U process:
    
        X_t | X_0 ~ N(mean_t, var_t)
    
    where:
        mean_t = μ_ou + (X_0 - μ_ou) e^{-θt}
        var_t  = σ²/(2θ) (1 - e^{-2θt})
    """
    mean_t = MU_OU + (X0 - MU_OU) * np.exp(-THETA * T_FINAL)
    var_t = (SIGMA**2 / (2 * THETA)) * (1 - np.exp(-2 * THETA * T_FINAL))

    p_exact = norm.pdf(x_grid, loc=mean_t, scale=np.sqrt(var_t))
    return p_exact, mean_t, var_t


# ============================================================================
# METHOD 3: Monte Carlo Histogram Estimation
# ============================================================================

def solve_kfe_monte_carlo(x_grid, n_paths=200_000, n_steps=2000):
    """
    Simulate the SDE using Euler-Maruyama and estimate the density
    at t = T_FINAL via a kernel density estimate (histogram).
    
    dX = θ(μ_ou - X) dt + σ dW
    """
    dt = T_FINAL / n_steps
    sqrt_dt = np.sqrt(dt)

    X = np.full(n_paths, X0)

    for _ in range(n_steps):
        dW = np.random.randn(n_paths) * sqrt_dt
        X = X + drift(X) * dt + SIGMA * dW

    # Build histogram-based density estimate
    dx = x_grid[1] - x_grid[0]
    counts, bin_edges = np.histogram(X, bins=len(x_grid),
                                     range=(x_grid[0], x_grid[-1]),
                                     density=True)
    # Centre the bins to match x_grid
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    return bin_centres, counts


# ============================================================================
# Run all three methods and compare
# ============================================================================

def main():
    print("=" * 65)
    print("Kolmogorov Forward Equation — Ornstein-Uhlenbeck Process")
    print(f"  dX = {THETA}·({MU_OU} - X) dt + {SIGMA} dW,   X₀ = {X0}")
    print(f"  Solving for p(x, T) at T = {T_FINAL}")
    print("=" * 65)

    # --- Method 1: Finite Difference ---
    print("\n[1] Finite Difference (explicit scheme) ...")
    x_fd, p_fd = solve_kfe_finite_difference()
    print(f"    Grid: {len(x_fd)} points,  ∫p dx ≈ {np.trapezoid(p_fd, x_fd):.6f}")

    # --- Method 2: Analytical ---
    print("\n[2] Analytical solution ...")
    p_exact, mean_t, var_t = solve_kfe_analytical(x_fd)
    print(f"    Mean = {mean_t:.4f},  Variance = {var_t:.4f}")
    print(f"    Std  = {np.sqrt(var_t):.4f}")

    # --- Method 3: Monte Carlo ---
    print("\n[3] Monte Carlo (200k paths, Euler-Maruyama) ...")
    x_mc, p_mc = solve_kfe_monte_carlo(x_fd)
    print(f"    Histogram bins: {len(x_mc)}")

    # --- Error analysis ---
    # Interpolate FD solution onto the exact grid for comparison
    from scipy.interpolate import interp1d
    fd_interp = interp1d(x_fd, p_fd, kind='linear', fill_value=0,
                         bounds_error=False)
    L2_fd = np.sqrt(np.trapezoid((fd_interp(x_fd) - p_exact)**2, x_fd))
    print(f"\n  L² error (Finite Diff vs Analytical): {L2_fd:.6f}")

    mc_interp = interp1d(x_mc, p_mc, kind='linear', fill_value=0,
                         bounds_error=False)
    L2_mc = np.sqrt(np.trapezoid((mc_interp(x_fd) - p_exact)**2, x_fd))
    print(f"  L² error (Monte Carlo  vs Analytical): {L2_mc:.6f}")

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left panel: all three densities
    ax = axes[0]
    ax.plot(x_fd, p_exact, 'k-', lw=2.5, label='Analytical (exact)')
    ax.plot(x_fd, p_fd, 'b--', lw=1.8, label='Finite Difference')
    ax.plot(x_mc, p_mc, 'r-', alpha=0.6, lw=1.5, label='Monte Carlo')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('p(x, T)', fontsize=12)
    ax.set_title(f'KFE Solution at T = {T_FINAL}', fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xlim(-3, 3)
    ax.grid(True, alpha=0.3)

    # Right panel: errors
    ax2 = axes[1]
    err_fd = np.abs(fd_interp(x_fd) - p_exact)
    err_mc = np.abs(mc_interp(x_fd) - p_exact)
    ax2.semilogy(x_fd, err_fd, 'b-', lw=1.5, label='|FD − Exact|')
    ax2.semilogy(x_fd, np.maximum(err_mc, 1e-10), 'r-', alpha=0.6,
                 lw=1.5, label='|MC − Exact|')
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('Absolute Error', fontsize=12)
    ax2.set_title('Error Comparison', fontsize=13)
    ax2.legend(fontsize=11)
    ax2.set_xlim(-3, 3)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/kfe_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Plot saved to kfe_comparison.png")


if __name__ == '__main__':
    main()
