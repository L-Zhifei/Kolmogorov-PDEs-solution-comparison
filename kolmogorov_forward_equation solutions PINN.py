"""
Physics-Informed Neural Network (PINN) for the Kolmogorov Forward Equation
==========================================================================

Two implementations:
  1. NumPy demo (runs anywhere) — shows the method works but converges slowly
  2. PyTorch version (production) — uses autograd for proper convergence

For the O-U process:  dX = θ(μ - X) dt + σ dW

KFE (Fokker-Planck):  ∂p/∂t = -∂/∂x[μ(x)·p] + D·∂²p/∂x²

The PINN approach:
  ┌──────────────────────────────────────────────────────────────────┐
  │  1. Represent p(x,t) as a neural network  p_θ(x, t)            │
  │  2. Compute derivatives ∂p/∂t, ∂p/∂x, ∂²p/∂x² via autograd    │
  │  3. Define loss = w₁·L_PDE + w₂·L_IC + w₃·L_BC + w₄·L_norm    │
  │     where L_PDE = ||PDE residual||²  at collocation points      │
  │           L_IC  = ||p(x,0) - p₀(x)||²                          │
  │           L_BC  = ||p(±∞,t)||²                                  │
  │           L_norm = (∫p dx - 1)²                                 │
  │  4. Minimise loss w.r.t. network weights θ using Adam           │
  └──────────────────────────────────────────────────────────────────┘

Requires: pip install torch    (for the PyTorch version)
"""

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# ============================================================================
# SDE Parameters
# ============================================================================
THETA = 1.0       # mean-reversion speed
MU_OU = 0.0       # long-run mean
SIGMA = 0.5       # volatility
X0    = 1.0       # initial state
T_FIN = 2.0       # final time
D     = 0.5 * SIGMA**2  # diffusion coefficient


def ou_exact(x, t):
    """Analytical transition density of the O-U process."""
    mean = MU_OU + (X0 - MU_OU) * np.exp(-THETA * t)
    var  = (SIGMA**2 / (2*THETA)) * (1 - np.exp(-2*THETA * t))
    return norm.pdf(x, loc=mean, scale=np.sqrt(var))


# ============================================================================
#  PyTorch Implementation (production quality)
# ============================================================================

def run_pytorch_pinn():
    """
    Full PINN with PyTorch autograd.
    
    Architecture:
        (x, t) → [64 tanh] → [64 tanh] → [64 tanh] → [1 softplus] → p
    
    Autograd computes ∂p/∂t, ∂p/∂x, ∂²p/∂x² exactly and efficiently,
    and backpropagates the PDE residual loss through all of these.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- Network definition ---
    class FokkerPlanckNet(nn.Module):
        def __init__(self, n_hidden=64, n_layers=3):
            super().__init__()
            layers = [nn.Linear(2, n_hidden), nn.Tanh()]
            for _ in range(n_layers - 1):
                layers += [nn.Linear(n_hidden, n_hidden), nn.Tanh()]
            layers += [nn.Linear(n_hidden, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, x, t):
            inp = torch.cat([x, t], dim=1)
            return torch.nn.functional.softplus(self.net(inp))

    model = FokkerPlanckNet(n_hidden=64, n_layers=3).to(device)
    print(f"  Model parameters: "
          f"{sum(p.numel() for p in model.parameters())}")

    # --- Sampling functions ---
    def sample_pde(N):
        x = torch.empty(N, 1, device=device).uniform_(-4, 4)
        t = torch.empty(N, 1, device=device).uniform_(0.01, T_FIN)
        x.requires_grad_(True)
        t.requires_grad_(True)
        return x, t

    def sample_ic(N):
        x = torch.empty(N, 1, device=device).uniform_(-3, 3)
        x.requires_grad_(False)
        return x

    def sample_bc(N):
        x = torch.cat([torch.full((N//2, 1), -4.0, device=device),
                        torch.full((N//2, 1),  4.0, device=device)])
        t = torch.empty(N, 1, device=device).uniform_(0, T_FIN)
        return x, t

    # --- Loss function ---
    def compute_loss(model):
        # PDE residual
        x, t = sample_pde(2000)
        p = model(x, t)

        # First derivatives via autograd
        dp_dt = torch.autograd.grad(p, t, torch.ones_like(p),
                                     create_graph=True)[0]
        dp_dx = torch.autograd.grad(p, x, torch.ones_like(p),
                                     create_graph=True)[0]
        # Second derivative
        d2p_dx2 = torch.autograd.grad(dp_dx, x, torch.ones_like(dp_dx),
                                       create_graph=True)[0]

        mu = THETA * (MU_OU - x)
        # KFE: ∂p/∂t + ∂/∂x[μ·p] - D·∂²p/∂x² = 0
        # ∂/∂x[μ·p] = μ'p + μ·∂p/∂x  with μ' = -θ
        residual = dp_dt + (-THETA)*p + mu*dp_dx - D*d2p_dx2
        L_pde = torch.mean(residual**2)

        # Initial condition
        x_ic = sample_ic(500)
        t_ic = torch.zeros_like(x_ic)
        p_ic = model(x_ic, t_ic)
        sigma_ic = 0.15
        target = torch.exp(-0.5*((x_ic - X0)/sigma_ic)**2) / (
            sigma_ic * np.sqrt(2*np.pi))
        L_ic = torch.mean((p_ic - target)**2)

        # Boundary conditions
        x_bc, t_bc = sample_bc(400)
        p_bc = model(x_bc, t_bc)
        L_bc = torch.mean(p_bc**2)

        # Normalisation
        x_norm = torch.linspace(-4, 4, 300, device=device).unsqueeze(1)
        L_norm = torch.tensor(0.0, device=device)
        for t_val in [0.5, 1.0, 1.5, 2.0]:
            t_n = torch.full_like(x_norm, t_val)
            p_n = model(x_norm, t_n).squeeze()
            integral = torch.trapezoid(p_n, x_norm.squeeze())
            L_norm = L_norm + (integral - 1.0)**2
        L_norm = L_norm / 4

        total = 1.0*L_pde + 20.0*L_ic + 10.0*L_bc + 5.0*L_norm
        return total, L_pde.item(), L_ic.item(), L_bc.item(), L_norm.item()

    # --- Training ---
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000,
                                                 gamma=0.5)
    history = []

    for epoch in range(1, 8001):
        optimizer.zero_grad()
        loss, Lp, Li, Lb, Ln = compute_loss(model)
        loss.backward()
        optimizer.step()
        scheduler.step()

        history.append((epoch, loss.item(), Lp, Li, Lb, Ln))

        if epoch % 500 == 0 or epoch == 1:
            print(f"  Epoch {epoch:5d} | Loss {loss.item():.6f} "
                  f"PDE={Lp:.3e} IC={Li:.3e} BC={Lb:.3e} Norm={Ln:.3e}")

    # --- Evaluate ---
    model.eval()
    x_eval = np.linspace(-3, 3, 500)
    with torch.no_grad():
        x_t = torch.tensor(x_eval, dtype=torch.float32, device=device
                           ).unsqueeze(1)

        results = {}
        for t_val in [0.3, 0.8, 1.5, 2.0]:
            t_t = torch.full_like(x_t, t_val)
            p_nn = model(x_t, t_t).squeeze().cpu().numpy()
            # Normalise
            intg = np.trapezoid(p_nn, x_eval)
            if intg > 0: p_nn /= intg
            results[t_val] = p_nn

    return x_eval, results, history


# ============================================================================
#  NumPy Implementation (demo — runs without PyTorch)
# ============================================================================

def run_numpy_pinn():
    """
    Simplified PINN using Random Fourier Features + squared output.
    
    p(x,t) = [Σ w_j cos(ω_j·[x,t] + b_j)]²
    
    Only 300 weights are trained (the RFF frequencies are fixed).
    Gradients are computed analytically via chain rule.
    """
    rng = np.random.default_rng(42)
    nf = 300
    omega = rng.normal(0, 1.25, (2, nf))
    bias = rng.uniform(0, 2*np.pi, nf)
    w = rng.normal(0, 0.01, nf)

    def evaluate(x, t, w_vec):
        inp = np.column_stack([x, t])
        phase = inp @ omega + bias
        c = np.cos(phase)
        s = -np.sin(phase)
        phi_x = s * omega[0]
        phi_t = s * omega[1]
        phi_xx = -c * omega[0]**2

        f = c @ w_vec
        fx = phi_x @ w_vec
        ft = phi_t @ w_vec
        fxx = phi_xx @ w_vec

        p = f**2
        return p, 2*f*ft, 2*f*fx, 2*(fx**2 + f*fxx), f, c, phi_x, phi_t, phi_xx

    def loss_grad(w_vec):
        xp = rng.uniform(-4, 4, 800)
        tp = rng.uniform(0.01, T_FIN, 800)
        xi = rng.uniform(-3, 3, 300)
        xb = np.concatenate([np.full(80, -4.0), np.full(80, 4.0)])
        tb = rng.uniform(0, T_FIN, 160)

        # PDE
        p, pt, px, pxx, f, phi, phx, pht, phxx = evaluate(xp, tp, w_vec)
        mu = THETA*(MU_OU - xp)
        res = pt + (-THETA)*p + mu*px - D*pxx
        Lp = np.mean(res**2)

        # Gradient of PDE loss
        dp_dw = 2*f[:,None]*phi
        dpt_dw = 2*((phi_t:=pht)@w_vec)[:,None]*phi + 2*f[:,None]*pht
        dpx_dw = 2*((phi_x:=phx)@w_vec)[:,None]*phi + 2*f[:,None]*phx
        fx_val = phx@w_vec
        fxx_val = phxx@w_vec
        dpxx_dw = 2*(2*fx_val[:,None]*phx + fxx_val[:,None]*phi + f[:,None]*phxx)
        dres = dpt_dw+(-THETA)*dp_dw+mu[:,None]*dpx_dw-D*dpxx_dw
        gp = (2/len(xp))*(res[:,None]*dres).sum(0)

        # IC
        p0,_,_,_,f0,phi0,_,_,_ = evaluate(xi, np.zeros(len(xi)), w_vec)
        sig = 0.15
        tgt = np.exp(-0.5*((xi-X0)/sig)**2)/(sig*np.sqrt(2*np.pi))
        d0 = p0-tgt; Li = np.mean(d0**2)
        gi = (2/len(xi))*(d0[:,None]*(2*f0[:,None]*phi0)).sum(0)

        # BC
        pb,_,_,_,fb,phib,_,_,_ = evaluate(xb, tb, w_vec)
        Lb = np.mean(pb**2)
        gb = (2/len(xb))*(pb[:,None]*(2*fb[:,None]*phib)).sum(0)

        total = 1.0*Lp + 20.0*Li + 10.0*Lb
        grad = 1.0*gp + 20.0*gi + 10.0*gb
        return total, Lp, Li, Lb, grad

    # Adam
    m = np.zeros(nf); v = np.zeros(nf)
    history = []

    for ep in range(1, 3001):
        L, Lp, Li, Lb, g = loss_grad(w)
        gn = np.linalg.norm(g)
        if gn > 5: g *= 5/gn
        m = 0.9*m+0.1*g; v = 0.999*v+0.001*g**2
        mh = m/(1-0.9**ep); vh = v/(1-0.999**ep)
        w -= 3e-3 * mh/(np.sqrt(vh)+1e-8)
        history.append((ep, L, Lp, Li, Lb))
        if ep % 500 == 0 or ep == 1:
            print(f"  Epoch {ep:5d} | Loss {L:.5f} "
                  f"PDE={Lp:.3e} IC={Li:.3e} BC={Lb:.3e}")

    # Evaluate
    xe = np.linspace(-3, 3, 500)
    results = {}
    for tv in [0.3, 0.8, 1.5, 2.0]:
        pn = evaluate(xe, np.full(500, tv), w)[0]
        ig = np.trapezoid(pn, xe)
        if ig > 0: pn /= ig
        results[tv] = pn

    return xe, results, history


# ============================================================================
#  Main — run whichever is available
# ============================================================================

def main():
    print("=" * 70)
    print("  PINN for Kolmogorov Forward Equation (Fokker-Planck)")
    print("  O-U process: dX = θ(μ-X)dt + σdW")
    print("=" * 70)

    try:
        import torch
        print("\n  PyTorch found — using autograd PINN (recommended)\n")
        xe, results, history = run_pytorch_pinn()
        method_name = "PyTorch PINN"
    except ImportError:
        print("\n  PyTorch not found — using NumPy RFF PINN (demo)\n")
        print("  For best results: pip install torch\n")
        xe, results, history = run_numpy_pinn()
        method_name = "NumPy RFF PINN"

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'PINN Solution of KFE ({method_name})', fontsize=14, y=1.01)

    # (a) Loss curve
    ax = axes[0, 0]
    ax.semilogy([h[0] for h in history], [h[1] for h in history],
                'b-', lw=0.6, alpha=0.7)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Total Loss')
    ax.set_title('(a) Training Loss'); ax.grid(True, alpha=0.3)

    # (b) Loss components
    ax = axes[0, 1]
    ax.semilogy([h[0] for h in history], [h[2] for h in history],
                lw=0.6, label='PDE')
    ax.semilogy([h[0] for h in history], [h[3] for h in history],
                lw=0.6, label='IC')
    ax.semilogy([h[0] for h in history], [h[4] for h in history],
                lw=0.6, label='BC')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Component Loss')
    ax.set_title('(b) Loss Components'); ax.legend(); ax.grid(True, alpha=0.3)

    # (c) Final density comparison
    ax = axes[1, 0]
    pex = ou_exact(xe, T_FIN)
    pnn = results[2.0]
    ax.plot(xe, pex, 'k-', lw=2.5, label='Exact (analytical)')
    ax.plot(xe, pnn, 'r--', lw=2, label='PINN')
    L2 = np.sqrt(np.trapezoid((pnn - pex)**2, xe))
    ax.set_xlabel('x'); ax.set_ylabel('p(x, T)')
    ax.set_title(f'(c) Density at T={T_FIN}  (L² err = {L2:.4f})')
    ax.legend(); ax.set_xlim(-3, 3); ax.grid(True, alpha=0.3)
    print(f"\n  L² error at T={T_FIN}: {L2:.6f}")

    # (d) Time evolution
    ax = axes[1, 1]
    for tv, col in zip([0.3, 0.8, 1.5, 2.0],
                       ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']):
        ax.plot(xe, ou_exact(xe, tv), '-', color=col, lw=2,
                label=f'Exact t={tv}')
        ax.plot(xe, results[tv], '--', color=col, lw=1.5)
    ax.set_xlabel('x'); ax.set_ylabel('p(x, t)')
    ax.set_title('(d) Evolution (solid=exact, dashed=PINN)')
    ax.legend(fontsize=9, ncol=2); ax.set_xlim(-3, 3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('pinn_kfe_solution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot saved to pinn_kfe_solution.png")


if __name__ == '__main__':
    main()
