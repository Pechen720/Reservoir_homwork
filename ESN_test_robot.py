# ============================================================
# Golgi + Conceptor ESN for System ID (NARX) + MPC surrogate
#   - TRUE plant is now NARX with regime-dependent STRUCTURE (memory/delay)
#   - Explicit per-regime conceptor collection
#   - Metrics:
#       Track_RMSE / Switch_RMSE / u_RMS / u_TV / OpenLoop_RMSE
#   - Saves all plots + summary CSV into OUTPUT_DIR
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Output config
# --------------------------
OUTPUT_DIR = "./mpc_surrogate_outputs3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_fig(fig, filename, dpi=220):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print("Saved:", path)

def save_csv(rows, header, filename="summary_metrics.csv"):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    print("Saved:", path)

# --------------------------
# Basic utils
# --------------------------
def rmse(a, b):
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    return float(np.sqrt(np.mean((a - b) ** 2)))

def safe_softmax(logits):
    logits = np.asarray(logits, dtype=float)
    logits = logits - np.max(logits)
    ex = np.exp(logits)
    return ex / (np.sum(ex) + 1e-12)

def total_variation(u):
    u = np.asarray(u).reshape(-1)
    if u.size < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(u))))

def switch_window_rmse(y, r, phase_id, window=80, start_idx=0):
    """
    RMSE in windows around regime boundaries: [b-window, b+window], averaged over boundaries.
    y, r: (T+1,)
    phase_id: (T,)
    """
    y = np.asarray(y).reshape(-1)
    r = np.asarray(r).reshape(-1)
    phase_id = np.asarray(phase_id).reshape(-1)
    T = phase_id.size

    boundaries = np.where(np.diff(phase_id) != 0)[0] + 1
    boundaries = boundaries[boundaries >= start_idx]

    vals = []
    for b in boundaries:
        l = max(1, b - window)
        rr = min(T, b + window)
        vals.append(rmse(y[l:rr+1], r[l:rr+1]))
    return float(np.mean(vals)) if vals else float("nan")

# --------------------------
# Reference
# --------------------------
def reference_signal(t):
    return 0.8 * np.sin(2*np.pi*0.01*t) + 0.4 * np.sin(2*np.pi*0.03*t + 0.5)

# --------------------------
# TRUE NARX plant (NEW INTERFACE)
# --------------------------
def true_plant_step(y, y1, y2, u, u1, u2, regime, rng=None):
    """
    Regime-dependent NARX-like plant with different structure per regime.
      y  = y(t)
      y1 = y(t-1)
      y2 = y(t-2)
      u  = u(t)
      u1 = u(t-1)
      u2 = u(t-2)
    """
    noise = 0.0 if rng is None else 0.01 * rng.standard_normal()
    reg = int(regime)

    if reg == 0:
        # A: saturating + mild cubic, moderate control authority
        y_next = (
            0.88 * y
            + 0.25 * np.tanh(1.6 * y)
            + 0.55 * u
            - 0.015 * (y ** 3)
            + noise
        )

    elif reg == 1:
        # B: deadzone/relay-like nonlinearity + input nonlinearity (qualitatively distinct)
        dead = 0.25
        if y > dead:
            rel = 1.0
        elif y < -dead:
            rel = -1.0
        else:
            rel = 0.0

        y_next = (
            0.70 * y
            + 0.35 * rel
            + 0.35 * u
            - 0.08 * np.tanh(2.0 * u)
            + noise
        )

    elif reg == 2:
        # C: explicit 2nd-order memory (depends strongly on y(t-1), y(t-2)), weaker input
        # (near-oscillatory AR2 behavior)
        y_next = (
            1.15 * y
            - 0.35 * y1
            + 0.10 * y2
            + 0.25 * u
            + 0.10 * np.tanh(1.2 * y1)
            + noise
        )

    else:
        # D: input-delay dominated (u(t-2)) + near-unstable linear part, stabilized by clipping
        y_next = (
            1.03 * y
            - 0.08 * y1
            + 0.55 * u2
            + 0.12 * np.tanh(1.4 * y)
            + noise
        )

    return float(np.clip(y_next, -2.5, 2.5))

# --------------------------
# Reservoir / Conceptor / RLS
# --------------------------
class ReservoirBase:
    def __init__(self, N=200, input_dim=2, rho_init=2.0, sparsity=0.08,
                 leak_rate=0.25, golgi_beta=3.5, golgi_gamma=0.06,
                 seed=42, use_golgi=True):
        self.N = int(N)
        self.input_dim = int(input_dim)
        self.rho_init = float(rho_init)
        self.sparsity = float(sparsity)
        self.leak_rate = float(leak_rate)
        self.golgi_beta = float(golgi_beta)
        self.golgi_gamma = float(golgi_gamma)
        self.use_golgi = bool(use_golgi)

        rng = np.random.default_rng(seed)

        W = rng.standard_normal((self.N, self.N))
        keep = (rng.random((self.N, self.N)) < self.sparsity)
        W *= keep

        curr_rho = self._spectral_radius(W)
        tries = 0
        while (not np.isfinite(curr_rho)) or curr_rho < 1e-12:
            tries += 1
            if tries > 10:
                W = np.eye(self.N) * 1e-3
                curr_rho = self._spectral_radius(W)
                break
            W = rng.standard_normal((self.N, self.N))
            keep = (rng.random((self.N, self.N)) < self.sparsity)
            W *= keep
            curr_rho = self._spectral_radius(W)

        self.W = (W / curr_rho) * self.rho_init
        self.W_in = rng.standard_normal((self.N, self.input_dim)) * 0.5

        self.x = np.zeros((self.N, 1), dtype=float)
        self.g = 0.0
        self.eff_rho_history = []

    @staticmethod
    def _spectral_radius(W):
        vals = np.linalg.eigvals(W)
        return float(np.max(np.abs(vals)))

    def reset_state(self):
        self.x[:] = 0.0
        self.g = 0.0
        self.eff_rho_history = []

    def step(self, u_vec):
        u = np.asarray(u_vec, dtype=float).reshape(self.input_dim, 1)
        pre_act = self.W @ self.x + self.W_in @ u
        if not np.all(np.isfinite(pre_act)):
            pre_act = np.nan_to_num(pre_act, nan=0.0, posinf=1e6, neginf=-1e6)

        if self.use_golgi:
            pot = float(np.mean(np.abs(pre_act)))
            self.g = (1 - self.golgi_gamma) * self.g + self.golgi_gamma * pot
            gain = 1.0 / (1.0 + self.golgi_beta * self.g)
        else:
            gain = 1.0

        self.eff_rho_history.append(self.rho_init * gain)

        update = np.tanh(gain * self.W @ self.x + self.W_in @ u)
        self.x = (1 - self.leak_rate) * self.x + self.leak_rate * update

        if not np.all(np.isfinite(self.x)):
            self.x = np.nan_to_num(self.x, nan=0.0, posinf=1.0, neginf=-1.0)
        return self.x

def compute_conceptor(X, aperture=30.0):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 1:
        N = X.shape[0] if X.ndim == 2 else 1
        return np.zeros((N, N), dtype=float)

    T = max(1, X.shape[1])
    R = (X @ X.T) / T
    R = np.nan_to_num(R, nan=0.0, posinf=1e6, neginf=-1e6)

    alpha_sq_inv = (1.0 / float(aperture)) ** 2
    A = R + alpha_sq_inv * np.eye(R.shape[0]) + 1e-8 * np.eye(R.shape[0])
    C = R @ np.linalg.inv(A)
    C = np.nan_to_num(C, nan=0.0, posinf=1.0, neginf=-1.0)
    return C

class RLSReadout:
    def __init__(self, input_dim, lambda_reg=0.995, delta=350.0):
        self.N = int(input_dim)
        self.w = np.zeros((1, self.N), dtype=float)
        self.P = np.eye(self.N, dtype=float) * float(delta)
        self.lam = float(lambda_reg)

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(self.N, 1)
        return float(self.w @ x)

    def update(self, x, y_target, training=True):
        x = np.asarray(x, dtype=float).reshape(self.N, 1)
        y_pred = float(self.w @ x)
        if training:
            y_t = float(np.asarray(y_target, dtype=float))
            Px = self.P @ x
            denom = self.lam + float(x.T @ Px)
            if (not np.isfinite(denom)) or abs(denom) < 1e-12:
                denom = 1e-12
            k = Px / denom
            err = y_t - y_pred
            self.w = self.w + (err * k.T)
            self.P = (self.P - k @ (x.T @ self.P)) / self.lam
            self.P = np.nan_to_num(self.P, nan=0.0, posinf=1e6, neginf=-1e6)
            self.w = np.nan_to_num(self.w, nan=0.0, posinf=1e6, neginf=-1e6)
        return y_pred

# --------------------------
# FIX: Explicit per-regime conceptor collection (now uses NARX plant too)
# --------------------------
def collect_conceptors_by_regime(res_template, steps_per_regime=700, aperture=30.0, seed=123):
    """
    Collect conceptors by running the TRUE NARX plant in each regime separately.
    Ensures each regime has sufficient samples -> no empty stacks.
    """
    rng = np.random.default_rng(seed)
    K = 4
    conceptors = []

    for reg in range(K):
        res_k = ReservoirBase(
            N=res_template.N, input_dim=res_template.input_dim,
            rho_init=res_template.rho_init, sparsity=res_template.sparsity,
            leak_rate=res_template.leak_rate, golgi_beta=res_template.golgi_beta, golgi_gamma=res_template.golgi_gamma,
            seed=1000 + reg, use_golgi=res_template.use_golgi
        )
        res_k.W = res_template.W.copy()
        res_k.W_in = res_template.W_in.copy()
        res_k.reset_state()

        # NARX histories
        y, y1, y2 = 0.0, 0.0, 0.0
        u, u1, u2 = 0.0, 0.0, 0.0

        X_list = []
        for t in range(steps_per_regime):
            u = float(rng.uniform(-1.0, 1.0))
            # Reservoir sees [current y, current u]
            x = res_k.step([y, u])
            X_list.append(x)

            # Plant update uses histories
            y_next = true_plant_step(y, y1, y2, u, u1, u2, reg, rng=rng)

            # shift histories
            y2, y1, y = y1, y, y_next
            u2, u1 = u1, u

        X = np.hstack(X_list)
        conceptors.append(compute_conceptor(X, aperture=aperture))

    return np.array(conceptors, dtype=float)

# --------------------------
# MPC choose u (beam search) using surrogate predictions
# --------------------------
def mpc_choose_u(current_y, current_state_x, res, rls, conceptors, belief,
                 t, H=12, u_grid=None, u_penalty=0.02,
                 use_conceptor=True, beta_evidence=200.0, smooth_factor=0.92):

    if u_grid is None:
        u_grid = np.linspace(-1.0, 1.0, 7)

    K = 4

    def apply_conceptor(x_raw, belief_local):
        if (not use_conceptor) or (conceptors is None):
            return x_raw, belief_local
        evidence = np.zeros(K, dtype=float)
        for i in range(K):
            x_proj = conceptors[i] @ x_raw
            evidence[i] = float(np.mean((x_raw - x_proj) ** 2))
        weights = safe_softmax(-beta_evidence * evidence)
        bel_new = smooth_factor * belief_local + (1 - smooth_factor) * weights
        bel_new = bel_new / (np.sum(bel_new) + 1e-12)

        C_eff = np.zeros((res.N, res.N), dtype=float)
        for i in range(K):
            C_eff += bel_new[i] * conceptors[i]
        return (C_eff @ x_raw), bel_new

    x0 = current_state_x.copy()
    g0 = float(res.g)

    beam_width = 20
    beam = [(0.0, float(current_y), x0, g0, belief.copy(), [])]

    for h in range(H):
        new_beam = []
        r_next = reference_signal(t + h + 1)
        for cost_so_far, y_sim, x_sim, g_sim, bel_sim, seq in beam:
            for u in u_grid:
                uvec = np.array([y_sim, u], dtype=float).reshape(res.input_dim, 1)
                pre_act = res.W @ x_sim + res.W_in @ uvec
                pre_act = np.nan_to_num(pre_act, nan=0.0, posinf=1e6, neginf=-1e6)

                if res.use_golgi:
                    pot = float(np.mean(np.abs(pre_act)))
                    g_new = (1 - res.golgi_gamma) * g_sim + res.golgi_gamma * pot
                    gain = 1.0 / (1.0 + res.golgi_beta * g_new)
                else:
                    g_new = g_sim
                    gain = 1.0

                update = np.tanh(gain * pre_act)
                x_new = (1 - res.leak_rate) * x_sim + res.leak_rate * update
                x_new = np.nan_to_num(x_new, nan=0.0, posinf=1.0, neginf=-1.0)

                x_used, bel_new = apply_conceptor(x_new, bel_sim)
                y_pred_next = rls.predict(x_used)

                stage = (y_pred_next - r_next) ** 2 + u_penalty * (float(u) ** 2)
                new_beam.append((cost_so_far + stage, y_pred_next, x_new, g_new, bel_new, seq + [float(u)]))

        new_beam.sort(key=lambda z: z[0])
        beam = new_beam[:beam_width]

    best_seq = beam[0][-1]
    return float(best_seq[0]) if best_seq else 0.0

# --------------------------
# Open-loop surrogate metric (fixed u, self-rollout y_hat)
# --------------------------
def open_loop_surrogate_rmse(result_dict, horizon=400, start_t=None,
                            beta_evidence=200.0, smooth_factor=0.92):
    y_true = np.asarray(result_dict["y_true"]).reshape(-1)  # (T+1,)
    u = np.asarray(result_dict["u"]).reshape(-1)            # (T,)
    T = u.size

    warmup = int(result_dict.get("warmup", 0))
    use_conceptor = bool(result_dict.get("use_conceptor", False))
    conceptors = result_dict.get("_conceptors", None)

    res_tr = result_dict["_res"]
    rls_tr = result_dict["_rls"]

    if start_t is None:
        start_t = max(warmup, int(0.55 * T))
    start_t = int(np.clip(start_t, warmup, T - 2))

    H = int(min(horizon, T - start_t - 1))
    if H < 20:
        return float("nan")

    res_eval = ReservoirBase(
        N=res_tr.N, input_dim=res_tr.input_dim,
        rho_init=res_tr.rho_init, sparsity=res_tr.sparsity,
        leak_rate=res_tr.leak_rate, golgi_beta=res_tr.golgi_beta, golgi_gamma=res_tr.golgi_gamma,
        seed=999, use_golgi=res_tr.use_golgi
    )
    res_eval.W = res_tr.W.copy()
    res_eval.W_in = res_tr.W_in.copy()
    res_eval.reset_state()

    K = 4
    belief = np.ones(K, dtype=float) / K

    y_hat = np.zeros(H + 1, dtype=float)
    y_hat[0] = float(y_true[start_t])

    for k in range(H):
        t = start_t + k
        x_raw = res_eval.step([y_hat[k], float(u[t])])

        if use_conceptor and conceptors is not None:
            E = np.zeros(K, dtype=float)
            for i in range(K):
                x_proj = conceptors[i] @ x_raw
                E[i] = float(np.mean((x_raw - x_proj) ** 2))
            w = safe_softmax(-beta_evidence * E)
            belief = smooth_factor * belief + (1 - smooth_factor) * w
            belief = belief / (np.sum(belief) + 1e-12)

            C_eff = np.zeros((res_eval.N, res_eval.N), dtype=float)
            for i in range(K):
                C_eff += belief[i] * conceptors[i]
            x_used = C_eff @ x_raw
        else:
            x_used = x_raw

        y_hat[k+1] = float(rls_tr.predict(x_used))

    y_ref = y_true[start_t:start_t + H + 1]
    return rmse(y_hat[1:], y_ref[1:])

# --------------------------
# Experiment runner
# --------------------------
def run_experiment(name, use_golgi=True, use_conceptor=True,
                   T_total=2600, N_neurons=240,
                   rho_init=2.2, sparsity=0.08, leak_rate=0.25,
                   golgi_beta=3.5, golgi_gamma=0.06,
                   aperture=30.0, conceptor_steps_per_regime=800,
                   rls_lambda=0.995, rls_delta=400.0,
                   warmup_random_steps=400,
                   beta_evidence=200.0, smooth_factor=0.92,
                   mpc_H=12, u_grid=None, u_penalty=0.02,
                   seed=42):

    rng = np.random.default_rng(seed)

    # regime schedule (TRUE plant only)
    phase_id = np.zeros(T_total, dtype=int)
    L = T_total // 4
    phase_id[L:2*L] = 1
    phase_id[2*L:3*L] = 2
    phase_id[3*L:] = 3

    y_true = np.zeros(T_total + 1, dtype=float)
    u_applied = np.zeros(T_total, dtype=float)
    r_ref = np.zeros(T_total + 1, dtype=float)

    # NARX histories (for the TRUE plant)
    y1, y2 = 0.0, 0.0
    u1, u2 = 0.0, 0.0

    res = ReservoirBase(
        N=N_neurons, input_dim=2, rho_init=rho_init, sparsity=sparsity,
        leak_rate=leak_rate, golgi_beta=golgi_beta, golgi_gamma=golgi_gamma,
        seed=seed, use_golgi=use_golgi
    )
    rls = RLSReadout(input_dim=N_neurons, lambda_reg=rls_lambda, delta=rls_delta)

    if u_grid is None:
        u_grid = np.linspace(-1.0, 1.0, 7)

    # ---- Warmup: random exploration, train surrogate
    for t in range(warmup_random_steps):
        u = float(rng.uniform(-1.0, 1.0))
        u_applied[t] = u
        r_ref[t+1] = reference_signal(t+1)

        reg = phase_id[t]
        x_raw = res.step([y_true[t], u])

        y_next = true_plant_step(
            y=float(y_true[t]), y1=float(y1), y2=float(y2),
            u=float(u), u1=float(u1), u2=float(u2),
            regime=reg, rng=rng
        )

        # train one-step surrogate
        rls.update(x_raw, y_target=y_next, training=True)
        y_true[t+1] = y_next

        # shift histories
        y2, y1 = y1, float(y_true[t])
        u2, u1 = u1, u

    # ---- Conceptors
    conceptors = None
    if use_conceptor:
        conceptors = collect_conceptors_by_regime(
            res_template=res,
            steps_per_regime=conceptor_steps_per_regime,
            aperture=aperture,
            seed=123
        )

    K = 4
    belief = np.ones(K, dtype=float) / K
    belief_hist = np.zeros((T_total, K), dtype=float) if use_conceptor else None

    # ---- MPC phase
    for t in range(warmup_random_steps, T_total):
        r_ref[t+1] = reference_signal(t+1)
        reg = phase_id[t]

        u = mpc_choose_u(
            current_y=y_true[t],
            current_state_x=res.x.copy(),
            res=res,
            rls=rls,
            conceptors=conceptors,
            belief=belief,
            t=t,
            H=mpc_H,
            u_grid=u_grid,
            u_penalty=u_penalty,
            use_conceptor=use_conceptor,
            beta_evidence=beta_evidence,
            smooth_factor=smooth_factor
        )
        u_applied[t] = u

        x_raw = res.step([y_true[t], u])

        if use_conceptor:
            evidence = np.zeros(K, dtype=float)
            for i in range(K):
                x_proj = conceptors[i] @ x_raw
                evidence[i] = float(np.mean((x_raw - x_proj) ** 2))
            weights = safe_softmax(-beta_evidence * evidence)
            belief = smooth_factor * belief + (1 - smooth_factor) * weights
            belief = belief / (np.sum(belief) + 1e-12)
            belief_hist[t, :] = belief

            C_eff = np.zeros((N_neurons, N_neurons), dtype=float)
            for i in range(K):
                C_eff += belief[i] * conceptors[i]
            x_used = C_eff @ x_raw
        else:
            x_used = x_raw

        y_next = true_plant_step(
            y=float(y_true[t]), y1=float(y1), y2=float(y2),
            u=float(u), u1=float(u1), u2=float(u2),
            regime=reg, rng=rng
        )
        y_true[t+1] = y_next

        # online update surrogate on filtered (or raw) state
        rls.update(x_used, y_target=y_next, training=True)

        # shift histories
        y2, y1 = y1, float(y_true[t])
        u2, u1 = u1, u

    # ---- Metrics
    tracking_rmse = rmse(y_true[1:], r_ref[1:])
    u_rms = float(np.sqrt(np.mean(u_applied**2)))
    sw_rmse = switch_window_rmse(y_true, r_ref, phase_id, window=90, start_idx=warmup_random_steps)
    u_tv = total_variation(u_applied[warmup_random_steps:])

    out_tmp = dict(
        y_true=y_true, u=u_applied, warmup=warmup_random_steps,
        use_conceptor=use_conceptor, _res=res, _rls=rls, _conceptors=conceptors
    )
    ol_rmse = open_loop_surrogate_rmse(out_tmp, horizon=450, start_t=None,
                                      beta_evidence=beta_evidence, smooth_factor=smooth_factor)

    return dict(
        name=name,
        phase_id=phase_id,
        y_true=y_true,
        u=u_applied,
        r=r_ref,
        rho_eff=np.asarray(res.eff_rho_history, dtype=float)[:T_total],
        belief=belief_hist,
        warmup=warmup_random_steps,
        use_conceptor=use_conceptor,
        _res=res,
        _rls=rls,
        _conceptors=conceptors,
        metrics=dict(
            tracking_rmse=tracking_rmse,
            switch_rmse=sw_rmse,
            u_rms=u_rms,
            u_tv=u_tv,
            openloop_rmse=ol_rmse
        )
    )

# --------------------------
# Plot helpers
# --------------------------
def plot_tracking(res_dict):
    y = res_dict["y_true"]
    r = res_dict["r"]
    phase_id = res_dict["phase_id"]
    boundaries = np.where(np.diff(phase_id) != 0)[0] + 1

    fig, ax = plt.subplots(1, 1, figsize=(15, 4))
    ax.plot(r, "--", linewidth=2, label="Reference r(t)")
    ax.plot(y, linewidth=2, label="True output y(t)")
    for b in boundaries:
        ax.axvline(b, linestyle=":", linewidth=2, alpha=0.7)
    ax.set_title(f"Tracking (MPC): {res_dict['name']}")
    ax.set_xlabel("t")
    ax.set_ylabel("y / r")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    plt.tight_layout()
    return fig

def plot_control(res_dict):
    u = res_dict["u"]
    phase_id = res_dict["phase_id"]
    boundaries = np.where(np.diff(phase_id) != 0)[0] + 1

    fig, ax = plt.subplots(1, 1, figsize=(15, 3))
    ax.plot(u, linewidth=1.8, label="u(t)")
    for b in boundaries:
        ax.axvline(b, linestyle=":", linewidth=2, alpha=0.7)
    ax.set_title(f"Control u(t): {res_dict['name']}")
    ax.set_xlabel("t")
    ax.set_ylabel("u")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    plt.tight_layout()
    return fig

def plot_rho(res_dict):
    rho = res_dict["rho_eff"]
    phase_id = res_dict["phase_id"]
    boundaries = np.where(np.diff(phase_id) != 0)[0] + 1

    fig, ax = plt.subplots(1, 1, figsize=(15, 3))
    ax.plot(rho, linewidth=1.7, label="rho_eff")
    ax.axhline(1.0, linestyle="--", linewidth=1.2, label="critical=1")
    for b in boundaries:
        ax.axvline(b, linestyle=":", linewidth=2, alpha=0.7)
    ax.set_title(f"Effective rho: {res_dict['name']}")
    ax.set_xlabel("t")
    ax.set_ylabel("rho_eff")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    plt.tight_layout()
    return fig

def plot_belief(res_dict):
    belief = res_dict["belief"]
    if belief is None:
        return None
    phase_id = res_dict["phase_id"]
    boundaries = np.where(np.diff(phase_id) != 0)[0] + 1
    labels = ["Regime A", "Regime B", "Regime C", "Regime D"]

    fig, ax = plt.subplots(1, 1, figsize=(15, 4))
    for k in range(4):
        ax.plot(belief[:, k], linewidth=2, label=labels[k])
    for b in boundaries:
        ax.axvline(b, linestyle=":", linewidth=2, alpha=0.7)
    ax.set_title(f"Belief: {res_dict['name']}")
    ax.set_xlabel("t")
    ax.set_ylabel("Probability")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right")
    plt.tight_layout()
    return fig

def plot_summary_table(results_list):
    header = ["Model", "Track_RMSE", "Switch_RMSE", "u_RMS", "u_TV", "OpenLoop_RMSE"]
    rows = []
    for r in results_list:
        m = r["metrics"]
        rows.append([
            r["name"],
            f"{m['tracking_rmse']:.4f}",
            f"{m['switch_rmse']:.4f}",
            f"{m['u_rms']:.4f}",
            f"{m['u_tv']:.4f}",
            f"{m['openloop_rmse']:.4f}",
        ])

    fig, ax = plt.subplots(1, 1, figsize=(14, 2.7))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=header, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.6)
    ax.set_title("Summary Metrics (NARX plant)", pad=10)
    plt.tight_layout()
    return fig, header, rows

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    common = dict(
        T_total=2600,
        N_neurons=240,
        rho_init=2.2,
        sparsity=0.08,
        leak_rate=0.25,
        golgi_beta=3.5,
        golgi_gamma=0.06,
        aperture=30.0,
        conceptor_steps_per_regime=800,
        rls_lambda=0.995,
        rls_delta=400.0,
        warmup_random_steps=400,
        beta_evidence=200.0,
        smooth_factor=0.92,
        mpc_H=12,
        u_grid=np.linspace(-1.0, 1.0, 7),
        u_penalty=0.02,
        seed=42
    )

    variants = [
        ("FULL (Golgi+Conceptor)", True, True),
        ("NO_GOLGI (Conceptor only)", False, True),
        ("NO_CONCEPTOR (Golgi only)", True, False),
        ("BASE (Plain ESN surrogate)", False, False),
    ]

    results = []
    for name, use_golgi, use_conceptor in variants:
        print("\nRunning:", name)
        out = run_experiment(name=name, use_golgi=use_golgi, use_conceptor=use_conceptor, **common)
        m = out["metrics"]
        print(
            f"  Track_RMSE={m['tracking_rmse']:.4f} | "
            f"Switch_RMSE={m['switch_rmse']:.4f} | "
            f"u_RMS={m['u_rms']:.4f} | "
            f"u_TV={m['u_tv']:.4f} | "
            f"OpenLoop_RMSE={m['openloop_rmse']:.4f}"
        )
        results.append(out)

    # CSV
    csv_header = ["Model", "Track_RMSE", "Switch_RMSE", "u_RMS", "u_TV", "OpenLoop_RMSE"]
    csv_rows = []
    for r in results:
        m = r["metrics"]
        csv_rows.append([
            r["name"].replace(",", ";"),
            f"{m['tracking_rmse']:.6f}",
            f"{m['switch_rmse']:.6f}",
            f"{m['u_rms']:.6f}",
            f"{m['u_tv']:.6f}",
            f"{m['openloop_rmse']:.6f}",
        ])
    save_csv(csv_rows, csv_header, "summary_metrics.csv")

    # Figures per variant
    for i, r in enumerate(results):
        key = r["name"].split()[0].lower()

        fig1 = plot_tracking(r)
        save_fig(fig1, f"{i+1:02d}_tracking_{key}.png")
        plt.close(fig1)

        fig2 = plot_control(r)
        save_fig(fig2, f"{i+1:02d}_control_{key}.png")
        plt.close(fig2)

        fig3 = plot_rho(r)
        save_fig(fig3, f"{i+1:02d}_rho_{key}.png")
        plt.close(fig3)

        fig4 = plot_belief(r)
        if fig4 is not None:
            save_fig(fig4, f"{i+1:02d}_belief_{key}.png")
            plt.close(fig4)

    figT, header, rows = plot_summary_table(results)
    save_fig(figT, "05_summary_table.png")
    plt.close(figT)

    print("\nAll done. Saved to:", os.path.abspath(OUTPUT_DIR))
