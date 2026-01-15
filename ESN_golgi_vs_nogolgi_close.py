import numpy as np
import matplotlib.pyplot as plt

import brainpy as bp
import brainpy.math as bm


# ============================================================
# Golgi-ESN / Standard ESN
#   - Train: teacher forcing on NARMA10 (input=[u_t, y_t])
#   - Test : closed-loop free-running (input=[u_t, yhat_t])
#   - Shock: during test, scale u_t by shock_scale in a window
# ============================================================
class GolgiESN(bp.DynamicalSystem):
  def __init__(self, num_in, num_rec, num_out,
               rho_init=1.2,
               leak_rate=0.25,
               golgi_beta=3.5,
               golgi_gamma=0.06,
               in_connectivity=0.1,
               rec_connectivity=0.1,
               rng_seed=1):
    super().__init__(mode=bm.batching_mode)

    self.num_in = int(num_in)
    self.num_rec = int(num_rec)
    self.num_out = int(num_out)

    self.rho_init = float(rho_init)
    self.leak_rate = float(leak_rate)
    self.golgi_beta = float(golgi_beta)
    self.golgi_gamma = float(golgi_gamma)

    rng = bm.random.RandomState(rng_seed)

    # Input weights
    W_in = rng.standard_normal((self.num_in, self.num_rec)) * 0.5
    W_in = bm.where(rng.random(W_in.shape) > in_connectivity, 0., W_in)
    self.W_in = W_in

    # Recurrent weights
    W = rng.standard_normal((self.num_rec, self.num_rec))
    W = bm.where(rng.random(W.shape) > rec_connectivity, 0., W)
    eig = bm.linalg.eig(W)[0]
    rho = float(bm.max(bm.abs(eig)))
    if (not np.isfinite(rho)) or rho < 1e-12:
      rho = 1e-6
    self.W = W * (self.rho_init / rho)

    # Readout
    self.readout = bp.layers.Dense(self.num_rec, self.num_out,
                                   W_initializer=bp.init.Normal(),
                                   mode=bm.training_mode)

    # States / Golgi vars
    self.state = bm.Variable(bm.zeros((1, self.num_rec)), batch_axis=0)
    self.g = bm.Variable(bm.zeros((1, 1)), batch_axis=0)
    self.rho_eff = bm.Variable(bm.zeros((1, 1)), batch_axis=0)

  def reset(self, batch_size=1):
    B = int(batch_size)
    self.state.value = bm.zeros((B, self.num_rec))
    self.g.value = bm.zeros((B, 1))
    self.rho_eff.value = bm.zeros((B, 1))

  def update(self, u):
    pre1 = bm.dot(self.state, self.W)    # (B,N)
    pre2 = bm.dot(u, self.W_in)         # (B,N)

    if self.golgi_beta > 0:
      # 这里用 recurrent drive 做能量估计（更接近“有效谱半径”调制的含义）
      pe = bm.mean(bm.abs(pre1), axis=1, keepdims=True)  # (B,1)
      self.g.value = (1 - self.golgi_gamma) * self.g + self.golgi_gamma * pe
      gain = 1.0 / (1.0 + self.golgi_beta * self.g)      # (B,1)
      upd = bm.tanh(pre1 * gain + pre2)
    else:
      gain = bm.ones(((pre1 + pre2).shape[0], 1))
      upd = bm.tanh(pre1 + pre2)

    self.rho_eff.value = self.rho_init * gain
    self.state.value = (1 - self.leak_rate) * self.state + self.leak_rate * upd
    return self.readout(self.state.value)


# ============================================================
# NARMA10 generator
# ============================================================
def gen_narma10(T=8000, seed=0):
  rng = np.random.default_rng(seed)
  u = rng.random(T) * 0.5  # [0,0.5]
  y = np.zeros(T)
  for t in range(10, T - 1):
    y[t + 1] = (0.3 * y[t]
                + 0.05 * y[t] * np.sum(y[t - 9:t + 1])
                + 1.5 * u[t - 9] * u[t]
                + 0.1)
  return u.reshape(-1, 1), y.reshape(-1, 1)


# ============================================================
# Train + Closed-loop test with single shock window
#   (新增：返回 rho_eff(t) 以便 sweep 统计 tail mean rho_eff)
# ============================================================
def run_shock_experiment(
    rho_init=1.4,
    num_res=300,
    T=8000,
    T_train=5000,
    washout=200,
    T_eval=2000,
    tail_K=1000,
    alpha=1e-6,
    leak_rate=0.25,
    golgi_beta=3.5,
    golgi_gamma=0.06,
    seed_data=0,
    seed_init1=123,
    seed_init2=234,
    shock_frac=0.20,
    shock_scale=5.0,
    shock_start_frac=0.40,
):
  bm.enable_x64()

  # --- generate dataset ---
  u, y = gen_narma10(T=T, seed=seed_data)

  # teacher forcing training data: input=[u_t, y_t], target=y_{t+1}
  X = np.concatenate([u[:-1], y[:-1]], axis=1)   # (T-1,2)
  Y = y[1:]                                      # (T-1,1)
  Xtr = X[:T_train]
  Ytr = Y[:T_train]

  # eval segment (predict y_{t+1})
  start = T_train + 200
  u_eval = u[start:start + T_eval].copy()          # (T_eval,1)
  y_true = y[start + 1:start + 1 + T_eval].copy()  # (T_eval,1)

  # shock window indices (within eval window)
  shock_len = int(np.round(shock_frac * T_eval))
  shock_start = int(np.round(shock_start_frac * T_eval))
  shock_end = min(T_eval, shock_start + shock_len)

  # apply shock on u during test
  u_eval_shock = u_eval.copy()
  u_eval_shock[shock_start:shock_end] *= float(shock_scale)

  def train_model(beta):
    model = GolgiESN(
      num_in=2, num_rec=num_res, num_out=1,
      rho_init=float(rho_init),
      leak_rate=leak_rate,
      golgi_beta=beta,
      golgi_gamma=golgi_gamma,
      in_connectivity=0.1,
      rec_connectivity=0.1,
      rng_seed=1
    )
    Xtr_b = bm.asarray(Xtr.reshape(1, -1, 2))
    Ytr_b = bm.asarray(Ytr.reshape(1, -1, 1))
    bp.RidgeTrainer(model, alpha=alpha).fit([Xtr_b[:, washout:], Ytr_b[:, washout:]])
    return model

  def closed_loop_run(model, init_seed, record_rhoeff=False):
    model.reset(1)
    model.state.value = bp.init.Uniform(-1., 1., seed=init_seed)((1, num_res))
    model.g.value = bm.zeros((1, 1))

    yhat_prev = float(y[start])  # warm start with true y_t
    yhat_list, x_list, rho_list = [], [], []

    for t in range(T_eval):
      inp = np.array([[u_eval_shock[t, 0], yhat_prev]], dtype=np.float64)  # [u_t, yhat_t]
      yhat = model.update(bm.asarray(inp))
      yhat = float(bm.as_numpy(yhat)[0, 0])

      yhat_list.append(yhat)
      x_list.append(bm.as_numpy(model.state.value)[0].copy())

      if record_rhoeff:
        rho_list.append(float(bm.as_numpy(model.rho_eff.value)[0, 0]))

      yhat_prev = yhat  # feedback

    yhat_arr = np.asarray(yhat_list).reshape(-1, 1)
    x_arr = np.asarray(x_list)
    if record_rhoeff:
      rho_arr = np.asarray(rho_list)
      return yhat_arr, x_arr, rho_arr
    else:
      return yhat_arr, x_arr

  # --- train models ---
  model_g = train_model(beta=golgi_beta)
  model_s = train_model(beta=0.0)

  # --- run two inits for each model ---
  yg1, xg1, rg1 = closed_loop_run(model_g, seed_init1, record_rhoeff=True)
  yg2, xg2      = closed_loop_run(model_g, seed_init2, record_rhoeff=False)

  ys1, xs1      = closed_loop_run(model_s, seed_init1, record_rhoeff=False)
  ys2, xs2      = closed_loop_run(model_s, seed_init2, record_rhoeff=False)

  # --- metrics ---
  def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

  rmse_g = rmse(yg1, y_true)
  rmse_s = rmse(ys1, y_true)

  out_div_g = float(np.mean(np.linalg.norm(yg1 - yg2, axis=1)[-tail_K:]))
  out_div_s = float(np.mean(np.linalg.norm(ys1 - ys2, axis=1)[-tail_K:]))

  state_div_g = float(np.mean(np.linalg.norm(xg1 - xg2, axis=1)[-tail_K:]))
  state_div_s = float(np.mean(np.linalg.norm(xs1 - xs2, axis=1)[-tail_K:]))

  # tail mean effective spectral radius (Golgi only; std is rho_init)
  rhoeff_tail_g = float(np.mean(rg1[-tail_K:]))

  return {
    "rmse_g": rmse_g, "rmse_s": rmse_s,
    "out_div_g": out_div_g, "out_div_s": out_div_s,
    "state_div_g": state_div_g, "state_div_s": state_div_s,
    "rhoeff_tail_g": rhoeff_tail_g,
  }


# ============================================================
# Sweep rho_init and plot 4 metrics vs rho_init + save
# ============================================================
def sweep_plot_metrics_vs_rho(
    rhos=None,
    num_res=300,
    T=8000,
    T_train=5000,
    washout=200,
    T_eval=2000,
    tail_K=1000,
    alpha=1e-6,
    leak_rate=0.25,
    golgi_beta=3.5,
    golgi_gamma=0.06,
    seed_data=0,
    shock_frac=0.20,
    shock_scale=5.0,
    shock_start_frac=0.40,
    save_path='metrics_vs_rhoinit_4panel.png',
    dpi=300,
):
  if rhos is None:
    rhos = np.linspace(0.6, 2.6, 11)
  rhos = np.asarray(rhos, dtype=float)

  rmse_g, rmse_s = [], []
  out_g, out_s = [], []
  st_g, st_s = [], []
  rhoeff_g = []   # tail mean rho_eff for Golgi

  for rho in rhos:
    res = run_shock_experiment(
      rho_init=float(rho),
      num_res=num_res,
      T=T,
      T_train=T_train,
      washout=washout,
      T_eval=T_eval,
      tail_K=tail_K,
      alpha=alpha,
      leak_rate=leak_rate,
      golgi_beta=golgi_beta,
      golgi_gamma=golgi_gamma,
      seed_data=seed_data,
      shock_frac=shock_frac,
      shock_scale=shock_scale,
      shock_start_frac=shock_start_frac,
    )

    rmse_g.append(res["rmse_g"]); rmse_s.append(res["rmse_s"])
    out_g.append(res["out_div_g"]); out_s.append(res["out_div_s"])
    st_g.append(res["state_div_g"]); st_s.append(res["state_div_s"])
    rhoeff_g.append(res["rhoeff_tail_g"])

    print(f'[rho_init={rho:.3f}] '
          f'RMSE(G={res["rmse_g"]:.3f}, S={res["rmse_s"]:.3f}) | '
          f'out-div(G={res["out_div_g"]:.3f}, S={res["out_div_s"]:.3f}) | '
          f'state-div(G={res["state_div_g"]:.3f}, S={res["state_div_s"]:.3f}) | '
          f'rhoeff_tail(G={res["rhoeff_tail_g"]:.3f})')

  rmse_g = np.asarray(rmse_g); rmse_s = np.asarray(rmse_s)
  out_g = np.asarray(out_g);   out_s = np.asarray(out_s)
  st_g = np.asarray(st_g);     st_s = np.asarray(st_s)
  rhoeff_g = np.asarray(rhoeff_g)

  fig, axs = plt.subplots(4, 1, figsize=(10, 14), sharex=True)

  # Panel 1: RMSE vs rho_init
  axs[0].plot(rhos, rmse_g, marker='o', label='Golgi-ESN')
  axs[0].plot(rhos, rmse_s, marker='s', linestyle='--', label='Standard ESN (no Golgi)')
  axs[0].set_ylabel('RMSE (closed-loop)')
  axs[0].set_title('NARMA10 closed-loop + single shock: metrics vs initial spectral radius')
  axs[0].grid(alpha=0.3)
  axs[0].legend()

  # Panel 2: Output divergence vs rho_init
  axs[1].plot(rhos, out_g, marker='o', label='Golgi-ESN')
  axs[1].plot(rhos, out_s, marker='s', linestyle='--', label='Standard ESN (no Golgi)')
  axs[1].set_ylabel(r'Tail mean $||\hat{y}^{(1)}-\hat{y}^{(2)}||_2$')
  axs[1].grid(alpha=0.3)
  axs[1].legend()

  # Panel 3: State divergence vs rho_init
  axs[2].plot(rhos, st_g, marker='o', label='Golgi-ESN')
  axs[2].plot(rhos, st_s, marker='s', linestyle='--', label='Standard ESN (no Golgi)')
  axs[2].set_ylabel(r'Tail mean $||x^{(1)}-x^{(2)}||_2$')
  axs[2].grid(alpha=0.3)
  axs[2].legend()

  # Panel 4: Effective spectral radius vs rho_init
  axs[3].plot(rhos, rhoeff_g, marker='o', label=r'Golgi tail mean $\bar{\rho}_{eff}$')
  axs[3].plot(rhos, rhos, linestyle='--', color='k', label=r'No Golgi: $\rho_{eff}=\rho_{init}$')
  axs[3].axhline(1.0, color='r', linestyle=':', label=r'$\rho_{eff}=1$ (critical)')
  axs[3].set_ylabel(r'Tail mean $\bar{\rho}_{eff}$')
  axs[3].set_xlabel(r'Initial spectral radius $\rho_{\mathrm{init}}$')
  axs[3].grid(alpha=0.3)
  axs[3].legend()

  plt.tight_layout()
  plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white', transparent=False)
  print(f'[Saved figure] {save_path}')
  plt.show()

  return {
    "rhos": rhos,
    "rmse_g": rmse_g, "rmse_s": rmse_s,
    "out_g": out_g, "out_s": out_s,
    "state_g": st_g, "state_s": st_s,
    "rhoeff_g": rhoeff_g,
  }


if __name__ == '__main__':
  results = sweep_plot_metrics_vs_rho(
    rhos=np.linspace(0.6, 2.8, 12),
    num_res=300,
    T=8000,
    T_train=5000,
    washout=200,
    T_eval=2000,
    tail_K=1000,
    alpha=1e-6,
    leak_rate=0.25,
    golgi_beta=3.5,
    golgi_gamma=0.06,
    seed_data=0,
    shock_frac=0.20,
    shock_scale=5.0,
    shock_start_frac=0.40,
    save_path='metrics_vs_rhoinit_4panel.png',
    dpi=300,
  )
