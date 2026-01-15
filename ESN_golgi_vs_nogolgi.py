import numpy as np
import matplotlib.pyplot as plt

import brainpy as bp
import brainpy.math as bm
import brainpy_datasets as bd


# ============================================================
# Golgi-ESN (golgi_beta>0) / Standard ESN (golgi_beta=0)
# ============================================================
class GolgiESN(bp.DynamicalSystem):
  def __init__(self, num_in, num_rec, num_out,
               rho_init=1.2,
               leak_rate=0.25,
               golgi_beta=3.5,
               golgi_gamma=0.06,
               in_connectivity=0.05,
               rec_connectivity=0.05,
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

    # ---- input weights ----
    W_in = rng.standard_normal((self.num_in, self.num_rec)) * 0.5
    W_in = bm.where(rng.random(W_in.shape) > in_connectivity, 0., W_in)
    self.W_in = W_in

    # ---- recurrent weights ----
    W = rng.standard_normal((self.num_rec, self.num_rec))
    W = bm.where(rng.random(W.shape) > rec_connectivity, 0., W)

    # scale to rho_init
    eig = bm.linalg.eig(W)[0]
    rho = float(bm.max(bm.abs(eig)))
    if (not np.isfinite(rho)) or rho < 1e-12:
      rho = 1e-6
    self.W = W * (self.rho_init / rho)

    # ---- readout ----
    self.readout = bp.layers.Dense(self.num_rec, self.num_out,
                                   W_initializer=bp.init.Normal(),
                                   mode=bm.training_mode)

    # ---- states ----
    self.state = bm.Variable(bm.zeros((1, self.num_rec)), batch_axis=0)
    self.g = bm.Variable(bm.zeros((1, 1)), batch_axis=0)
    self.rho_eff = bm.Variable(bm.zeros((1, 1)), batch_axis=0)

  def reset(self, batch_size=None):
    B = self.state.shape[0] if batch_size is None else int(batch_size)
    self.state.value = bm.zeros((B, self.num_rec))
    self.g.value = bm.zeros((B, 1))
    self.rho_eff.value = bm.zeros((B, 1))

  def update(self, u):
    # u: (B, num_in)
    pre1 = bm.dot(self.state, self.W)  # (B,N)
    pre2 = bm.dot(u, self.W_in)  # (B,N)

    if self.golgi_beta > 0:
      pe = bm.mean(bm.abs(pre1+pre2), axis=1, keepdims=True)       # (B,1)
      self.g.value = (1 - self.golgi_gamma) * self.g + self.golgi_gamma * pe
      gain = 1.0 / (1.0 + self.golgi_beta * self.g)          # (B,1)
      upd = bm.tanh(pre1 * gain + pre2)
    else:
      gain = bm.ones(((pre1+pre2).shape[0], 1))
      upd = bm.tanh(pre1 + pre2)

    self.rho_eff.value = self.rho_init * gain
    self.state.value = (1 - self.leak_rate) * self.state + self.leak_rate * upd
    return self.readout(self.state.value)


# ============================================================
# Utility: robust squeeze to 1D (T,)
# ============================================================
def _to_1d_time_series(arr):
  a = np.asarray(arr)
  # remove singleton dims from the end first, then from anywhere
  a = np.squeeze(a)
  # after squeeze, expect (T,) or (T,1) or (T,B) etc.
  if a.ndim == 0:
    return a.reshape(1)
  if a.ndim == 1:
    return a
  # if still 2D or more, take the first "batch/feature" index
  # (T, B) -> (T,)
  # (T, B, D) -> squeeze would have removed D=1; if not, pick first
  return a[:, 0]


# ============================================================
# Sweep comparison (Golgi vs NoGolgi) + rho_eff
# ============================================================
def sweep_compare_golgi_vs_nogolgi_with_rhoeff(
    rhos=np.linspace(0.2, 2.2, 11),
    num_res=200,
    num_step_train=30000,
    horizon_shift=200,
    washout=50,
    tail_K=2000,
    alpha=1e-6,
    golgi_beta=3.5,
    golgi_gamma=0.06,
    leak_rate=0.25,
    in_connectivity=0.05,
    rec_connectivity=0.05,
    seed_init1=123,
    seed_init2=234,
    save_fig=True,
    save_path='golgi_vs_nogolgi_4metrics.png',
    dpi=300,
):

  bm.enable_x64()

  # -------- Lorenz data --------
  lorenz = bd.chaos.LorenzEq(100)
  data = bm.hstack([lorenz.xs, lorenz.ys, lorenz.zs])

  X = bm.expand_dims(data[:-horizon_shift], axis=0)  # (1,T,3)
  Y = bm.expand_dims(data[horizon_shift:], axis=0)   # (1,T,3)
  Y_np = bm.as_numpy(Y[0])

  Xtr = X[:, :num_step_train]
  Ytr = Y[:, :num_step_train]

  # -------- run helper --------
  def run_one(model, init_seed):
    model.reset(1)
    model.state.value = bp.init.Uniform(-1., 1., seed=init_seed)((1, num_res))
    model.g.value = bm.zeros((1, 1))

    runner = bp.DSTrainer(model, monitors=['state', 'rho_eff'])
    yhat = runner.predict(X, reset_state=False)
    yhat = bm.as_numpy(yhat)[0]  # (T,3)

    # state: list of (B,N) or (N,) -> stack to (T,N)
    state_list = [bm.as_numpy(s) for s in runner.mon['state']]
    x = np.concatenate(state_list, axis=0)
    x = np.squeeze(x)
    if x.ndim == 1:
      x = x.reshape(-1, num_res)
    elif x.ndim == 3:
      x = x[:, 0, :]

    # rho_eff: list of arrays -> stack then robust squeeze to (T,)
    rho_list = [bm.as_numpy(r) for r in runner.mon['rho_eff']]
    rhoe = np.concatenate(rho_list, axis=0)
    rhoe = _to_1d_time_series(rhoe)  # (T,)

    return yhat, x, rhoe

  # -------- metrics --------
  metrics = {k: {'rmse': [], 'out': [], 'state': [], 'rhoeff': []}
             for k in ['golgi', 'nogolgi']}

  for rho0 in rhos:
    for label, beta in [('golgi', golgi_beta), ('nogolgi', 0.0)]:
      model = GolgiESN(
        num_in=3, num_rec=num_res, num_out=3,
        rho_init=float(rho0),
        leak_rate=leak_rate,
        golgi_beta=beta,
        golgi_gamma=golgi_gamma,
        in_connectivity=in_connectivity,
        rec_connectivity=rec_connectivity,
        rng_seed=1
      )

      bp.RidgeTrainer(model, alpha=alpha).fit([Xtr, Ytr])

      y1, x1, rhoe1 = run_one(model, seed_init1)
      y2, x2, rhoe2 = run_one(model, seed_init2)

      rmse = float(np.sqrt(np.mean((y1[washout:] - Y_np[washout:]) ** 2)))
      out_div = float(np.mean(np.linalg.norm(y1 - y2, axis=1)[-tail_K:]))
      state_div = float(np.mean(np.linalg.norm(x1 - x2, axis=1)[-tail_K:]))
      rhoeff_tail = float(np.mean(rhoe1[-tail_K:]))

      metrics[label]['rmse'].append(rmse)
      metrics[label]['out'].append(out_div)
      metrics[label]['state'].append(state_div)
      metrics[label]['rhoeff'].append(rhoeff_tail)

  # convert to arrays
  rhos = np.asarray(rhos, dtype=float)
  for k in metrics:
    for m in metrics[k]:
      metrics[k][m] = np.asarray(metrics[k][m], dtype=float)

  # -------- plotting: 4 panels in ONE FIGURE --------
  fig, axs = plt.subplots(4, 1, figsize=(9, 14), sharex=True)

  axs[0].plot(rhos, metrics['golgi']['rmse'], 'o-', label='Golgi-ESN')
  axs[0].plot(rhos, metrics['nogolgi']['rmse'], 's--', label='Standard ESN (no Golgi)')
  axs[0].set_ylabel('RMSE')
  axs[0].set_title('Lorenz 200-step ahead: metrics vs initial spectral radius')
  axs[0].legend()
  axs[0].grid(alpha=0.3)

  axs[1].plot(rhos, metrics['golgi']['out'], 'o-', label='Golgi-ESN')
  axs[1].plot(rhos, metrics['nogolgi']['out'], 's--', label='Standard ESN (no Golgi)')
  axs[1].set_ylabel(r'Mean $||\hat y^{(1)}-\hat y^{(2)}||$ (tail)')
  axs[1].legend()
  axs[1].grid(alpha=0.3)

  axs[2].plot(rhos, metrics['golgi']['state'], 'o-', label='Golgi-ESN')
  axs[2].plot(rhos, metrics['nogolgi']['state'], 's--', label='Standard ESN (no Golgi)')
  axs[2].set_ylabel(r'Mean $||x^{(1)}-x^{(2)}||$ (tail)')
  axs[2].legend()
  axs[2].grid(alpha=0.3)

  axs[3].plot(rhos, metrics['golgi']['rhoeff'], 'o-', label=r'Golgi $\bar\rho_{\mathrm{eff}}$')
  axs[3].plot(rhos, rhos, 'k--', label=r'No Golgi: $\rho_{\mathrm{eff}}=\rho_{\mathrm{init}}$')
  axs[3].axhline(1.0, color='r', linestyle=':')
  axs[3].set_xlabel(r'Initial spectral radius $\rho_{\mathrm{init}}$')
  axs[3].set_ylabel(r'Tail mean $\bar\rho_{\mathrm{eff}}$')
  axs[3].legend()
  axs[3].grid(alpha=0.3)

  plt.tight_layout()

  if save_fig:
    plt.savefig(
        save_path,
        dpi=dpi,
        bbox_inches='tight',
        facecolor='white',   # 强制白底
        transparent=False    # 关闭透明，避免黑背景
    )
    print(f'[Saved figure] {save_path}')

  plt.show()


  return {"rhos": rhos, **metrics}


# =========================
# Run
# =========================
if __name__ == '__main__':
    sweep_compare_golgi_vs_nogolgi_with_rhoeff(
        rhos=np.linspace(0.2, 4.5, 20),
        num_res=200,
        num_step_train=30000,
        horizon_shift=200,
        washout=50,
        tail_K=2000,
        alpha=1e-6,
        golgi_beta=3.5,
        golgi_gamma=0.06,
        leak_rate=0.25,
        save_fig=True,
        save_path='golgi_vs_nogolgi_4metrics.png',
        dpi=300,
    )

