import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


def notears_linear(
    X: np.ndarray,
    lambda1: float = 0.08,
    max_iter: int = 40,
    h_tol: float = 1e-8,
    rho_max: float = 1e12,
    w_threshold: float = 0.30,
) -> dict:
  """Implementación desde cero de NOTEARS lineal mediante Lagrangiano Aumentado (L-BFGS-B)."""
  n, d = X.shape

  def _loss_and_grad(W: np.ndarray) -> tuple[float, np.ndarray]:
    M = X @ W
    R = X - M
    loss = 0.5 / n * float(np.sum(R**2))
    G_loss = -(1.0 / n) * (X.T @ R)
    return loss, G_loss

  def _h_and_grad(W: np.ndarray) -> tuple[float, np.ndarray]:
    E = expm(W * W)
    h = float(np.trace(E) - d)
    G_h = E.T * W * 2.0
    return h, G_h

  def _adj(w_vec: np.ndarray) -> np.ndarray:
    return (w_vec[: d * d] - w_vec[d * d :]).reshape((d, d))

  def _func(w_vec: np.ndarray, rho: float, alpha: float) -> tuple[float, np.ndarray]:
    W = _adj(w_vec)
    loss, G_loss = _loss_and_grad(W)
    h, G_h = _h_and_grad(W)
    obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * float(np.sum(w_vec))
    G_smooth = G_loss + (rho * h + alpha) * G_h
    g_obj = np.concatenate((G_smooth.ravel() + lambda1, -G_smooth.ravel() + lambda1))
    return obj, g_obj

  # Restricciones: diagonal en cero (sin auto-ciclos) y variables w+, w- >= 0
  w_est = np.zeros(2 * d * d, dtype=float)
  bnds = [
      (0.0, 0.0) if i == j else (0.0, None)
      for _ in range(2)
      for i in range(d)
      for j in range(d)
  ]

  rho, alpha, h_val = 1.0, 0.0, np.inf
  h_history = []
  rho_history = []

  for _ in range(max_iter):
    w_new, h_new = w_est, h_val
    while rho < rho_max:
      sol = minimize(
          _func,
          w_est,
          args=(rho, alpha),
          method="L-BFGS-B",
          jac=True,
          bounds=bnds,
      )
      w_new = sol.x
      h_new, _ = _h_and_grad(_adj(w_new))
      if h_new > 0.25 * h_val:
        rho *= 10.0
      else:
        break

    w_est = w_new
    h_val = float(max(h_new, 0.0))
    h_history.append(h_val)
    rho_history.append(rho)
    alpha += rho * h_val
    if h_val <= h_tol or rho >= rho_max:
      break

  W_raw = _adj(w_est)
  W_est = W_raw.copy()
  W_est[np.abs(W_est) < w_threshold] = 0.0

  return {
      "W_raw": W_raw,
      "W_est": W_est,
      "h_final": h_val,
      "h_history": h_history,
      "rho_history": rho_history,
  }


def evaluate_dag_metrics(W_true: np.ndarray, W_est: np.ndarray) -> dict:
  """Calcula métricas estructurales de recuperación causal: SHD, Precision, Recall, F1 y FDR."""
  B_true = (np.abs(W_true) > 1e-8).astype(int)
  B_est = (np.abs(W_est) > 1e-8).astype(int)

  tp = int(np.sum((B_true == 1) & (B_est == 1)))
  fp = int(np.sum((B_true == 0) & (B_est == 1)))
  fn = int(np.sum((B_true == 1) & (B_est == 0)))

  # Structural Hamming Distance (aristas invertidas cuentan como 1 error, no 2)
  rev = int(np.sum((B_true == 1) & (B_est.T == 1) & (B_est == 0)))
  shd = fp + fn - rev

  precision = tp / max(tp + fp, 1)
  recall = tp / max(tp + fn, 1)
  f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12)
  fdr = fp / max(tp + fp, 1)

  return {
      "shd": int(shd),
      "tp": tp,
      "fp": fp,
      "fn": fn,
      "reversed": rev,
      "precision": round(precision, 3),
      "recall": round(recall, 3),
      "f1": round(f1, 3),
      "fdr": round(fdr, 3),
  }
