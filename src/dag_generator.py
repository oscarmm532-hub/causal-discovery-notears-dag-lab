import numpy as np


def generate_random_dag(
    d: int = 7,
    edge_prob: float = 0.35,
    weight_range: tuple[float, float] = (0.6, 1.5),
    seed: int = 42,
) -> np.ndarray:
  """Genera una matriz de adyacencia ponderada W para un DAG Erdős-Rényi."""
  rng = np.random.default_rng(seed)
  # Matriz triangular estrictamente superior garantiza aciclicidad
  upper = np.triu(rng.uniform(0.0, 1.0, size=(d, d)) < edge_prob, k=1).astype(float)
  signs = rng.choice([-1.0, 1.0], size=(d, d))
  mags = rng.uniform(weight_range[0], weight_range[1], size=(d, d))
  W_tri = upper * signs * mags

  # Permutación aleatoria de nodos para no revelar el orden topológico
  perm = rng.permutation(d)
  W_true = W_tri[np.ix_(perm, perm)]
  return W_true


def simulate_linear_sem(
    W_true: np.ndarray,
    n_samples: int = 400,
    noise_std: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
  """Simula datos observacionales X = X W + Z bajo un SEM lineal Gaussiano."""
  rng = np.random.default_rng(seed + 100)
  d = W_true.shape[0]
  Z = rng.normal(0.0, noise_std, size=(n_samples, d))
  I = np.eye(d)
  X = np.linalg.solve((I - W_true).T, Z.T).T
  # Centrar columnas para el estimador de mínimos cuadrados
  X -= X.mean(axis=0, keepdims=True)
  return X
