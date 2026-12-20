import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from dag_generator import generate_random_dag, simulate_linear_sem
from notears_solver import evaluate_dag_metrics, notears_linear

st.set_page_config(
    page_title="NOTEARS Causal Discovery DAG Lab",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 NOTEARS Differentiable Causal Discovery Lab")
st.markdown(
    "From-scratch implementation of **NOTEARS** (*Non-combinatorial Optimization via Trace"
    " Exponential and Augmented lagRangian for Structure learning*) built with **Python**,"
    " **NumPy**, **SciPy**, **Matplotlib**, and **Streamlit**."
)


def draw_circular_dag(ax, W: np.ndarray, title: str, edge_color: str = "#2563eb"):
  """Dibuja un DAG dirigido en disposición circular con grosores proporcionales a |W_ij|."""
  d = W.shape[0]
  angles = np.linspace(0, 2 * np.pi, d, endpoint=False)
  xs = np.cos(angles)
  ys = np.sin(angles)

  max_w = float(np.max(np.abs(W))) if np.max(np.abs(W)) > 0 else 1.0
  for i in range(d):
    for j in range(d):
      w = W[i, j]
      if abs(w) > 1e-8:
        lw = 1.0 + 2.4 * (abs(w) / max_w)
        ax.annotate(
            "",
            xy=(xs[j] * 0.84, ys[j] * 0.84),
            xytext=(xs[i] * 0.84, ys[i] * 0.84),
            arrowprops=dict(
                arrowstyle="-|>",
                color=edge_color if w > 0 else "#dc2626",
                lw=lw,
                shrinkA=8,
                shrinkB=8,
                alpha=0.82,
                connectionstyle="arc3,rad=0.10",
            ),
        )

  ax.scatter(xs, ys, s=520, color="#1e293b", edgecolor="#f8fafc", linewidth=1.6, zorder=5)
  for i in range(d):
    ax.text(xs[i], ys[i], f"X{i}", color="white", ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=6)

  ax.set_xlim(-1.28, 1.28)
  ax.set_ylim(-1.28, 1.28)
  ax.set_aspect("equal")
  ax.axis("off")
  ax.set_title(title, fontsize=10.3, fontweight="bold")


with st.sidebar:
  st.header("DAG & NOTEARS Controls")
  d = st.slider("Number of Variables (Nodes d)", 5, 10, 7, 1)
  n_samples = st.slider("Observational Samples (n)", 150, 1200, 450, 50)
  edge_prob = st.slider("Edge Density Probability", 0.20, 0.55, 0.35, 0.05)
  lambda1 = st.slider("L1 Sparsity Penalty (λ₁)", 0.02, 0.25, 0.08, 0.02)
  w_threshold = st.slider("Edge Pruning Threshold", 0.15, 0.55, 0.30, 0.05)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

W_true = generate_random_dag(d=d, edge_prob=edge_prob, seed=int(seed))
X = simulate_linear_sem(W_true, n_samples=n_samples, noise_std=1.0, seed=int(seed))
sol = notears_linear(X, lambda1=lambda1, w_threshold=w_threshold)
W_est = sol["W_est"]
metrics = evaluate_dag_metrics(W_true, W_est)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Structural Hamming Distance (SHD)", f"{metrics['shd']}", delta=f"{metrics['reversed']} reversed")
m2.metric("Edge Recovery F1 Score", f"{metrics['f1']:.3f}")
m3.metric("Precision / Recall", f"{metrics['precision']:.2f} / {metrics['recall']:.2f}")
m4.metric("Final Acyclicity h(W)", f"{sol['h_final']:.2e}")

col_g1, col_g2 = st.columns(2)
with col_g1:
  st.subheader("1. Ground-Truth Causal DAG")
  fig_t, ax_t = plt.subplots(figsize=(4.8, 4.4), dpi=120)
  draw_circular_dag(ax_t, W_true, "True DAG (Blue: +, Red: -)")
  fig_t.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.04)
  st.pyplot(fig_t)
  plt.close(fig_t)

with col_g2:
  st.subheader("2. NOTEARS Discovered DAG")
  fig_e, ax_e = plt.subplots(figsize=(4.8, 4.4), dpi=120)
  draw_circular_dag(ax_e, W_est, "Estimated DAG (After Pruning)")
  fig_e.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.04)
  st.pyplot(fig_e)
  plt.close(fig_e)

st.divider()

col_hm, col_h = st.columns([1.2, 0.9])
with col_hm:
  st.subheader("3. Adjacency Matrix Comparison (W_true vs. W_est)")
  fig_m, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3), dpi=120)
  vlim = float(max(np.max(np.abs(W_true)), np.max(np.abs(W_est)), 1.0))
  ax1.imshow(W_true, cmap="coolwarm", vmin=-vlim, vmax=vlim)
  ax1.set_title("True W", fontsize=9.8, fontweight="bold")
  ax1.set_xticks(range(d))
  ax1.set_yticks(range(d))
  ax1.set_xlabel("To Node j")
  ax1.set_ylabel("From Node i")

  im = ax2.imshow(W_est, cmap="coolwarm", vmin=-vlim, vmax=vlim)
  ax2.set_title("Estimated W (NOTEARS)", fontsize=9.8, fontweight="bold")
  ax2.set_xticks(range(d))
  ax2.set_yticks(range(d))
  ax2.set_xlabel("To Node j")
  fig_m.colorbar(im, ax=[ax1, ax2], fraction=0.032, pad=0.03)
  fig_m.subplots_adjust(left=0.08, right=0.88, top=0.88, bottom=0.16, wspace=0.22)
  st.pyplot(fig_m)
  plt.close(fig_m)

with col_h:
  st.subheader("4. Acyclicity Constraint Convergence h(W)")
  fig_c, ax_c = plt.subplots(figsize=(5.2, 3.3), dpi=120)
  h_safe = np.maximum(np.array(sol["h_history"], dtype=float), 1e-10)
  iters = np.arange(1, len(h_safe) + 1)
  ax_c.plot(iters, h_safe, marker="o", linewidth=2.2, color="#10b981", label="h(W) = tr(exp(W⊙W)) - d")
  ax_c.set_yscale("log")
  ax_c.set_xlabel("Augmented Lagrangian Iteration")
  ax_c.set_ylabel("h(W) (log scale)")
  ax_c.set_title("Convergence Toward Exact DAG", fontsize=9.8, fontweight="bold")
  ax_c.grid(True, linestyle="--", alpha=0.35)
  ax_c.legend(fontsize=8.0, loc="upper right")
  fig_c.subplots_adjust(left=0.17, right=0.96, top=0.88, bottom=0.16)
  st.pyplot(fig_c)
  plt.close(fig_c)
