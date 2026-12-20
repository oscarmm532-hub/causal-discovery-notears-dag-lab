# NOTEARS Differentiable Causal Discovery Lab

A from-scratch causal discovery workstation built with **Python**, **NumPy**, **SciPy**, **Matplotlib**, and **Streamlit** implementing **NOTEARS** (*Non-combinatorial Optimization via Trace Exponential and Augmented lagRangian for Structure learning*) to recover directed acyclic graphs (DAGs) from observational data via continuous matrix-exponential acyclicity constraints ($h(W) = \mathrm{tr}(e^{W \odot W}) - d = 0$).

🚀 **Live Demo:** [Try the NOTEARS Causal Discovery Lab Here](https://oscar-notears-dag-lab.streamlit.app/)

## Modular NOTEARS Causal Discovery Architecture
```mermaid
flowchart LR
    A["Random Erdős-Rényi DAG<br/>True Adjacency W_true"] --> B["Linear Gaussian SEM<br/>Observational Matrix X = XW + Z"]
    B --> C["Augmented Lagrangian (L-BFGS-B)<br/>L1 Sparsity + Matrix Exponential h(W)"]
    C --> D["Edge Pruning Threshold<br/>Estimated Sparse DAG W_est"]
    D --> E["Structural Recovery Metrics<br/>SHD • F1 • Precision • Recall"]
```

## Project Structure
* `src/dag_generator.py` — Generates random Erdős-Rényi weighted DAGs with permuted topological ordering and simulates observational datasets from linear Gaussian structural equation models (SEMs).
* `src/notears_solver.py` — Implements **NOTEARS** from scratch using `scipy.optimize.minimize` (L-BFGS-B) and `scipy.linalg.expm` for the analytical trace-exponential gradient, along with **SHD** (*Structural Hamming Distance*), **Precision**, **Recall**, **F1**, and **FDR** graph recovery metrics.
* `app.py` — Interactive Streamlit workstation with controls for node count ($d$), sample size ($n$), edge density, $L_1$ penalty ($\lambda_1$), and pruning threshold, visualizing true vs. discovered DAGs, adjacency heatmaps, and log-scale acyclicity convergence $h(W) \to 0$.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Continuous Acyclicity Characterization:** Reformulates combinatorial DAG search into smooth constrained optimization via the matrix-exponential trace constraint $h(W) = \mathrm{tr}(e^{W \odot W}) - d = 0$.
* **Augmented Lagrangian Solver:** Iteratively tightens the penalty parameter $\rho$ and dual multiplier $\alpha$ with L-BFGS-B bounds enforcing zero-diagonal (no self-loops) and split $L_1$ regularization ($W = W^+ - W^-$).
* **Structural Evaluation:** Accounts for reversed edges cleanly in **SHD** while exposing **F1**, **Precision**, and **Recall** side by side with the true causal graph.

<img width="932" height="408" alt="image" src="https://github.com/user-attachments/assets/94e9f074-f39e-4c19-ad38-ad77116a6aa2" />
