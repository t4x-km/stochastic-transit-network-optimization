# Stochastic Queueing & Dynamic Network Optimization Engine
[![Live Interactive Simulator](https://img.shields.io/badge/Live_Demo-Interactive_Transit_Sandbox-0284c7?style=for-the-badge&logo=github)](https://t4x-km.github.io/stochastic-transit-network-optimization/)


A headless discrete-event simulation and stochastic network optimization framework modeled on dynamic planar transit networks (*Mini Metro*). Built to study **Non-Homogeneous Poisson Process (NHPP)** multi-class queueing networks, **rolling-horizon Capacitated Vehicle Routing (CVRP)**, and **right-censored survival analysis (RMST & Log-Rank inference)** under finite-buffer overflow constraints.

---

## 1. Mathematical Formulation

### 1.1 Network & State Space
Let $G(t) = (V(t), E(t))$ denote the planar transit graph at continuous time $t \ge 0$. Each station $v \in V(t)$ is defined by:

$$\mathbf{x}(v) \in \mathbb{R}^2, \qquad k(v) \in \mathcal{K} = \{\text{Circle}, \text{Triangle}, \text{Square}\}, \qquad |Q(v, t)| \le C_{\max} = 8$$

where $\mathbf{x}(v)$ are Euclidean coordinates, $k(v)$ is the passenger destination class, and $Q(v, t)$ is a finite FIFO queue with soft buffer capacity $C_{\max} = 8$.

### 1.2 Stochastic Arrival & Topology Dynamics
1. **Non-Homogeneous Poisson Arrivals (NHPP):** Passengers of destination class $k \neq k(v)$ arrive at station $v$ according to a time-varying Poisson intensity (synthetic dimensionless simulation units):
   $$\lambda_v(t) = \lambda_0 (1 + \alpha t)$$
2. **Spatial Node Spawns:** New stations emerge dynamically via a homogeneous spatial Poisson point process with rate $\mu_{\text{node}}$ subject to minimum pairwise Euclidean separation $d_{\min}$.
3. **System Collapse (Queue Overflow):** If $|Q(v, t)| > C_{\max}$, an overload clock $\tau(v, t)$ accumulates at unit rate. Network failure occurs at stopping time:
   $$T_{\text{fail}} = \inf \{ t \ge 0 : \exists v \in V(t) \text{ such that } \tau(v, t) \ge \tau_{\text{crit}} \}$$

### 1.3 Rolling-Horizon Routing Objective
At each replanning epoch or topological shock where $V(t) \neq V(t^-)$, the routing policy selects a set of transit lines $\mathcal{L}$ (up to $L_{\max}$ lines) to minimize weighted congestion exposure and class-coverage penalties:

$$\min_{\mathcal{L} = \{\ell_1, \dots, \ell_L\}} \sum_{\ell \in \mathcal{L}} \left[ \sum_{(u,v) \in \ell} \| \mathbf{x}(u) - \mathbf{x}(v) \|_2 \big(1 + \eta (|Q(u, t)| + |Q(v, t)|)\big) + \beta \big(|\mathcal{K}| - |\mathcal{K}(\ell)|\big) \right]$$

---

## 2. Experimental Methodology & Statistical Rigor

* **Right-Censored Survival Metric ($\text{RMST}_{400}$):** Because well-performing topologies survive the full $T = 400$ observation window in ~80% of runs, the Kaplan-Meier curve never reaches zero. Rather than reporting an extrapolated uncensored mean, we evaluate **Restricted Mean Survival Time ($\text{RMST}_{400}$)** truncated at $T = 400$ with **95% non-parametric bootstrap confidence intervals** and **Mantel-Haenszel Log-Rank tests**.
* **Common Random Numbers (CRN):** All routing policies are evaluated across paired random seeds so each policy faces identical spatial node spawn coordinates and NHPP arrival realizations, eliminating inter-run arrival variance.
* **Baselines & Compute Fairness:** We benchmark **Simulated Annealing** ($220$ iterations, $<2\text{ ms}$/epoch) against a myopic lower bound (**Greedy Nearest-Neighbor**), a structural topology baseline (**Hub-and-Spoke** via geometric median), and a steepest-descent local search heuristic (**Rolling 2-Opt**).

---

## 3. Empirical Results & Load Sensitivity Sweep

### Paired CRN Monte Carlo Benchmark ($N = 500$ Episodes, Horizon $T = 400$)

| Routing Policy | $\text{RMST}_{400}$ (95% Bootstrap CI) | Overflow Rate | Mean Wait | System Utilization ($\rho$) | Compute / Epoch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Greedy Nearest-Neighbor** | 270.44 [261.18, 279.67] | 77.0% | 5.02 | 0.26 | 0.01 ms |
| **Rolling 2-Opt Heuristic** | 308.89 [301.36, 316.28] | 68.2% | 3.64 | 0.22 | 0.08 ms |
| **Hub-and-Spoke Topology** | 353.16 [346.98, 358.86] | 46.4% | 9.04 | 0.21 | 0.03 ms |
| **Simulated Annealing (Rolling CVRP)** | **391.37 [388.46, 394.06]** | **10.0%** | 11.35 | 0.23 | 3.21 ms |

![Kaplan-Meier Survival Curve](results/kaplan_meier_survival.png)
![Load Sensitivity Phase Transition](results/sensitivity_sweep.png)

### Key Findings
1. **Statistically Significant Survival Gain:** Evaluated across 500 Common-Random-Number (CRN) paired episodes, **Simulated Annealing** achieves an $\text{RMST}_{400}$ of **391.37s** (`[388.46, 394.06]`) and reduces queue overflow collapse to **10.0%**, outperforming both **Hub-and-Spoke** (`353.16s`, `46.4%` overflow) and **Rolling 2-Opt** (`308.89s`, `68.2%` overflow) with non-overlapping 95% confidence intervals at a budget of just **3.21 ms per replanning epoch**.
2. **Wait Time vs. Survival Trade-off:** Myopic policies (Greedy and 2-Opt) exhibit lower mean wait times (`3.64–5.02s`) only due to **survivorship bias**—they collapse early before network congestion builds up, whereas Simulated Annealing keeps peripheral stations alive across the full horizon.
3. **Load Sensitivity Phase Transition:** Sweeping $(\lambda_0, \alpha)$ across Light, Baseline, High-Load, and Super-Critical regimes confirms that Hub-and-Spoke suffers a central-node bottleneck under rising load, while Simulated Annealing forms multi-class loops that bypass overloaded stations until total fleet capacity is exceeded.

---

## 4. Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt pytest scipy

# 3. Run unit tests
python -m pytest

# 4. Run CRN statistical benchmark & arrival-rate sensitivity sweep
python -m src.experiments.rigorous_benchmark --episodes 500 --max-time 400