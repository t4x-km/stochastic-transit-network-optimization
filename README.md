# Stochastic Queueing & Dynamic Network Optimization Engine

A headless discrete-event simulation and stochastic network optimization framework modeled on dynamic planar transit networks (*Mini Metro*). Built to study **Non-Homogeneous Poisson Process (NHPP)** multi-class queueing networks, **rolling-horizon Capacitated Vehicle Routing (CVRP)**, and **Kaplan-Meier survival analysis** under queue overflow constraints.

---

## 1. Mathematical Formulation

### 1.1 Network & State Space
Let $G_t = (V_t, E_t)$ denote the planar transit graph at continuous time $t \ge 0$, where each station $v \in V_t$ lies at Euclidean coordinates $\mathbf{x}_v \in \mathbb{R}^2$, belongs to a passenger destination class $k_v \in \mathcal{K} = \{\text{Circle}, \text{Triangle}, \text{Square}\}$, and maintains a finite FIFO queue $Q_v(t)$ with soft buffer capacity $C_{\max} = 8$.

### 1.2 Stochastic Arrival & Topology Dynamics
1. **Non-Homogeneous Poisson Arrivals (NHPP):** Passengers of destination class $k \neq k_v$ arrive at station $v$ according to a time-varying Poisson intensity:
   $$\lambda_v(t) = \lambda_0 (1 + \alpha t)$$
2. **Spatial Node Spawns:** New stations emerge dynamically via a homogeneous spatial Poisson point process with rate $\mu_{\text{node}}$ subject to minimum pairwise Euclidean separation $d_{\min}$.
3. **System Collapse (Queue Overflow):** If $|Q_v(t)| > C_{\max}$, an overload clock $\tau_v(t)$ accumulates at unit rate. Network failure occurs at stopping time:
   $$T_{\text{fail}} = \inf \{ t \ge 0 : \exists v \in V_t \text{ such that } \tau_v(t) \ge \tau_{\text{crit}} \}$$

### 1.3 Rolling-Horizon Routing Objective
At each replanning epoch or topological shock ($V_t \neq V_{t^-}$), the routing policy selects up to $L_{\max}$ transit lines $\mathcal{L} = \{\ell_1, \dots, \ell_L\}$ to minimize weighted congestion exposure and class-coverage penalties:
$$\min_{\mathcal{L}} \sum_{\ell \in \mathcal{L}} \left[ \sum_{(u,v) \in \ell} \| \mathbf{x}_u - \mathbf{x}_v \|_2 \big(1 + \eta (|Q_u(t)| + |Q_v(t)|)\big) + \beta \big(|\mathcal{K}| - |\mathcal{K}(\ell)|\big) \right]$$

---

## 2. Repository Architecture

```text
stochastic-transit-network-optimization/
├── src/
│   ├── env/
│   │   ├── network_entities.py   # Station, Train, TransitLine, Passenger dataclasses
│   │   └── simulator.py          # Headless NHPP queueing & transit physics engine
│   ├── policies/
│   │   └── routing_policies.py   # Greedy NN, Hub-and-Spoke, & Simulated Annealing CVRP
│   └── experiments/
│       └── monte_carlo.py        # N-episode benchmarking & Kaplan-Meier survival estimator
├── tests/
│   └── test_simulator.py         # Unit & integration verification suite
├── results/                      # Auto-generated CSV metrics and high-DPI plots
├── requirements.txt
└── README.md
```

---

## 3. Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
pytest

# 4. Run Monte Carlo benchmark (default: 200 episodes per policy; use 1000+ for final plots)
python -m src.experiments.monte_carlo --episodes 500 --max-time 400
```

Generated outputs in `results/`:
* `monte_carlo_results.csv` — Episode-level survival times, wait times, and throughput.
* `kaplan_meier_survival.png` — Non-parametric survival curves $S(t) = \mathbb{P}(T_{\text{fail}} > t)$ across policies.
* `wait_time_distribution.png` — Comparative passenger latency boxplots.
