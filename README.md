# Stochastic Queueing & Dynamic Network Optimization Engine

A headless discrete-event simulation and stochastic network optimization framework modeled on dynamic planar transit networks (*Mini Metro*). Built to study **Non-Homogeneous Poisson Process (NHPP)** multi-class queueing networks, **rolling-horizon Capacitated Vehicle Routing (CVRP)**, and **Kaplan-Meier survival analysis** under queue overflow constraints.

---

## 1. Mathematical Formulation

### 1.1 Network & State Space
Let $G(t) = (V(t), E(t))$ denote the planar transit graph at continuous time $t \ge 0$. Each station $v \in V(t)$ is defined by:

$$\mathbf{x}(v) \in \mathbb{R}^2, \qquad k(v) \in \mathcal{K} = \{\text{Circle}, \text{Triangle}, \text{Square}\}, \qquad \vert{}Q(v, t)\vert{} \le C_{\max} = 8$$

where $\mathbf{x}(v)$ are Euclidean coordinates, $k(v)$ is the passenger destination class, and $Q(v, t)$ is a finite FIFO queue with soft buffer capacity $C_{\max} = 8$.

### 1.2 Stochastic Arrival & Topology Dynamics
1. **Non-Homogeneous Poisson Arrivals (NHPP):** Passengers of destination class $k \neq k(v)$ arrive at station $v$ according to a time-varying Poisson intensity:
   $$\lambda_v(t) = \lambda_0 (1 + \alpha t)$$
2. **Spatial Node Spawns:** New stations emerge dynamically via a homogeneous spatial Poisson point process with rate $\mu_{\text{node}}$ subject to minimum pairwise Euclidean separation $d_{\min}$.
3. **System Collapse (Queue Overflow):** If $\vert{}Q(v, t)\vert{} > C_{\max}$, an overload clock $\tau(v, t)$ accumulates at unit rate. Network failure occurs at stopping time:
   $$T_{\text{fail}} = \inf \{ t \ge 0 : \exists v \in V(t) \text{ such that } \tau(v, t) \ge \tau_{\text{crit}} \}$$

### 1.3 Rolling-Horizon Routing Objective
At each replanning epoch or topological shock ($V(t) \neq V(t^-)$), the routing policy selects up to $L_{\max}$ transit lines $\mathcal{L} = \{\ell_1, \dots, \ell_L\}$ to minimize weighted congestion exposure and class-coverage penalties:
$$\min_{\mathcal{L}} \sum_{\ell \in \mathcal{L}} \left[ \sum_{(u,v) \in \ell} \Vert{} \mathbf{x}(u) - \mathbf{x}(v) \Vert{}_2 \big(1 + \eta (\vert{}Q(u, t)\vert{} + \vert{}Q(v, t)\vert{})\big) + \beta \big(\vert{}\mathcal{K}\vert{} - \vert{}\mathcal{K}(\ell)\vert{}\big) \right]$$

---

## 2. Empirical Results (1,500 Monte Carlo Episodes)

| Routing Policy | Mean Time-to-Failure (MTTF) | Median Survival | Mean Wait Time | Avg Delivered | Overflow Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Greedy Nearest-Neighbor** | 132.22 | 127.75 | 11.15 | 28.82 | 100.0% |
| **Hub-and-Spoke Topology** | 377.52 | 400.00 | 13.89 | 173.36 | 21.2% |
| **Simulated Annealing (Rolling CVRP)** | **382.97** | **400.00** | **13.04** | **185.70** | **19.2%** |

![Kaplan-Meier Survival Curve](results/kaplan_meier_survival.png)
![Passenger Wait Time Distribution](results/wait_time_distribution.png)

---

## 3. Repository Architecture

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
├── results/                      # Generated CSV metrics and high-DPI plots
├── requirements.txt
└── README.md