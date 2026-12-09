import argparse
import os
from typing import Dict, List, Type
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.env.simulator import TransitNetworkSimulator
from src.policies.routing_policies import (
    BaseRoutingPolicy,
    GreedyNearestNeighborPolicy,
    HubAndSpokePolicy,
    SimulatedAnnealingCVRPPolicy,
)


def run_single_episode(
    policy: BaseRoutingPolicy,
    seed: int,
    max_time: float = 400.0,
    replan_interval: float = 25.0,
) -> Dict[str, float]:
    sim = TransitNetworkSimulator(seed=seed)
    sim.set_lines(policy.plan_routes(sim.stations))

    next_replan = replan_interval
    while sim.time < max_time:
        terminal, spawned = sim.step()
        if terminal:
            break
        if spawned or sim.time >= next_replan:
            # Weekly resource grant every 50 time units
            if int(sim.time) > 0 and int(sim.time) % 50 == 0:
                sim.add_train_capacity(1)
            sim.set_lines(policy.plan_routes(sim.stations))
            next_replan = sim.time + replan_interval

    metrics = sim.get_metrics()
    metrics["censored"] = 0.0 if sim.failed else 1.0
    return metrics


def kaplan_meier_curve(times: np.ndarray, event_observed: np.ndarray):
    """Computes non-parametric Kaplan-Meier survival function S(t) = P(T > t)."""
    order = np.argsort(times)
    times = times[order]
    events = event_observed[order]

    unique_times = np.unique(times)
    n_at_risk = len(times)
    survival_prob = 1.0

    t_out = [0.0]
    s_out = [1.0]

    for t in unique_times:
        mask = times == t
        d_i = np.sum(events[mask])
        c_i = np.sum(1 - events[mask])
        if n_at_risk > 0 and d_i > 0:
            survival_prob *= 1.0 - (d_i / n_at_risk)
            t_out.append(float(t))
            s_out.append(float(survival_prob))
        n_at_risk -= d_i + c_i

    return np.array(t_out), np.array(s_out)


def run_benchmark(n_episodes: int = 200, max_time: float = 400.0, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)
    policies: List[BaseRoutingPolicy] = [
        GreedyNearestNeighborPolicy(max_lines=3),
        HubAndSpokePolicy(max_lines=3),
        SimulatedAnnealingCVRPPolicy(max_lines=3, iterations=250),
    ]

    all_records = []
    for policy in policies:
        print(f"Running {n_episodes} Monte Carlo episodes for: {policy.name} ...")
        for ep in range(n_episodes):
            res = run_single_episode(policy, seed=1000 + ep, max_time=max_time)
            res["policy"] = policy.name
            res["episode"] = ep
            all_records.append(res)

    df = pd.DataFrame(all_records)
    csv_path = os.path.join(output_dir, "monte_carlo_results.csv")
    df.to_csv(csv_path, index=False)

    # Summary Statistics Table
    summary = (
        df.groupby("policy")
        .agg(
            MTTF=("survival_time", "mean"),
            Median_Survival=("survival_time", "median"),
            Std_Survival=("survival_time", "std"),
            Mean_Wait_Time=("avg_wait_time", "mean"),
            Avg_Delivered=("delivered", "mean"),
            Overflow_Rate=("censored", lambda x: 1.0 - np.mean(x)),
        )
        .reset_index()
    )
    print("\n=== Monte Carlo Benchmark Summary ===")
    print(summary.to_string(index=False))

    # Plot 1: Kaplan-Meier Survival Curves
    plt.figure(figsize=(9, 5.5))
    for policy_name, group in df.groupby("policy"):
        t_km, s_km = kaplan_meier_curve(
            group["survival_time"].values, 1.0 - group["censored"].values
        )
        plt.step(t_km, s_km, where="post", linewidth=2.2, label=policy_name)

    plt.title("Kaplan-Meier Network Survival Probability S(t) = P(T > t)", fontsize=13)
    plt.xlabel("Simulation Time t (Arbitrary Units)", fontsize=11)
    plt.ylabel("Survival Probability (No Queue Overflow)", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "kaplan_meier_survival.png"), dpi=300)
    plt.close()

    # Plot 2: Passenger Wait-Time Boxplot
    plt.figure(figsize=(8.5, 5))
    policy_names = [p.name for p in policies]
    wait_data = [
        df[df["policy"] == name]["avg_wait_time"].values for name in policy_names
    ]
    plt.boxplot(wait_data, tick_labels=policy_names, patch_artist=True)
    plt.title("Distribution of Mean Passenger Wait Time Across Policies", fontsize=13)
    plt.ylabel("Mean Passenger Wait Time", fontsize=11)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "wait_time_distribution.png"), dpi=300)
    plt.close()
    print(f"\nSaved CSV and plots to ./{output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Monte Carlo Benchmarking for Stochastic Transit Network Optimization"
    )
    parser.add_argument(
        "--episodes", type=int, default=200, help="Number of Monte Carlo runs per policy"
    )
    parser.add_argument(
        "--max-time", type=float, default=400.0, help="Horizon cap per episode"
    )
    args = parser.parse_args()
    run_benchmark(n_episodes=args.episodes, max_time=args.max_time)
