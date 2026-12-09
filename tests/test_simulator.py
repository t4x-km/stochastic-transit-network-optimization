from src.env.simulator import TransitNetworkSimulator
from src.policies.routing_policies import (
    GreedyNearestNeighborPolicy,
    HubAndSpokePolicy,
    SimulatedAnnealingCVRPPolicy,
)


def test_simulator_initialization():
    sim = TransitNetworkSimulator(seed=42, initial_stations=5)
    assert len(sim.stations) == 5
    assert sim.time == 0.0
    assert not sim.failed


def test_all_policies_execute_steps():
    policies = [
        GreedyNearestNeighborPolicy(max_lines=3),
        HubAndSpokePolicy(max_lines=3),
        SimulatedAnnealingCVRPPolicy(max_lines=3, iterations=50),
    ]
    for policy in policies:
        sim = TransitNetworkSimulator(seed=7, initial_stations=6)
        lines = policy.plan_routes(sim.stations)
        assert len(lines) >= 1
        sim.set_lines(lines)
        for _ in range(20):
            terminal, _ = sim.step()
            if terminal:
                break
        metrics = sim.get_metrics()
        assert metrics["survival_time"] > 0.0
