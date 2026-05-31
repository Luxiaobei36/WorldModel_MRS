import argparse
from pathlib import Path

import numpy as np

from agents.particle import HeteroParticle
from utils.world_model import WorldModelChecker


def make_agents():
    return [
        HeteroParticle(agent_id=0, mass=1.0, max_v=5.0, load_limit=5.0, current_load=1.0),
        HeteroParticle(agent_id=1, mass=3.0, max_v=3.0, load_limit=12.0, current_load=3.0),
        HeteroParticle(agent_id=2, mass=5.0, max_v=2.0, load_limit=20.0, current_load=5.0),
    ]


def main():
    parser = argparse.ArgumentParser(description="Offline pretraining for the world-model verifier.")
    parser.add_argument("--model-path", default="models/world_model.pt", help="output checkpoint path")
    parser.add_argument("--horizon", type=int, default=30, help="verification rollout horizon saved with the checker")
    parser.add_argument("--samples", type=int, default=768, help="synthetic dynamics samples")
    parser.add_argument("--epochs", type=int, default=120, help="training epochs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--verify", action="store_true", help="run a tiny post-training verification smoke test")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    checker = WorldModelChecker(
        horizon=args.horizon,
        train_samples=args.samples,
        train_epochs=args.epochs,
        seed=args.seed,
        model_path=model_path,
        auto_train=False,
        allow_online_update=False,
    )
    agents = make_agents()
    samples = checker.train_offline(agents, epochs=args.epochs)
    print(f"Saved pretrained world model to {model_path.resolve()} ({samples} samples, {args.epochs} epochs)")

    if args.verify:
        targets = [np.array([15.0, 15.0], dtype=float) for _ in agents]

        def smoke_reward(_agents, _targets):
            distances = [np.linalg.norm(agent.pos - _targets[i]) for i, agent in enumerate(_agents)]
            obstacle_center = np.array([10.0, 10.0], dtype=float)
            obstacle_dists = [np.linalg.norm(agent.pos - obstacle_center) for agent in _agents]
            near_obstacle = float(np.mean([max(0.0, 1.8 - dist) / 1.8 for dist in obstacle_dists]))
            collision = any(dist < 1.0 for dist in obstacle_dists)
            reward = -float(np.mean(distances)) / 20.0 - 1.5 * near_obstacle
            if collision:
                reward -= 4.0
            return reward, False, {"violation": collision}

        safe, msg = checker.imagine_and_verify(agents, smoke_reward, targets)
        print(f"Smoke verification: safe={safe}, {msg}")


if __name__ == "__main__":
    main()
