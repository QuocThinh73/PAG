"""Inference latency per method: wall-clock time of each inference call (observation -> action chunk), averaged."""

import collections
import dataclasses
import pathlib
import statistics
import time
from typing import Literal, Sequence

import pandas as pd
import torch
import tyro
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env
from lerobot.envs.utils import NEW_ROLLOUT_OPTION

import eval_libero
import model as _model


def make_sampler(config: eval_libero.EvalConfig, policy: _model.FlowPolicy, obs: dict):
    """One inference call at batch size 1, as on a robot, synchronized so wall-clock time covers the GPU work."""
    action_chunk = torch.zeros((1, policy.action_chunk_size, policy.action_dim), device=obs["observation.state"].device)
    te_num_queries = config.method.num_queries if isinstance(config.method, eval_libero.TEMethodConfig) else 1
    te_counts = torch.ones((te_num_queries, 1), dtype=torch.long, device=action_chunk.device)
    te_state = (torch.zeros_like(action_chunk), te_counts, True)

    def sample():
        eval_libero.sample_action_chunk(config, policy, obs, action_chunk, *te_state)
        torch.cuda.synchronize()

    return sample


def main(
    model: Literal["smolvla", "pi05"],
    methods: Sequence[str] = tuple(eval_libero.METHODS),
    config: eval_libero.EvalConfig = eval_libero.EvalConfig(),
    num_trials: int = 100,
    device: str = "cuda",
    output_dir: str = "eval_output",
):
    # latency depends on neither the task nor the scene, so one observation of one task suffices
    env_cfg = LiberoEnv(task="libero_spatial", task_ids=[0])
    policy, prepare_obs, _ = eval_libero.load_policy(model, env_cfg, device)
    env = make_env(env_cfg, n_envs=1)["libero_spatial"][0]
    observation, _ = env.reset(seed=[0], options={NEW_ROLLOUT_OPTION: True})
    obs = prepare_obs(env, observation)
    env.close()
    num_flow_steps = config.num_flow_steps or policy.num_flow_steps

    samplers = {}
    for name in methods:
        method = eval_libero.METHODS[name]
        if isinstance(method, eval_libero.TEMethodConfig):
            method = dataclasses.replace(method, num_queries=policy.action_chunk_size)
        # compute is the same for any delay > 0, so time at delay 1
        c = dataclasses.replace(
            config, num_flow_steps=num_flow_steps, inference_delay=1, execute_horizon=1, method=method
        )
        samplers[name] = make_sampler(c, policy, obs)
    for sample in samplers.values():
        for _ in range(10):  # warm-up
            sample()
    # round-robin over methods, so load from other jobs on a shared GPU hits every method alike
    times_ms = collections.defaultdict(list)
    for _ in range(num_trials):
        for name, sample in samplers.items():
            start = time.perf_counter()
            sample()
            times_ms[name].append(1000 * (time.perf_counter() - start))

    results = collections.defaultdict(list)
    for name, t in times_ms.items():
        print(f"{model} {name}: median {statistics.median(t):.2f} ms, {statistics.mean(t):.2f} ± {statistics.stdev(t):.2f}")
        results["model"].append(model)
        results["method"].append(name)
        results["latency_ms"].append(statistics.mean(t))
        results["latency_ms_std"].append(statistics.stdev(t))
        results["latency_ms_median"].append(statistics.median(t))
    output_path = pathlib.Path(output_dir) / "latency.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, mode="a", header=not output_path.exists(), index=False)


if __name__ == "__main__":
    tyro.cli(main)
