"""Asynchronous action chunking on LIBERO with LeRobot checkpoints."""

import collections
import dataclasses
import pathlib
from typing import Literal, Sequence

import numpy as np
import pandas as pd
import torch
import tyro
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import NEW_ROLLOUT_OPTION, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION

import model as _model

MODELS = {
    "smolvla": "lerobot/smolvla_libero",
    "pi05": "lerobot/pi05_libero_finetuned_v044",
}
# LIBERO env cameras are `observation.images.{image,image2}`; checkpoints trained under other names need a rename
RENAME_MAPS = {
    "smolvla": {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    },
}


@dataclasses.dataclass(frozen=True)
class NaiveMethodConfig:
    pass


@dataclasses.dataclass(frozen=True)
class RealtimeMethodConfig:
    max_guidance_weight: float = 5.0


@dataclasses.dataclass(frozen=True)
class PAINTMethodConfig:
    pass


@dataclasses.dataclass(frozen=True)
class TEMethodConfig:
    k: float = -0.015
    num_queries: int = 50  # must equal the policy's chunk size


@dataclasses.dataclass(frozen=True)
class FreeBARMethodConfig:
    alpha: float = 10.0
    max_guidance_weight: float = 5.0
    exp_decay_rate: float = 3.0


@dataclasses.dataclass(frozen=True)
class PAGMethodConfig:
    pass


METHODS = {
    "naive": NaiveMethodConfig(),
    "te": TEMethodConfig(),
    "realtime": RealtimeMethodConfig(),
    "paint": PAINTMethodConfig(),
    "freebar": FreeBARMethodConfig(),
    "pag": PAGMethodConfig(),
}


@dataclasses.dataclass(frozen=True)
class EvalConfig:
    num_episodes: int = 50  # per task, one per LIBERO init state
    batch_size: int = 10  # parallel envs per task
    use_async_envs: bool = True
    num_flow_steps: int | None = None  # None: the checkpoint's own number of flow steps

    inference_delay: int = 0
    execute_horizon: int = 1
    method: (
        NaiveMethodConfig
        | RealtimeMethodConfig
        | PAINTMethodConfig
        | TEMethodConfig
        | FreeBARMethodConfig
        | PAGMethodConfig
    ) = NaiveMethodConfig()


def handoff_jump(actions: np.ndarray, first_done_idx: np.ndarray, inference_delay: int, execute_horizon: int):
    """Mean L2 jump between consecutive environment actions at the handoff."""
    t = np.arange(1, actions.shape[0])[:, None]
    boundary = t % execute_horizon == inference_delay % execute_horizon
    jumps = np.linalg.norm(actions[1:] - actions[:-1], axis=-1)
    valid = boundary & (t <= first_done_idx)
    return jumps[valid].mean() if valid.any() else np.nan


def sample_action_chunk(
    config: EvalConfig,
    policy: _model.FlowPolicy,
    obs: dict,
    action_chunk: torch.Tensor,
    te_ensemble: torch.Tensor,
    te_counts: torch.Tensor,
    te_is_init: bool,
):
    """One inference call of `config.method`: the next action chunk, plus the updated TE state."""
    if isinstance(config.method, NaiveMethodConfig):
        next_action_chunk = policy.action(obs, config.num_flow_steps)
    elif isinstance(config.method, RealtimeMethodConfig):
        prefix_attention_horizon = policy.action_chunk_size - config.execute_horizon
        assert (
            config.inference_delay <= policy.action_chunk_size
            and prefix_attention_horizon <= policy.action_chunk_size
        ), f"{config.inference_delay=} {prefix_attention_horizon=} {policy.action_chunk_size=}"
        next_action_chunk = policy.realtime_action(
            obs,
            config.num_flow_steps,
            action_chunk,
            config.inference_delay,
            prefix_attention_horizon,
            config.method.max_guidance_weight,
        )
    elif isinstance(config.method, PAINTMethodConfig):
        assert config.inference_delay <= policy.action_chunk_size, f"{config.inference_delay=}"
        next_action_chunk = policy.paint_action(
            obs,
            config.num_flow_steps,
            action_chunk,
            config.inference_delay,
        )
    elif isinstance(config.method, TEMethodConfig):
        # TE queries the policy every `execute_horizon` steps and slides its ensemble by that many actions per call
        assert config.method.num_queries == policy.action_chunk_size, f"{config.method.num_queries=}"
        ensemble_weights = torch.exp(config.method.k * torch.arange(config.method.num_queries, device=action_chunk.device))
        next_action_chunk, te_ensemble, te_counts, te_is_init = policy.te_action(
            obs,
            config.num_flow_steps,
            te_ensemble,
            te_counts,
            te_is_init,
            config.method.num_queries,
            ensemble_weights,
            torch.cumsum(ensemble_weights, dim=0),
            config.execute_horizon,
        )
    elif isinstance(config.method, FreeBARMethodConfig):
        next_action_chunk = policy.freebar_action(
            obs,
            config.num_flow_steps,
            action_chunk,
            config.inference_delay,
            config.execute_horizon,
            config.method.alpha,
            config.method.max_guidance_weight,
            config.method.exp_decay_rate,
        )
    elif isinstance(config.method, PAGMethodConfig):
        # the committed prefix must lie inside the part of the previous chunk that the shift keeps
        assert config.inference_delay <= policy.action_chunk_size - config.execute_horizon, (
            f"{config.inference_delay=} {config.execute_horizon=} {policy.action_chunk_size=}"
        )
        next_action_chunk = policy.pag_action(
            obs,
            config.num_flow_steps,
            action_chunk,
            config.inference_delay,
        )
    else:
        raise ValueError(f"Unknown method: {config.method}")
    return next_action_chunk, te_ensemble, te_counts, te_is_init


def load_policy(model: str, env_cfg: LiberoEnv, device: str):
    """Load the policy and its observation and action pipelines."""
    repo_id = MODELS[model]
    rename_map = RENAME_MAPS.get(model, {})
    policy_cfg = PreTrainedConfig.from_pretrained(repo_id)
    policy_cfg.pretrained_path = repo_id
    policy_cfg.device = device
    if hasattr(policy_cfg, "compile_model"):
        policy_cfg.compile_model = False
    policy = make_policy(policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg,
        pretrained_path=repo_id,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)

    def prepare_obs(env, observation) -> dict:
        obs = preprocess_observation(observation)
        obs["task"] = list(env.call("task_description"))
        return preprocessor(env_preprocessor(obs))

    def to_env_action(action: torch.Tensor) -> np.ndarray:
        action = postprocessor(action[:, : policy_cfg.output_features[ACTION].shape[0]])  # drop padding dims
        return env_postprocessor({ACTION: action})[ACTION].cpu().numpy()

    return _model.FlowPolicy(policy), prepare_obs, to_env_action


def rollout(
    config: EvalConfig,
    policy: _model.FlowPolicy,
    env,
    prepare_obs,
    to_env_action,
    seeds: list[int],
):
    """First episode of each env in the batch. All envs run until the slowest one is done, as in `lerobot-eval`."""
    observation, _ = env.reset(seed=seeds, options={NEW_ROLLOUT_OPTION: True})
    max_steps = env.call("_max_episode_steps")[0]
    d, s = config.inference_delay, config.execute_horizon
    num_envs = env.num_envs

    obs = prepare_obs(env, observation)
    action_chunk = policy.action(obs, config.num_flow_steps)  # [batch, horizon, action_dim]
    te_num_queries = config.method.num_queries if isinstance(config.method, TEMethodConfig) else 1
    te_counts = torch.ones((te_num_queries, 1), dtype=torch.long, device=action_chunk.device)
    te_state = (torch.zeros_like(action_chunk), te_counts, True)

    actions = np.zeros((max_steps, num_envs, 0))  # executed env actions, sized on the first step
    done = np.zeros(num_envs, dtype=bool)
    success = np.zeros(num_envs, dtype=bool)
    first_done_idx = np.full(num_envs, max_steps - 1)
    con_sum, match_count = 0.0, 0
    step = 0
    while not done.all() and step < max_steps:
        next_action_chunk, *te_state = sample_action_chunk(config, policy, obs, action_chunk, *te_state)

        # we execute `inference_delay` actions from the *previously generated* action chunk, and then the remaining
        # `execute_horizon - inference_delay` actions from the newly generated action chunk
        action_chunk_to_execute = torch.cat([action_chunk[:, :d], next_action_chunk[:, d:s]], dim=1)
        if d > 0:
            r = policy.real_action_dim
            prefix_diff = next_action_chunk[:, :d, :r] - action_chunk[:, :d, :r]
            prefix_con = torch.linalg.vector_norm(prefix_diff, dim=-1).mean(dim=1).cpu().numpy()
            con_sum += prefix_con[~done].sum()
            match_count += (~done).sum()
        # throw away the first `execute_horizon` actions from the newly generated action chunk, to align it with the
        # correct frame of reference for the next iteration
        action_chunk = torch.cat([next_action_chunk[:, s:], torch.zeros_like(next_action_chunk[:, :s])], dim=1)

        for action in action_chunk_to_execute.unbind(dim=1):
            env_action = to_env_action(action)
            if actions.shape[-1] == 0:
                actions = np.zeros((max_steps, num_envs, env_action.shape[-1]))
            actions[step] = env_action
            observation, _, terminated, truncated, info = env.step(env_action)
            info = info.get("final_info", info)
            success |= np.asarray(info.get("is_success", np.zeros(num_envs)), dtype=bool) & ~done
            newly_done = (terminated | truncated) & ~done
            first_done_idx[newly_done] = step
            done |= newly_done
            step += 1
            if done.all() or step == max_steps:
                break
        obs = prepare_obs(env, observation)

    return {
        "success": success,
        "actions": actions,
        "first_done_idx": first_done_idx,
        "con_sum": con_sum,
        "match_count": match_count,
    }


def eval(
    config: EvalConfig,
    policy: _model.FlowPolicy,
    env,
    prepare_obs,
    to_env_action,
    seed: int,
):
    """`config.num_episodes` first episodes of one LIBERO task, in batches of `env.num_envs`."""
    torch.manual_seed(seed)
    outs = [
        rollout(
            config,
            policy,
            env,
            prepare_obs,
            to_env_action,
            list(range(seed + start, seed + start + env.num_envs)),
        )
        for start in range(0, config.num_episodes, env.num_envs)
    ]
    success = np.concatenate([o["success"] for o in outs])
    match_count = sum(o["match_count"] for o in outs)
    return {
        "success": success.mean(),
        "con": sum(o["con_sum"] for o in outs) / match_count if match_count else 0.0,
        "chunk_discontinuity": handoff_jump(
            np.concatenate([o["actions"] for o in outs], axis=1),
            np.concatenate([o["first_done_idx"] for o in outs]),
            config.inference_delay,
            config.execute_horizon,
        ),
    }


def main(
    suite: Literal["libero_spatial", "libero_object", "libero_goal", "libero_10"],
    model: Literal["smolvla", "pi05"],
    inference_delays: Sequence[int] = (5, 10, 15, 20),
    execute_horizons: Sequence[int] = (25,),
    methods: Sequence[str] = tuple(METHODS),
    config: EvalConfig = EvalConfig(),
    task_ids: Sequence[int] | None = None,  # None: every task of the suite
    seed: int = 7,
    device: str = "cuda",
    output_dir: str = "eval_output",
):
    if not set(methods) <= METHODS.keys():
        raise ValueError(f"Choose methods from {tuple(METHODS)}")
    assert config.num_episodes % config.batch_size == 0, f"{config.num_episodes=} {config.batch_size=}"
    torch.backends.cuda.matmul.allow_tf32 = True  # as in `lerobot-eval`
    env_cfg = LiberoEnv(task=suite, task_ids=list(task_ids) if task_ids is not None else None)
    policy, prepare_obs, to_env_action = load_policy(model, env_cfg, device)
    h = policy.action_chunk_size
    config = dataclasses.replace(config, num_flow_steps=config.num_flow_steps or policy.num_flow_steps)

    runs = [(name, d, s) for d in inference_delays for s in execute_horizons for name in methods if d <= s <= h - d]
    skipped = [(d, s) for d in inference_delays for s in execute_horizons if not d <= s <= h - d]
    if skipped:
        print(f"skipping (delay, execute_horizon) {skipped}: need delay <= execute_horizon <= {h} - delay")

    output_path = pathlib.Path(output_dir) / "results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for name, inference_delay, execute_horizon in runs:
        method = METHODS[name]
        if isinstance(method, TEMethodConfig):
            method = dataclasses.replace(method, num_queries=h)
        c = dataclasses.replace(config, inference_delay=inference_delay, execute_horizon=execute_horizon, method=method)
        # fresh envs per run, so every method sees the same init states 0..num_episodes-1
        envs = make_env(env_cfg, n_envs=config.batch_size, use_async_envs=config.use_async_envs)[suite]
        results = collections.defaultdict(list)
        for task_id, env in envs.items():
            out = eval(c, policy, env, prepare_obs, to_env_action, seed)
            env.close()
            for k, v in out.items():
                results[k].append(v)
            results["model"].append(model)
            results["suite"].append(suite)
            results["task_id"].append(task_id)
            results["method"].append(name)
            results["delay"].append(inference_delay)
            results["execute_horizon"].append(execute_horizon)
            print(f"{model} {suite} task {task_id} {name} {inference_delay=} {execute_horizon=} success={out['success']:.3f}")
        pd.DataFrame(results).to_csv(output_path, mode="a", header=not output_path.exists(), index=False)


if __name__ == "__main__":
    tyro.cli(main)
