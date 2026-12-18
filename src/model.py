"""Flow sampling for LIBERO using LeRobot policies.

Time follows Kinetix: t=0 is noise, t=1 is action, velocity = action - noise. Action chunks stay in the policy's
internal action space (normalized, padded to `max_action_dim`); only executed actions get postprocessed for the env.
"""

import math
import sys
from typing import Callable, TypeAlias
from unittest import mock

import torch
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS

Context: TypeAlias = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def get_prefix_weights(start: int, end: int, total: int) -> torch.Tensor:
    """RTC exponential weights on the overlap with the previous chunk."""
    start = min(start, end)
    idx = torch.arange(total, dtype=torch.float32)
    w = torch.clip((start - 1 - idx) / (end - start + 1) + 1, 0, 1)
    w = w * torch.expm1(w) / (math.e - 1)
    return torch.where(idx >= end, 0.0, w)


class FlowPolicy:
    def __init__(self, policy: PreTrainedPolicy):
        assert policy.config.type in ("smolvla", "pi05"), policy.config.type
        self.policy = policy.eval().requires_grad_(False)
        self.action_chunk_size = policy.config.chunk_size
        self.action_dim = policy.config.max_action_dim
        # dims the env executes; the rest is padding, so prefix constraints and losses only look at these
        self.real_action_dim = policy.config.output_features[ACTION].shape[0]
        # the checkpoint's own number of flow steps (SmolVLA calls it `num_steps`)
        self.num_flow_steps = getattr(policy.config, "num_inference_steps", None) or policy.config.num_steps
        self._modeling = sys.modules[type(policy.model).__module__]

    def encode(self, obs: dict) -> Context:
        """Runs the VLM prefix once per observation and returns LeRobot's velocity function bound to its KV cache.

        LeRobot's `sample_actions` builds the prefix cache and hands `euler_integrate` a closure
        `denoise_fn(x_t, time)` (time 1 = noise, 0 = action); we intercept that closure instead of integrating.
        """
        captured = []

        def capture(denoise_fn, noise, num_steps, **kwargs):
            captured.append(denoise_fn)
            return noise

        with mock.patch.object(self._modeling, "euler_integrate", capture):
            self.policy.predict_action_chunk(obs)
        return captured[0]

    def __call__(self, ctx: Context, x_t: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
        # flip before casting to float32, so the time LeRobot sees is bit-identical to its own `1.0 + step * dt`
        time = torch.as_tensor(1 - time, dtype=torch.float32, device=x_t.device).expand(x_t.shape[0])
        return -ctx(x_t, time).to(x_t.dtype)

    def _noise(self, obs: dict) -> torch.Tensor:
        tokens = obs[OBS_LANGUAGE_TOKENS]
        return torch.randn(tokens.shape[0], self.action_chunk_size, self.action_dim, device=tokens.device)

    def _euler(self, ctx: Context, x_0: torch.Tensor, num_steps: int) -> torch.Tensor:
        dt = 1 / num_steps
        x_t = x_0
        for i in range(num_steps):
            x_t = x_t + dt * self(ctx, x_t, i * dt)
        return x_t

    @torch.no_grad()
    def action(self, obs: dict, num_steps: int) -> torch.Tensor:
        return self._euler(self.encode(obs), self._noise(obs), num_steps)

    @torch.no_grad()
    def realtime_action(
        self,
        obs: dict,
        num_steps: int,
        prev_action_chunk: torch.Tensor,  # [batch, horizon, action_dim]
        inference_delay: int,
        prefix_attention_horizon: int,
        max_guidance_weight: float,
    ) -> torch.Tensor:
        ctx = self.encode(obs)
        dt = 1 / num_steps
        weights = get_prefix_weights(
            inference_delay, prefix_attention_horizon, self.action_chunk_size
        ).to(prev_action_chunk.device)[:, None]

        x_t = self._noise(obs)
        for i in range(num_steps):
            t = i * dt
            # samples are independent, so one VJP of the batch equals the per-sample VJPs of Kinetix's vmap
            with torch.enable_grad():
                x = x_t.detach().requires_grad_()
                v_t = self(ctx, x, t)
                x_1 = x + v_t * (1 - t)
                error = (prev_action_chunk - x_1.detach()) * weights
                error[..., self.real_action_dim :] = 0
                (pinv_correction,) = torch.autograd.grad(x_1, x, error)
            # constants from paper
            inv_r2 = (t**2 + (1 - t) ** 2) / ((1 - t) ** 2)
            c = (1 - t) / t if t > 0 else max_guidance_weight
            guidance_weight = min(c * inv_r2, max_guidance_weight)
            x_t = x_t + dt * (v_t.detach() + guidance_weight * pinv_correction)
        return x_t

    @torch.no_grad()
    def paint_action(
        self,
        obs: dict,
        num_steps: int,
        prev_action_chunk: torch.Tensor,  # [B, H, action_dim]
        inference_delay: int,
    ) -> torch.Tensor:
        """PAINT with backward Euler inversion and two forward passes."""
        ctx = self.encode(obs)
        prefix_mask = (torch.arange(self.action_chunk_size, device=prev_action_chunk.device) < inference_delay)[
            None, :, None
        ]  # [1, H, 1]

        x_0_free = self._noise(obs)
        x_1_naive = self._euler(ctx, x_0_free, num_steps)
        x_1_target = torch.where(prefix_mask, prev_action_chunk, x_1_naive)

        x_0_star = self._invert_euler(ctx, x_1_target, num_steps)
        x_0_repaint = torch.where(prefix_mask, x_0_star, x_0_free)
        return self._euler(ctx, x_0_repaint, num_steps)

    def _invert_euler(self, ctx: Context, x_1_target: torch.Tensor, num_steps: int) -> torch.Tensor:
        """Backward Euler from t=1-dt down to 0: x_{t-dt} = x_t - dt · v_θ(x_t, t). N model calls."""
        dt = 1.0 / num_steps
        x_t, time = x_1_target, 1.0 - dt
        for _ in range(num_steps):
            x_t, time = x_t - dt * self(ctx, x_t, time), time - dt
        return x_t

    @torch.no_grad()
    def te_action(
        self,
        obs: dict,
        num_steps: int,
        te_ensemble: torch.Tensor,  # [B, H, action_dim]
        te_counts: torch.Tensor,  # [num_queries, 1]
        te_is_init: bool,
        num_queries: int,
        ensemble_weights: torch.Tensor,  # [num_queries]
        ensemble_weights_cumsum: torch.Tensor,  # [num_queries]
        execute_horizon: int,  # actions executed between calls
    ):
        """
        Temporal Ensembling (TE), the exponential weighting of Zhao et al. [2023]: w_i = exp(-m * i).

        Returns
        -------
        action_chunk   : [B, H, action_dim]  ensemble output (full chunk)
        te_ensemble    : [B, H, action_dim]  updated ensemble for the next call
        te_counts      : [num_queries, 1]    updated counts for the next call
        te_is_init     : bool                always False after first call
        """
        x_1 = self.action(obs, num_steps)

        if te_is_init:
            # first call — no prior ensemble to blend with
            new_ensemble = x_1
            new_counts = torch.ones((num_queries, 1), dtype=torch.long, device=x_1.device)
        else:
            # positions with a prior prediction: weighted average between old and new prediction (assumes num_queries == H)
            # positions no earlier chunk reached (count 0, the last execute_horizon): take the newest prediction
            counts = te_counts  # [H, 1]
            w_prev = ensemble_weights_cumsum[counts - 1]  # [H, 1]
            w_new = ensemble_weights[counts]  # [H, 1]
            w_sum = ensemble_weights_cumsum[counts]  # [H, 1]
            new_ensemble = torch.where(counts > 0, (te_ensemble * w_prev + x_1 * w_new) / w_sum, x_1)  # [B, H, D]
            new_counts = torch.clip(counts + 1, max=num_queries)

        # slide: remove the executed actions, pad end with zeros, to align with the next call `execute_horizon` steps later
        s = execute_horizon
        next_ensemble = torch.cat([new_ensemble[:, s:, :], torch.zeros_like(new_ensemble[:, :s, :])], dim=1)
        next_counts = torch.cat([new_counts[s:], torch.zeros_like(new_counts[:s])])  # new slots: no prediction yet
        return new_ensemble, next_ensemble, next_counts, False

    @torch.no_grad()
    def freebar_action(
        self,
        obs: dict,
        num_steps: int,
        prev_action_chunk: torch.Tensor,
        inference_delay: int,
        execute_horizon: int,
        alpha: float = 10.0,
        max_guidance_weight: float = 5.0,
        exp_decay_rate: float = 3.0,
    ) -> torch.Tensor:
        """FreeBAR with the validity mask, weighted barrier and remaining flow time."""
        ctx = self.encode(obs)
        h = self.action_chunk_size
        dt = 1.0 / num_steps
        d = inference_delay
        execute_horizon = min(execute_horizon, h)

        indices = torch.arange(h, dtype=torch.float32, device=prev_action_chunk.device)
        safe_span = max(execute_horizon - d, 1.0)
        normalized_pos = (indices - d + 1.0) / safe_span
        middle_weights = torch.exp(-exp_decay_rate * normalized_pos)
        is_prefix = indices < d
        is_middle = (indices >= d) & (indices < execute_horizon)
        weights = torch.where(is_prefix, 1.0, torch.where(is_middle, middle_weights, 0.0))[:, None]
        weights = weights * (indices < h - execute_horizon)[:, None]
        weights = weights * (torch.arange(self.action_dim, device=weights.device) < self.real_action_dim)

        x_t = self._noise(obs)
        for i in range(num_steps):
            t = i * dt
            v_theta = self(ctx, x_t, t)
            x_1_pred = x_t + v_theta * (1.0 - t)
            error = x_1_pred - prev_action_chunk

            weighted_error = weights * error
            h_val = -0.5 * torch.sum(weights * error**2, dim=(-2, -1))  # [B]
            g = -weighted_error

            tau = 1.0 - t
            b = (-alpha * h_val) / tau
            g_dot_v = torch.sum(g * v_theta, dim=(-2, -1))
            g_norm_sq = torch.sum(g**2, dim=(-2, -1)) + 1e-8
            lambda_cbf = torch.clip(torch.clip(b - g_dot_v, min=0.0) / g_norm_sq, max=max_guidance_weight)
            x_t = x_t + dt * (v_theta + lambda_cbf[:, None, None] * g)
        return x_t

    @torch.no_grad()
    def pag_action(
        self,
        obs: dict,
        num_steps: int,
        prev_action_chunk: torch.Tensor,  # [batch, horizon, action_dim], shifted by execute_horizon, zero-padded
        inference_delay: int,
    ) -> torch.Tensor:
        """Prefix Action Guidance (PAG)"""
        ctx = self.encode(obs)
        # committed-prefix mask M: M_j = 1 iff j < d
        mask = (torch.arange(self.action_chunk_size, device=prev_action_chunk.device) < inference_delay)[None, :, None]
        x_t = self._noise(obs)
        for i in range(num_steps):
            t, t_next = i / num_steps, (i + 1) / num_steps
            v_t = self(ctx, x_t, t)
            x_1_hat = x_t + (1 - t) * v_t  # action endpoint
            x_1_tilde = torch.where(mask, prev_action_chunk, x_1_hat)  # projection onto the committed prefix
            x_t = x_1_tilde - (1 - t_next) * v_t
        return x_t
