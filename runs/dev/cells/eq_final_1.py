import contextlib

import numpy as np
import torch
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent


class _PlannerImpl(LatentPolicyAgent):
    """Test-time planner over policy action chunks with the latent world model.

    Same loop as the baseline (sample candidate chunks from the policy, imagine them with the world
    model, execute the first block of the best one, replan every block), plus the changes below.
    Every change is a keyword argument; the value in [brackets] gives back the baseline exactly.

      switch_tau      Subgoal switching threshold, used instead of cell 8's tau [None -> tau = 0.25].
                      The baseline advances from g_m only when ||z - g_m||^2 < tau * gap_m. The policy
                      rarely matches the scripted pose that closely around a placement, so the index
                      froze on an already-finished subgoal and the planner kept steering back to it.
      stall_rho,      Stall release [None]: if the agent stays farther than stall_rho * gap_m from the
      stall_k         active subgoal for stall_k calls, advance it (normal tracking sits at 0.7-1.0 gap).
      path_cost       Score the whole imagined trajectory against the subgoal path (time-aligned,
                      interpolated between subgoal latents) instead of only its last latent [False].
      warm_start,     Add the previously chosen chunk (shifted by the executed blocks, its new tail
      guard           inpainted with Diffusion Forcing) as a candidate, and keep it unless a fresh
                      candidate is better by the relative margin `guard` [False, 0].
      n_candidates    Candidate chunks per replan, used instead of cell 8's `candidates` [None].
      bf16_sampling   Run the policy sampler under bf16 autocast (about 4x faster than fp32, which
                      funds more candidates at the baseline's wall-clock time) [False].
      mc_dropout      Score with the mean cost over this many MC-dropout world-model rollouts [0].
    """

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, switch_tau=None,
                 stall_rho=None, stall_k=24, path_cost=False, warm_start=False, guard=0.0,
                 n_candidates=None, bf16_sampling=False, mc_dropout=0, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates = n_candidates or candidates
        self.tau = tau if switch_tau is None else switch_tau
        self.stall_rho, self.stall_k = stall_rho, stall_k
        self.path_cost, self.warm_start, self.guard = path_cost, warm_start, guard
        self.bf16_sampling, self.mc_dropout = bf16_sampling, mc_dropout
        b = torch.arange(1, self.generate + 1, dtype=torch.float32, device=self.device)
        self.path_weights = b / b.sum()          # later blocks count more
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError("init_frame is required with goal_frames")
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.plan, self.stall, self.calls, self.seed = None, 0, 0, int(seed or 0)
        if goal_frames is not None:
            # Encode all M subgoal frames (M, 128, 256, 3) -> (M, 192).
            self.goals = self._encode(np.asarray(goal_frames))
            init = self._encode(np.asarray(init_frame)[None])
            prev = torch.cat([init, self.goals[:-1]])
            self.gap = (self.goals - prev).square().sum(-1)
            self.path = torch.cat([init, self.goals])   # path[j + 1] = g_j, path[0] = first frame

    # ------------------------------------------------------------------ subgoal tracking
    def goal_index(self, z):
        start = self.index
        # Advance monotonically while ||z_k - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2.
        while self.index < len(self.goals) - 1 and \
                (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]:
            self.index += 1
        if self.stall_rho is not None and self.index < len(self.goals) - 1:
            d = (z - self.goals[self.index]).square().sum()
            far = self.index == start and d > self.stall_rho * self.gap[self.index]
            self.stall = self.stall + 1 if far else 0
            if self.stall >= self.stall_k:
                self.index, self.stall = self.index + 1, 0
        return self.index

    def _path_targets(self, z):
        """Subgoal path from the current position on, one target per imagined block."""
        m = self.index
        a, b = self.path[m], self.path[m + 1]          # active segment: g_{m-1} -> g_m
        u = b - a
        alpha = (((z - a) * u).sum() / u.square().sum().clamp_min(1e-6)).clamp(0, 1)
        s = m + alpha + torch.arange(1, self.generate + 1, device=self.device) / self.generate
        last = len(self.path) - 1
        s = s.clamp(max=last)
        j = s.floor().long().clamp(max=last - 1)
        w = (s - j)[:, None]
        return self.path[j] * (1 - w) + self.path[j + 1] * w   # (generate, 192)

    # ------------------------------------------------------------------ models
    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    def _sampler_precision(self):
        # bf16 only where it is native (Ampere+). On e.g. a Colab T4 the notebook's autocast would be
        # float16, which can overflow in the policy, so fall back to the baseline's float32 there.
        native = self._device_type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        if self.bf16_sampling and native:
            return torch.autocast("cuda", torch.bfloat16)
        return contextlib.nullcontext()

    def _velocity(self, ctx, x, t):
        with self._sampler_precision():
            return self.policy(ctx, x, t).float()

    def _sample(self, ctx, n):
        with self._sampler_precision():
            return self.policy.sample(ctx.expand(n, -1, -1), self.generate, self.n_steps, self.lag, self.generator)

    def _incumbent(self, ctx):
        """Previous plan shifted by the executed blocks; the new tail is inpainted by Diffusion
        Forcing (clean prefix tokens at noise level 0, tail tokens denoised from pure noise)."""
        keep = self.plan[self.execute:]
        x = torch.randn(1, self.generate, keep.shape[-1], device=self.device, generator=self.generator)
        x[0, :len(keep)] = keep
        t0 = torch.ones(1, self.generate, device=self.device)
        t0[0, :len(keep)] = 0
        for s in range(self.n_steps):                  # same Euler grid as DFPolicy.sample
            t_now, t_next = t0 * (1 - s / self.n_steps), t0 * (1 - (s + 1) / self.n_steps)
            x = x + (t_next - t_now)[..., None] * self._velocity(ctx, x, t_now)
        return x

    def _imagine(self, blocks):
        """Roll candidates forward from the last C<=3 real latents -> (R, n, generate, 192)."""
        n = len(blocks)
        # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
        # and the current frame with the n candidate chunks of length `generate`.
        past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        ctx = torch.stack(self.frames)[None].expand(n, -1, -1)
        r = max(1, self.mc_dropout)
        if r > 1:
            ctx, acts = ctx.repeat(r, 1, 1), acts.repeat(r, 1, 1)
            dev = torch.device(self.device)
            rng = torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else [])
            with rng:
                torch.cuda.manual_seed(self.seed * 1000 + self.calls)   # reproducible dropout masks
                self.encoder.predictor.train()     # dropout only; pred_proj (BatchNorm) stays in eval
                try:
                    with self._autocast():
                        pred = self.encoder.rollout(ctx, self.encoder.action_encoder(acts), self.generate)
                finally:
                    self.encoder.predictor.eval()
        else:
            with self._autocast():
                pred = self.encoder.rollout(ctx, self.encoder.action_encoder(acts), self.generate)
        return pred.float().view(r, n, self.generate, -1)

    def _cost(self, pred, z):
        if self.path_cost:
            per = (pred - self._path_targets(z)).square().sum(-1) @ self.path_weights
        else:   # baseline: distance of the final imagined latent to the active subgoal
            per = (pred[:, :, -1] - self.goals[self.index]).square().sum(-1)
        return per.mean(0)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError("Call agent.reset(goal_frames, init_frame) before step().")
        # 1. Encode the current (128, 256, 3) frame into z_k in R^192 and update the subgoal index.
        z = self._encode(frame[None])[0]
        self.frames = (self.frames + [z])[-self.encoder.cfg.context:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)
        if not self.queue:
            # 2. Sample N candidate chunks (N, generate, 125), plus the incumbent plan if enabled.
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            ctx = torch.stack(pctx)[None]
            n = self.candidates
            blocks = self._sample(ctx, n)
            if self.warm_start and self.plan is not None:
                blocks = torch.cat([blocks, self._incumbent(ctx)])
            best = 0
            if len(blocks) > 1:
                # 3. Imagine every candidate with the world model and score it.
                cost = self._cost(self._imagine(blocks), z)
                self.last_distance = cost
                pick = cost.clone()
                if len(blocks) > n:                 # keep the incumbent unless clearly beaten
                    pick[n] = pick[n] * (1 - self.guard)
                best = int(pick.argmin())
            # 4. Execute the first `execute` blocks of the chosen chunk.
            self.plan = blocks[best]
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        self.calls += 1
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block


# Settings of this experiment (everything else is the baseline behaviour).
PLANNER_SETTINGS = {
    'bf16_sampling': True,
    'switch_tau': 0.5,
    'mc_dropout': 4,
}


class GoalPlanningAgent(_PlannerImpl):
    """Planner used by the evaluation cell; PLANNER_SETTINGS are applied on top of cell 8's arguments."""

    def __init__(self, policy_path, device="cuda", **kwargs):
        super().__init__(policy_path, device, **{**PLANNER_SETTINGS, **kwargs})
