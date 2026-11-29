import numpy as np
import torch
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent


class _PlannerImpl(LatentPolicyAgent):
    """Dev v2: baseline + rate-limited, clock-capped pure-pursuit tracking + path cost + bf16 sampling."""

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, trace=False,
                 sample_dtype="fp32", n_cand=None, target="threshold", lookahead=1.0,
                 loc_back=1, loc_fwd=2, clock_slack=0.5, max_rate=2.0, cost="final", path_w="linear",
                 **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates = n_cand or candidates
        self.tau = tau
        self.trace_on, self.sample_dtype = trace, sample_dtype
        self.target_mode, self.lookahead = target, lookahead
        self.loc_back, self.loc_fwd, self.clock_slack, self.max_rate = loc_back, loc_fwd, clock_slack, max_rate
        self.cost_mode, self.path_w = cost, path_w
        b = torch.arange(1, self.generate + 1, dtype=torch.float32, device=self.device)
        self.w = b / b.sum() if path_w == "linear" else torch.full_like(b, 1 / len(b))
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError("init_frame is required with goal_frames")
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.trace, self.k, self.pos = [], 0, 0.0
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            init = self._encode(np.asarray(init_frame)[None])
            prev = torch.cat([init, self.goals[:-1]])
            self.gap = (self.goals - prev).square().sum(-1)
            # Reference polyline R_0 = init, R_{j+1} = g_j; position s = j + alpha lies on [R_j, R_{j+1}].
            self.R = torch.cat([init, self.goals])
            if self.trace_on:
                self.trace.append(dict(gap=self.gap.tolist()))

    # ----------------------------------------------------------------------------- targets
    def goal_index(self, z):
        while self.index < len(self.goals) - 1 and \
                (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]:
            self.index += 1
        return self.index

    def _ref(self, s):
        """Reference latent at fractional positions s (tensor) by linear interpolation."""
        M = self.R.shape[0] - 1
        s = s.clamp(0, M)
        j = s.floor().long().clamp(max=M - 1)
        a = (s - j).unsqueeze(-1)
        return self.R[j] * (1 - a) + self.R[j + 1] * a

    def _localize(self, z):
        """Project z onto the polyline segments in a window around the current position."""
        M = self.R.shape[0] - 1
        j0 = int(self.pos)
        lo, hi = max(0, j0 - self.loc_back), min(M - 1, j0 + self.loc_fwd)
        a = self.R[lo:hi + 1]
        u = self.R[lo + 1:hi + 2] - a
        alpha = (((z - a) * u).sum(-1) / u.square().sum(-1).clamp_min(1e-6)).clamp(0, 1)
        e = (z - a - alpha[:, None] * u).square().sum(-1)
        i = int(e.argmin())
        return lo + i + float(alpha[i])

    def _update_pos(self, z):
        # Localize, cap at the reference clock (+ slack), and move forward at most max_rate x the
        # reference pace (one interval = `generate` calls), so look-alike subgoals ahead can't pull
        # the target forward in one jump. Progress never decreases.
        s = self._localize(z)
        if self.clock_slack is not None:
            s = min(s, self.k / self.generate + self.clock_slack)
        if s > self.pos:
            self.pos += min(s - self.pos, self.max_rate / self.generate)
        M = self.R.shape[0] - 1
        tgt = min(self.pos + self.lookahead, M)
        self.index = int(min(max(np.ceil(tgt) - 1, 0), M - 1))
        return s

    # ----------------------------------------------------------------------------- models
    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    def _sample(self, ctx):
        if self.sample_dtype == "bf16":
            with self._autocast():
                return self.policy.sample(ctx, self.generate, self.n_steps, self.lag, self.generator)
        return self.policy.sample(ctx, self.generate, self.n_steps, self.lag, self.generator)

    def _costs(self, pred, goal):
        if self.target_mode == "threshold":
            return (pred[:, -1] - goal).square().sum(-1)
        b = torch.arange(1, self.generate + 1, dtype=torch.float32, device=self.device)
        if self.cost_mode == "final":
            tgt = self._ref(torch.tensor([self.pos + self.lookahead], device=self.device))[0]
            return (pred[:, -1] - tgt).square().sum(-1)
        tgts = self._ref(self.pos + self.lookahead * b / self.generate)          # (generate, D)
        per = (pred - tgts[None]).square().sum(-1)                                # (n, generate)
        return per @ self.w

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError("Call agent.reset(goal_frames, init_frame) before step().")
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        rec = None
        if self.target_mode == "threshold":
            goal = self.goals[self.goal_index(z)]
            s_loc = None
        else:
            goal = None
            s_loc = self._update_pos(z)
        if self.trace_on:
            rec = dict(k=self.k, m=self.index, pos=self.pos, s=s_loc,
                       d=(self.goals - z).square().sum(-1).tolist())
        if not self.queue:
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            n = self.candidates
            blocks = self._sample(torch.stack(pctx)[None].expand(n, -1, -1))
            best = 0
            if n > 1:
                past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = self._costs(pred.float(), goal)
                best = int(self.last_distance.argmin())
                if rec is not None:
                    c = self.last_distance
                    rec.update(cmin=float(c.min()), cmed=float(c.median()), cmax=float(c.max()), best=best)
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        if rec is not None:
            self.trace.append(rec)
        self.k += 1
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block


# Settings of this experiment (everything else is the baseline behaviour).
PLANNER_SETTINGS = {
    'sample_dtype': 'bf16',
    'target': 'pursuit',
    'cost': 'final',
}


class GoalPlanningAgent(_PlannerImpl):
    """Planner used by the evaluation cell; PLANNER_SETTINGS are applied on top of cell 8's arguments."""

    def __init__(self, policy_path, device="cuda", **kwargs):
        super().__init__(policy_path, device, **{**PLANNER_SETTINGS, **kwargs})
