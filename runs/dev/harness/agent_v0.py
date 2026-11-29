import numpy as np
import torch
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent


class GoalPlanningAgent(LatentPolicyAgent):
    """Baseline planner + opt-in trace + optional bf16 policy sampling (dev v0)."""

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, trace=False,
                 sample_dtype="fp32", **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.trace_on, self.sample_dtype = trace, sample_dtype
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError("init_frame is required with goal_frames")
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.trace, self.k = [], 0
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals - prev).square().sum(-1)
            if self.trace_on:
                self.trace.append(dict(gap=self.gap.tolist()))

    def goal_index(self, z):
        while self.index < len(self.goals) - 1 and \
                (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]:
            self.index += 1
        return self.index

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    def _sample(self, ctx, n):
        if self.sample_dtype == "bf16":
            with self._autocast():
                return self.policy.sample(ctx, self.generate, self.n_steps, self.lag, self.generator)
        return self.policy.sample(ctx, self.generate, self.n_steps, self.lag, self.generator)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError("Call agent.reset(goal_frames, init_frame) before step().")
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        rec = None
        if self.trace_on:
            rec = dict(k=self.k, m=self.index, d=(self.goals - z).square().sum(-1).tolist())
        if not self.queue:
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            n = self.candidates
            blocks = self._sample(torch.stack(pctx)[None].expand(n, -1, -1), n)
            best = 0
            if n > 1:
                past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = (pred[:, -1].float() - goal).square().sum(-1)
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
