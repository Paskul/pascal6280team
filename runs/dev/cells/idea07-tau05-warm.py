import numpy as np
import torch
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent


class _PlannerImpl(LatentPolicyAgent):
    """Dev v5: v4 + abstain (execute the policy's own sample while the active subgoal is out of reach)."""

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, trace=False,
                 sample_dtype="fp32", n_cand=None, target="threshold", lookahead=1.0,
                 loc_back=1, loc_fwd=2, clock_slack=0.5, max_rate=2.0, cost="final", path_w="linear",
                 warm=False, guard=0.0, commit_k=0, commit_p=4, mc=0, mc_kappa=0.0, exec_n=None,
                 tau_set=None, stall_rho=None, stall_k=24, stall_next=True, abstain_rho=None, abstain_k=1, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates = n_cand or candidates
        self.tau = tau if tau_set is None else tau_set   # cell 8 always passes tau=0.25
        self.stall_rho, self.stall_k, self.stall_next = stall_rho, stall_k, stall_next
        self.abstain_rho, self.abstain_k = abstain_rho, abstain_k
        self.trace_on, self.sample_dtype = trace, sample_dtype
        self.target_mode, self.lookahead = target, lookahead
        self.loc_back, self.loc_fwd, self.clock_slack, self.max_rate = loc_back, loc_fwd, clock_slack, max_rate
        self.cost_mode, self.path_w = cost, path_w
        self.warm, self.guard, self.commit_k, self.commit_p = warm, guard, commit_k, commit_p
        self.mc, self.mc_kappa = mc, mc_kappa
        if exec_n is not None:
            self.execute = exec_n
        b = torch.arange(1, self.generate + 1, dtype=torch.float32, device=self.device)
        self.w = b / b.sum() if path_w == "linear" else torch.full_like(b, 1 / len(b))
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError("init_frame is required with goal_frames")
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.trace, self.zlog, self.k, self.pos, self.plan = [], [], 0, 0.0, None
        self.stall, self.far, self.far_m = 0, 0, 0
        self.mc_seed = int(seed or 0)
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            init = self._encode(np.asarray(init_frame)[None])
            prev = torch.cat([init, self.goals[:-1]])
            self.gap = (self.goals - prev).square().sum(-1)
            self.R = torch.cat([init, self.goals])
            if self.trace_on:
                self.trace.append(dict(gap=self.gap.tolist()))

    # ----------------------------------------------------------------------------- targets
    def goal_index(self, z):
        start = self.index
        while self.index < len(self.goals) - 1 and \
                (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]:
            self.index += 1
        if self.stall_rho is not None and self.index < len(self.goals) - 1:
            # Stall release: the agent has stayed farther than stall_rho * gap from the active subgoal
            # for stall_k calls (normal tracking sits at ~0.7-1.0 gap), so the subgoal was passed in a
            # different pose or is unreachable -> move on (optionally only if the next one is closer).
            m = self.index
            d_m = (z - self.goals[m]).square().sum()
            self.stall = self.stall + 1 if (self.index == start and d_m > self.stall_rho * self.gap[m]) else 0
            if self.stall >= self.stall_k and (not self.stall_next or
                                               (z - self.goals[m + 1]).square().sum() < d_m):
                self.index, self.stall = m + 1, 0
        return self.index

    def _ref(self, s):
        M = self.R.shape[0] - 1
        s = s.clamp(0, M)
        j = s.floor().long().clamp(max=M - 1)
        a = (s - j).unsqueeze(-1)
        return self.R[j] * (1 - a) + self.R[j + 1] * a

    def _localize(self, z):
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

    def _denoise(self, ctx, x, t0):
        """Euler-integrate tokens from per-token noise level t0 (n, h) to 0 on DFPolicy.sample's grid.
        Tokens with t0 = 0 are clean context and never move (Diffusion-Forcing inpainting)."""
        for s in range(self.n_steps):
            t_now, t_next = t0 * (1 - s / self.n_steps), t0 * (1 - (s + 1) / self.n_steps)
            if self.sample_dtype == "bf16":
                with self._autocast():
                    v = self.policy(ctx, x, t_now).float()
            else:
                v = self.policy(ctx, x, t_now).float()
            x = x + (t_next - t_now)[..., None] * v
        return x

    def _committed(self, ctx1):
        """Candidates that continue the previous plan: the incumbent (plan shifted by `execute` blocks,
        new tail inpainted) and `commit_k` candidates that keep only its first `commit_p` blocks."""
        h, e = self.generate, self.execute
        keep = self.plan[e:]                                    # (h - e, A) already-planned future
        out = []
        groups = ([(1, h - e)] if self.warm else []) + ([(self.commit_k, min(self.commit_p, h - e))]
                                                         if self.commit_k else [])
        for count, p in groups:
            x = torch.randn(count, h, keep.shape[-1], device=self.device, generator=self.generator)
            x[:, :p] = keep[:p]
            t0 = torch.ones(count, h, device=self.device)
            t0[:, :p] = 0
            out.append(self._denoise(ctx1.expand(count, -1, -1), x, t0))
        return torch.cat(out) if out else None

    def _rollout(self, blocks):
        n = len(blocks)
        past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        ctx = torch.stack(self.frames)[None].expand(n, -1, -1)
        if self.mc > 1:
            # MC dropout: the predictor was trained with dropout 0.1. pred_proj has BatchNorm -> stays eval.
            r = self.mc
            dev = torch.device(self.device)
            with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
                torch.cuda.manual_seed(self.mc_seed * 1000 + self.k)   # reproducible dropout masks
                self.encoder.predictor.train()
                try:
                    with self._autocast():
                        pred = self.encoder.rollout(ctx.repeat(r, 1, 1),
                                                    self.encoder.action_encoder(acts.repeat(r, 1, 1)), self.generate)
                finally:
                    self.encoder.predictor.eval()
            return pred.float().view(r, n, *pred.shape[1:])
        with self._autocast():
            pred = self.encoder.rollout(ctx, self.encoder.action_encoder(acts), self.generate)
        return pred.float()[None]

    def _costs(self, pred, goal):
        """pred: (R, n, generate, D) -> (n,) costs (mean over MC samples + kappa * std)."""
        if self.target_mode == "threshold" and self.cost_mode == "final":
            per = (pred[:, :, -1] - goal).square().sum(-1)
        elif self.cost_mode == "final":
            tgt = self._ref(torch.tensor([self.pos + self.lookahead], device=self.device))[0]
            per = (pred[:, :, -1] - tgt).square().sum(-1)
        else:
            b = torch.arange(1, self.generate + 1, dtype=torch.float32, device=self.device)
            tgts = self._ref(self.pos + self.lookahead * b / self.generate)
            per = (pred - tgts).square().sum(-1) @ self.w
        c = per.mean(0)
        if self.mc_kappa and per.shape[0] > 1:
            c = c + self.mc_kappa * per.std(0)
        return c

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError("Call agent.reset(goal_frames, init_frame) before step().")
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        if self.target_mode == "threshold":
            goal, s_loc = self.goals[self.goal_index(z)], None
            if self.cost_mode != "final":
                # position = m + alpha, alpha = projection of z on the active segment [R_m, R_m+1]
                a, b = self.R[self.index], self.R[self.index + 1]
                u = b - a
                alpha = float((((z - a) * u).sum() / u.square().sum().clamp_min(1e-6)).clamp(0, 1))
                self.pos = s_loc = self.index + alpha
        else:
            goal, s_loc = None, self._update_pos(z)
        rec = dict(k=self.k, m=self.index, pos=self.pos, s=s_loc,
                   d=(self.goals - z).square().sum(-1).tolist()) if self.trace_on else None
        if self.trace_on:
            self.zlog.append(z.half().cpu().numpy())
        if not self.queue:
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            ctx1 = torch.stack(pctx)[None]
            n = self.candidates
            blocks = self._sample(ctx1.expand(n, -1, -1))
            if self.plan is not None and (self.warm or self.commit_k):
                blocks = torch.cat([blocks, self._committed(ctx1)])
            best = 0
            if len(blocks) > 1:
                cost = self._costs(self._rollout(blocks), goal)
                self.last_distance = cost
                pick = cost.clone()
                if self.warm and self.plan is not None:
                    pick[n] = pick[n] * (1 - self.guard)     # keep the incumbent unless clearly beaten
                best = int(pick.argmin())
                if self.abstain_rho is not None and self.target_mode == "threshold":
                    # Target out of reach (normal tracking sits at 0.7-1.0 gap): don't steer toward it,
                    # execute the policy's own (first) sample, i.e. the no-planning behaviour.
                    d_m = (z - self.goals[self.index]).square().sum()
                    far = d_m > self.abstain_rho * self.gap[self.index]
                    self.far = self.far + 1 if (far and self.index == self.far_m) else int(far)
                    self.far_m = self.index
                    if self.far >= self.abstain_k:
                        best = 0
                if rec is not None:
                    rec.update(cmin=float(cost.min()), cmed=float(cost.median()), best=best,
                               inc=float(cost[n]) if self.warm and self.plan is not None else None)
            self.plan = blocks[best]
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
    'tau_set': 0.5,
    'warm': True,
    'guard': 0.1,
}


class GoalPlanningAgent(_PlannerImpl):
    """Planner used by the evaluation cell; PLANNER_SETTINGS are applied on top of cell 8's arguments."""

    def __init__(self, policy_path, device="cuda", **kwargs):
        super().__init__(policy_path, device, **{**PLANNER_SETTINGS, **kwargs})
