import contextlib

import numpy as np
import torch
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent


class GoalPlanningAgent(LatentPolicyAgent):
    """Test-time planner over policy action chunks with the latent world model.

    Same loop as the baseline (sample candidate chunks from the policy, imagine them with the world
    model, execute the first block of the best one, replan every block), plus the changes below.
    Every change is a keyword argument; the value in [brackets] gives back the baseline exactly.
    Enabled by default: switch_tau=0.5, bf16_sampling=True and stage_jump=True. The other knobs were tested and did not
    help on the dev scenes; results and reasons are in notesForRunning.md at the repo root.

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
      bf16_sampling   Run the policy sampler under bf16 autocast: about 4x faster than float32 with
                      no measurable effect on results. Falls back to float32 on GPUs without native
                      bf16 (e.g. a Colab T4, where autocast would mean float16) [False].
      mc_dropout      Score with the mean cost over this many MC-dropout world-model rollouts [0].
      stage_jump      Forward-only stage jump from the images [False; enabled here]. If the tower in the
                      live frame holds more boxes than the reference stage of the active subgoal, jump the
                      index forward to the nearest approach subgoal of the matching stage (never back).
                      The stack count is the tower height above the green goal zone in both fixed camera
                      views (HSV thresholds, debounced: up after 2 calls, down after 20); the reference stage
                      of each subgoal comes from the same measurement on the subgoal images. It fixes episodes
                      whose index never passes the reference's placement subgoal although the box is down.
    """

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, switch_tau=0.5,
                 stall_rho=None, stall_k=24, path_cost=False, warm_start=False, guard=0.0,
                 n_candidates=None, bf16_sampling=True, mc_dropout=0, stage_jump=True, **kwargs):
        self.stage_jump = stage_jump                  # read by reset(), which the parent calls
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
        self.vzones = self.vgoals = self.vframe = self.ref_stage = self.ref_hold = None
        self.v_raw, self.ph_count, self.ph_up, self.ph_down = 0, 0, 0, 0
        if self.stage_jump and goal_frames is not None:
            self.vzones = self._zones(np.asarray(init_frame))
            self.vgoals = np.asarray(goal_frames)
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
        if self.stage_jump and self.vzones is not None:
            self._stage_jump(z)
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


    # ------------------------------------------------------------------ forward-only stage jump (images)
    def _stage_jump(self, z):
        if self.ref_stage is None:
            self.ref_stage, self.ref_hold = self._vision_ref(self.vgoals)
        h, clear = self._tower_height(self.vframe)
        if clear:                                 # measure only while the hand is clear of the tower
            self.v_raw = self._stack_from_height(h, self._FEAS_MM)
        self.ph_up = self.ph_up + 1 if self.v_raw > self.ph_count else 0
        self.ph_down = self.ph_down + 1 if self.v_raw < self.ph_count else 0
        if self.ph_up >= 2 or self.ph_down >= 20:  # debounce: up after 2 calls, down after 20
            self.ph_count, self.ph_up, self.ph_down = self.v_raw, 0, 0
        seg = [j for j in range(len(self.goals)) if self.ref_stage[j] == self.ph_count]
        if seg and self.index < seg[0]:            # the stack grew past the index: jump forward
            appr = [j for j in seg if not self.ref_hold[j]] or seg
            self.index = self._nearest(z, appr)

    _TOWER_A, _TOWER_B = 20.4, 0.229            # height (px, front + side) ~= A + B * stack height (mm)
    _FEAS_MM = ((0,), (55, 85), (110, 140, 170), (195, 225), (280,))   # 2 short + 2 tall boxes
    _REF_MM = (0, 55, 110, 195, 280)            # scripted reference: short boxes first

    def _zones(self, frame):
        from scipy import ndimage
        out = []
        for v in (frame[:, :128], frame[:, 128:]):
            h, s, val = self._hsv(v)
            z = (h > 140) & (h < 175) & (s > .3) & (val > .3)
            lab, n = ndimage.label(z)
            if not n:
                out.append(None)
                continue
            m = lab == (int(np.argmax(ndimage.sum(z, lab, np.arange(1, n + 1)))) + 1)
            ys, xs = np.nonzero(m)
            out.append((ys.max(), xs.min(), xs.max(), m))
        return out

    def _tower_height(self, frame, masks=None):
        """(front + side tower height in px, hand clear of the tower in both views)."""
        from scipy import ndimage
        tot, clear = 0.0, True
        for v, z in zip((frame[:, :128], frame[:, 128:]), self.vzones):
            if z is None:
                continue
            y1, x0, x1, zm = z
            h, s, val = self._hsv(v)
            box = np.zeros(v.shape[:2], bool)
            for _, lo, hi in self._HUES:
                box |= (h > lo) & (h < hi) & (s > .45) & (val > .45)
            col = np.zeros_like(box)
            col[:y1 + 1, max(0, x0 - 3):x1 + 4] = True
            lab, n = ndimage.label(box & col)
            if not n:
                continue
            keep = np.zeros(n + 1, bool)
            seed = ndimage.binary_dilation(zm, iterations=2)
            keep[np.unique(lab[seed & (lab > 0)])] = True
            keep[0] = False
            while True:                               # grow through touching blobs (stacked boxes)
                near = ndimage.binary_dilation(keep[lab], iterations=1)
                new = np.unique(lab[near & (lab > 0)])
                if keep[new].all():
                    break
                keep[new] = True
            tm = keep[lab]
            if masks is not None:
                masks.append((tm, box))
            if not tm.any():
                continue
            ys, _ = np.nonzero(tm)
            tot += float(y1 - ys.min())
            hand = (s < .18) & (val > .55)
            hl, hn = ndimage.label(hand)                  # only sizable white blobs are the hand (a box's
            if hn:                                        # lit top face can also be pale)
                big = np.flatnonzero(ndimage.sum(hand, hl, np.arange(1, hn + 1)) >= 40) + 1
                hand = np.isin(hl, big)
            if hand.any() and (ndimage.binary_dilation(tm, iterations=3) & hand).any():
                clear = False
        return tot, clear

    def _stack_from_height(self, h, classes):
        px = [[self._TOWER_A + self._TOWER_B * mm if mm else 0.0 for mm in F] for F in classes]
        return int(np.argmin([min(abs(h - f) for f in F) for F in px]))

    def _vision_ref(self, goal_frames):
        """Reference stage per subgoal from the subgoal images; carry phase = last two subgoals of a stage."""
        hs, last = [], 0.0
        for f in goal_frames:
            x, clear = self._tower_height(f)
            if clear:
                last = x
            hs.append(last)
        hs = np.maximum.accumulate(np.array(hs))
        stage = [self._stack_from_height(x, [(mm,) for mm in self._REF_MM]) for x in hs]
        hold = [j + 2 < len(stage) and stage[j + 2] > stage[j] or j + 1 < len(stage) and stage[j + 1] > stage[j]
                for j in range(len(stage))]
        return stage, hold

    def _nearest(self, z, cand):
        d = (self.goals[cand] - z).square().sum(-1)
        return cand[int(d.argmin())]

    _HUES = (("orange", 10, 45), ("blue", 195, 225), ("purple", 265, 300))

    @staticmethod
    def _hsv(img):
        x = img.astype(np.float32) / 255
        mx, mn = x.max(-1), x.min(-1)
        d = mx - mn
        s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
        r, g, b = x[..., 0], x[..., 1], x[..., 2]
        dd = np.maximum(d, 1e-6)
        h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60
        return np.where(d > 0, h, 0), s, mx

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
            return self.policy.sample(ctx.expand(n, -1, -1), self.generate, self.n_steps, self.lag,
                                      self.generator)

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
        self.vframe = frame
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
