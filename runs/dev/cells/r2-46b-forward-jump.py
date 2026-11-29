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
    Enabled by default: switch_tau=0.5 and bf16_sampling=True. The other knobs were tested and did not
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
      futures,        Rank first blocks, not whole chunks [0 = off]: take the futures_k lowest-cost
      futures_k       candidates, predict one block for each, draw `futures` fresh 15-block policy
                      continuations at that predicted latent with the SAME noise for every first block,
                      and execute the first block whose continuations end closest to the subgoal on
                      average (round-2 idea 49). Modeled depth stays 16 blocks.
      futures_own     Also count the candidate's own continuation in that mean [False].
      regrasp         Empty-lift recovery from the images [False]. When the hand closes on a box that
                      is still where it started (both views), remember the subgoal index. If the hand
                      then rises (both views) while that box stays where it was and no box moved with
                      the hand, for `regrasp_k` calls, set the index back to the remembered one and keep
                      it there until the hand is back at a box. Otherwise the hand-dominated latent lets
                      the index follow the reference carry with an empty hand.
      regrasp_k,      Consecutive empty-lift calls before the rewind [3]; rise in pixels [8].
      regrasp_rise
      regrasp_return  While the index is held after a rewind, add one candidate that moves the wrist
                      back by the agent's own issued wrist increments since the grasp moment (to 2 cm
                      above the grasp point) within ~3 s, fingers untouched, then holds. The world
                      model scores it like any other candidate [False].
      phase_mode      "full": all sync rules below. "behind": only jump forward when the stack visibly grew
                      while the index is still before that placement; otherwise normal tracking ["full"].
      phase_source    "vision": stack size from the images (tower height above the goal zone, fixed camera
                      geometry), reference stages from the subgoal images; holding is not estimated
                      (failed lifts are left to `regrasp`). "oracle": DEV-only privileged state.
      phase_sync      Keep the subgoal index inside the reference segment that matches the stack built so
                      far, and inside its approach/grasp part while no box is held or its carry/place part
                      while one is; out-of-range indices are relocalized to the nearest allowed subgoal
                      [False]. DEV: state from `oracle_state`/`oracle_ref` if the harness sets them.
      noise_scales    Per-candidate scale of the sampler's initial noise, e.g. [0.7]*8 + [1.0]*8 (idea 35):
                      colder samples sit nearer the policy's mode [None = all 1.0].
      pyramid_lag     Diffusion-Forcing pyramid schedule: block i trails block i-1 by this many Euler
                      steps (idea 23); costs (10 + 15*lag)/10 x the sampler [None = 0].
      trace           Keep a per-replan record in self.trace (diagnostics only) [False].
    """

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, switch_tau=0.5,
                 stall_rho=None, stall_k=24, path_cost=False, warm_start=False, guard=0.0,
                 n_candidates=None, bf16_sampling=True, mc_dropout=0, futures=0, futures_k=4,
                 futures_own=False, futures_check=False, regrasp=False, regrasp_k=3, regrasp_rise=8.0,
                 regrasp_return=False, phase_sync=True, phase_source='vision', noise_scales=None,
                 pyramid_lag=None, phase_mode='behind', trace=False, **kwargs):
        self.phase_mode = phase_mode
        self.noise_scales = noise_scales
        self.phase_sync, self.phase_source = phase_sync, phase_source
        self.regrasp, self.regrasp_k, self.regrasp_rise = regrasp, regrasp_k, regrasp_rise
        self.regrasp_return = regrasp_return
        self.futures, self.futures_k, self.futures_own = futures, futures_k, futures_own
        self.futures_check, self.tracing = futures_check, trace
        # Private generator for any extra randomness, so the candidate stream (self.generator) is
        # the same as without these knobs for as long as the executed actions are the same.
        # (Created before super().__init__, which calls reset().)
        self.fgen = torch.Generator(device)
        super().__init__(policy_path, device, **kwargs)
        self.candidates = n_candidates or candidates
        if pyramid_lag is not None:                   # Diffusion-Forcing pyramid schedule (idea 23)
            self.lag = pyramid_lag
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
        self.fgen.manual_seed(self.seed + 7_777_777)
        self.trace = []
        self.grasp, self.hold_index, self.empty_calls, self.hold_calls = None, None, 0, 0
        self.ret_from = None
        self.oracle_state = self.oracle_ref = None
        self.ref_stage = self.ref_hold = None
        # smoothed phase state: stack size (up after 2 calls, down after 20), holding (on 2, off 4)
        self.ph_count, self.ph_hold, self.ph_up, self.ph_down, self.ph_on, self.ph_off = 0, False, 0, 0, 0, 0
        self.ph_grace, self.ph_empty, self.ph_lost = 0, 0, False
        self.vis0 = self._vis(np.asarray(init_frame)) if (self.regrasp and init_frame is not None) else None
        self.vzones = self.vgoals = self.vframe = None
        self.v_raw, self.v_clear_h = 0, 0.0
        if self.phase_sync and self.phase_source == "vision" and goal_frames is not None:
            self.vzones = self._zones(np.asarray(init_frame))
            self.vinit = self._vis(np.asarray(init_frame))
            self.vgoals = np.asarray(goal_frames)
        if goal_frames is not None:
            # Encode all M subgoal frames (M, 128, 256, 3) -> (M, 192).
            self.goals = self._encode(np.asarray(goal_frames))
            init = self._encode(np.asarray(init_frame)[None])
            prev = torch.cat([init, self.goals[:-1]])
            self.gap = (self.goals - prev).square().sum(-1)
            self.path = torch.cat([init, self.goals])   # path[j + 1] = g_j, path[0] = first frame

    # ------------------------------------------------------------------ subgoal tracking
    # --- image-based stack size (tower height above the goal zone; fixed camera geometry)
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

    def _holding_vis(self, masks, h):
        """A box that has left its start position touches the hand and is not part of the tower (either
        view), or the tower looks taller than at its last clear measurement (a box being lowered onto it)."""
        from scipy import ndimage
        if h > self.v_clear_h + 4:
            return True
        for i, ((tm, _), v) in enumerate(zip(masks, (self.vframe[:, :128], self.vframe[:, 128:]))):
            hh, s, val = self._hsv(v)
            hand = (s < .18) & (val > .55)
            if hand.sum() < 40:
                continue
            near = ndimage.binary_dilation(hand, iterations=2)
            for name, lo, hi in self._HUES:
                m = (hh > lo) & (hh < hi) & (s > .45) & (val > .45) & ~tm
                lab, n = ndimage.label(m)
                for k in np.unique(lab[near & (lab > 0)]):
                    bm = lab == k
                    if bm.sum() < 15:
                        continue
                    ys, xs = np.nonzero(bm)
                    d0 = min((np.hypot(ys.mean() - b[1], xs.mean() - b[2]) for b in self.vinit[i]["blobs"]
                              if b[0] == name), default=99.)
                    if d0 > 6:
                        return True
        return False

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

    def _ref_phases(self):
        """Per subgoal: reference stack size and whether the reference is carrying/placing a box."""
        if self.ref_stage is None and self.phase_source == "vision" and self.vgoals is not None:
            self.ref_stage, self.ref_hold = self._vision_ref(self.vgoals)
        if self.ref_stage is None and self.phase_source == "oracle" and self.oracle_ref is not None:
            ref, sub = self.oracle_ref['ref_steps'], self.oracle_ref['sub_steps']
            self.ref_stage = [sum(p <= s for p in ref) for s in sub]
            self.ref_hold = [any(0 < p - s <= 160 for p in ref) for s in sub]
        return self.ref_stage, self.ref_hold

    def _phase_update(self, count, holding):
        """Debounce raw (stack size, holding) observations into the phase used for tracking."""
        self.ph_up = self.ph_up + 1 if count > self.ph_count else 0
        self.ph_down = self.ph_down + 1 if count < self.ph_count else 0
        if self.ph_up >= 2 or self.ph_down >= 20:
            if count > self.ph_count:                # a placement: the box has left the hand
                self.ph_hold, self.ph_on, self.ph_off = False, -6, 0   # and no new hold for ~6 calls
                self.ph_lost = False
            self.ph_count, self.ph_up, self.ph_down, self.ph_grace = count, 0, 0, 0
        self.ph_on = self.ph_on + 1 if holding and not self.ph_hold else 0
        self.ph_off = self.ph_off + 1 if (not holding) and self.ph_hold else 0
        if self.ph_on >= 2:
            self.ph_hold, self.ph_on, self.ph_lost = True, 0, False
        if self.ph_off >= 4:
            self.ph_hold, self.ph_off, self.ph_grace = False, 0, 8   # a release: wait for the count
            self.ph_lost = True                       # cleared if the count goes up (a placement)
        elif self.ph_grace:
            self.ph_grace -= 1

    def _phase(self):
        """Debounced (stack size, holding) from the phase source, or None."""
        if self.phase_source == "vision":
            if self.vzones is None or self.vframe is None:
                return None
            masks = []
            h, clear = self._tower_height(self.vframe, masks)
            if clear:
                self.v_raw, self.v_clear_h = self._stack_from_height(h, self._FEAS_MM), h
            self._phase_update(self.v_raw, self._holding_vis(masks, h))
            return self.ph_count, self.ph_hold
        st = self.oracle_state
        if st is None:
            return None
        self._phase_update(st['count'], st['holding'])
        return self.ph_count, self.ph_hold

    def goal_index(self, z):
        start = self.index
        if self.phase_sync:
            stage, hold = self._ref_phases()
            ph = self._phase()
            if stage is not None and ph is not None:
                n, holding = ph
                seg = [j for j in range(len(self.goals)) if stage[j] == n]
                if seg:
                    lo, hi = seg[0], seg[-1]
                    appr = [j for j in seg if not hold[j]] or seg
                    carry = [j for j in seg if hold[j]] or seg
                    new, why = None, None
                    if self.phase_mode == "behind":
                        if self.index < lo:                   # the stack grew past the index: jump forward
                            new = self._nearest(z, appr)
                            if self.tracing:
                                self.trace.append(dict(k=self.calls, sync=[self.index, new], why='behind',
                                                       st=dict(count=n, holding=holding)))
                            self.index = new
                        while self.index < len(self.goals) - 1 and \
                                (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]:
                            self.index += 1                   # normal tracking, uncapped
                        return self.index
                    if self.index < lo:                       # behind: the stack grew past the index
                        new, why = self._nearest(z, carry if holding else appr), 'behind'
                    elif self.index > hi:                     # ahead of the stack the agent really has
                        new, why = self._nearest(z, carry if holding else appr), 'ahead'
                    elif hold[self.index] and not holding and not self.ph_grace:
                        self.ph_empty += 1                    # a carry subgoal but nothing in hand
                        if (self.ph_empty >= 6 and self.ph_lost or self.ph_empty >= 30) and appr[-1] < self.index:
                            new, why = appr[-1], 'empty'
                    else:
                        self.ph_empty = 0
                    if new is not None:
                        if self.tracing:
                            self.trace.append(dict(k=self.calls, sync=[self.index, new], why=why,
                                                   st=dict(count=n, holding=holding)))
                        self.index, self.ph_empty = new, 0
                    while self.index < hi and \
                            (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]:
                        self.index += 1                       # normal tracking, but not past the stage
                    return self.index
        top = len(self.goals) - 1 if self.hold_index is None else min(self.hold_index, len(self.goals) - 1)
        while self.index < top and \
                (z - self.goals[self.index]).square().sum() < self.tau * self.gap[self.index]:
            self.index += 1
        if self.stall_rho is not None and self.index < len(self.goals) - 1:
            d = (z - self.goals[self.index]).square().sum()
            far = self.index == start and d > self.stall_rho * self.gap[self.index]
            self.stall = self.stall + 1 if far else 0
            if self.stall >= self.stall_k:
                self.index, self.stall = self.index + 1, 0
        return self.index

    # ------------------------------------------------------------------ image cues (regrasp)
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

    def _vis(self, frame):
        """Per view (front, side): white-hand mask and saturated box blobs (colour, centroid, mask)."""
        from scipy import ndimage
        out = []
        for v in (frame[:, :128], frame[:, 128:]):
            h, s, val = self._hsv(v)
            hand = (s < .18) & (val > .55)
            blobs = []
            for name, lo, hi in self._HUES:
                m = (h > lo) & (h < hi) & (s > .45) & (val > .45)
                lab, n = ndimage.label(m)
                for k in range(1, n + 1):
                    bm = lab == k
                    if bm.sum() >= 6:
                        ys, xs = np.nonzero(bm)
                        blobs.append((name, ys.mean(), xs.mean(), bm))
            ys, _ = np.nonzero(hand)
            near = ndimage.binary_dilation(hand, np.ones((5, 5), bool)) if len(ys) >= 20 else None
            out.append(dict(near=near, hand_y=ys.mean() if len(ys) >= 20 else None, blobs=blobs))
        return out

    def _rest(self, blob, view):
        """Distance (px) from a blob to the nearest same-colour blob of the first frame in that view."""
        return min((np.hypot(blob[1] - b[1], blob[2] - b[2]) for b in self.vis0[view]["blobs"]
                    if b[0] == blob[0]), default=99.)

    def _regrasp_update(self, frame):
        d = self._vis(frame)
        if any(v["near"] is None for v in d):
            return
        touch_rest = [[b for b in v["blobs"] if (b[3] & v["near"]).any() and self._rest(b, i) <= 4]
                      for i, v in enumerate(d)]
        colours = {b[0] for b in touch_rest[0]} & {b[0] for b in touch_rest[1]}
        if colours:                                   # hand at a box that is still at its start position
            # the grasped box: the colour whose resting blobs overlap the hand region most (both views)
            c = max(sorted(colours), key=lambda col: sum(int((b[3] & v["near"]).sum()) for i, v in enumerate(d)
                                                         for b in touch_rest[i] if b[0] == col))
            hy = [v["hand_y"] for v in d]
            rest = [min((b for b in touch_rest[i] if b[0] == c), key=lambda b: self._rest(b, i))[1:3]
                    for i in range(2)]
            if self.grasp is None or self.grasp["colour"] != c:
                self.grasp = dict(index=self.index, colour=c, hand_y=hy, rest=rest, k=self.calls,
                                  n_exec=len(self.executed))
            else:                                     # keep the lowest hand position of this attempt
                self.grasp["hand_y"] = [max(a, b) for a, b in zip(self.grasp["hand_y"], hy)]
            self.hold_index, self.empty_calls, self.ret_from = None, 0, None
            return
        if self.grasp is None:
            if self.hold_index is not None:
                self.hold_calls += 1
                back = all(v["hand_y"] >= y0 - 5 for v, y0 in zip(d, self.hold_hand_y))
                if back or self.hold_calls > 40:      # hand back down at the grasp height, or 20 s passed
                    self.hold_index, self.ret_from = None, None
            return
        g = self.grasp
        rose = all(v["hand_y"] < y0 - self.regrasp_rise for v, y0 in zip(d, g["hand_y"]))
        # the grasped box, still at its spot and clear of the hand, in each view
        left = [[b for b in v["blobs"] if b[0] == g["colour"] and np.hypot(b[1] - r[0], b[2] - r[1]) <= 4]
                for v, r in zip(d, g["rest"])]
        at_rest = [bool(L) for L in left]
        apart = [bool(L) and not any((b[3] & v["near"]).any() for b in L) for v, L in zip(d, left)]
        if rose and not any(at_rest):                 # the grasped box left its spot with the hand: lifted
            self.grasp, self.empty_calls = None, 0
            return
        self.empty_calls = self.empty_calls + 1 if (rose and all(apart)) else 0
        if self.empty_calls >= self.regrasp_k:
            if self.tracing:
                self.trace.append(dict(k=self.calls, rewind=[self.index, g["index"]]))
            back = max(g["index"], self.index - 2)    # never rewind more than two subgoals
            self.index = min(self.index, back)
            self.hold_index, self.hold_calls, self.ret_from = back, 0, g["n_exec"]
            self.hold_hand_y = g["hand_y"]
            self.grasp, self.empty_calls = None, 0
        elif self.calls - g["k"] > 24:                # stale attempt memory (12 s)
            self.grasp = None

    def _return_plan(self):
        """Standardized (generate, 125) chunk undoing the issued actions since the grasp moment."""
        done = self.executed[self.ret_from:]
        if not done:
            return None
        raw = (torch.stack(done).cpu().numpy() * self.a_std + self.a_mean).reshape(-1, STRIDE, RAW_ACTION_DIM)
        total = -raw.sum((0, 1))                              # per-channel increment that undoes them
        total[2] = -max(-total[2] - 2 / 1.5, 0.0)            # stop 2 cm (1.5 cm/unit) above the grasp
        total[3:] = 0                                         # wrist only: never open the fingers
        if np.abs(total[:3]).max() <= 1.0:                   # wrist is back (within 1.5 cm): done
            return None
        steps = int(max(30, np.ceil(np.abs(total).max())))
        per = np.clip(total / steps, -1, 1)
        plan = np.zeros((self.generate * STRIDE, RAW_ACTION_DIM), np.float32)
        plan[:min(steps, len(plan))] = per
        std = (plan.reshape(self.generate, -1) - self.a_mean) / self.a_std
        return torch.from_numpy(std.astype(np.float32)).to(self.device)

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
        if self.noise_scales is not None:             # same draw as DFPolicy.sample, then rescaled
            x = torch.randn(n, self.generate, self.policy.cfg.action_dim, device=self.device,
                            generator=self.generator)
            sc = torch.as_tensor(self.noise_scales, dtype=x.dtype, device=x.device)
            return self._sample_noise(ctx.expand(n, -1, -1), x * sc.view(-1, 1, 1)[:n])
        with self._sampler_precision():
            return self.policy.sample(ctx.expand(n, -1, -1), self.generate, self.n_steps, self.lag,
                                      self.generator)

    def _sample_noise(self, ctx, x):
        """DFPolicy.sample (lag 0, same Euler grid) from explicit initial noise x: (B, h, 125)."""
        h = x.shape[1]
        with self._sampler_precision():
            for s in range(self.n_steps):
                t_now = torch.full((h,), 1 - s / self.n_steps, device=x.device)
                t_next = torch.full((h,), 1 - (s + 1) / self.n_steps, device=x.device)
                v = self.policy(ctx, x, t_now.expand(len(ctx), h)).float()
                x = x + (t_next - t_now)[None, :, None] * v
        return x

    def _futures_cost(self, blocks, pred, top, noise):
        """Mean terminal cost of each first block in `top` over shared-noise policy continuations."""
        k, f = len(top), len(noise)
        z1 = pred[0, top, 0]                                         # predicted latent after block 1
        pctx = ((z1 - self.z_mean) / self.z_std)[:, None, None].expand(k, f, 1, -1).reshape(k * f, 1, -1)
        x0 = noise[None].expand(k, f, *noise.shape[1:]).reshape(k * f, *noise.shape[1:])
        cont = self._sample_noise(pctx, x0.clone())                  # (k*f, generate-1, 125)
        first = blocks[top, :1][:, None].expand(k, f, 1, -1).reshape(k * f, 1, -1)
        seqs = torch.cat([first, cont], 1)                           # (k*f, generate, 125)
        return self._cost(self._imagine(seqs), None).view(k, f)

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
        self.vframe = frame
        if self.regrasp:
            self._regrasp_update(frame)
        self.goal_index(z)
        if not self.queue:
            # 2. Sample N candidate chunks (N, generate, 125), plus the incumbent plan if enabled.
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            ctx = torch.stack(pctx)[None]
            n = self.candidates
            blocks = self._sample(ctx, n)
            if self.warm_start and self.plan is not None:
                blocks = torch.cat([blocks, self._incumbent(ctx)])
            ret = None
            if self.regrasp_return and self.hold_index is not None and self.ret_from is not None:
                ret = self._return_plan()
                if ret is None:                       # back at the box: hand control back to the policy
                    self.hold_index, self.ret_from = None, None
                else:
                    blocks = torch.cat([blocks, ret[None]])
            best = 0
            if len(blocks) > 1:
                # 3. Imagine every candidate with the world model and score it.
                self.last_pred = self._imagine(blocks)
                cost = self._cost(self.last_pred, z)
                self.last_distance = cost
                pick = cost.clone()
                if self.warm_start and self.plan is not None and len(blocks) > n:
                    pick[n] = pick[n] * (1 - self.guard)  # keep the incumbent unless clearly beaten
                best = int(pick.argmin())
                if ret is not None and self.tracing:
                    self.trace.append(dict(k=self.calls, m=self.index, ret_cost=float(cost[-1]),
                                           best_cost=float(cost[:n].min()), chose_ret=best == len(blocks) - 1))
                if self.futures:
                    top = cost.argsort()[:self.futures_k]
                    gen = self.fgen
                    noise = torch.randn(self.futures, self.generate - 1, blocks.shape[-1],
                                        device=self.device, generator=gen)
                    fc = self._futures_cost(blocks, self.last_pred, top, noise)
                    score = fc.mean(1)
                    if self.futures_own:
                        score = (fc.sum(1) + cost[top]) / (self.futures + 1)
                    new = int(top[score.argmin()])
                    if self.tracing:
                        rec = dict(k=self.calls, m=self.index, base=best, new=new,
                                   rank=int((cost < cost[new]).sum()), c=cost[top].tolist(),
                                   f=fc.tolist(), d1=(blocks[top, 0] - blocks[best, 0]).norm(dim=-1).tolist())
                        if self.futures_check:     # independent second panel: is the choice stable?
                            n2 = torch.randn(noise.shape, device=self.device, generator=gen)
                            fc2 = self._futures_cost(blocks, self.last_pred, top, n2)
                            rec['f2'] = fc2.tolist()
                        self.trace.append(rec)
                    best = new
            # 4. Execute the first `execute` blocks of the chosen chunk.
            self.plan = blocks[best]
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        self.calls += 1
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block
