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
    Enabled by default: switch_tau=0.5, bf16_sampling=True, stage_jump=True, escape="home", inv_penalty=1.0 and
    coherence=1.0. The other knobs were tested and did not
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
      escape          Stall escape ["home"; None = off]. When the images show no new box on the tower for
      escape_d        `escape_d` control steps [500] and no box is visibly held, lift the wrist 4.5 cm as a
                      probe. If no box rose with the hand, move the wrist back to its start position (up,
                      across, down; exact dead reckoning of the issued wrist increments, 1.5 cm per unit;
                      fingers held), then hand control back to the planner with the index at the first
                      subgoal of the reference stage that matches the image stack count. At most
                      `escape_max` [3] escapes per episode. Stuck episodes otherwise idle for ~1,000 steps.
      inv_penalty     Inverse-dynamics consistency penalty [1.0; 0 = off]. The world model's inverse-dynamics
                      head reads the action back from each pair of consecutive imagined latents of a candidate;
                      the mismatch with the candidate's own commanded blocks (z-scored across candidates) is
                      added to its score at inv_penalty x the spread of the costs. It disfavours imagined
                      futures the world model cannot explain with their own actions (exploited predictions).
      coherence,      Backward coherence with the previous plan [1.0; 0 = off]: add coherence x the z-scored mismatch
      coh_k           between each candidate's first coh_k [4] blocks and the blocks the previously chosen chunk had
                      lined up next, at coherence x the spread of the costs. It favours continuing the current
                      plan over switching to a different one on world-model noise. Reset after scripted blocks.
      squeeze,        Grip squeeze [0 = off]: when the images show a held box (the hold cue used by the escape),
      sq_blocks,      deepen the grasp by `squeeze` rad of finger target along the policy's mean closing direction,
      sq_release      spread over sq_blocks [2] blocks; give it back within one block when the policy's own command
                      along that direction falls below sq_release [-0.15] (it starts to release) or the hold ends.
                      Drops are slips of weakly gripped boxes, and the grip force follows the commanded closure.
      sq_gate,        Squeeze only if the agent's own finger commands closed the hand by more than sq_gate rad
      sq_win          since its most open point in the last sq_win [60] blocks [0 = no gate]; filters hold cues
                      that fire with an empty hand.
    """

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, switch_tau=0.5,
                 stall_rho=None, stall_k=24, path_cost=False, warm_start=False, guard=0.0,
                 n_candidates=None, bf16_sampling=True, mc_dropout=0, stage_jump=True,
                 escape="home", escape_d=500, escape_max=3, inv_penalty=1.0, coherence=1.0, coh_k=4,
                 squeeze=0.0, sq_blocks=2, sq_release=-0.15, sq_gate=0.0, sq_win=60,
                 open_move=False, om_hover=0.22, om_off=(-0.04, 0.01), om_v=0.8, om_fix=0.02,
                 retarget=False, rt_r=0.05, rt_z=0.24, rt_dz=0.01, rt_n=2, rt_wa=2, rt_wc=2, rt_off=1,
                 rt_carry=True, stage_move=False, sm_up=0.04, sm_choice="ref", fail_move=False, fm_low=0.13,
                 fm_rise=0.06, fm_max=3, fm_same=False, drop_move=False, esc_move=False, place_move=False,
                 pm_clear=0.12, pm_v=0.4, pm_lift=0.16, pm_far=0.08, pm_dr=False, pm_kbox=(0.0386, -0.0078),
                 pm_kplace=(0.0376, -0.0098), place_fix=False, pf_near=0.06, pf_min=0.015, pf_up=0.015,
                 pf_zwin=0.05, pf_still=0.005, pm_travel=0.0, trace=False, **kwargs):
        self.stage_jump = stage_jump                  # read by reset(), which the parent calls
        self.open_move, self.om_hover, self.om_off = open_move, om_hover, np.asarray(om_off, float)
        self.om_v, self.om_fix = om_v, om_fix
        self.retarget, self.rt_r, self.rt_z, self.rt_dz, self.rt_n = retarget, rt_r, rt_z, rt_dz, rt_n
        self.rt_wa, self.rt_wc, self.rt_off, self.rt_carry = rt_wa, rt_wc, rt_off, rt_carry
        self.stage_move, self.sm_up, self.sm_choice = stage_move, sm_up, sm_choice
        self.fail_move, self.fm_low, self.fm_rise, self.fm_max, self.fm_same = fail_move, fm_low, fm_rise, fm_max, fm_same
        self.drop_move, self.esc_move = drop_move, esc_move
        self.place_move, self.pm_clear, self.pm_v, self.pm_lift, self.pm_far = place_move, pm_clear, pm_v, pm_lift, pm_far
        self.pm_dr, self.pm_kbox, self.pm_kplace = pm_dr, np.asarray(pm_kbox, float), np.asarray(pm_kplace, float)
        self.place_fix, self.pf_near, self.pf_min, self.pf_up, self.pf_zwin = place_fix, pf_near, pf_min, pf_up, pf_zwin
        self.pf_still, self.pm_travel = pf_still, pm_travel
        if place_fix:
            self.pm_dr = True                               # the fix needs the dead-reckoned box and tower positions
        self.coherence, self.coh_k = coherence, coh_k
        self.squeeze, self.sq_blocks, self.sq_release = squeeze, sq_blocks, sq_release
        self.sq_gate, self.sq_win = sq_gate, sq_win
        self.escape, self.escape_d, self.escape_max, self.escape_up = escape, escape_d, escape_max, 12.0
        self.tracing = trace
        self.inv_penalty = inv_penalty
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
        self.v_raw, self.v_clear_h, self.ph_count, self.ph_hold = 0, 0.0, 0, False
        self.ph_up = self.ph_down = self.ph_on = self.ph_off = self.ph_grace = 0
        self.ph_lost, self.trace = False, []
        self.coh_prev = None
        self.sq_debt, self.sq_add, self.sq_was, self.sq_cum = 0.0, [], False, [0.0]
        self.esc = dict(peak=0, last=0, n=0, queue=[], state=None, pre=None)
        if (self.stage_jump or self.escape) and goal_frames is not None:
            self.vzones = self._zones(np.asarray(init_frame))
            self.vinit = self._vis(np.asarray(init_frame))
            self.vgoals = np.asarray(goal_frames)
        self.bx, self.bx_pk, self.stage_box = None, None, []
        self.om = dict(state=None, queue=[])
        self.rt = dict(box=None, n=0, run=None, active=False, hz=[])
        self.sm = dict(count=0, pending=bool(self.stage_move), tries=0, queue=[], why='open', lost=False,
                       last_box=None, last_count=-1, exclude=None)
        self.fm = dict(box=None, zmin=None, held=False, n=0, queue=[], up=0)
        self.pm = dict(done=False, queue=[], zone=None, top=None, c0=None, T=np.zeros(3), hold_T=None, count=0)
        if (self.open_move or self.retarget or self.stage_move or self.fail_move) and goal_frames is not None:
            self.bx = self._init_boxes(self._bdesc(np.asarray(init_frame)))
            self.bx_pk, self.stage_box = self._ref_pickups(np.asarray(goal_frames))
            if self.vzones is not None and all(v is not None for v in self.vzones):
                cs = []
                for v in self.vzones:
                    ys, xs = np.nonzero(v[3])
                    cs.append((float(ys.mean()), float(xs.mean())))
                zc, gap = self._tri(cs[0], cs[1])
                self.pm['zone'] = zc[:2] if gap < .02 else None
            self.om['state'] = 'start' if self.open_move else None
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
        if self.vzones is not None:
            self._vision_phase()                  # debounced image stack count + holding, once per call
            if self.ref_stage is None:
                self.ref_stage, self.ref_hold = self._vision_ref(self.vgoals)
            if self.stage_jump and not self.rt['active']:
                self._stage_jump(z)                   # (paused while the index follows a retargeted box)
            if self.bx and (self.retarget or self.stage_move):
                self._retarget()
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
        seg = [j for j in range(len(self.goals)) if self.ref_stage[j] == self.ph_count]
        if seg and self.index < seg[0]:            # the stack grew past the index: jump forward
            appr = [j for j in seg if not self.ref_hold[j]] or seg
            self.index = self._nearest(z, appr)

    def _vision_phase(self):
        """Debounced (stack size, holding) from the two camera views."""
        masks = []
        h, clear = self._tower_height(self.vframe, masks)
        if clear:                                 # measure only while the hand is clear of the tower
            self.v_raw, self.v_clear_h = self._stack_from_height(h, self._FEAS_MM), h
        self._phase_update(self.v_raw, self._holding_vis(masks, h))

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

    # ------------------------------------------------------------------ stall escape (images)
    def _escape_step(self, frame):
        """Stall escape state machine; returns a forced raw block or None (plan normally)."""
        e = self.esc
        if self.ph_count > e["peak"]:
            e["peak"], e["last"] = self.ph_count, self.calls
        if e["queue"]:
            return e["queue"].pop(0)
        if e["state"] == "probe":
            if self._moved_with_hand(e["pre"], self._vis(frame)):
                e["state"], e["last"] = None, self.calls       # a box came up with the hand: keep going
                self._log(esc="abort")
                return None
            e["queue"], e["state"] = self._retreat_blocks(), "retreat"
            self._log(esc="retreat", blocks=len(e["queue"]))
            if e["queue"]:
                return e["queue"].pop(0)
        if e["state"] == "retreat":                             # retreat done: back to the planner
            e["state"], e["last"], e["n"] = None, self.calls, e["n"] + 1
            ref = (self.ref_stage, self.ref_hold) if self.ref_stage else None
            if ref is not None:
                seg = [j for j, s in enumerate(ref[0]) if s == self.ph_count]
                if seg:
                    self._log(esc="reset", to=seg[0])
                    self.index = seg[0]
                    self.rt['active'] = False
            if self.esc_move and self.stage_move and self.bx:   # from home, move above the next box to stack (not
                sm = self.sm                                     # the one the last move went to, if nothing came of it)
                sm.update(pending=True, tries=0, why='escape',
                          exclude=sm['last_box'] if sm['last_count'] == self.ph_count else None)
            return None
        if e["n"] < self.escape_max and not self.ph_hold and self.calls - e["last"] >= self.escape_d // STRIDE:
            e["pre"], e["state"] = self._vis(frame), "probe"
            self._log(esc="probe", count=self.ph_count)
            return self._probe_block()
        return None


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


    def _log(self, **kw):
        if self.tracing:
            self.trace.append(dict(k=self.calls, m=self.index, **kw))


    def _probe_block(self):
        a = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)
        a[:, 2] = 0.6                                  # 3 target units = 4.5 cm up, fingers held
        return a


    def _moved_with_hand(self, pre, post):
        """A box blob rose >= 3 px with the hand (probe lift) in both views -> a box is held."""
        rose = []
        for a, b in zip(pre, post):
            hit = False
            for blob in b["blobs"]:
                same = [p for p in a["blobs"] if p[0] == blob[0]]
                if same:
                    p = min(same, key=lambda p: np.hypot(p[1] - blob[1], p[2] - blob[2]))
                    hit = hit or (blob[1] <= p[1] - 3 and abs(blob[2] - p[2]) <= 5)
            rose.append(hit)
        return all(rose)


    def _retreat_blocks(self):
        """Raw blocks of the retreat; wrist only (exact dead reckoning: 1 unit = 1.5 cm), fingers held."""
        raw = (torch.stack(self.executed).cpu().numpy() * self.a_std + self.a_mean).reshape(-1, RAW_ACTION_DIM)
        S = raw[:, :3].sum(0)                          # wrist offset from its start position, in units
        seq, v = [], 0.8

        def move(dx, dy, dz):
            k = int(np.ceil(max(abs(dx), abs(dy), abs(dz)) / v))
            for _ in range(k):
                a = np.zeros(RAW_ACTION_DIM, np.float32)
                a[:3] = (dx / k, dy / k, dz / k)
                seq.append(a)
        if self.escape == "home":                       # up (>= start + 3 cm), across, then down to start
            up = max(0.0, 2.0 - S[2])
            move(0, 0, up)
            move(-S[0], -S[1], 0)
            move(0, 0, -(S[2] + up))
        else:
            move(0, 0, self.escape_up / 1.5)
        while len(seq) % STRIDE:
            seq.append(np.zeros(RAW_ACTION_DIM, np.float32))
        return list(np.stack(seq).reshape(-1, STRIDE, RAW_ACTION_DIM)) if seq else []


    # ------------------------------------------------------------------ image box identity (routes A and B)
    # The two fixed world cameras (front, side) of the scene; 128 x 128 px, fovy 58 deg. Used to triangulate the hand
    # and the boxes from the two views (constants of the environment, like the colour thresholds).
    _CAM = (((.48, -.65, .58), (.804, .594, 0.), (-.330, .447, .831)),
            ((-.50, -.55, .52), (.740, -.673, 0.), (.363, .399, .842)))
    _CAM_F = 64 / np.tan(np.radians(29.0))

    def _ray(self, px, vi):
        pos, x, y = (np.array(v, float) for v in self._CAM[vi])
        x = x / np.linalg.norm(x)
        y = y - x * (x @ y)
        y = y / np.linalg.norm(y)
        d = (px[1] - 64) / self._CAM_F * x - (px[0] - 64) / self._CAM_F * y - np.cross(x, y)
        return pos, d / np.linalg.norm(d)

    def _tri(self, pf, ps):
        """World point closest to the viewing rays of pixel pf (front view) and ps (side view), and the rays' gap (m)."""
        (p1, d1), (p2, d2) = self._ray(pf, 0), self._ray(ps, 1)
        t = np.linalg.lstsq(np.stack([d1, -d2], 1), p2 - p1, rcond=None)[0]
        a, b = p1 + t[0] * d1, p2 + t[1] * d2
        return (a + b) / 2, float(np.linalg.norm(a - b))

    def _bdesc(self, frame):
        """Per view: hand mask (white blobs >= 40 px), its centroid, and saturated colour blobs (name, y, x, area, mask)."""
        from scipy import ndimage
        out = []
        for v in (frame[:, :128], frame[:, 128:]):
            h, s, val = self._hsv(v)
            hand = (s < .18) & (val > .55)
            hl, hn = ndimage.label(hand)
            if hn:
                big = np.flatnonzero(ndimage.sum(hand, hl, np.arange(1, hn + 1)) >= 40) + 1
                hand = np.isin(hl, big)
            blobs = []
            for name, lo, hi in self._HUES:
                lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (val > .35))
                for k in range(1, n + 1):
                    bm = lab == k
                    a = int(bm.sum())
                    if a >= 8:
                        ys, xs = np.nonzero(bm)
                        blobs.append((name, float(ys.mean()), float(xs.mean()), a, bm))
            hc = None
            if hand.sum() >= 30:
                ys, xs = np.nonzero(hand)
                hc = (float(ys.mean()), float(xs.mean()))
            out.append(dict(hand=hand, hc=hc, blobs=blobs, near=ndimage.binary_dilation(hand, iterations=2)))
        return out

    def _hand_xyz(self, d):
        if d[0]['hc'] is None or d[1]['hc'] is None:
            return None
        p, gap = self._tri(d[0]['hc'], d[1]['hc'])
        return p if gap < .03 else None

    def _init_boxes(self, d):
        """Boxes in the init frame: per colour, the cross-view pairing of its blobs with the smallest total ray gap
        among pairings whose triangulated centres rest on the table (z 1..7 cm)."""
        import itertools
        out = []
        for name, _, _ in self._HUES:
            F = [b for b in d[0]['blobs'] if b[0] == name and b[3] >= 15]
            S = [b for b in d[1]['blobs'] if b[0] == name and b[3] >= 15]
            if len(F) <= len(S):
                pairings = [list(zip(range(len(F)), p)) for p in itertools.permutations(range(len(S)), len(F))]
            else:
                pairings = [list(zip(p, range(len(S)))) for p in itertools.permutations(range(len(F)), len(S))]
            best = None
            for pairing in pairings:
                tot, pts, ok = 0.0, [], True
                for i, j in pairing:
                    p, gap = self._tri(F[i][1:3], S[j][1:3])
                    ok = ok and gap < .04 and .01 < p[2] < .07
                    tot += gap
                    pts.append((i, j, p))
                if ok and (best is None or tot < best[0]):
                    best = (tot, pts)
            for i, j, p in (best[1] if best else []):
                out.append(dict(c=name, px=(F[i][1:3], S[j][1:3]), xyz=p))
        return out

    def _at_start(self, d, box, tol=4.0):
        """Per view: 1 = an untouched same-colour blob sits on the box's start position, 2 = one touching the hand
        (being grasped, or another box carried over the spot), None = hidden by the hand, 0 = empty."""
        out = []
        for vi in range(2):
            py, px = box['px'][vi]
            code = 0
            for b in d[vi]['blobs']:
                if b[0] == box['c'] and np.hypot(b[1] - py, b[2] - px) <= tol:
                    code = 2 if (b[4] & d[vi]['near']).any() else 1
                    if code == 1:
                        break
            if not code:
                y0, x0 = int(round(py)), int(round(px))
                code = None if d[vi]['hand'][max(0, y0 - 3):y0 + 4, max(0, x0 - 3):x0 + 4].any() else 0
            out.append(code)
        return out

    def _ref_pickups(self, goal_frames):
        """Subgoal index after which each box's start position stays empty in the reference (its pickup), and the
        boxes in the reference's pickup order (= stage order: each stage picks one box)."""
        st = [[self._at_start(self._bdesc(f), b) for b in self.bx] for f in goal_frames]
        pk = []
        for k in range(len(self.bx)):
            last = -1
            for j, s in enumerate(st):
                if 1 in s[k] or s[k] == [None, None]:
                    last = j
            pk.append(last + 1 if last + 1 < len(goal_frames) else None)
        return pk, [k for _, k in sorted((j, k) for k, j in enumerate(pk) if j is not None)]

    # ------------------------------------------------------------------ route B: opening move above the first box
    def _move_blocks(self, delta, v):
        """Raw blocks moving the wrist by delta (m): across at the current height, then vertically; fingers held."""
        u = np.asarray(delta, float) / 0.015                 # wrist units (1 unit = 1.5 cm per env step)
        seq = []

        def move(dx, dy, dz):
            k = int(np.ceil(max(abs(dx), abs(dy), abs(dz)) / v))
            for _ in range(k):
                a = np.zeros(RAW_ACTION_DIM, np.float32)
                a[:3] = (dx / k, dy / k, dz / k)
                seq.append(a)
        if u[2] > 0:
            move(0, 0, u[2])
        move(u[0], u[1], 0)
        if u[2] < 0:
            move(0, 0, u[2])
        while len(seq) % STRIDE:
            seq.append(np.zeros(RAW_ACTION_DIM, np.float32))
        return list(np.stack(seq).reshape(-1, STRIDE, RAW_ACTION_DIM)) if seq else []

    def _om_target(self):
        if not self.stage_box:
            return None
        b = self.bx[self.stage_box[0]]
        return np.array([b['xyz'][0] + self.om_off[0], b['xyz'][1] + self.om_off[1], self.om_hover])

    def _open_move_step(self, frame):
        """At the opening: move the hand above the reference's first box (image identity), then hand over."""
        s = self.om
        if s['queue']:
            return s['queue'].pop(0)
        h = self._hand_xyz(self._bdesc(frame))
        tgt = self._om_target()
        if s['state'] == 'start':
            if h is None or tgt is None:
                s['state'] = None
                self._log(om='skip')
                return None
            s['queue'] = self._move_blocks(tgt - h, self.om_v)
            s['state'] = 'fix' if self.om_fix else None
            self._log(om='move', box=int(self.stage_box[0]), hand=[round(float(x), 3) for x in h],
                      tgt=[round(float(x), 3) for x in tgt], blocks=len(s['queue']))
            return s['queue'].pop(0) if s['queue'] else None
        if s['state'] == 'fix':
            s['state'] = None
            if h is not None and np.linalg.norm(tgt - h) > self.om_fix:
                s['queue'] = self._move_blocks(tgt - h, self.om_v)
                self._log(om='fix', hand=[round(float(x), 3) for x in h], blocks=len(s['queue']))
                if s['queue']:
                    return s['queue'].pop(0)
            self._log(om='done', hand=None if h is None else [round(float(x), 3) for x in h])
        return None

    # ------------------------------------------------------------------ route B at every stage
    def _path_blocks(self, h, tgt, top):
        """Raw blocks: up to height `top` (if above the hand), across at that height, then vertically to tgt's
        height; wrist only (1 unit = 1.5 cm per env step), fingers held."""
        seq, v = [], self.om_v

        def move(d):
            u = np.asarray(d, float) / 0.015
            k = int(np.ceil(np.abs(u).max() / v)) if np.abs(u).max() > 1e-9 else 0
            for _ in range(k):
                a = np.zeros(RAW_ACTION_DIM, np.float32)
                a[:3] = u / k
                seq.append(a)
        z = float(h[2])
        if top > z:
            move((0, 0, top - z))
            z = top
        move((tgt[0] - h[0], tgt[1] - h[1], 0))
        move((0, 0, tgt[2] - z))
        while len(seq) % STRIDE:
            seq.append(np.zeros(RAW_ACTION_DIM, np.float32))
        return list(np.stack(seq).reshape(-1, STRIDE, RAW_ACTION_DIM)) if seq else []

    def _stage_move_step(self, frame):
        """At the opening and after every image-counted placement: move the hand above the next box to stack (the
        first fresh box in the reference's order, i.e. short boxes first), then hand back to the planner. If that box
        is not the reference's box for this stage, the subgoal index follows it (route A's retarget)."""
        s = self.sm
        if s['queue']:
            return s['queue'].pop(0)
        if self.ph_count > s['count']:
            s.update(count=self.ph_count, pending=True, tries=0, why='placed', exclude=None)
        if self.drop_move:                                  # a held box left the hand without a placement
            if self.ph_lost and not s['lost'] and not self.ph_grace and not self.ph_hold:
                s['lost'] = True
                s.update(pending=True, tries=0, why='drop', exclude=None)
            elif not self.ph_lost:
                s['lost'] = False
        if not s['pending'] or self.ph_hold or self.ph_count >= len(self.stage_box):
            return None
        d = self._bdesc(frame)
        h = self._hand_xyz(d)
        if h is not None and s['why'] == 'drop':           # only with an empty hand, clear of the boxes
            touch = any((b[4] & v['near']).any() for v in d for b in v['blobs'])
            if touch or h[2] < .12:
                s['tries'] += 1
                if s['tries'] >= 10:
                    s['pending'] = False
                    self._log(sm='skip', why='drop', count=self.ph_count)
                return None
        if h is None:
            s['tries'] += 1
            if s['tries'] >= 5:
                s['pending'] = False
                self._log(sm='skip', count=self.ph_count)
            return None
        s['pending'] = False
        X = self._choose_box(d, s['exclude'])
        if X is None:
            self._log(sm='none', count=self.ph_count, why=s['why'])
            return None
        s['last_box'], s['last_count'] = X, self.ph_count
        b = self.bx[X]
        tgt = np.array([b['xyz'][0] + self.om_off[0], b['xyz'][1] + self.om_off[1], self.om_hover])
        top = max(float(h[2]), float(tgt[2])) + (self.sm_up if self.ph_count else 0.0)
        s['queue'] = self._path_blocks(h, tgt, top)
        ref = self.stage_box[self.ph_count]
        if X != ref and self.bx_pk[X] is not None:
            self.index, self.rt['active'] = int(self.bx_pk[X]), True
        elif s['why'] in ('drop', 'escape') and self.bx_pk[X] is not None:
            self.index, self.rt['active'] = int(self.bx_pk[X]), False   # a fresh approach to this stage's box
        self._log(sm='move', why=s['why'], count=self.ph_count, box=int(X), ref=int(ref), hand=[round(float(x), 3) for x in h],
                  tgt=[round(float(x), 3) for x in tgt], blocks=len(s['queue']), m_to=self.index)
        return s['queue'].pop(0) if s['queue'] else None


    # ------------------------------------------------------------------ route B after a failed grasp
    def _choose_box(self, d, exclude=None):
        """First fresh box in the reference's order (short boxes first), skipping `exclude` if another is fresh."""
        fresh = [k for k in self.stage_box if self._fresh(self._at_start(d, self.bx[k]))]
        other = [k for k in fresh if k != exclude]
        return (other or fresh or [None])[0]

    def _fail_move_step(self, frame):
        """Image-detected failed grasp: the hand went down to grasp height over a fresh box, then rose fm_rise without a
        visible hold. Then move the hand above the next box to stack other than the failed one (route B), with the
        index following that box (route A's retarget) if it is not this stage's reference box."""
        f = self.fm
        if f['queue']:
            return f['queue'].pop(0)
        if f['up'] >= self.fm_max:
            return None
        d = self._bdesc(frame)
        h = self._hand_xyz(d)
        if h is None:
            return None
        if self.ph_hold:
            f['held'] = True
        if h[2] < self.fm_low:                              # at grasp height: which fresh box is under the hand?
            q = h[:2] - self.om_off
            near = [(float(np.hypot(*(q - b['xyz'][:2]))), k) for k, b in enumerate(self.bx)
                    if self._fresh(self._at_start(d, b))]
            near = [x for x in near if x[0] < .06]
            if near:
                X = min(near)[1]
                if f['box'] != X:
                    f.update(box=X, zmin=float(h[2]), held=bool(self.ph_hold), n=0)
                f['zmin'] = min(f['zmin'], float(h[2]))
            return None
        if f['box'] is None:
            return None
        if f['held'] or self.ph_hold:                       # the box came up with the hand: not a failure
            if h[2] > f['zmin'] + self.fm_rise:
                f['box'] = None
            return None
        if h[2] <= f['zmin'] + self.fm_rise:
            f['n'] = 0
            return None
        # risen: a failure only if the box is seen, untouched, back at its start position (it stayed behind); if its
        # spot is empty the box went up with the hand (the hold cue can lag ~20 calls) or was knocked away
        st = self._at_start(d, self.bx[f['box']])
        if 1 not in st:
            if 0 in st and None not in st:
                f['box'] = None
            f['n'] = 0
            return None
        f['n'] += 1
        if f['n'] < 2:
            return None
        X, f['box'] = f['box'], None
        Y = self._choose_box(d, None if self.fm_same else X)
        if Y is None:
            self._log(fm='none', failed=int(X))
            return None
        b = self.bx[Y]
        tgt = np.array([b['xyz'][0] + self.om_off[0], b['xyz'][1] + self.om_off[1], self.om_hover])
        top = max(float(h[2]), float(tgt[2])) + self.sm_up
        f['queue'], f['up'] = self._path_blocks(h, tgt, top), f['up'] + 1
        if self.ph_count < len(self.stage_box) and self.bx_pk[Y] is not None:
            # the index goes to the chosen box's pickup frame (its approach), as for a first approach; the stage jump
            # is paused only if that box is not this stage's reference box
            self.index, self.rt['active'] = int(self.bx_pk[Y]), Y != self.stage_box[self.ph_count]
        self._log(fm='move', failed=int(X), box=int(Y), hand=[round(float(x), 3) for x in h],
                  tgt=[round(float(x), 3) for x in tgt], blocks=len(f['queue']), m_to=self.index)
        return f['queue'].pop(0) if f['queue'] else None


    # ------------------------------------------------------------------ route B for the carry: box above the tower
    def _tower_top_xy(self, frame):
        """Tower position (m): the triangulated top 6 px of the image tower mask (bias-corrected; measured only while
        the hand is clear of the tower), else the goal zone's centroid; the zone wins if they differ by > 3 cm."""
        masks = []
        _, clear = self._tower_height(frame, masks)
        zone = self.pm['zone']
        if clear and len(masks) == 2 and self.ph_count > 0:
            cs = []
            for tm, _ in masks:
                ys, xs = np.nonzero(tm)
                if len(ys) < 10:
                    break
                sel = ys <= ys.min() + 6
                cs.append((float(ys[sel].mean()), float(xs[sel].mean())))
            if len(cs) == 2:
                p, gap = self._tri(cs[0], cs[1])
                p = p[:2] + np.array([0.005, 0.0])
                if gap < .02 and (zone is None or np.hypot(*(p - zone)) < .03):
                    self.pm['top'] = p
        if self.ph_count > 0 and self.pm['top'] is not None:
            return self.pm['top']
        return zone

    def _place_move_step(self, frame):
        """After a visible lift: carry the box (fingers held, slowly) to above the tower, the box's bottom about 3 cm
        over the tower top, then hand back to the planner to lower and release. Once per hold."""
        p = self.pm
        if p['queue']:
            return p['queue'].pop(0)
        if self.pm_dr:
            if self.ph_count > p['count']:                  # a placement: the box went where the hand last held it
                if p['hold_T'] is not None and p['c0'] is not None:
                    p['top'] = p['c0'][:2] + p['hold_T'][:2] + self.pm_kplace
                    self._log(pm='top', count=self.ph_count, xy=[round(float(x), 3) for x in p['top']])
                p['count'] = self.ph_count
            if self.ph_hold:
                p['hold_T'] = p['T'].copy()
        if not self.ph_hold:
            p['done'] = False
            if not self.pm_dr:
                self._tower_top_xy(frame)                   # keep the tower-top estimate fresh while the hand is free
            return None
        tower = p['top'] if (self.ph_count and p['top'] is not None) else p['zone']
        if p['done'] or tower is None:
            return None
        d = self._bdesc(frame)
        h = self._hand_xyz(d)
        if h is None or h[2] < self.pm_lift or np.hypot(*(h[:2] - self.om_off - tower)) < self.pm_far:
            return None
        if not all(any((b[4] & v['near']).any() for b in v['blobs']) for v in d):
            return None                                     # no box touches the hand in both views: not a real hold
        p['done'] = True
        top_z = max(0.0, (self.v_clear_h - self._TOWER_A) / self._TOWER_B / 1000.0) if self.ph_count else 0.0
        tgt = np.array([tower[0] + self.om_off[0], tower[1] + self.om_off[1], top_z + self.pm_clear])
        start = h
        if self.pm_dr and p['c0'] is not None:
            # xy by dead reckoning: the held box sits at c0 + T + kbox; move T so that it ends above the tower
            start = np.array([0.0, 0.0, float(h[2])])
            tgt = np.array([tower[0] - p['c0'][0] - p['T'][0] - self.pm_kbox[0],
                            tower[1] - p['c0'][1] - p['T'][1] - self.pm_kbox[1], top_z + self.pm_clear])
        v, self.om_v = self.om_v, self.pm_v
        try:
            p['queue'] = self._path_blocks(start, tgt, max(float(h[2]), float(tgt[2])) + self.pm_travel)
        finally:
            self.om_v = v
        self._log(pm='move', count=self.ph_count, hand=[round(float(x), 3) for x in h],
                  tgt=[round(float(x), 3) for x in tgt], blocks=len(p['queue']))
        return p['queue'].pop(0) if p['queue'] else None


    def _place_fix_step(self, frame):
        """Late placement fix (dead reckoning): keep the policy's own carry; when the held box is within pf_near (xy) of
        the remembered tower top and its bottom is about to reach the top (hand within pf_zwin of the hand-over
        height), and the box is more than pf_min off-centre, lift pf_up, shift the box over the top, lower pf_up, and
        hand back. Once per hold."""
        p = self.pm
        if p['queue']:
            return p['queue'].pop(0)
        if self.ph_count > p['count']:                  # a placement: the box went where the hand last held it
            if p['hold_T'] is not None and p['c0'] is not None:
                p['top'] = p['c0'][:2] + p['hold_T'][:2] + self.pm_kplace
                self._log(pf='top', count=self.ph_count, xy=[round(float(x), 3) for x in p['top']])
            p['count'] = self.ph_count
        if not self.ph_hold:
            p['done'], p['hist'] = False, []
            return None
        p['hold_T'] = p['T'].copy()
        p.setdefault('hist', [])
        p['hist'] = (p['hist'] + [p['T'][:2].copy()])[-3:]
        tower = p['top'] if (self.ph_count and p['top'] is not None) else p['zone']
        if p['done'] or tower is None or p['c0'] is None:
            return None
        box = p['c0'][:2] + p['T'][:2] + self.pm_kbox
        off = tower - box
        if np.hypot(*off) > self.pf_near:
            return None
        if len(p['hist']) < 3 or np.hypot(*(p['hist'][-1] - p['hist'][0])) > 2 * self.pf_still:
            return None                                     # the policy is still moving the box across: wait
        d = self._bdesc(frame)
        h = self._hand_xyz(d)
        if h is None:
            return None
        top_z = max(0.0, (self.v_clear_h - self._TOWER_A) / self._TOWER_B / 1000.0) if self.ph_count else 0.0
        if h[2] > top_z + self.pm_clear + self.pf_zwin:
            return None                                     # still high above the tower: wait
        if not all(any((b[4] & v['near']).any() for b in v['blobs']) for v in d):
            return None                                     # no box touches the hand in both views
        p['done'] = True
        if np.hypot(*off) < self.pf_min:
            self._log(pf='ok', off=[round(float(x), 3) for x in off])
            return None
        seq, v = [], self.pm_v

        def move(dv):
            u = np.asarray(dv, float) / 0.015
            k = int(np.ceil(np.abs(u).max() / v)) if np.abs(u).max() > 1e-9 else 0
            for _ in range(k):
                a = np.zeros(RAW_ACTION_DIM, np.float32)
                a[:3] = u / k
                seq.append(a)
        move((0, 0, self.pf_up))
        move((off[0], off[1], 0))
        move((0, 0, -self.pf_up))
        while len(seq) % STRIDE:
            seq.append(np.zeros(RAW_ACTION_DIM, np.float32))
        p['queue'] = list(np.stack(seq).reshape(-1, STRIDE, RAW_ACTION_DIM))
        self._log(pf='fix', off=[round(float(x), 3) for x in off], hz=round(float(h[2]), 3), top_z=round(top_z, 3),
                  blocks=len(p['queue']))
        return p['queue'].pop(0)


    # ------------------------------------------------------------------ route A: box-aware subgoal retrieval
    def _retarget(self):
        """When the hand descends over a fresh box whose reference pickup is not near the active subgoal, move the
        index to that box's pickup frames (+rt_off). After a hold that follows a retarget, move the index to the
        pickup frame of the reference stage that matches the image stack count (its carry/place frames)."""
        rt = self.rt
        if self.ph_hold:
            if rt['active'] and self.rt_carry and self.ph_count < len(self.stage_box):
                j = self.bx_pk[self.stage_box[self.ph_count]]
                to = int(min(len(self.goals) - 1, j + self.rt_off)) if j is not None else None
                if to is not None and to != self.index:
                    self._log(rt='carry', frm=self.index, to=to)
                    self.index = to
            rt['active'], rt['n'], rt['run'] = False, 0, None
            return
        if not self.retarget:
            return
        d = self._bdesc(self.vframe)
        h = self._hand_xyz(d)
        rt['hz'] = (rt['hz'] + [None if h is None else float(h[2])])[-3:]
        X = None
        if h is not None and h[2] < self.rt_z and len(rt['hz']) == 3 and rt['hz'][0] is not None \
                and rt['hz'][0] - h[2] > self.rt_dz:
            q = h[:2] - self.om_off
            near = [(float(np.hypot(*(q - b['xyz'][:2]))), k) for k, b in enumerate(self.bx)
                    if self.bx_pk[k] is not None and self._fresh(self._at_start(d, b))]
            near = [x for x in near if x[0] < self.rt_r]
            if near:
                X = min(near)[1]
        rt['n'] = rt['n'] + 1 if (X is not None and X == rt['run']) else (1 if X is not None else 0)
        rt['run'] = X
        if X is None or rt['n'] != self.rt_n:
            return
        j = self.bx_pk[X]
        if j - self.rt_wa <= self.index <= j + self.rt_wc:
            return                                          # the active subgoals already belong to this box
        to = int(min(len(self.goals) - 1, max(0, j + self.rt_off)))
        self._log(rt='box', box=int(X), frm=self.index, to=to)
        self.index, rt['active'] = to, True

    @staticmethod
    def _fresh(v):
        return 1 in v or 2 in v or v == [None, None]


    def _inv_term(self, blocks, pred, z, cost):
        p = pred[0]
        zz = torch.cat([z.expand(len(p), 1, -1), p], 1)
        with self._autocast():
            inv = self.encoder.inverse(torch.cat([zz[:, :-1], zz[:, 1:]], -1)).float()
        P = (inv - blocks).square().mean((-1, -2))
        P = (P - P.mean()) / P.std().clamp_min(1e-6)
        return self.inv_penalty * P * cost.std()

    def _coh_term(self, blocks, cost):
        prev = self.coh_prev
        k = min(self.coh_k, prev.shape[0] - self.execute, blocks.shape[1])
        d = (blocks[:, :k] - prev[self.execute:self.execute + k]).square().mean((-1, -2))
        d = (d - d.mean()) / d.std().clamp_min(1e-6)
        return self.coherence * d * cost.std()

    # unit closing direction of the 22 finger commands: the policy's mean finger command in the 30 env steps
    # before a lift (690 lifts of dev runs); finger targets move 0.15 rad per unit of command and env step
    _SQ_U = np.array([0.239, 0.051, 0.202, 0.088, -0.185, 0.193, 0.215, 0.229, 0.153, 0.181, 0.004, 0.476, -0.042,
                      0.166, -0.006, 0.402, 0.264, -0.056, 0.210, -0.188, 0.138, 0.277], np.float32)
    _FINGER_SCALE = 0.15

    def _squeeze_update(self):
        hold = self.ph_hold
        if hold and not self.sq_was and self.sq_debt == 0 and not self.sq_add:
            if self.sq_gate and self.sq_cum[-1] - min(self.sq_cum) < self.sq_gate:
                self._log(sq="gated")                  # the hand did not close lately: not a real hold
            else:
                per = self.squeeze / (self.sq_blocks * STRIDE * self._FINGER_SCALE)
                self.sq_add, self.sq_debt = [per] * self.sq_blocks, self.squeeze
                self._log(sq="on")
        elif not hold and self.sq_debt > 0 and not self.sq_add:
            self._sq_undo("lost")
        self.sq_was = hold

    def _sq_undo(self, why):
        self.sq_add, self.sq_debt = [-self.sq_debt / (STRIDE * self._FINGER_SCALE)], 0.0
        self._log(sq=why)

    def _squeeze_block(self, block):
        if self.sq_debt > 0 and not self.sq_add and float((block[:, 3:] @ self._SQ_U).mean()) < self.sq_release:
            self._sq_undo("release")                 # the policy starts to open: hand the extra closure back
        if self.sq_add:
            block = block.copy()
            block[:, 3:] = np.clip(block[:, 3:] + self.sq_add.pop(0) * self._SQ_U, -1, 1)
        if self.sq_gate:
            c = self.sq_cum[-1] + float((block[:, 3:] @ self._SQ_U).sum()) * self._FINGER_SCALE
            self.sq_cum = (self.sq_cum + [c])[-(self.sq_win + 1):]
        return block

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
        if (self.place_move or self.place_fix) and self.pm_dr and self.calls == 0 and self.bx:
            h0 = self._hand_xyz(self._bdesc(frame))       # the hand's start position (first frame, open hand)
            self.pm['c0'] = None if h0 is None else np.asarray(h0, float)
        forced = self._open_move_step(frame) if self.om['state'] else None
        if forced is None and self.stage_move and self.bx:
            forced = self._stage_move_step(frame)
        if forced is None and self.fail_move and self.bx:
            forced = self._fail_move_step(frame)
        if forced is None and self.place_move and self.bx:
            forced = self._place_move_step(frame)
        if forced is None and self.place_fix and self.bx:
            forced = self._place_fix_step(frame)
        if forced is None and self.escape and self.vzones is not None:
            forced = self._escape_step(frame)
        if self.squeeze and self.vzones is not None:
            self._squeeze_update()
        if forced is not None:
            self.queue = [forced]                # a scripted block; replan from scratch afterwards
            self.coh_prev = None                 # the last plan no longer continues from here
        elif not self.queue:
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
                pred = self._imagine(blocks)
                cost = self._cost(pred, z)
                self.last_distance = cost
                pick = cost.clone()
                if len(blocks) > n:                 # keep the incumbent unless clearly beaten
                    pick[n] = pick[n] * (1 - self.guard)
                if self.inv_penalty:
                    pick = pick + self._inv_term(blocks, pred, z, cost)
                if self.coherence and self.coh_prev is not None:
                    pick = pick + self._coh_term(blocks, cost)
                best = int(pick.argmin())
            # 4. Execute the first `execute` blocks of the chosen chunk.
            self.plan = self.coh_prev = blocks[best]
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        self.calls += 1
        block = self.queue.pop(0)
        if self.squeeze:
            block = self._squeeze_block(block)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        if (self.place_move or self.place_fix) and self.pm_dr:
            self.pm['T'] = self.pm['T'] + np.asarray(block, float)[:, :3].sum(0) * 0.015
        return block
