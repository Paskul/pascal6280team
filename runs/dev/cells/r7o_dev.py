import contextlib

import numpy as np
import torch
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent


class GoalPlanningAgent(LatentPolicyAgent):
    """Test-time planner over policy action chunks with the latent world model (round-3 dev class).

    Same loop as the baseline (sample candidate chunks from the policy, imagine them with the world
    model, execute the first block of the best one, replan every block), plus the switches below.
    Every switch is a keyword argument; its default gives back the final cell 7 (tau 0.5 + bf16) exactly.
    Round-1/2 switches are documented in notesForRunning.md; round-3 switches:

      n_execute       Blocks executed per replan, instead of cell 8's execute=1 (idea 8) [None].
      euler_steps     Policy Euler steps, instead of 10 (idea 26) [None].
      escape          Stall escape (PDF option C) [None]: when the images show no new box for `escape_d`
                      control steps and no box is visibly held, lift the wrist 4.5 cm as a probe; if no box
                      rose with the hand, retreat ("home": wrist back to its start position by undoing the
                      issued wrist increments, over the top; "raise": wrist up `escape_up` cm), fingers held.
                      Then hand control back to the planner.
      escape_reset    After a retreat, set the index to the first subgoal of the reference stage that
                      matches the image stack count ("tracker reset to the next box") [True].
      escape_max      Retreats per episode [3].
      guard_skip,     Stall guard (PDF option D, idea 9) [0 = off]: after `guard_k` replans without a new
      guard_k,        index high, skip ahead `guard_skip` subgoals once the world model predicts on two
      guard_reach     consecutive replans that some candidate passes within guard_reach * gap of it.
      boost,          Exploration boost when stalled (idea 21) [0 = off]: after `boost_k` replans without a
      boost_k,        new index high, sample `boost` candidates (noise scales 0.8/1.0/1.25) for
      boost_len       `boost_len` replans.
      noise_iters,    Noise-space search (idea 15) [1 = off]: a second round perturbs the initial noise of
      noise_elites,   the `noise_elites` best candidates (sigma `noise_sigma`, projected back to the Gaussian
      noise_sigma     shell per block), decodes and scores them; the best of both rounds runs.
      noise_scheme    "iid" [baseline] | "antithetic" (pairs eps, -eps; idea 24) | "persist" (each initial
                      noise lives for two replans, decoded from the new state each time; idea 68).
      select          "argmin" [baseline] | "medoid": the medoid of the predicted end latents among the
                      candidates within select_eps * (median - min) of the best cost (idea 13).
      metric          "l2" [baseline] | "zscore": per-dimension z-scored latent distance (idea 17).
      wm_context      Real frames of world-model context (idea 18; W_p = 2) [None = 3].
      inv_penalty     Inverse-dynamics consistency penalty weight (idea 27) [0].
      reach_cost      Cost = min over the imagined blocks of the distance to g_m (reach at any pace) +
                      reach_cost * terminal distance to g_{m+1}, both per gap (idea 29) [0 = off].
      hand_proj,      Down-weight the scene's hand-motion directions in the terminal distance (idea 56):
      hand_alpha      SVD of latent differences between consecutive approach subgoals (same box layout,
                      different hand pose), top `hand_proj` directions weighted by 1 - hand_alpha [0 = off].
      anchor          Score against g_m + anchor * (z_entry - g_{m-1}), capped at a quarter of the
                      reference step (idea 57) [0 = off].
      servo           Extra inverse-dynamics "latent servoing" candidates (idea 45) [0].
      pick_hook       DEV-only attribute (simulator oracle O2): fn(blocks, cost, best) -> best [None].
    Round-4 switches (all need `escape`):
      escape_fast     Also escape right after an image-detected empty lift (the round-2 regrasp detector:
                      the hand rose from a box that stayed at its start position) [False].
      escape_loss     Also escape when a visibly held box is lost without a placement [False].
      escape_d        May also be a list indexed by the image stack count (stage-dependent timer).
    """

    def __init__(self, policy_path, device="cuda", candidates=16, tau=0.25, switch_tau=0.5,
                 stall_rho=None, stall_k=24, path_cost=False, warm_start=False, guard=0.0,
                 n_candidates=None, bf16_sampling=True, mc_dropout=0, futures=0, futures_k=4,
                 futures_own=False, futures_check=False, regrasp=False, regrasp_k=3, regrasp_rise=8.0,
                 regrasp_return=False, phase_sync=False, phase_source="oracle", noise_scales=None,
                 pyramid_lag=None, phase_mode="full", trace=False,
                 n_execute=None, euler_steps=None, escape=None, escape_d=500, escape_reset=True,
                 escape_max=3, escape_up=12.0, guard_skip=0, guard_k=48, guard_reach=1.0,
                 boost=0, boost_k=48, boost_len=16, noise_iters=1, noise_elites=4, noise_sigma=0.5,
                 noise_scheme="iid", select="argmin", select_eps=0.25, metric="l2", wm_context=None,
                 inv_penalty=0.0, reach_cost=0.0, hand_proj=0, hand_alpha=0.5, anchor=0.0, servo=0,
                 escape_fast=False, escape_loss=False, inv_blocks=0, horizon=None, coherence=0.0, coh_k=4,
                 squeeze=0.0, sq_blocks=2, sq_release=-0.15,
                 fsmooth=0.0, fs_k=8, sq_gate=0.0, sq_win=60,
                 sq_tower=False, sq_back=2, coh_dims="all", wsmooth=0.0, ws_k=8, wspeed=0.0, wsp_k=4, term_win=1, align=0.0, al_T=6.0, servo_al=0.0, sv_B=2, al_act=0.0, coh_reset_switch=False, lift_xy=1.0, lx_n=5, lx_z=0.25, lx_close=4.0, grip_xy=1.0, gx_close=1.0, gx_n=4, rel_xy=1.0, rx_open=1.0, rx_n=2, abort_mis=0.0, ab_lift=0.5, ab_max=2, start_cands=0, sc_calls=16, first_short=False, fs_max=2, fs_hw=1.2, ljerk=0.0, wm_dis=0.0, wd_ctx=2, al2=0.0, al2_T=3.0, al2_cap=1.0, esc_rot=False, er_ang=15.0, er_wait=12, wander_n=0, wander_px=12.0, pl2=0.0, pl2_T=1.0, pl2_cap=3.0, pl2_when="over", **kwargs):
        self.phase_mode = phase_mode
        self.noise_scales = noise_scales
        self.phase_sync, self.phase_source = phase_sync, phase_source
        self.regrasp, self.regrasp_k, self.regrasp_rise = regrasp, regrasp_k, regrasp_rise
        self.regrasp_return = regrasp_return
        self.futures, self.futures_k, self.futures_own = futures, futures_k, futures_own
        self.futures_check, self.tracing = futures_check, trace
        self.escape, self.escape_d, self.escape_reset = escape, escape_d, escape_reset
        self.escape_max, self.escape_up = escape_max, escape_up
        self.guard_skip, self.guard_k, self.guard_reach = guard_skip, guard_k, guard_reach
        self.boost, self.boost_k, self.boost_len = boost, boost_k, boost_len
        self.boost_scales = (0.8, 1.0, 1.25)
        self.noise_iters, self.noise_elites, self.noise_sigma = noise_iters, noise_elites, noise_sigma
        self.noise_scheme, self.select, self.select_eps = noise_scheme, select, select_eps
        self.metric, self.wm_context, self.inv_penalty = metric, wm_context, inv_penalty
        self.reach_cost, self.hand_proj, self.hand_alpha = reach_cost, hand_proj, hand_alpha
        self.anchor, self.servo = anchor, servo
        self.pick_hook = None
        self.escape_fast, self.escape_loss = escape_fast, escape_loss
        self.inv_blocks = inv_blocks   # round 5: inverse-dynamics check over the first k blocks only [0 = all]
        self.horizon = horizon         # round 6: score the latent after `horizon` imagined blocks [None = all 16]
        self.coherence, self.coh_k = coherence, coh_k   # round 6: backward coherence with the last plan (idea 31)
        # round 6: once the images show a held box, deepen the grasp by `squeeze` rad along the policy's mean
        # closing direction (spread over `sq_blocks` blocks); hand it back when the policy starts opening
        # (block command along the direction < sq_release) or the hold ends
        self.squeeze, self.sq_blocks, self.sq_release = squeeze, sq_blocks, sq_release
        # round 6: penalize candidates whose finger command along the closing direction swings back and forth
        # (total variation over the first `fs_k` blocks, from the last executed block), z-scored, x cost spread
        self.fsmooth, self.fs_k = fsmooth, fs_k
        # round 6: squeeze only if the agent's own finger commands closed the hand by > sq_gate rad (along the
        # closing direction) since its most open point in the last `sq_win` blocks [0 = no gate]
        self.sq_gate, self.sq_win = sq_gate, sq_win
        # round 6: hand the squeeze back gradually (over `sq_back` blocks) as soon as the images show something
        # above the tower (tower taller than at its last clear measurement), i.e. before the policy's release
        self.sq_tower, self.sq_back = sq_tower, sq_back
        # round 6: which action dims the coherence mismatch uses: 'all', 'wrist' (3) or 'fingers' (22)
        self.coh_dims = coh_dims
        # round 7: penalize candidates whose wrist command swings (total variation of the per-block mean wrist command
        # over the first `ws_k` blocks, from the last executed block), z-scored, x cost spread
        self.wsmooth, self.ws_k = wsmooth, ws_k
        # round 7: prefer slower wrist motion: z-scored mean |wrist command| over the first `wsp_k` blocks, x cost spread
        self.wspeed, self.wsp_k = wspeed, wsp_k
        # round 7: average the terminal distance over the last `term_win` imagined latents [1 = baseline]
        self.term_win = term_win
        # round 7: grasp-alignment gate from the images. While no box is held and a box touches the hand in both views,
        # compare the live hand-minus-box pixel vector with the one in the reference subgoal frame where the reference
        # holds a box of that colour; if they differ by more than al_T px, penalize candidates that close the fingers
        self.align, self.al_T = align, al_T
        # round 7: wrist servo toward alignment. An in-episode ridge fit maps a block's summed wrist command to the hand
        # centroid's pixel motion in both views; in pre-grasp, prefer candidates whose first sv_B blocks are predicted to
        # shrink the hand-minus-box vector's deviation from the reference (servo_al x z-score x cost spread)
        self.servo_al, self.sv_B = servo_al, sv_B
        # round 7: direct horizontal wrist correction toward alignment (max al_act command units per env step), added
        # to the executed block in pre-grasp while the chosen block is not closing; the policy keeps the height
        self.al_act = al_act
        # round 7: drop the coherence reference when the subgoal index changes (the target moved on)
        self.coh_reset_switch = coh_reset_switch
        # round 7: lift straight up first. While the executed wrist command rises fast (mean clipped a_z > lx_z) for at
        # most lx_n consecutive blocks, and the rise started right after a grasp (net finger closing over the last 8
        # executed blocks > lx_close, and a box touching the hand in either view), scale the block's horizontal wrist
        # command by lift_xy [1.0 = off]. Logs: sideways motion early in a lift predicts slips.
        self.lift_xy, self.lx_n, self.lx_z, self.lx_close = lift_xy, lx_n, lx_z, lx_close
        # round 7: hold the wrist still while grasping: when the executed block closes the fingers (closing amount
        # > gx_close) and a box touches the hand (either view), scale the horizontal wrist command of this block and
        # of the next gx_n blocks (until a lift streak starts) by grip_xy [1.0 = off].
        # Logs: sideways motion while the fingers close predicts failed grasps at any misalignment.
        self.grip_xy, self.gx_close, self.gx_n, self.gx_left = grip_xy, gx_close, gx_n, 0
        # round 7: hold the wrist still while releasing: when the executed block opens the fingers (closing amount
        # < -rx_open) while a box touches the hand (either view), scale the horizontal wrist command of this block and
        # of the next rx_n blocks by rel_xy [1.0 = off]. Logs: failed releases at the tower move sideways more.
        self.rel_xy, self.rx_open, self.rx_n, self.rx_left = rel_xy, rx_open, rx_n, 0
        # round 7: abort a misaligned grasp. When the executed block would start closing the fingers (closing amount
        # > 1 after a block that did not close), no box is visibly held, and the image misalignment of the box touching
        # the hand (min over colours of |hand-minus-box vector - the colour's reference vector| in px, as in `align`)
        # exceeds abort_mis, replace the block by a straight lift (wrist z = ab_lift per step, fingers held) and let
        # the planner re-approach. At most ab_max aborts until the next visible hold or stack change [0 = off].
        # Frames run: closes > 8 px off succeed 25% vs 77%; a failed grasp rotates the box >= 5 deg in 55% of cases,
        # and grasps on rotated boxes succeed ~30%.
        self.abort_mis, self.ab_lift, self.ab_max = abort_mis, ab_lift, ab_max
        # round 7: more candidates for the opening approach. For the first sc_calls replans of an episode, sample
        # start_cands candidates instead of `candidates` [0 = off]. Logs: the first grasp attempt (median step 67)
        # is on the reference's first box in 68% of episodes (2.30 boxes), on a tall box in 14% (1.43 boxes).
        self.start_cands, self.sc_calls = start_cands, sc_calls
        # round 7: no tall box first. While nothing is stacked yet, when the executed block would start closing the
        # fingers on a box that looks tall (mean height/width of its init-frame blob over both views > fs_hw), replace
        # the block by a straight lift and force the stall escape (probe, home, index reset) so the policy chooses
        # its first box again; at most fs_max times per episode, each with one extra escape allowed.
        # Logs: within the same scene, a tall first box costs 0.85-0.91 boxes vs a short one.
        self.first_short, self.fs_max, self.fs_hw = first_short, fs_max, fs_hw
        self.fs_used, self.fs_last_fc, self.fs_init = 0, 0.0, None
        self.fs_escape_max0 = self.escape_max
        # round 7: imagined-path plausibility. Add ljerk x the z-scored mean squared second difference of each
        # candidate's imagined latents (current latent prepended), x the cost spread [0 = off]. Same family as the
        # inverse-dynamics penalty: disfavour imagined futures that jump.
        self.ljerk = ljerk
        # round 7: world-model disagreement penalty. Imagine every candidate a second time with only the last wd_ctx
        # real latents as context; add wm_dis x the z-scored mean squared difference between the two imagined paths
        # x the cost spread [0 = off]. Uncertain (context-sensitive) futures are where the planner can exploit model
        # errors; same family as the inverse-dynamics penalty.
        self.wm_dis, self.wd_ctx = wm_dis, wd_ctx
        # round 7, route 1: damped alignment correction. In pre-grasp (box blob touching the hand, nothing held, the
        # block not closing, the hand descending), estimate the horizontal correction est = -M^+ (v - v_ref) (cm) from
        # the hand-minus-box pixel vector of the blob nearest the hand, the expert reference of its colour, and the
        # in-episode pixel-per-command map. If |est| > al2_T cm, add al2 x |est| (capped at al2_cap cm) in est's
        # direction to the executed block, at most once per approach (cooldown until the hand leaves the box).
        # Offline (harness/align_policy_eval.py): direction cos +0.84..+0.98 for needed corrections > 1 cm.
        self.al2, self.al2_T, self.al2_cap = al2, al2_T, al2_cap
        self.al2_cool = False
        # round 7, route 3: escape after a failed grasp only when the box looks rotated. At a closing onset, remember
        # the box under the hand (colour, init blob per view); if no hold follows within er_wait calls, compare the
        # box blob's principal-axis angle with its init-frame blob; > er_ang deg in either view forces the escape.
        self.esc_rot, self.er_ang, self.er_wait = esc_rot, er_ang, er_wait
        self.er_target, self.er_last_fc, self.er_init = None, 0.0, None
        # round 7, route 4: escape when the hand wanders: nothing held and no free box blob (outside the tower column)
        # within wander_px of the hand centroid in either view for wander_n consecutive calls [0 = off].
        self.wander_n, self.wander_px, self.wander_run = wander_n, wander_px, 0
        # round 7, route 2: placement correction over the tower. While a box is visibly held and the hand is over the
        # tower column in both views, v = hand centroid - remembered tower-top centroid (top rows of the tower mask,
        # remembered from the last frame where the hand was clear of the tower). The expert reference for the current
        # stack height comes from the subgoal frames (the expert's hand minus its remembered tower top in its last
        # frame before that release). est = -M^+ (v - v_ref) with the in-episode map; if |est| > pl2_T cm add
        # pl2 x |est| (capped at pl2_cap cm) along est, once per carry [0 = off].
        self.pl2, self.pl2_T, self.pl2_cap, self.pl2_when = pl2, pl2_T, pl2_cap, pl2_when
        self.pl2_mem, self.pl2_ref, self.pl2_done = [None, None], None, False
        self.ab_used, self.ab_count, self.ab_last_fc = 0, 0, 0.0
        self.lx_streak, self.lx_on, self.lx_fc = 0, False, []
        # Private generator for any extra randomness, so the candidate stream (self.generator) is
        # the same as without these knobs for as long as the executed actions are the same.
        # (Created before super().__init__, which calls reset().)
        self.fgen = torch.Generator(device)
        super().__init__(policy_path, device, **kwargs)
        self.candidates = n_candidates or candidates
        if pyramid_lag is not None:                   # Diffusion-Forcing pyramid schedule (idea 23)
            self.lag = pyramid_lag
        if n_execute:
            self.execute = int(n_execute)
        if euler_steps:
            self.n_steps = int(euler_steps)
        self.tau = tau if switch_tau is None else switch_tau
        self.stall_rho, self.stall_k = stall_rho, stall_k
        self.path_cost, self.warm_start, self.guard = path_cost, warm_start, guard
        self.bf16_sampling, self.mc_dropout = bf16_sampling, mc_dropout
        b = torch.arange(1, self.generate + 1, dtype=torch.float32, device=self.device)
        self.path_weights = b / b.sum()          # later blocks count more
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self.lx_streak, self.lx_on, self.lx_fc, self.gx_left, self.rx_left = 0, False, [], 0, 0
        self.ab_used, self.ab_count, self.ab_last_fc = 0, 0, 0.0
        self.fs_used, self.fs_last_fc, self.fs_init = 0, 0.0, None
        self.al2_cool, self.er_target, self.er_last_fc, self.er_init, self.wander_run = False, None, 0.0, None, 0
        self.pl2_mem, self.pl2_ref, self.pl2_done = [None, None], None, False
        if hasattr(self, 'fs_escape_max0'):
            self.escape_max = self.fs_escape_max0        # undo the extra escapes the previous episode allowed
        if goal_frames is not None and init_frame is None:
            raise ValueError("init_frame is required with goal_frames")
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.plan, self.stall, self.calls, self.seed = None, 0, 0, int(seed or 0)
        self.coh_prev = None
        self.sq_debt, self.sq_add, self.sq_was = 0.0, [], False
        self.sq_cum = [0.0]
        self.al_ideal = None
        self.sv_pairs, self.sv_prev = [], None
        self.v_over = False
        self.fgen.manual_seed(self.seed + 7_777_777)
        self.trace = []
        self.grasp, self.hold_index, self.empty_calls, self.hold_calls = None, None, 0, 0
        self.ret_from = None
        self.oracle_state = self.oracle_ref = None
        self.ref_stage = self.ref_hold = None
        # smoothed phase state: stack size (up after 2 calls, down after 20), holding (on 2, off 4)
        self.ph_count, self.ph_hold, self.ph_up, self.ph_down, self.ph_on, self.ph_off = 0, False, 0, 0, 0, 0
        self.ph_grace, self.ph_empty, self.ph_lost = 0, 0, False
        self.vis0 = self._vis(np.asarray(init_frame)) if ((self.regrasp or self.escape_fast) and init_frame is not None) else None
        self.vzones = self.vgoals = self.vframe = None
        self.v_raw, self.v_clear_h = 0, 0.0
        # round-3 episode memory
        self.esc = dict(peak=0, last=0, n=0, queue=[], state=None, pre=None)
        self.g_best, self.g_last, self.g_hits, self.boost_left = 0, 0, 0, 0
        self.z_entry, self.hand_U, self.vref, self.bank, self.bank_half = None, None, None, None, 0
        vision = (self.phase_sync and self.phase_source == "vision") or self.escape or self.hand_proj
        if vision and goal_frames is not None:
            self.vzones = self._zones(np.asarray(init_frame))
            self.vinit = self._vis(np.asarray(init_frame))
            self.vinit_frame = np.asarray(init_frame)
            self.vgoals = np.asarray(goal_frames)
        if goal_frames is not None:
            # Encode all M subgoal frames (M, 128, 256, 3) -> (M, 192).
            self.goals = self._encode(np.asarray(goal_frames))
            init = self._encode(np.asarray(init_frame)[None])
            prev = torch.cat([init, self.goals[:-1]])
            self.gap = (self.goals - prev).square().sum(-1)
            self.path = torch.cat([init, self.goals])   # path[j + 1] = g_j, path[0] = first frame
            if self.hand_proj:
                self.hand_U = self._hand_dirs(init)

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
            self.v_over = h > self.v_clear_h + 4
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
        if self.empty_calls >= self.regrasp_k and self.escape_fast:
            self.esc["force"] = "empty-lift"          # round 4: go home now instead of rewinding the index
            self.grasp, self.empty_calls = None, 0
            return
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


    # ------------------------------------------------------------------ round 3
    def _log(self, **kw):
        if self.tracing:
            self.trace.append(dict(k=self.calls, m=self.index, **kw))

    def _decode(self, ctx, x):
        """DFPolicy.sample from explicit initial noise x (B, h, 125), with exactly its arithmetic."""
        h = x.shape[1]
        with self._sampler_precision():
            offset = torch.arange(h, device=x.device) * self.lag
            for s in range(self.n_steps + (h - 1) * self.lag):
                t_now = (1 - (s - offset) / self.n_steps).clamp(0, 1)
                t_next = (1 - (s + 1 - offset) / self.n_steps).clamp(0, 1)
                if not (t_now > t_next).any():
                    continue
                v = self.policy(ctx, x, t_now.expand(len(ctx), h)).float()
                x = x + (t_next - t_now)[None, :, None] * v
        return x

    def _propose(self, ctx, n, boosting):
        """Candidate chunks (N, generate, 125) and their initial noise (None on the baseline path)."""
        h, A = self.generate, self.policy.cfg.action_dim
        if self.noise_scheme == "iid" and self.noise_scales is None and not boosting and self.noise_iters == 1:
            return self._sample(ctx, n), None                     # baseline path, bit-identical
        if boosting:
            m = self.boost
            x = torch.randn(m, h, A, device=self.device, generator=self.generator)
            sc = torch.tensor([self.boost_scales[i % len(self.boost_scales)] for i in range(m)], device=self.device)
            x = x * sc.view(-1, 1, 1)
        elif self.noise_scheme == "antithetic":
            x = torch.randn((n + 1) // 2, h, A, device=self.device, generator=self.generator)
            x = torch.cat([x, -x])[:n]
        elif self.noise_scheme == "persist":
            fresh = torch.randn(n, h, A, device=self.device, generator=self.generator)
            if self.bank is None:
                self.bank = fresh
            else:                                                  # refresh every other noise tensor
                swap = (torch.arange(n, device=self.device) % 2) == self.bank_half
                self.bank = torch.where(swap[:, None, None], fresh, self.bank)
                self.bank_half ^= 1
            x = self.bank.clone()
        else:
            x = torch.randn(n, h, A, device=self.device, generator=self.generator)
            if self.noise_scales is not None:
                x = x * torch.as_tensor(self.noise_scales, dtype=x.dtype, device=x.device).view(-1, 1, 1)[:n]
        return self._decode(ctx.expand(len(x), -1, -1), x.clone()), x

    def _refine(self, ctx, blocks, cost, noise, n, z):
        """Idea 15: one noise-space round around the elites (CEM-style, on the policy's own manifold)."""
        k = min(self.noise_elites, n)
        el = cost[:n].argsort()[:k]
        base = noise[el].repeat_interleave(max(1, n // k), 0)
        x = base + self.noise_sigma * torch.randn(base.shape, device=self.device, generator=self.fgen)
        x = x / x.norm(dim=-1, keepdim=True) * (x.shape[-1] ** 0.5)     # back onto the Gaussian shell
        new = self._decode(ctx.expand(len(x), -1, -1), x.clone())
        pred2 = self._imagine(new)
        self.last_pred = torch.cat([self.last_pred, pred2], 1)
        return torch.cat([blocks, new]), torch.cat([cost, self._cost(pred2, z)])

    def _vision_phase(self):
        """Debounced (stack size, holding) from the images (the phase_source='vision' rule)."""
        if self.vzones is None or self.vframe is None:
            return None
        masks = []
        h, clear = self._tower_height(self.vframe, masks)
        if clear:
            self.v_raw, self.v_clear_h = self._stack_from_height(h, self._FEAS_MM), h
        self.v_over = h > self.v_clear_h + 4
        self._phase_update(self.v_raw, self._holding_vis(masks, h))
        return self.ph_count, self.ph_hold

    def _vref(self):
        if self.vref is None and self.vgoals is not None:
            self.vref = self._vision_ref(self.vgoals)
        return self.vref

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
            self.g_last = self.calls
            e.pop("force", None)                     # triggers that arrived during the escape are stale
            ref = self._vref() if self.escape_reset else None
            if ref is not None:
                seg = [j for j, s in enumerate(ref[0]) if s == self.ph_count]
                if seg:
                    self._log(esc="reset", to=seg[0])
                    self.index = seg[0]
            return None
        D = self.escape_d
        if isinstance(D, (list, tuple)):
            D = D[min(self.ph_count, len(D) - 1)]
        if self.escape_loss and self.ph_lost and not self.ph_grace and not self.ph_hold:
            e["force"], self.ph_lost = "lost-box", False   # a held box left the hand without a placement
        force = e.pop("force", None)
        if e["n"] < self.escape_max and not self.ph_hold and (force or self.calls - e["last"] >= D // STRIDE):
            e["pre"], e["state"] = self._vis(frame), "probe"
            self._log(esc="probe", count=self.ph_count, why=force or "timer")
            return self._probe_block()
        return None

    def _guard_check(self, pred):
        """Stall guard: skip ahead once the imagined futures pass near the later subgoal twice."""
        j = min(self.index + self.guard_skip, len(self.goals) - 1)
        r = float((pred[0] - self.goals[j]).square().sum(-1).min() / self.gap[j])
        self.g_hits = self.g_hits + 1 if r < self.guard_reach else 0
        if self.g_hits >= 2:
            self._log(guard=[self.index, j], r=round(r, 3))
            self.index, self.g_hits, self.g_last = j, 0, self.calls
            self.g_best = max(self.g_best, j)
            return True
        return False

    def _hand_dirs(self, init):
        ref = self._vref()
        if ref is None:
            return None
        stage, hold = ref
        lat = torch.cat([init, self.goals])                       # lat[0] = first frame, lat[j + 1] = g_j
        st, hd = [0] + list(stage), [False] + list(hold)
        diffs = [lat[j + 1] - lat[j] for j in range(len(st) - 1)
                 if st[j] == st[j + 1] and not hd[j] and not hd[j + 1]]
        if len(diffs) < 3:
            return None
        D = torch.stack(diffs)
        if self.metric == "zscore":
            D = D / self.z_std
        return torch.linalg.svd(D, full_matrices=False).Vh[:self.hand_proj].T.contiguous()

    def _target(self):
        g = self.goals[self.index]
        if self.anchor and self.z_entry is not None:
            prev = self.path[self.index]                          # g_{m-1} (first frame for m = 0)
            off = self.anchor * (self.z_entry - prev)
            cap = 0.25 * (g - prev).norm()
            if off.norm() > cap:
                off = off * (cap / off.norm())
            g = g + off
        return g

    def _dist(self, a, g):
        d = a - g
        if self.metric == "zscore":
            d = d / self.z_std
        out = d.square().sum(-1)
        if self.hand_U is not None:
            out = out - self.hand_alpha * (d @ self.hand_U).square().sum(-1)
        return out

    def _servo_blocks(self, z):
        g = self._target()
        tg = torch.stack([z + (g - z) / 16, z + (g - z) / 8])[:self.servo]
        with self._autocast():
            a = self.encoder.inverse(torch.cat([z.expand(len(tg), -1), tg], -1)).float()
        return a[:, None].expand(-1, self.generate, -1).contiguous()

    def _inv_term(self, blocks, pred, z, cost):
        p = pred[0]
        zz = torch.cat([z.expand(len(p), 1, -1), p], 1)
        with self._autocast():
            inv = self.encoder.inverse(torch.cat([zz[:, :-1], zz[:, 1:]], -1)).float()
        err = (inv - blocks).square()
        if self.inv_blocks:
            err = err[:, :self.inv_blocks]
        P = err.mean((-1, -2))
        P = (P - P.mean()) / P.std().clamp_min(1e-6)
        return self.inv_penalty * P * cost.std()

    # unit closing direction of the 22 finger commands: the policy's mean finger command in the 30 env steps
    # before a lift (690 lifts of the final_E dev runs)
    _SQ_U = np.array([0.239, 0.051, 0.202, 0.088, -0.185, 0.193, 0.215, 0.229, 0.153, 0.181, 0.004, 0.476, -0.042,
                      0.166, -0.006, 0.402, 0.264, -0.056, 0.210, -0.188, 0.138, 0.277], np.float32)
    _FINGER_SCALE = 0.15                       # rad of finger target per unit of normalized action and env step

    def _squeeze_update(self):
        hold = self.ph_hold
        start = hold and not self.sq_was and self.sq_debt == 0 and not self.sq_add
        if start and self.sq_tower and self.v_over:
            self._log(sq="over")                     # the hold shows up only over the tower: too late to squeeze
        elif start and self.sq_gate and self.sq_cum[-1] - min(self.sq_cum) < self.sq_gate:
            self._log(sq="gated")
        elif start:
            per = self.squeeze / (self.sq_blocks * STRIDE * self._FINGER_SCALE)
            self.sq_add, self.sq_debt = [per] * self.sq_blocks, self.squeeze
            self._log(sq="on")
        elif self.sq_tower and self.sq_debt > 0 and not self.sq_add and self.v_over:
            self.sq_add, self.sq_debt = [-self.sq_debt / (self.sq_back * STRIDE * self._FINGER_SCALE)] * self.sq_back, 0.0
            self._log(sq="tower")
        elif not hold and self.sq_debt > 0 and not self.sq_add:
            self._sq_undo("lost")
        self.sq_was = hold

    def _sq_undo(self, why):
        self.sq_add, self.sq_debt = [-self.sq_debt / (STRIDE * self._FINGER_SCALE)], 0.0
        self._log(sq=why)

    def _squeeze_block(self, block):
        if self.sq_debt > 0 and not self.sq_add and float((block[:, 3:] @ self._SQ_U).mean()) < self.sq_release:
            self._sq_undo("release")
        if self.sq_add:
            block = block.copy()
            block[:, 3:] = np.clip(block[:, 3:] + self.sq_add.pop(0) * self._SQ_U, -1, 1)
        return block

    def _al_view(self, view):
        """Hand centroid + dilated hand mask, and colour blobs (name, cy, cx, mask), of one 128x128 view."""
        from scipy import ndimage
        h, s, val = self._hsv(view)
        hand = (s < .18) & (val > .55)
        ys, xs = np.nonzero(hand)
        if len(ys) < 30:
            return None, None, []
        blobs = []
        for name, lo, hi in self._HUES:
            lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (val > .35))
            for k in range(1, n + 1):
                bm = lab == k
                if bm.sum() >= 8:
                    by, bx = np.nonzero(bm)
                    blobs.append((name, by.mean(), bx.mean(), bm))
        return np.array([ys.mean(), xs.mean()]), ndimage.binary_dilation(hand, iterations=2), blobs

    def _al_touching(self, frame):
        """Per colour: hand-minus-blob vector (4,) for a blob of that colour touching the hand in both views."""
        out = {}
        views = [self._al_view(frame[:, :128]), self._al_view(frame[:, 128:])]
        if any(v[0] is None for v in views):
            return out
        for name, _, _ in self._HUES:
            vec = []
            for hc, near, blobs in views:
                cand = [b for b in blobs if b[0] == name and (near & b[3]).any()]
                if not cand:
                    break
                b = min(cand, key=lambda b: np.hypot(hc[0] - b[1], hc[1] - b[2]))
                vec += [hc[0] - b[1], hc[1] - b[2], b[1], b[2]]
            if len(vec) == 8:
                out[name] = np.array(vec)
        return out

    def _al_init(self):
        """Reference vectors: first subgoal frame where a box of each colour touches the hand and left its start."""
        self.al_ideal = {}
        starts = [[(b[0], b[1], b[2]) for b in self._al_view(self.vinit_frame[:, :128])[2]],
                  [(b[0], b[1], b[2]) for b in self._al_view(self.vinit_frame[:, 128:])[2]]]
        for f in self.vgoals:
            for name, v in self._al_touching(np.asarray(f)).items():
                if name in self.al_ideal:
                    continue
                moved = all(min((np.hypot(v[4 * i + 2] - s[1], v[4 * i + 3] - s[2]) for s in starts[i] if s[0] == name),
                                default=99.) > 6 for i in (0, 1))
                if moved:
                    self.al_ideal[name] = v[[0, 1, 4, 5]]

    def _al_term(self, blocks, cost):
        if self.al_ideal is None:
            self._al_init()
        live = self._al_touching(self.vframe)
        mis = [float(np.linalg.norm(v[[0, 1, 4, 5]] - self.al_ideal[n])) for n, v in live.items() if n in self.al_ideal]
        if not mis or min(mis) <= self.al_T:
            return torch.zeros_like(cost)
        std = torch.as_tensor(self.a_std, dtype=blocks.dtype, device=blocks.device)
        mean = torch.as_tensor(self.a_mean, dtype=blocks.dtype, device=blocks.device)
        u = torch.as_tensor(self._SQ_U, dtype=blocks.dtype, device=blocks.device)
        raw = (blocks[:, 0] * std + mean).clamp(-1, 1).view(len(blocks), STRIDE, RAW_ACTION_DIM)
        c = (raw[..., 3:] @ u).mean(-1).clamp_min(0)                  # closing amount in the first block
        if float(c.std()) < 0.02:
            self._log(al="flat", mis=round(min(mis), 1))
            return torch.zeros_like(cost)
        self._log(al="gate", mis=round(min(mis), 1))
        return self.align * (c - c.mean()) / c.std().clamp_min(1e-6) * cost.std()

    def _sv_hand(self, frame):
        """Hand centroids (4,) in both views, or None."""
        a, b = self._al_view(frame[:, :128])[0], self._al_view(frame[:, 128:])[0]
        return None if a is None or b is None else np.concatenate([a, b])

    def _sv_record(self, frame):
        """Pair the last executed block's summed wrist command with the hand's pixel motion since the previous call."""
        h = self._sv_hand(frame)
        if h is not None and self.sv_prev is not None and self.executed:
            w = (self.executed[-1].cpu().numpy() * self.a_std + self.a_mean).reshape(STRIDE, RAW_ACTION_DIM)[:, :3].sum(0)
            d = h - self.sv_prev
            if np.abs(w).sum() > 0.05 and np.abs(d).max() < 15:
                self.sv_pairs = (self.sv_pairs + [(w, d)])[-80:]
        self.sv_prev = h

    def _sv_map(self):
        if len(self.sv_pairs) < 20:
            return None
        W = np.stack([p[0] for p in self.sv_pairs]); D = np.stack([p[1] for p in self.sv_pairs])
        return np.linalg.solve(W.T @ W + 0.5 * np.eye(3), W.T @ D).T     # (4, 3): pixels per summed command

    def _al_correct(self, block):
        if float((block[:, 3:] @ self._SQ_U).mean()) > 0.1:              # the policy is closing: leave it alone
            return block
        if self.al_ideal is None:
            self._al_init()
        M = self._sv_map()
        live = self._al_touching(self.vframe)
        errs = [(float(np.linalg.norm(v[[0, 1, 4, 5]] - self.al_ideal[n])), v[[0, 1, 4, 5]] - self.al_ideal[n])
                for n, v in live.items() if n in self.al_ideal]
        if M is None or not errs:
            return block
        mis, e = min(errs, key=lambda t: t[0])
        dw = np.linalg.lstsq(M, -e, rcond=None)[0]                          # 3D summed command that cancels e
        hcm = float(np.linalg.norm(dw[:2])) * 1.5                           # horizontal part in cm (1.5 cm per unit)
        if hcm < 1.0 or mis <= self.al_T:                                    # aligned enough; height is left to the policy
            return block
        step = np.clip(dw[:2] / STRIDE, -self.al_act, self.al_act)
        block = block.copy()
        block[:, :2] = np.clip(block[:, :2] + step, -1, 1)
        self._log(ac=round(hcm, 1), mis=round(mis, 1))
        return block

    def _sv_term(self, blocks, cost):
        if self.al_ideal is None:
            self._al_init()
        M = self._sv_map()
        live = self._al_touching(self.vframe)
        errs = [(float(np.linalg.norm(v[[0, 1, 4, 5]] - self.al_ideal[n])), v[[0, 1, 4, 5]] - self.al_ideal[n])
                for n, v in live.items() if n in self.al_ideal]
        if M is None or not errs:
            return torch.zeros_like(cost)
        mis, e = min(errs, key=lambda t: t[0])
        if mis <= self.al_T:
            return torch.zeros_like(cost)
        std = torch.as_tensor(self.a_std, dtype=blocks.dtype, device=blocks.device)
        mean = torch.as_tensor(self.a_mean, dtype=blocks.dtype, device=blocks.device)
        B = min(self.sv_B, blocks.shape[1])
        raw = (blocks[:, :B] * std + mean).clamp(-1, 1).view(len(blocks), B, STRIDE, RAW_ACTION_DIM)
        W = raw[..., :3].sum((1, 2)).float().cpu().numpy()               # (N, 3) summed wrist command
        r = np.linalg.norm(e[None] + W @ M.T, axis=1)                     # hand moves by M w; vector = hand - box
        r = torch.as_tensor((r - r.mean()) / max(r.std(), 1e-6), dtype=cost.dtype, device=cost.device)
        self._log(sv=round(mis, 1))
        return self.servo_al * r * cost.std()

    def _wsp_term(self, blocks, cost):
        k = min(self.wsp_k, blocks.shape[1])
        std = torch.as_tensor(self.a_std, dtype=blocks.dtype, device=blocks.device)
        mean = torch.as_tensor(self.a_mean, dtype=blocks.dtype, device=blocks.device)
        raw = (blocks[:, :k] * std + mean).clamp(-1, 1).view(len(blocks), k, STRIDE, RAW_ACTION_DIM)
        sp = raw[..., :3].norm(dim=-1).mean((1, 2))                     # mean wrist command magnitude
        sp = (sp - sp.mean()) / sp.std().clamp_min(1e-6)
        return self.wspeed * sp * cost.std()

    def _ws_term(self, blocks, cost):
        k = min(self.ws_k, blocks.shape[1])
        dev = blocks.device
        std = torch.as_tensor(self.a_std, dtype=blocks.dtype, device=dev)
        mean = torch.as_tensor(self.a_mean, dtype=blocks.dtype, device=dev)
        raw = (blocks[:, :k] * std + mean).clamp(-1, 1).view(len(blocks), k, STRIDE, RAW_ACTION_DIM)
        w = raw[..., :3].mean(2)                                         # (N, k, 3) wrist command per block
        if self.executed:
            last = (self.executed[-1].to(blocks.dtype) * std + mean).clamp(-1, 1).view(STRIDE, RAW_ACTION_DIM)
            w = torch.cat([last[:, :3].mean(0).expand(len(blocks), 1, 3), w], 1)
        tv = (w[:, 1:] - w[:, :-1]).norm(dim=-1).sum(1)
        tv = (tv - tv.mean()) / tv.std().clamp_min(1e-6)
        return self.wsmooth * tv * cost.std()

    def _fs_term(self, blocks, cost):
        k = min(self.fs_k, blocks.shape[1])
        dev = blocks.device
        std = torch.as_tensor(self.a_std, dtype=blocks.dtype, device=dev)
        mean = torch.as_tensor(self.a_mean, dtype=blocks.dtype, device=dev)
        u = torch.as_tensor(self._SQ_U, dtype=blocks.dtype, device=dev)
        raw = (blocks[:, :k] * std + mean).clamp(-1, 1).view(len(blocks), k, STRIDE, RAW_ACTION_DIM)
        s = (raw[..., 3:] @ u).mean(-1)                                   # (N, k) closing command per block
        if self.executed:
            last = (self.executed[-1].to(blocks.dtype) * std + mean).clamp(-1, 1).view(STRIDE, RAW_ACTION_DIM)
            s = torch.cat([(last[:, 3:] @ u).mean().expand(len(blocks), 1), s], 1)
        tv = (s[:, 1:] - s[:, :-1]).abs().sum(1)
        tv = (tv - tv.mean()) / tv.std().clamp_min(1e-6)
        return self.fsmooth * tv * cost.std()

    def _lx_touch(self, frame):
        """A colour blob touches the (dilated) hand mask in either view."""
        for v in (frame[:, :128], frame[:, 128:]):
            hc, near, blobs = self._al_view(v)
            if hc is not None and any((near & b[3]).any() for b in blobs):
                return True
        return False

    def _blob_shapes(self, view):
        """Colour blobs (name, cy, cx, principal-axis angle deg) of one 128x128 view."""
        from scipy import ndimage
        h, s, val = self._hsv(view)
        out = []
        for name, lo, hi in self._HUES:
            lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (val > .35))
            for k in range(1, n + 1):
                ys, xs = np.nonzero(lab == k)
                if len(ys) >= 12:
                    c = np.cov(np.stack([xs, ys]).astype(float))
                    ev, evec = np.linalg.eigh(c)
                    out.append((name, ys.mean(), xs.mean(), float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180)))
        return out

    def _al2_block(self, block, frame):
        live = self._al_touching(frame)
        if not live:
            self.al2_cool = False                        # the hand left the boxes: a new approach may correct again
            return block
        if self.al2_cool or float((block[:, 3:] @ self._SQ_U).mean()) > 0.1 or float(np.clip(block[:, 2], -1, 1).mean()) >= 0:
            return block
        if self.al_ideal is None:
            self._al_init()
        col = min(live, key=lambda c: np.hypot(*live[c][[0, 1]]) + np.hypot(*live[c][[4, 5]]))
        if col not in self.al_ideal:
            return block
        M = self._sv_map()
        if M is None:
            return block
        e = live[col][[0, 1, 4, 5]] - self.al_ideal[col]
        est = np.linalg.lstsq(M, -e, rcond=None)[0][:2] * 1.5           # cm, command axes = world axes
        m = float(np.linalg.norm(est))
        if m <= self.al2_T:
            return block
        c = est / m * min(self.al2 * m, self.al2_cap)                     # cm to add over this block
        block = block.copy()
        block[:, :2] = np.clip(block[:, :2] + c / 1.5 / STRIDE, -1, 1)
        self.al2_cool = True
        self._log(al2=round(m, 1), c=[round(float(x), 2) for x in c])
        return block

    def _er_update(self, block, frame):
        fc = float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())
        onset = fc > 1.0 and self.er_last_fc <= 1.0
        self.er_last_fc = fc
        if self.er_init is None:
            self.er_init = [self._blob_shapes(self.vinit_frame[:, :128]), self._blob_shapes(self.vinit_frame[:, 128:])]
        if self.er_target is not None:
            if self.ph_hold:
                self.er_target = None                     # a visible hold: the grasp worked
            elif self.calls - self.er_target["k"] >= self.er_wait:
                t, self.er_target = self.er_target, None
                worst = 0.0
                for i, v in enumerate((frame[:, :128], frame[:, 128:])):
                    if t["init"][i] is None:
                        continue
                    hc, near, blobs = self._al_view(v)
                    cur = [x for x in blobs if x[0] == t["col"] and x[3].sum() >= 12]
                    if not cur:
                        continue
                    x = min(cur, key=lambda x: np.hypot(x[1] - t["init"][i][1], x[2] - t["init"][i][2]))
                    if np.hypot(x[1] - t["init"][i][1], x[2] - t["init"][i][2]) > 15:
                        continue
                    if near is not None and (near & x[3]).any():
                        continue                          # still touching the hand: maybe held, can't judge
                    ys, xs = np.nonzero(x[3])
                    ev, evec = np.linalg.eigh(np.cov(np.stack([xs, ys]).astype(float)))
                    ang = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180)
                    worst = max(worst, abs((ang - t["init"][i][3] + 90) % 180 - 90))
                self._log(er=round(worst, 1))
                if worst > self.er_ang and not self.ph_hold:
                    self.esc["force"] = "rot-fail"
            return
        if not onset or self.ph_hold:
            return
        live = self._al_touching(frame)
        if not live:
            return
        col = min(live, key=lambda c: np.hypot(*live[c][[0, 1]]) + np.hypot(*live[c][[4, 5]]))
        init = []
        for i in range(2):
            by, bx = live[col][4 * i + 2], live[col][4 * i + 3]
            cand = [b for b in self.er_init[i] if b[0] == col and np.hypot(b[1] - by, b[2] - bx) <= 15]
            init.append(min(cand, key=lambda b: np.hypot(b[1] - by, b[2] - bx)) if cand else None)
        if any(x is not None for x in init):
            self.er_target = dict(k=self.calls, col=col, init=init)

    @staticmethod
    def _pl2_top(tm):
        ys, xs = np.nonzero(tm)
        if len(ys) < 6:
            return None
        sel = ys <= ys.min() + 3
        return np.array([ys[sel].mean(), xs[sel].mean()])

    def _pl2_refs(self):
        """Expert reference vectors per stack height from the subgoal frames."""
        stage, hold = self._ref_phases()
        refs, mem = {}, [None, None]
        tops = []
        for f in self.vgoals:
            f = np.asarray(f)
            masks = []
            h, clear = self._tower_height(f, masks)
            if clear and len(masks) == 2:
                for i in range(2):
                    c = self._pl2_top(masks[i][0])
                    if c is not None:
                        mem[i] = c
            tops.append(([None if m is None else m.copy() for m in mem], self._sv_hand(f)))
        if stage is not None:
            for j in range(len(stage) - 1):
                if stage[j + 1] > stage[j] and stage[j] >= 1:
                    mm, hc = tops[j]
                    if hc is not None and mm[0] is not None and mm[1] is not None:
                        refs[stage[j]] = np.concatenate([hc[:2] - mm[0], hc[2:] - mm[1]])
        return refs

    def _pl2_block(self, block, frame):
        masks = []
        h, clear = self._tower_height(frame, masks)
        if clear and len(masks) == 2:
            for i in range(2):
                c = self._pl2_top(masks[i][0])
                if c is not None:
                    self.pl2_mem[i] = c
        if not self.ph_hold:
            self.pl2_done = False
            return block
        if self.pl2_done or self.pl2_mem[0] is None or self.pl2_mem[1] is None or self.ph_count < 1:
            return block
        hc = self._sv_hand(frame)
        if hc is None:
            return block
        for i, z in enumerate(self.vzones):                 # the hand must be over the tower column in both views
            if z is None or not (z[1] - 3 <= hc[2 * i + 1] <= z[2] + 3):
                return block
        if self.pl2_when == "over" and not getattr(self, 'v_over', False):
            return block                                    # wait until the held box is lowered onto the tower
        if self.pl2_ref is None:
            self.pl2_ref = self._pl2_refs()
        ref = self.pl2_ref.get(self.ph_count)
        M = self._sv_map()
        if ref is None or M is None:
            return block
        v = np.concatenate([hc[:2] - self.pl2_mem[0], hc[2:] - self.pl2_mem[1]])
        est = np.linalg.lstsq(M, -(v - ref), rcond=None)[0][:2] * 1.5
        m = float(np.linalg.norm(est))
        self.pl2_done = True
        if m <= self.pl2_T:
            self._log(pl2=round(m, 1), c=None)
            return block
        c = est / m * min(self.pl2 * m, self.pl2_cap)
        block = block.copy()
        block[:, :2] = np.clip(block[:, :2] + c / 1.5 / STRIDE, -1, 1)
        self._log(pl2=round(m, 1), c=[round(float(x), 2) for x in c])
        return block

    def _wander_update(self, frame):
        if self.ph_hold or self.vzones is None:
            self.wander_run = 0
            return
        near_box = False
        for i, (v, z) in enumerate(zip((frame[:, :128], frame[:, 128:]), self.vzones)):
            hc, _, blobs = self._al_view(v)
            if hc is None:
                continue
            for name, cy, cx, m in blobs:
                if z is not None and z[1] - 3 <= cx <= z[2] + 3 and cy <= z[0] + 2:
                    continue                              # the tower column: not a free box
                if np.hypot(cy - hc[0], cx - hc[1]) < self.wander_px:
                    near_box = True
        self.wander_run = 0 if near_box else self.wander_run + 1
        if self.wander_run >= self.wander_n:
            self.wander_run = 0
            self.esc["force"] = "wander"
            self._log(wander=self.wander_n)

    def _fs_blobs(self, view):
        """Colour blobs (name, cy, cx, height/width) of one 128x128 view."""
        from scipy import ndimage
        h, s, val = self._hsv(view)
        out = []
        for name, lo, hi in self._HUES:
            lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (val > .35))
            for k in range(1, n + 1):
                ys, xs = np.nonzero(lab == k)
                if len(ys) >= 8:
                    out.append((name, ys.mean(), xs.mean(), (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)))
        return out

    def _fs_block(self, block, frame):
        fc = float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())
        onset = fc > 1.0 and self.fs_last_fc <= 1.0
        if not onset or self.ph_count > 0 or self.ph_hold or self.fs_used >= self.fs_max:
            return block
        if self.fs_init is None:
            self.fs_init = [self._fs_blobs(self.vinit_frame[:, :128]), self._fs_blobs(self.vinit_frame[:, 128:])]
        hws = []
        for i, v in enumerate((frame[:, :128], frame[:, 128:])):
            hc, near, blobs = self._al_view(v)
            if hc is None:
                continue
            touch = [b for b in blobs if (near & b[3]).any()]
            if not touch:
                continue
            b = min(touch, key=lambda b: np.hypot(hc[0] - b[1], hc[1] - b[2]))
            init = [x for x in self.fs_init[i] if x[0] == b[0] and np.hypot(x[1] - b[1], x[2] - b[2]) <= 10]
            if init:
                hws.append(min(init, key=lambda x: np.hypot(x[1] - b[1], x[2] - b[2]))[3])
        if not hws or float(np.mean(hws)) <= self.fs_hw:
            return block
        self.fs_used += 1
        self.escape_max += 1                             # keep the stall-escape budget
        self.esc["force"] = "tall-first"
        self.queue, self.coh_prev = [], None
        self._log(fs=self.fs_used, hw=round(float(np.mean(hws)), 2))
        out = np.zeros_like(block)
        out[:, 2] = 0.5
        return out

    def _abort_block(self, block, frame):
        if self.ph_hold or self.ph_count != self.ab_count:
            self.ab_used, self.ab_count = 0, self.ph_count
            return block
        fc = float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())
        if fc <= 1.0 or self.ab_last_fc > 1.0 or self.ab_used >= self.ab_max:
            return block
        if self.al_ideal is None:
            self._al_init()
        live = self._al_touching(frame)
        mis = [float(np.linalg.norm(v[[0, 1, 4, 5]] - self.al_ideal[n])) for n, v in live.items() if n in self.al_ideal]
        if not mis or min(mis) <= self.abort_mis:
            return block
        self.ab_used += 1
        self.queue, self.coh_prev = [], None            # the plan was interrupted: replan from scratch
        self._log(ab=self.ab_used, mis=round(min(mis), 1))
        out = np.zeros_like(block)
        out[:, 2] = self.ab_lift
        return out

    def _lift_block(self, block, frame):
        if self.rel_xy != 1.0:
            fo = float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())
            new = fo < -self.rx_open and self._lx_touch(frame)
            if new or self.rx_left > 0:
                if self.tracing:
                    self.trace.append(dict(k=self.calls, rx=1 if new else 0, fc=round(fo, 2),
                                           xy=round(float(np.abs(block[:, :2]).sum()), 3)))
                self.rx_left = self.rx_n if new else self.rx_left - 1
                block = block.copy()
                block[:, :2] *= self.rel_xy
        if self.grip_xy != 1.0:
            fc = float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())
            new = fc > self.gx_close and self._lx_touch(frame)
            if new or self.gx_left > 0:
                if self.tracing:
                    self.trace.append(dict(k=self.calls, gx=1 if new else 0, fc=round(fc, 2),
                                           xy=round(float(np.abs(block[:, :2]).sum()), 3)))
                self.gx_left = self.gx_n if new else self.gx_left - 1
                block = block.copy()
                block[:, :2] *= self.grip_xy
        if self.lift_xy == 1.0:
            return block
        az = float(np.clip(block[:, 2], -1, 1).mean())
        if az <= self.lx_z:
            self.lx_streak, self.lx_on = 0, False
            return block
        if self.lx_streak == 0:
            self.lx_on = sum(self.lx_fc[-8:]) > self.lx_close and self._lx_touch(frame)
            if self.lx_on:
                self.gx_left = 0                      # the lift rule takes over from the grip rule
        self.lx_streak += 1
        if self.lx_on and self.lx_streak <= self.lx_n:
            if self.tracing:
                self.trace.append(dict(k=self.calls, lx=self.lx_streak,
                                       xy=round(float(np.abs(block[:, :2]).sum()), 3)))
            block = block.copy()
            block[:, :2] *= self.lift_xy
        return block

    def _coh_term(self, blocks, cost):
        """Backward coherence (idea 31, BID-style): mismatch between each candidate's first coh_k blocks and
        the blocks the previously chosen plan had lined up next; z-scored across candidates, scaled by the
        cost spread like the inverse-dynamics term."""
        prev = self.coh_prev
        k = min(self.coh_k, prev.shape[0] - self.execute, blocks.shape[1])
        diff = blocks[:, :k] - prev[self.execute:self.execute + k]
        if self.coh_dims != "all":
            diff = diff.view(len(blocks), k, STRIDE, RAW_ACTION_DIM)
            diff = diff[..., :3] if self.coh_dims == "wrist" else diff[..., 3:]
            d = diff.square().mean((-1, -2, -3))
        else:
            d = diff.square().mean((-1, -2))
        d = (d - d.mean()) / d.std().clamp_min(1e-6)
        return self.coherence * d * cost.std()

    def _medoid(self, pick, pred, best):
        lo, med = pick.min(), pick.median()
        S = torch.nonzero(pick <= lo + self.select_eps * (med - lo))[:, 0]
        if len(S) < 3:
            return best
        e = pred[0, S, -1]
        return int(S[(e[:, None] - e[None]).square().sum(-1).sum(1).argmin()])

    def _rollout(self, emb, act_emb, steps, W):
        """encoder.rollout with a W-frame predictor window."""
        hist = emb
        for _ in range(steps):
            window = hist[:, -W:]
            first = hist.size(1) - window.size(1)
            pred = self.encoder.predict(window, act_emb[:, first:first + window.size(1)])[:, -1:]
            hist = torch.cat([hist, pred], 1)
        return hist[:, emb.size(1):]

    def _imagine(self, blocks):
        """Roll candidates forward from the last C<=3 real latents -> (R, n, generate, 192)."""
        n = len(blocks)
        frames = self.frames[-self.wm_context:] if self.wm_context else self.frames
        # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
        # and the current frame with the n candidate chunks of length `generate`.
        past = self.executed[len(self.executed) - len(frames) + 1:] if len(frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        ctx = torch.stack(frames)[None].expand(n, -1, -1)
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
                if self.wm_context:
                    pred = self._rollout(ctx, self.encoder.action_encoder(acts), self.generate, self.wm_context)
                else:
                    pred = self.encoder.rollout(ctx, self.encoder.action_encoder(acts), self.generate)
        return pred.float().view(r, n, self.generate, -1)

    def _cost(self, pred, z):
        if self.path_cost:
            per = (pred - self._path_targets(z)).square().sum(-1) @ self.path_weights
        elif self.reach_cost:
            m = self.index
            per = self._dist(pred, self._target()).min(-1).values / self.gap[m]
            if m + 1 < len(self.goals):
                per = per + self.reach_cost * self._dist(pred[:, :, -1], self.goals[m + 1]) / self.gap[m + 1]
        else:   # baseline: distance of the final imagined latent to the active subgoal
            h = self.horizon or pred.shape[2]
            if self.term_win > 1:
                per = torch.stack([self._dist(pred[:, :, h - 1 - j], self._target()) for j in range(self.term_win)]).mean(0)
            else:
                per = self._dist(pred[:, :, h - 1], self._target())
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
        if self.regrasp or self.escape_fast:
            self._regrasp_update(frame)
        prev = self.index
        self.goal_index(z)
        if self.coh_reset_switch and self.index != prev:
            self.coh_prev = None
        if self.escape and not (self.phase_sync and self.phase_source == "vision"):
            self._vision_phase()
        forced = self._escape_step(frame) if self.escape else None
        if self.wander_n and self.escape:
            if forced is None:
                self._wander_update(frame)
            else:
                self.wander_run = 0                       # escape blocks (home pose) are not wandering
        if (self.servo_al or self.al_act or self.al2 or self.pl2) and self.vzones is not None:
            self._sv_record(frame)
        if self.squeeze and self.vzones is not None:
            self._squeeze_update()
        if self.anchor and (self.index != prev or self.z_entry is None):
            self.z_entry = z
        if self.index > self.g_best:
            self.g_best, self.g_last = self.index, self.calls
        if forced is not None:
            self.queue = []                             # a scripted block; replan from scratch afterwards
            self.coh_prev = None                        # the last plan no longer continues from here
            block = forced
        else:
            if not self.queue:
                # 2. Sample N candidate chunks (N, generate, 125), plus the incumbent plan if enabled.
                pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
                ctx = torch.stack(pctx)[None]
                n = self.candidates
                if self.start_cands and self.calls < self.sc_calls:
                    n = self.start_cands
                stalled = self.calls - self.g_last
                boosting = False
                if self.boost and (self.boost_left > 0 or stalled >= self.boost_k):
                    if self.boost_left == 0:
                        self.boost_left = self.boost_len
                        self._log(boost=self.boost)
                    self.boost_left -= 1
                    if self.boost_left == 0:
                        self.g_last = self.calls
                    boosting = True
                blocks, noise = self._propose(ctx, n, boosting)
                n = len(blocks)
                if self.warm_start and self.plan is not None:
                    blocks = torch.cat([blocks, self._incumbent(ctx)])
                ret = None
                if self.regrasp_return and self.hold_index is not None and self.ret_from is not None:
                    ret = self._return_plan()
                    if ret is None:                       # back at the box: hand control back to the policy
                        self.hold_index, self.ret_from = None, None
                    else:
                        blocks = torch.cat([blocks, ret[None]])
                if self.servo:
                    blocks = torch.cat([blocks, self._servo_blocks(z)])
                best = 0
                if len(blocks) > 1:
                    # 3. Imagine every candidate with the world model and score it.
                    self.last_pred = self._imagine(blocks)
                    cost = self._cost(self.last_pred, z)
                    if self.guard_skip and stalled >= self.guard_k and self.index < len(self.goals) - 1:
                        if self._guard_check(self.last_pred):
                            cost = self._cost(self.last_pred, z)
                    if self.noise_iters > 1 and noise is not None:
                        blocks, cost = self._refine(ctx, blocks, cost, noise, n, z)
                    self.last_distance = cost
                    pick = cost.clone()
                    if self.warm_start and self.plan is not None and len(blocks) > n:
                        pick[n] = pick[n] * (1 - self.guard)  # keep the incumbent unless clearly beaten
                    if self.inv_penalty:
                        pick = pick + self._inv_term(blocks, self.last_pred, z, cost)
                    if self.coherence and self.coh_prev is not None:
                        pick = pick + self._coh_term(blocks, cost)
                    if self.wm_dis and len(self.frames) > self.wd_ctx:
                        keep = self.wm_context
                        self.wm_context = self.wd_ctx
                        try:
                            alt = self._imagine(blocks)
                        finally:
                            self.wm_context = keep
                        dd = (alt - self.last_pred).square().sum(-1).mean((0, 2))
                        dd = (dd - dd.mean()) / dd.std().clamp_min(1e-6)
                        pick = pick + self.wm_dis * dd * cost.std()
                    if self.ljerk:
                        P = torch.cat([z.view(1, 1, -1).expand(self.last_pred.shape[1], 1, -1).to(self.last_pred.dtype),
                                       self.last_pred.mean(0)], 1)                     # (n, 1 + generate, D)
                        j = (P[:, 2:] - 2 * P[:, 1:-1] + P[:, :-2]).square().sum(-1).mean(-1)
                        j = (j - j.mean()) / j.std().clamp_min(1e-6)
                        pick = pick + self.ljerk * j * cost.std()
                    if self.fsmooth:
                        pick = pick + self._fs_term(blocks, cost)
                    if self.wsmooth:
                        pick = pick + self._ws_term(blocks, cost)
                    if self.wspeed:
                        pick = pick + self._wsp_term(blocks, cost)
                    if self.align and self.vzones is not None and not self.ph_hold:
                        pick = pick + self._al_term(blocks, cost)
                    if self.servo_al and self.vzones is not None and not self.ph_hold:
                        pick = pick + self._sv_term(blocks, cost)
                    best = int(pick.argmin())
                    if self.select == "medoid":
                        best = self._medoid(pick, self.last_pred, best)
                    if ret is not None and self.tracing:
                        self.trace.append(dict(k=self.calls, m=self.index, ret_cost=float(cost[-1]),
                                               best_cost=float(cost[:n].min()), chose_ret=best == len(blocks) - 1))
                    if self.futures:
                        top = cost.argsort()[:self.futures_k]
                        gen = self.fgen
                        noise_f = torch.randn(self.futures, self.generate - 1, blocks.shape[-1],
                                              device=self.device, generator=gen)
                        fc = self._futures_cost(blocks, self.last_pred, top, noise_f)
                        score = fc.mean(1)
                        if self.futures_own:
                            score = (fc.sum(1) + cost[top]) / (self.futures + 1)
                        best = int(top[score.argmin()])
                    if self.pick_hook is not None:      # DEV-only simulator oracle
                        best = int(self.pick_hook(blocks, cost, best))
                # 4. Execute the first `execute` blocks of the chosen chunk.
                self.plan = blocks[best]
                self.coh_prev = blocks[best]
                raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
                self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
            block = self.queue.pop(0)
        if self.lift_xy != 1.0 or self.grip_xy != 1.0 or self.rel_xy != 1.0:
            if forced is None:
                block = self._lift_block(block, frame)
            else:
                self.lx_streak, self.lx_on, self.gx_left, self.rx_left = 0, False, 0, 0
        if self.abort_mis and forced is None:
            block = self._abort_block(block, frame)
        if self.first_short and forced is None and self.escape:
            block = self._fs_block(block, frame)
        if self.al2 and forced is None and self.vzones is not None and not self.ph_hold:
            block = self._al2_block(block, frame)
        if self.pl2 and forced is None and self.vzones is not None:
            block = self._pl2_block(block, frame)
        if self.esc_rot and self.escape:
            if forced is None:
                self._er_update(block, frame)
            else:
                self.er_target, self.er_last_fc = None, 0.0
        if self.al_act and self.vzones is not None and not self.ph_hold and forced is None:
            block = self._al_correct(block)
        if self.squeeze:
            block = self._squeeze_block(block)
            if self.sq_gate:
                c = self.sq_cum[-1] + float((block[:, 3:] @ self._SQ_U).sum()) * self._FINGER_SCALE
                self.sq_cum = (self.sq_cum + [c])[-(self.sq_win + 1):]
        if self.lift_xy != 1.0 or self.grip_xy != 1.0 or self.rel_xy != 1.0:
            self.lx_fc = (self.lx_fc + [float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())])[-8:]
        if self.abort_mis:
            self.ab_last_fc = float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())
        if self.first_short:
            self.fs_last_fc = float((np.clip(block[:, 3:], -1, 1) @ self._SQ_U).sum())
        self.calls += 1
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block
