# notesForRunning — running the planning notebook locally

**Final write-up (2026-11-28): `finalResults.md` at the repo root** — the project history, the final planner (`final_H`), results, and why we stopped. This file remains the detailed running log.

**Official benchmark (2026-11-30):** `final_H` scores **3.09 mean boxes** on the 300 val scenes × sample seeds 0, 2, 3 (3.17 / 3.04 / 3.08; 95% CI 3.01 … 3.18), against 1.41 for the original planner and 1.27 for the policy alone. It ran through the official `evaluate.py` with a new `--agent-source assignment/planning/colab.ipynb` flag. Compute ratio: 0.56 (98.6 vs 176.2 ms per decision). Results, config and method are at the top of `finalResults.md`; files are in `runs/official-val300/` and `runs/official-val300-timing/`.

Verified 2026-11-23 on this machine (2× RTX A5000). No repo code was changed to get it running.

## Training options and machine speed (2026-11-28, late; measurements only, no runs, cell 7 unchanged)

**Both A5000s are power-braked.** `nvidia-smi -q -d PERFORMANCE` shows "HW Power Brake Slowdown: Active" on both cards. The braking counter (440,068 s) equals the uptime (5 d 2 h), so the brake has been on since boot. Under load the SM clock stays at 660 MHz (max 2,100). A large bf16 matmul runs at 11.5 TFLOPS and plain fp32 at 3.3 TFLOPS (A5000 spec: 27.8 TFLOPS fp32). The released policy recipe (39 M parameters, batch 1,024, synthetic data) trains at 2.9 steps/s here, against 39 steps/s in the authors' log (`policy/df-smwm-c1-sigma04/train-log.jsonl` on HF; GPU unknown). This only affects speed; results are unaffected. A planning step is ~80% GPU time, so fixing the brake (PSU, power cabling, BMC/BIOS) speeds up evals as well as training.

**What each training option needs** (time at the current, braked speed; harness: `final_H` ≈ 344 s per episode per worker, 8 workers ≈ 1.4 episodes/min):

| Option | Only cell 7? | Data | Training | Ceiling / first check |
|---|---|---|---|---|
| Learned release check: an image net estimates the held box's offset from the tower top; replaces dead reckoning in the `rg` gate | yes; the weights ship as a small file or are pasted into the cell | 300–500 `final_H` episodes on train scenes (`goals.py --split train`), `--privlog` + frames: 4–6 h | < 1 h | perfect offsets ≤ +0.18 placements/ep (gate replay), and `rg` raised collapses → first run the gate fed the true offset (privileged, ~2 h) |
| Teammate option A: verifier on the imagined candidates | yes (weights) | E0 pilot (all 16 candidates simulated at each state), ~100 worker-hours ≈ ½–1 day | minutes | PDF +0.02 (≤ +0.12) vs the original planner; its oracle over the 16 candidates tied the planner. Our losses need moves the candidates lack |
| Teammate option B: teacher-agreement head | yes (weights) | teacher's clean actions from the 187 GB raw shards, or teacher labels on our states | ~1 h | first run O1 (pick the candidate nearest the true teacher action; privileged, no training); drop it if < +0.15 |
| Retrain / fine-tune the policy (DART clean labels, DAgger with the teacher) | no: replaces `policy.pt`, and Stage 4 must rerun (`model.pt`), so it belongs to the training track; `final_H`'s measured constants would need re-measuring | 187 GB raw shards, or a DAgger collection (~1 day) | from scratch 200 k steps ≈ 19 h on one GPU (single-GPU script); fine-tune 20–50 k steps 2–5 h; Stage 4: re-collect rollouts (½–2 days) + 60 k steps (3.5 h on the authors' GPU, ~2 days here by the same ratio) | the teacher alone scores 3.16 (PDF); `final_H` already 3.13–3.18 |

Testing any of them: a 50-episode screen + 100 fresh ≈ 2 h (controls exist: `r8_F_sm_a`, `r9_H_ctrl_v0`). All of them break the training-free rule; that is the user's call.

**Decision: no training.** The user would train only if it could lift the mean above 3.5 boxes. It can't realistically:
- Inside cell 7, the best learned add-on (the release check) tops out at about +0.18 placements per episode even with perfect offsets (gate replay), i.e. ~3.33. The other heads read the latent, which can't see centimetre offsets.
- Retraining the policy is capped by its teacher. The BC teacher that generated the 20k demos sees the exact simulator state and scores 3.155 on 200 val episodes (all four 0.505; `bc/step-050000.pt.eval-val-t4.json` on HF), the same as `final_H` (3.13–3.18, all four 0.52–0.54).
- The only controller above 3.5 is the scripted expert behind the subgoal images (all four boxes in 293 of 300 val scenes, mean 3.98; `goals.npz` `steps`). It uses exact state. Learning from it means new demos plus retraining the encoder, the policy and the world model: weeks here, a 722 GB image cache that exceeds the free disk, and the training track.

Cell 7 stays `final_H`; the work stops here.

## Round 9 (2026-11-28, evening): the remaining training-free ideas on top of `final_H` (running log, newest last)

**Summary.** **Cell 7 stays `final_H`** (sync check OK). Nothing tried in this round beat it.
- The remaining losses are fixed by the policy itself. Releases are aimed at a fixed point near the zone centre, not at the actual tower; tall boxes slip in transit. Every training-free lever on them is now closed:

| Idea | Result |
|---|---|
| Calibrated hover (`sm_cal`) | harmful, fresh −0.48 ± 0.18 |
| Release gate (`rg`) | null, −0.04 ± 0.04 |
| Drop recovery, tall box first, reorder within a class, settle pause, early-release veto, more time | closed offline |
| Plan only while the hand is empty | closed offline: the policy alone also ignores the tower |

  Rounds 7–8 had already closed the placement correction, the scripted carries and the place fix.
- Diagnostics:
  - Planning still adds +0.84 boxes on top of the scripted moves.
  - On 100 new episodes, `final_H` stacks 3.13 vs 1.46 for the original planner (+1.67 ± 0.15; all four boxes 0.54 vs 0.02).
- What is left needs training: a policy that aims at the tower it sees and holds tall boxes more securely, or a learned release check. The teammate PDF's verifier is one option.

Same rules: only cell 7 changes, training-free, frames and subgoal images only (plus fixed constants of this environment, as `final_H` already uses), keep an arm only if it wins on ≥ 100 fresh paired episodes. Controls: the `final_H` runs `r8_F_sm_a` (val idx 100–149, seed 0), `r8_F_sm_s1` (idx 200–299, seed 1), `r8_F_sm_s0b` (idx 200–299, seed 0); 250 episodes. Offline scripts: `runs/dev/harness/release_diag.py`, `release_onset.py`, `drop_state.py`, `aim_point.py`, `gate_replay.py`, `slot_cal.py`.

**Where `final_H` loses boxes at the tower (597 releases onto an existing tower; 24% fail).**
- The policy's own release decides it. At the moment it starts opening the hand (first block whose finger command along the closing direction is below −0.15), the box's offset from the top box predicts the outcome: 0–1.5 cm → tower grows 0.95; 1.5–2 cm 0.86; 2–3 cm 0.76; **3–5 cm 0.07**; > 5 cm 0.10.
- **The policy aims at a fixed point near the zone centre, not at the actual tower top.** Regressing the released box's position (from the goal centre) on the top box's position gives slopes −0.17 (x) and +0.26 (y); 1 would mean it follows the tower. Towers whose top drifted 3+ cm from the centre grow only 0.50.
- That explains the round-8 place fix: it centred the box 10–15 blocks before the release (2.0 → 1.1–1.8 cm), and the policy then carried it back toward its own aim point.
- 46 of the 143 failures have no opening command at all: slips. They concentrate at the third placement (the first tall box onto two shorts): 18% of those releases are slips or drops from above, growing the tower 3%; many are transit slips 25–40 cm from the tower.

**Closed offline (no runs):**

| Idea | Check | Verdict |
|---|---|---|
| (a) Recover a box dropped next to the tower | 140 drops: 23 land upright, only 1 of them unrotated (< 5° yaw); the fixed-orientation hand can't grasp rotated boxes | closed |
| Tall box first (the empty zone never fails) | It creates short-on-tall placements, which grow the tower only 0.30 (23) vs 0.71–0.87 for the other pairings | closed |
| Reorder within a height class (wider or heavier box lower) | Only short-60 mm on short-50 mm is bad (placement 2: 0.54 vs 0.83–0.92), in ~10% of scenes: ≈ +0.02 boxes. Heavy vs light tall boxes place alike (0.70 vs 0.71) | closed |
| Let tall boxes settle before the release (pause) | Tilt at first contact is the same for releases that land and that fail (10.9° vs 11.5°); the offset differs (1.0 vs 2.4 cm) | closed |
| Veto early releases above the tower (the data has an `early_release` mode) | Only 21 failures in 250 episodes leave the hand > 1 cm above the tower; about half show any opening command, and the closure barely changes (+0.01 rad vs −1.30 for releases that land). The 28 transit failures are pure slips (fingers not opening) | closed (≤ +0.03) |
| Centre the first box on the policy's aim point (it aims the second box at goal + (0.70, 0.02) cm) | Second placements grow 0.38–0.67 when the first box is > 2 cm from that point, but that is 11% of them: ≈ +0.03 placements per episode | parked (an add-on to the gate at most) |
| More time | Failed episodes stall early: a median 1,135 steps pass after their last placement; only 8 of 121 were still mid-attempt at the time limit | nothing to gain |

**New lever: where the hand hovers decides tall-box slips** (stage moves of the 250 control episodes; privileged poses).
- From the hover, the policy descends straight: the hand moves a median 1.2 mm (tall boxes) or 3.5 mm (short) in xy before the grasp, so the hover sets the grasp point.
- The hover's small random error (sd 2–2.5 mm, from the hand triangulation at the move's start) is a natural experiment. Within each start slot, tall-box drops per lift fall with the hover's +x residual: quintiles 0.31, 0.35, 0.20, 0.17, 0.09. It holds in each box size (50 mm: 0.14 vs 0.34 above/below the slot median; 55 mm: 0.09 vs 0.23; 60 mm: 0.24 vs 0.36). Short boxes too (60 mm: 0.07 vs 0.22).
- The init-frame box triangulation has a **fixed bias per (start slot, height class)**, calibrated on the init frames of all 300 val scenes against the scene configs (`slot_cal.py`; sd ≤ 2.6 mm within a class). Near+ slot (x −0.17, y +0.15): short (−0.97, +0.57) cm, tall (−0.72, +0.29). Other slots: −0.2 to −0.4 cm in x. Near+ short boxes grasp 0.94 and drop 0.13 per lift, against 0.96–1.00 and 0.05–0.06 in the other slots.
- Triangulated box height separates short from tall without overlap (≤ 3.69 vs ≥ 4.23 cm), so the cell can pick the class.
- **Arm `sm_cal`:** subtract that bias from the stage move's box target (`cells/r9a_dev.py`). This shifts every hover 2–4 mm in +x (near+ 7–10 mm), toward the side that slips less.

**Release gate (offline replay, `gate_replay.py`).**
- At the policy's opening onset over an existing tower, estimate the box's offset by dead reckoning: held box = start hand centroid + exact wrist commands + a constant; tower top = the same at the previous placement's opening onset + a constant. Both constants were re-calibrated at the onset: box (3.42, −1.14) cm, top (3.62, −0.89) cm.
- The estimate is off by 0.9 cm median (90th percentile 2.2 cm).
- If the offset is above T, re-centre the box (lift, shift, lower; fingers held) and let the policy try again. The replay predicts **+0.08 placements per episode at T = 1.5 cm and +0.07 at 2 cm** (0.3–0.6 fires per episode). A perfect estimate would reach +0.18.
- **Arm `rg`** (`rg_T` 2 cm, `rg_up` 2.5 cm, at most 2 per hold).
- Smoke (scene 101096): remembered tops within 0.1–0.8 cm. One false fire (true 1.5 cm, estimated 2.5 cm). One true fire took a 4.4 cm miss to 2.0 cm, but that box still fell and the tower collapsed. Hence the 2.5 cm lift instead of the 1.5 cm smoke default.

**Runs** (`cells/r9a_dev.py`, sha c99eec31a7f6, = `final_H` + switches `sm_cal`, `sm_extra`, `rg`; action-identical to `final_H` with the switches off over 300 + 150 closed-loop calls):
- `r9_H_ctrl_v0`: a fresh `final_H` control, val idx 0–99, seed 0 (scenes not used in rounds 8–9).
- `r9_H_cal_a`: `sm_cal` screen (idx 100–149, seed 0, vs `r8_F_sm_a`).
- `r9_H_cal_v0`: `sm_cal` fresh set (idx 0–99, seed 0, vs `r9_H_ctrl_v0`), started at once.
- `r9_H_rg_a`: `rg` screen (idx 100–149, seed 0, vs `r8_F_sm_a`).

**Results (paired Δ boxes):**

| Arm | Set | Δ | W/T/L | Mechanism | Verdict |
|---|---|---|---|---|---|
| `sm_cal` (calibrated hover) | screen, 50 | −0.16 ± 0.22 | 14/19/17 | hovers uniform across slots as designed (+2–3 mm x; near+ +10 mm); tall drops per lift 0.22 → 0.10–0.13, but grasp success 0.92 → 0.88 | — |
| `sm_cal` | **fresh** (idx 0–99, s0, vs `r9_H_ctrl_v0`), 50 | **−0.48 ± 0.18** | 7/26/17 | grasp success **0.91 → 0.78** (near+ short 1.00 → 0.78, near+ tall 0.94 → 0.80, near− short 1.00 → 0.82, far+ short 0.97 → 0.86); lifts 3.52 → 3.08 | **harmful, stopped at 50** |
| `rg` (release gate) | screen, 50 | −0.04 ± 0.04 | 1/46/3 | 17 fixes in 14 episodes (0.34/ep); true offset 2.0 → 1.2 cm (median), the shift's own error 1.2 cm; failed tower releases 0.24 → 0.20; but collapses 0.10 → 0.18 per episode; boxes in the 14 fired episodes 42 vs 44 | **no** |

- **Why `sm_cal` failed.** The hover offset `sm_off` was measured from the policy's own grasps relative to the *triangulated* boxes, so each slot's bias was already part of the right target. The policy approaches each slot in its own way: the near+ "deficit" that suggested the fix doesn't recur in the fresh control (near+ short drops 0.04 per lift). The within-slot gradient (±2–3 mm) didn't extrapolate to shifts of 3–10 mm, which cost grasps. **The hover-shift line is closed**, including the per-class variants it suggested (+y for short boxes, +x for tall ones; a joint x/y/z fit put the short-box effect in y, 3.4 SE, and the tall one in x, 2 SE).
- **Why `rg` is null.** Offsets above 3 cm at the release are rare (5–9% of tower releases), and the dead-reckoned estimate (error ~1.2 cm) is as large as the typical 2 cm offsets it fires on. The lift–shift–lower near a tower adds collapses. With the round-7 placement correction, the B-place carries and the place fix, **the release side is closed for training-free work.**
- **Closed offline as well: plan only while the hand is empty.** The hypothesis was that the subgoal images, which show the reference's tower at the zone centre, make the planner pull releases toward the centre. But the policy alone aims at a fixed point too. Releases over the tower, box − goal regressed on top − goal: no planning (`r2_noplan`) slope −0.04 ± 0.29 (x) / 0.08 ± 0.32 (y), n = 23; `final_F` 0.06 / 0.30; `final_H` 0.23 / 0.24.
- **Diagnostic: `final_H` with planning off** (`r9_H_noplan_a`: `n_candidates` = 1, i.e. the policy's own sample; stage moves, escape and stage jump kept; screen set vs `r8_F_sm_a`).
  - **−0.84 ± 0.19** (8/10/32): 3.14 → 2.30 boxes.
  - Grasp success 0.92 → 0.74, drops 0.50 → 0.90 per episode, failed tower releases 0.24 → 0.51 (offsets > 3 cm at the opening 0.09 → 0.25).
  - So the world-model planner still adds most of a box on top of the scripted moves: they place the hand, the planner picks the policy's better grasps, carries and releases. (Analysis only; nothing to adopt.)
- **Fresh check of `final_H` itself** (`r9_H_ctrl_v0`, val idx 0–99, seed 0, 100 episodes; `final_H` had never run on these scenes) against the original git-HEAD planner on the same episodes (`base_plan`, round 1):
  - **3.13 vs 1.46 boxes, +1.67 ± 0.15** (bootstrap 95% CI +1.38 … +1.96; 78/12/10).
  - ≥1/≥2/≥3/4: 0.97/0.91/0.71/**0.54** vs 0.86/0.45/0.13/0.02. The round-8 ladder (3.18 on 250 episodes) holds on new scenes.

## Report of 2026-11-28 (round 8): choose the box, then put the hand above it — cell 7 is now `final_H`

**Bottom line.** **Cell 7 changed today: `final_F` → `final_H` = `final_F` + route B at every stage (`stage_move`).**
- At the opening and after every image-counted placement, a scripted wrist move puts the hand above the next box to stack (the reference's order, short boxes first), then hands back to the planner.
- On **200 fresh paired episodes** (val idx 200–299, seeds 0 and 1, never used to choose the idea): **+1.02 ± 0.10 boxes** (bootstrap 95% CI +0.81 … +1.22; 130/38/32).
- On the 250 paired episodes where all three planners ran (`final_F` 2.15, original baseline 1.32):

| Planner | Boxes (of 4) | ≥1 | ≥2 | ≥3 | All 4 |
|---|---|---|---|---|---|
| Original baseline (git-HEAD cell 7) | 1.32 | 0.84 | 0.39 | 0.08 | 0.01 |
| `final_F` (cell 7 this morning) | 2.15 | 0.94 | 0.71 | 0.36 | 0.13 |
| **`final_H` (cell 7 now)** | **3.18** | **1.00** | **0.93** | **0.73** | **0.52** |

`final_H` vs the original baseline: **+1.86 ± 0.08** (250 paired episodes). It is training-free and uses only the frames, the subgoal images and the fixed camera constants. It adds no policy samples or world-model rollouts.

### What `final_H` adds (`runs/dev/cells/final_H.py`)

1. **Boxes and the hand in 3D from the two fixed cameras.** Colour blobs and the white hand mask in the front and side views are triangulated with the cameras' constants.
   - The field of view is 58° (read from the `VariedBoxEnv` model; `cube_pick/sharpa.py`'s source text says 44°). True box centres project to within 0.8 px.
   - The triangulated hand centroid tracks the hand to ~1 cm.
2. **Which box the reference stacks at each stage, read from the subgoal frames.** A box is its init-frame position (the four boxes start on a 2 × 2 grid of slots). The reference picks a box up at the subgoal after which its start position stays empty, and it picks them in stage order. This gets 208 of 208 boxes right on 52 episodes.
3. **The stage move.** At the opening and after every image-counted placement:
   - choose the first box in the reference's order that is still at its start position;
   - move the wrist by exact dead reckoning (1.5 cm per command unit, fingers held): up 4 cm after a placement, across, then down. The hand centroid ends 22 cm above the box at the measured grasp offset (−3.4, +0.6) cm;
   - hand back to the planner.
   - If the chosen box isn't the reference's box for this stage, the subgoal index moves to that box's pickup frames (the stage jump waits). At the next hold it moves to the carry frames of the stage that matches the image stack count.

**Why it works (mechanism, privileged logs).**
- The policy grasps the box it is put above: on the first attempt 0.90–0.94 of the time, against 0.66–0.76 without the move.
- From that hover it only descends and closes, so its grasps are well aligned. Grasp success on fresh boxes is 0.96–0.97 (`final_F`: 0.70–0.85).
- Attempts on rotated boxes drop from about 1.0 to 0.27 per episode.
- This is the centimetre misalignment that round 7 found to decide grasps and slips, and that no correction or selection term could reach: the error came from the policy's own approach.

**Checks.**
- Closed-loop action identity with the measured dev arm (`cells/r8c_dev.py`): 300 calls including stage moves and an escape. With `stage_move=False`, identity with `final_F`: 150 calls.
- Only cell 7 differs from the backup (`runs/dev/backups/colab.before_r8_finalH.ipynb`).
- The notebook runs end to end (`runs/r8-final-H-stage/`, 119 s). On demo scene 100038 the planner stacks **3** boxes (`final_F`: 1; no planning: 3). Over 8 sample seeds of the demo scene: 3, 3, 2, 4, 4, 4, 3, 2 (mean 3.12; `final_F` 1.88, original 1.00).
- Compute: 109.7 ms per step vs 110.0 ms for `final_F` (median of 55, idle A5000, `harness/time_step.py`). Box identity adds 0.42 s once per episode at reset (~20 subgoal frames), and 5.7 ms on the few calls that plan a move.
- Graceful fallback: if the init frame shows no plausible boxes (pairings must triangulate onto the table) or the hand can't be triangulated, no move is made and the cell behaves as `final_F`. It does depend on the fixed camera geometry of this environment.
- Revert: `cd runs/dev && ../../.venv/bin/python harness/sync_cell7.py cells/final_F.py`.

### Everything tried today (paired Δ boxes; screens = val idx 100–149, seed 0)

| Idea | Result | Verdict |
|---|---|---|
| **Route A**: point the subgoals at the box the hand descends on (offline check passed: stage box 208/208, heading box 90–100%) | +0.06 ± 0.09 (50); grasps on other boxes unchanged (0.64–0.69 → 0.63–0.67) | no |
| **Route B, opening only** | +0.30 ± 0.18 (50); first attempt on the reference box 0.76 → 0.90 | subsumed by the next row |
| **Route B at every stage** | screen **+1.06 ± 0.21** (50); fresh **+1.02 ± 0.10** (200) | **promoted (`final_H`)** |
| **Route C**: let tall boxes settle (check: is tilt visible?) | the held box's blob angle doesn't track its tilt (Spearman ≤ 0, AUC 0.37–0.46) | closed at the check |
| B after a failed grasp | detector replay: 16 of 57 failures caught, 13 false fires (10 after successful grasps; the image hold cue lags ~20 calls) | rejected offline |
| B-full: also after drops and after the escape | +0.02 ± 0.09 vs B at every stage (50) | no |
| B-place v1: scripted carry to above the tower (image tower estimate) | −0.53 ± 0.27 vs B at every stage (17): aiming errors on existing towers | harmful |
| B-place v2: the same aimed by dead reckoning | −0.37 ± 0.20 (30): aim better (0.7 vs 1.2 cm), collapses ×7 | harmful |
| B-place v3: v2 crossing 6 cm higher | −0.12 ± 0.16 (50): collapses gone, but placements flat (2.90 vs 2.88), grasp success 0.92 → 0.85 | no |
| Place fix: keep the policy's carry, centre the box by dead reckoning just before the release | −0.02 ± 0.10 (50): successful releases centred as before, failed releases 18 vs 17 (still 3 cm off, tilted 15°) | no |
| Reference stage clamped by pickups (fixes the cell's tower reading in 6 of 8 bad scenes) | offline only; ~2% of scenes | documented, not adopted |

### What the logs showed (privileged, analysis only; details in the "Round 8 log" below)
- **`final_H` loses boxes mostly at the tower.** 22% of releases onto a tower fail, mostly tall boxes. A failed release is already ~3 cm off-centre 12 blocks before the release; the policy doesn't correct it while lowering, so the box rests on the tower's edge (12° tilt) and falls. Collapses (0.29 per episode) follow these failures.
- **The box sits consistently in the hand** (90th-percentile spread 0.7 cm), and dead reckoning from the first frame predicts its position within 0.9 cm. So the tower aim can be made precise. But neither taking over the carry (B-place v1–v3) nor a late centring (place fix) reduces failed releases. The failures stay tilted, mostly tall boxes, and tilt is invisible at 128 px (route C).
- **The policy keeps still after a hand-over.** At the tower too, the policy barely moves the box after a scripted hand-over (median 0.6 cm). Where the hand is put is where the box goes.

### Next steps
- **Cell 7 = `final_H`.** The remaining losses are failed releases of tall boxes at the tower: ~22% of releases, tilted ~15° at the release. Every training-free fix on the release side failed today (scripted carry, late centring) or earlier (round 7's placement correction). They likely need a policy that can see and handle box tilt, or a better release.
- If more training-free work is wanted (**done in round 9, see above: (a) closed offline, nothing else beat `final_H`**):
  - (a) A recovery for boxes dropped next to the tower: move above the dropped box when it lies upright. The dropped box would be found by its colour blob away from its start and away from the tower. It applies to the ~40% of episodes that end below 4 boxes after a failed release; small expected gain.
  - (b) The reference-stage clamp (gross stage errors in 8 → 3 of 300 scenes); too rare to measure.
- Prepared but not synced: `cells/final_I.py` (`final_H` + place fix), null on its screen.
- `final_H` depends on the fixed camera geometry (constants in the class). If the held-out evaluation used other cameras, the triangulation would fail and the class would fall back to `final_F` behaviour (no moves).

## What to try next before training (2026-11-28): choose which box to attempt

Round 7 closed the alignment and placement-correction routes: the errors a correction could fix are small or rare, and the policy undoes corrections. Re-reading the logs points at a loss no round has tried to fix: **which box the agent attempts.** Nothing here has run in closed loop yet. The numbers are offline checks on the 300 `final_F` control episodes (`r6_E_coh10_s0a`, `_s1`, `_s0b`; privileged labels, analysis only; scripts in `runs/dev/harness/`: `box_value.py`, `rot_escape_after.py`, `fail_rot_timing.py`, `release_gap2.py`, `tilt_carry.py`).

### What the logs show

"Fresh" = rotated less than 5° and still at its start position.

| Box at the attempt | Attempts per episode | Grasp success | Ends in a placement |
|---|---|---|---|
| Short, fresh | 1.78 | 0.85 | 0.70 |
| Tall, fresh | 1.32 | 0.80 | 0.42 |
| Short, rotated | 0.31 | 0.34 | 0.18 |
| Tall, rotated | 0.33 | 0.28 | 0.10 |
| The tower's own top box | 0.14 | 0.19 | — (it was already stacked) |

1. **Bad choices while a better box was free.** Per episode: 0.57 attempts on a rotated box while a fresh one was free; 0.50 on a tall box while a fresh short one was free (the reference stacks short boxes first, and a tall first box costs 0.85 boxes within the same scene, round 7); 0.13 on the tower's top box.
2. **The planner only helps with the reference's box.** On the same 100 episodes (val idx 100–199, seed 0: `r2_noplan` vs `r6_E_coh10_s0a`), planning raises grasp success on the reference's next box from 0.72 to 0.88, but not on other fresh boxes (0.71 without planning, 0.66 with). Over all 300 `final_F` episodes: 0.87 on the reference's next box vs 0.75 on other fresh boxes. The subgoal images pull the hand toward the reference's box. 1.13 attempts per episode go to a fresh box that isn't the reference's next.
3. **Why route 3's escapes didn't pay** (`r7_F_er_a` vs its control; 19 episodes with a forced escape). The next attempt went to a different box 72% of the time (control 63%), but 61% of the next attempts were on tall boxes. Success 0.50 vs 0.47; placements after the trigger 8 vs 8. Leaving a bad box doesn't help unless the agent also chooses the next one.
4. **Why steering through the subgoals is weak.** The policy never sees the subgoal images; it samples from its own last few latents (`LatentPolicyAgent`). Subgoals act only through which of the 16 candidates is picked, and the world model can't tell which box a candidate heads for (AUC ≈ 0.5, round 7). So after an escape, the policy goes to whichever box it prefers.

### Routes

**A. Box-aware subgoal retrieval: let the planner help with whichever fresh box the hand is going for.**
- The reference grasps every box once, at its start position, so its subgoal frames contain an approach and a grasp for each box.
- When the images show the hand heading for a fresh box other than the active stage's reference box, switch the active subgoals to the reference's approach and grasp frames for that box. Once the hold is seen, switch to the carry and place frames of the stage that matches the image stack count.
- No rewinds: only the box the current phase aims at changes. (Round 2: sending the index back hurts, even with an oracle.)
- Ceiling: about +0.08 placements per episode, if the reference-box help (+0.12 to +0.15 grasp success) transferred fully. Proposed in round 2 (estimated +0.07), never built.
- **First check (offline, the 52 episodes saved with frames):** read each stage's box from the subgoal frames (check against `ref_order`), and the box the hand is heading for from the live frames 5 or more blocks before contact (check against the attempt labels).

**B. Choose the box, then move the hand to it.**
- **Choosing:** the next fresh box in the reference order (short first). Never one that looks rotated (blob-angle change), nor the tower's top box.
- **Moving:** a scripted wrist move (up, across, down, with the escape's exact dead reckoning) to the reference's hand position just before its grasp of that box, matched hand to hand in both views. The hand is always visible, so the occlusion that broke route 1's direction estimate doesn't apply. Then hand back to the planner with A's subgoals for that box.
- **Triggers:**
  1. the opening, when the hand heads for a tall box (ceiling +0.12 boxes);
  2. after a failed grasp, when another fresh box is free. The failed box ends up rotated 55% of the time; quick retries on it succeed 64% if it stayed aligned and 19% if it rotated (round 7), against 0.80–0.85 for fresh boxes;
  3. right after the stall escape (only the first escape pays, and 16–21% of first escapes lead to a new box);
  4. as a guard against attempts on the tower's top box.
- **On-policy alternative:** choose among the 16 candidates by where their wrist commands take the hand (the wrist motion is known exactly; 18% of opening candidates head for the reference box, round 7). Softer, but every executed action stays the policy's own.
- Ceiling about +0.3 if every bad choice were redirected; realistically +0.1 to +0.15 if the steering works most of the time. Main risk: after the handover, the policy drifts back to the box it prefers (as with `abort_mis` and `first_short`).
- **First check (~20 min of GPU):** 16 episodes. At the opening, move the hand above the reference's first box and hand over. Does the first attempt land on it (control: 68%, tall first 14%), and does grasp success hold (0.85)? If the policy doesn't take the box it is placed above, B is closed cheaply.

**C. Let tall boxes settle on the tower before releasing (speculative).**
- Tall boxes land 0.67 on a short top and 0.61 on a tall top, against 0.95 for short on short; 23% of tall carries end with the box falling at the tower.
- Failed releases are tilted (median 10–14°, vs 0.2–0.7° for successes). Boxes that land flatten against the tower top before the release. Placement by tilt at release (tall boxes): below 5° 0.91, 5–10° 0.41, 10–20° 0.31, above 20° 0.18.
- Lever: keep the fingers closed (lowering slightly) until the box looks seated, then let the policy open.
- Unknowns: whether a 10° tilt is visible at 128 px, and whether offsets of 3 cm or more (0.14 placed) are the real cause, which route 2 couldn't fix. **First check:** a blob-angle tilt measurement on the saved frames.

### Ruled out by the same checks

- **Opening the hand before leaving a failed grasp,** to stop the rotation cascade: 92% of boxes that end up rotated are already rotated when the failure is labelled, so the damage happens while the fingers close. The hand still touches the box after the label in only 15% of failures.
- **Gripping tall boxes lower:** no trend to use. The lowest quarter of grasp heights places worst (0.40), the second quarter best (0.70).

### Order

1. A's offline check and B's 16-episode test (about an hour in all).
2. A as a paired arm.
3. B at the opening, which fires in only ~15% of episodes (the rest are exact ties); then B after failed grasps and after the escape.
4. C only if the tilt check works.
5. As before, keep an arm only if it wins on ≥ 100 fresh paired episodes.

### Round 8 log (2026-11-28): routes A, B, C (running notes, newest last)

Same rules as before: only cell 7 changes, training-free, frames and subgoal images only, and keep an arm only if it wins on ≥ 100 fresh paired episodes. Controls are the `final_F` runs: `r6_E_coh10_s0a` (val idx 100–199, seed 0; screens use idx 100–149), `r6_E_coh10_s1` (idx 200–299, seed 1) and `r6_E_coh10_s0b` (idx 200–299, seed 0).

**New perception: boxes and the hand in 3D from the two fixed cameras** (`runs/dev/harness/cam.py`, `boxsel.py`; cell code in `cells/r8a_dev.py`).
- The front and side cameras are fixed, so the scene can be triangulated. Camera constants come from `cube_pick/sharpa.py`, but the field of view is **58°**, not the 44° in that file's source text (read from the `VariedBoxEnv` model). With 58°, true box centres project to within **0.8 px** (median, 416 boxes). The hand-mask centroid, triangulated from both views, tracks the true hand point with a constant offset (−4.7, −2.5, +3.1 cm), scattered by about 1 cm.
- The four boxes always start on a fixed 2 × 2 grid of slots: x ≈ −0.34 or −0.17 m, y ≈ ±0.15 m, jittered under 1 cm. The tower is at (0.16, 0). Every scene has 2 short and 2 tall boxes, and one colour appears twice.
  - So a box = a slot plus a colour. Each init-frame blob is paired across the two views. For the duplicated colour, the agent keeps the pairing whose triangulated centres rest on the table.
  - A box is "at its start" while a same-colour blob sits on its init position in a view. A blob there that touches the hand counts separately: it is either this box being grasped or another box carried over the spot.

**Route A, offline check (52 `final_F` episodes saved with frames: `r7_F_frames`, `r7_F_frames2`; `harness/routeA_check.py`, `routeA_index.py`). Passed.**
1. **The reference's box for each stage, read from the subgoal frames:** 208 of 208 boxes, all four right in 52 of 52 episodes.
   - The reference picks a box up at the subgoal after which its start position stays empty, and it picks the boxes in stage order.
   - The cell's image tower-height stage reading gets 199/208 right. It fails in 3 of 52 scenes, where it jumps to stage 4 early, e.g. `[0,0,0,4,4,…]` in scenes 100501 and 100509. `final_F`'s stage jump and escape reset use that reading, so they are degraded in those scenes.
2. **The box the hand heads for, from the live frames:** the fresh box nearest the triangulated hand in xy.
   - Before an attempt on the reference's next box it is right **100%** of the time up to 8 blocks before contact (96% at 10 blocks). Before an attempt on another fresh box it is right **90%** up to 8 blocks before (72% at 10).
   - The hand hovers at about 0.23 m (centroid) until ~8 blocks before contact, already within ~4–5 cm (xy) of the box, then descends to ~0.09 m at contact.
3. **Where `final_F`'s subgoal index sits at the attempt** (relative to the attempted box's reference pickup subgoal):
   - On the reference's next box it is one subgoal past the pickup (quartiles 1–2): the planner aims at "box lifted".
   - On other fresh boxes it is a median **5 subgoals before** that box's pickup (quartiles −8 … −4): the planner still aims at the reference's box, about 30 cm away.
   - So the retarget sets the index to the hand's box's pickup subgoal + 1.
4. **Trigger replay** (`harness/routeA_trigger.py`): a fire means the hand descends (centroid z drops > 1 cm over 2 calls, below 0.24 m) within 5 cm (xy) of a fresh image box. The xy uses the grasp offset measured at K = 4: hand centroid − box = (−3.4, +0.6) cm. The box must stay the same for 2 calls, and the index must be outside that box's pickup window (±3 subgoals).
   - It fires 94 times in 52 episodes (1.8 per episode). In 70%, the next attempt (within 15 blocks) is on that box.
   - It covers 45 of the 63 attempts on other fresh boxes, 3–15 blocks before contact. In 13 more, the index is already in the box's window.
   - A ±2 window gives 114 fires (63% true) and the same coverage. Dropping the descent condition gives 136 fires (54% true).

**Route A, the cell** (`cells/r8b_dev.py`, switch `retarget`; `cells/r8a_dev.py` has the first version).
- When the trigger fires, the index goes to the box's pickup subgoal + 1. The stage jump is paused while the index follows a retargeted box: otherwise it would undo a backward retarget on the next call.
- At the next visible hold, the index goes to the pickup subgoal + 1 of the reference stage that matches the image stack count. Those are the carry and place frames at the right tower height.
- The escape's index reset ends the retarget.
- With the switch off it is action-identical to `final_F`: 150 closed-loop calls, scenes 100038 and 100060 (`harness/equiv_loop.py`).
- Smoke (`harness/smoke8a.py`): it fires in scene 100085 on the policy's first box (a stage-3 box: index 0 → 16), then at the hold moves to stage 0's carry frames (index 17 → 1).

**Route B, opening test** (`cells/r8a_dev.py`, `open_move=true, om_fix=0`; val idx 100–115, seed 0, vs `r6_E_coh10_s0a`; `results/r8_F_om_a.jsonl`; readout `harness/open_readout.py`). **Passed: the policy takes the box it is placed above.**
- At the first call, the agent triangulates the hand and the reference's first box, read from the subgoal frames (route A's check: 100%). A scripted wrist move puts the hand centroid 22 cm high, above the box plus the grasp offset: across first, then vertically, fingers held. Then it hands back to the planner, with the coherence reference reset.
- The move is exact by dead reckoning: the hand point ends within ~1 cm of the planned spot in the smoke test.
- An extra image-measured correction after the move (`om_fix`) was dropped. Near the image border (far slots) the hand mask is cut off, and in scene 100060 the correction pushed the hand 8 cm off.

| 16 episodes | First attempt on the reference's first box | Tall box first | First-attempt grasp success | First placement on the reference box | Boxes |
|---|---|---|---|---|---|
| `final_F` (control) | 0.75 | 0.06 | 1.00 | 0.73 | 2.06 |
| Route B opening move | **0.94** | 0.00 | **1.00** | 0.94 | 2.25 (Δ +0.19 ± 0.25, 6/7/3) |

On all 300 control episodes, `final_F`'s first attempt goes to the reference's first box 66–71% of the time (tall 14%, first-attempt grasp success 0.90–0.92). For the policy alone (`r2_noplan`) it is 50% (tall 20%, success 0.84).

**Route C, tilt check** (`harness/routeC_tilt.py`; 45 releases of tall boxes onto the tower in the 52 frame episodes). **Failed: closed.**
- The held box's blob angle (vs its upright init blob, both views) does not measure its true tilt: Spearman −0.28 … −0.03, AUC 0.37–0.46 for tilt > 5°, at 0–4 blocks before the release. The fingers cover much of a held box at 128 px.
- True tilt at the release itself: placed 2.6° vs failed 9.1° (median). But 1–4 blocks earlier, boxes that end up placed also swing 7–10°.
- With no visible tilt signal, "settle before opening" has no trigger.

**Route B at every stage** (`cells/r8c_dev.py`, switch `stage_move`; built after the opening test passed).
- It runs at the opening and after every image-counted placement. The target is the first fresh box in the reference's order (the reference stacks short boxes first). The move goes up 4 cm first (not at the opening), across at that height, then down to 22 cm above the box.
- If the chosen box isn't the reference's box for this stage (because that one is gone), the index goes to the chosen box's pickup subgoal, with route A's stage-jump pause and carry jump.
- At the opening it issues the same blocks as the opening-only version.
- Smoke on scene 100038: an opening move, then moves from above the tower to the next reference box after placements 1 and 2 (11–12 blocks each).

**Screens running** (50 episodes, val idx 100–149, seed 0, vs `r6_E_coh10_s0a`):
- `r8_F_om_a`: route B at the opening, extending the 16 episodes above.
- `r8_F_rt_a`: route A (`retarget=true, rt_wa=3, rt_wc=3, om_off=[-0.034, 0.006]`; `cells/r8b_dev.py`, sha 6b037d7e7342).
- `r8_F_sm_a`: route B at every stage (`stage_move=true, om_off=[-0.034, 0.006]`; `cells/r8c_dev.py`, sha 2dc358aa3d19).

**Screen results (50 episodes, val idx 100–149, seed 0, paired vs `r6_E_coh10_s0a`):**

| Arm | Boxes | Δ (paired) | W/T/L | ≥3 | Grasp success | Drops per episode | Verdict |
|---|---|---|---|---|---|---|---|
| `final_F` (control) | 2.08 | — | — | 0.36 | 0.72 | 0.92 | |
| Route A: retarget the subgoals to the hand's box | 2.14 | +0.06 ± 0.09 (CI −0.12 … +0.24) | 7/38/5 | 0.38 | 0.71 | 0.88 | **no** |
| Route B, opening move only | 2.38 | +0.30 ± 0.18 (CI −0.06 … +0.66) | 21/15/14 | 0.42 | 0.79 | 0.74 | subsumed by the next row |
| **Route B at every stage** (`stage_move`) | **3.14** | **+1.06 ± 0.21** (CI +0.66 … +1.46) | **33/9/8** | **0.70** | **0.92** | **0.50** | **to the fresh sets** |

- **Route A** fires 1.5 times per episode (plus 0.8 carry jumps), but grasp success on its target group doesn't move: other fresh boxes, short 0.64 → 0.67 and tall 0.69 → 0.63. Pointing the subgoals at the hand's box doesn't transfer the help the planner gives on the reference's box. **Closed.**
- **Route B, opening only:** first attempt on the reference's first box 0.90 vs 0.76, tall first 0.02 vs 0.12, first-attempt grasp success 1.00 vs 0.94 (`harness/open_readout.py`).

**Interim (early completions slightly favour arms whose episodes end sooner, e.g. by stacking all 4):**
- B opening: +0.27 ± 0.18 (48, 20/15/13).
- Route A: 0.00 ± 0.13 (32, 5/22/5).
- **B at every stage: +1.19 ± 0.34 (21 episodes, 13/6/2)**: 2.10 → 3.29 boxes, grasp success 0.69 → 0.97, drops 0.71 → 0.43.
- A fresh confirmation set for B at every stage was started at once: `r8_F_sm_s1` (val idx 200–299, seed 1, vs `r6_E_coh10_s1`).

**Why B at every stage helps (mechanism, 22 common episodes, `harness/box_value.py` on `harness/common_filter.py` subsets):**
- Grasps on fresh boxes succeed **75 of 75** (control 0.82 short / 0.70 tall). Placed after the attempt: short 0.95, tall 0.74 (control 0.72 / 0.37).
- Attempts on rotated boxes fall from 1.0 to 0.14 per episode.
- Every approach now starts from a hover at the measured grasp offset above a fresh box, and the policy only descends and closes. So the centimetre misalignment that round 7 found to decide grasps and slips is gone. No correction reached it, because the error comes from the policy's own approach.

**Where B at every stage still loses boxes** (34 screen episodes, `harness/taxonomy.py`).
- Events vs control: grasp failures 13 vs 39, drops 15 vs 29, lifts 117 vs 88, placements 99 vs 68.
- 14 of the 15 drops are failed releases at the tower, median 4.3 cm off its top (tower growth 0.73 at 2–3 cm, 0.17 at 3–5 cm). Transit slips have nearly gone.
- In the episodes that end below 4 boxes, the typical story is: the next box is lifted, then dropped at the tower. That box is no longer fresh, so nothing more happens except escapes. A few end on a failed grasp of a box that is no longer fresh.

**New B triggers built on this.** All on top of `stage_move`; each moves the hand above the next box to stack, with the index following that box.
- **After a failed grasp** (`fail_move`, `cells/r8d_dev.py`): **rejected offline.**
  - Trigger: the hand went low over a fresh box, then rose 6 cm with no visible hold.
  - The cell's image hold cue can lag a real lift by ~20 calls (scene 100085). The first version therefore fired on a successful lift and carried the box away. Fix: fire only if the box is seen, untouched, back at its start position.
  - Replay on the 52 frame episodes (`harness/fail_replay.py`): it catches 16 of 57 failed grasps, with 13 false fires, 10 of them after successful grasps. Under B at every stage, grasps on fresh boxes almost never fail, so there is little left to catch.
- **After a drop** (`drop_move`, `cells/r8e_dev.py`): the image hold ended with no placement. Fires only with an empty hand (no colour blob touching it in either view) above 12 cm.
- **After the stall escape** (`esc_move`, same file): from the home pose, move above the next fresh box. If the stack hasn't grown since the last move, skip the box that move went to.
- Smoke on scene 101316: open → placed → drop (to the next fresh box, then a carry jump to the right stage) → placed → none left → escape move.
- **Carry to the tower** (`place_move`, `cells/r8f_dev.py`): once the image hold is on, a box touches the hand in both views, and the hand is lifted (centroid > 16 cm) at least 8 cm from the tower, the hand carries the box slowly (0.6 cm per step, fingers held) to above the tower. Its bottom ends ~3 cm over the image-measured tower top, and the planner lowers and releases.
  - Tower xy: the triangulated top 6 px of the image tower mask. Quartiles are ±0.3 cm against the true top box, but the 90th-percentile error is 3.6 cm, so it falls back to the goal-zone centroid when they differ by more than 3 cm. The zone centroid is within 1.1 cm of the true goal in 90% of scenes.
  - Smoke on scene 101086: carries after each visible lift (9–21 blocks); a drop recovered by the drop move.

**The reference stage reading of `final_F` (offline, all 300 val scenes; `harness/refstage_check2.py`).**
- Truth comes from the goals file's reference placement steps (analysis only). In 7 scenes the reference places only 3 boxes, and the file pads the 4th step with −1.
- The cell's image tower reading is grossly wrong in **8 of 300 scenes**: it jumps to stage 3–4 right after the first placement (e.g. 100501, 100509, 102745, 103099). In those scenes the stage jump and the escape's index reset find no matching segment. The other differences are off-by-one at stage boundaries.
- Clamping the stage to the number of image-read reference pickups one subgoal earlier fixes 6 of the 8. It breaks one new scene (101849, where the pickups are read late) and can't fix undercounts (102752).
- Net: gross errors in 8 → 3 scenes (~2% of scenes). Too rare to confirm in closed loop, so it is **documented, not adopted**.

**CONFIRMED and PROMOTED (2026-11-28 ~12:10): cell 7 = `runs/dev/cells/final_H.py` (`final_F` + route B at every stage).**
- Fresh paired sets (episodes that played no part in choosing the idea), vs the `final_F` controls:
  - seed 1, val idx 200–299 (`r8_F_sm_s1` vs `r6_E_coh10_s1`): +0.96 ± 0.19 (56);
  - seed 0, val idx 200–299 (`r8_F_sm_s0b` vs `r6_E_coh10_s0b`): +0.93 ± 0.22 (44);
  - **pooled +0.95 ± 0.14 over 100 fresh paired episodes (bootstrap 95% CI +0.67 … +1.23; 61/23/16).**
  - **Final, both sets complete (12:44): seed 1 +0.97 ± 0.15 (100), seed 0 +1.06 ± 0.15 (100); pooled +1.02 ± 0.10 over 200 fresh paired episodes (bootstrap CI +0.81 … +1.22; 130/38/32).**
- Ladder on the same 250 paired episodes (screen set val idx 100–149 s0 + both fresh sets; original = git-HEAD cell 7: `r4_orig_base`, `r5_orig_s1`, `r6_orig_s0`):

  | Planner | Boxes | ≥1 | ≥2 | ≥3 | All 4 |
  |---|---|---|---|---|---|
  | Original baseline | 1.32 | 0.84 | 0.39 | 0.08 | 0.01 |
  | `final_F` | 2.15 | 0.94 | 0.71 | 0.36 | 0.13 |
  | **`final_H`** | **3.18** | **1.00** | **0.93** | **0.73** | **0.52** |

  `final_H` vs the original baseline: **+1.86 ± 0.08** (250 paired episodes); per set +1.66, +1.80, +2.01. Grasp success 0.72–0.75 → 0.89–0.90; placements 1.9–2.0 → 2.9 per episode.
- Notebook: `harness/nb_single.sh r8-final-H-stage cells/final_H.py` (GPU-0 dev workers frozen during the run). It runs end to end in 119 s.
  - Demo scene 100038: planner **3** boxes (≥1/≥2/≥3, grasp; 1.1 min), no planning 3 (0.7 min). `final_F` stacked 1 there.
  - Over 8 sample seeds of the demo scene (dev harness, `results/r8_H_demo100038.jsonl`), `final_H` stacks 3, 3, 2, 4, 4, 4, 3, 2 (mean **3.12**), against 1.88 for `final_F` and 1.00 for the original baseline. Seed 0 = 3, the same as the notebook run.
  - Output in `runs/r8-final-H-stage/`.
- Only cell 7 differs from the backup `runs/dev/backups/colab.before_r8_finalH.ipynb` (`sync_cell7.py --check` passes).
- Revert: `cd runs/dev && ../../.venv/bin/python harness/sync_cell7.py cells/final_F.py`.
- Compute: box identity at reset 0.42 s per episode (once). One frame description + hand triangulation 5.7 ms, only on the calls where a move is planned (a few per episode). Planning calls are unchanged; the scripted blocks need no planning.
- Controls for arms on top of `final_H`: `r8_F_sm_a` (val idx 100–149, seed 0), `r8_F_sm_s1`, `r8_F_sm_s0b`.

**Where `final_H` still loses boxes** (fresh sets, 118 episodes so far; `harness/taxonomy.py`, `box_value.py`).
- 3.20 boxes; ≥1/≥2/≥3/4: 1.00 / 0.94 / 0.74 / **0.53**.
- **Failed releases at the tower are the main loss.** 61 of 276 releases onto an existing tower fail (22%), at a median 4.0 cm off its top. Growth by offset: 0–2 cm 0.93–0.94, 2–3 cm 0.80, 3–5 cm 0.16. Tall fresh boxes place 0.65 after the attempt, short 0.86 (grasps 0.96–0.97 for both).
- Of the 55 episodes below 4 boxes, 39 had a failed release after their last placement.
- **Collapses are commoner (0.29 vs 0.15 per episode for `final_F`) because towers are taller.** None happen during or right after a stage move. They follow a failed release (11), chain with another collapse (12), or have no preceding event (8).
- Attempts on rotated boxes fell to 0.27 per episode, and on the tower's top box to 0.17 (grasp 0.25).
- **How the failed releases happen** (296 releases onto a tower, privileged poses).
  - Failed releases are 79% tall boxes (placed ones 58%). They are already **3.0 cm** off the top box 12 blocks before the release, against 1.2 cm for releases that land.
  - The policy doesn't fix the offset while lowering. The box comes to rest on the tower's edge, tilted 12° at the release (placed: 0.1°), and falls when the hand opens.
  - So the error is set by where the carry ends, not by the release itself.

**B-full (B at every stage + the drop and escape moves) is null** (`r8_F_bfull_a`, 50 episodes, val idx 100–149, seed 0).
- Against B at every stage on the same episodes: **+0.02 ± 0.09** (7/38/5, CI −0.16 … +0.20): 3.14 → 3.16 boxes, lifts 3.46 → 3.68, drops 0.50 → 0.72.
- The moves fire as designed: 0.6 drop moves and 0.4 escape moves per episode. But the boxes left after a drop or a stall are mostly the hard ones (tall, or next to a damaged tower), and starting their approach well doesn't change that. **Closed.**

**Dead-reckoned carry to the tower (B-place v2, `pm_dr`, `cells/r8g_dev.py`).** The fix the B-place diagnosis pointed to.
- Offline (privileged logs, B at every stage): the held box's xy = start hand position + exact sum of wrist commands × 1.5 cm + a constant (−1.3, −4.0) cm, to within **0.9 cm** (90th percentile). A released box ends within **1.9 cm** (90th percentile) of where the same dead reckoning puts it at the release.
- The start position is the triangulated hand centroid at call 0. The start pose is the same in every episode: true hand point − centroid = (5.16, 3.22, −1.75) cm, max deviation 0.27 cm over 52 episodes.
- The cell aims the held box (centroid + T + `pm_kbox` (3.86, −0.78) cm) at the tower top. For the first box that is the goal-zone centroid; after that, it is where the agent last held a box when the image count went up (+ `pm_kplace` (3.76, −0.98) cm). Height still comes from the images.
- Smoke on scene 101086: remembered tower tops (0.160, −0.013) and (0.158, −0.014), against the true goal (0.16, 0).
- Screen `r8_H_pdr_a` (val idx 100–149, seed 0) against `r8_F_sm_a` (B at every stage, the new cell 7): **−0.37 ± 0.20 after 30 episodes** (5/12/13). Stopped.
  - **The aim works:** releases that land are centred at 0.7 cm (B at every stage: 1.2 cm), 92% within 2 cm (85%).
  - **But collapses rise sevenfold**, to 0.70 per episode from 0.10. The scripted carry crosses at the hand-over height, with the box bottom only ~3 cm over the image-measured tower top; the policy's own carries go higher. So the box likely clips the tower on the way in.
- Two follow-ups are running (`cells/r8h_dev.py`, sha 1269f02261d2; screens vs `r8_F_sm_a`):
  - **`place_fix`** (`r8_H_pfix_a`): keep the policy's own carry. Fire once the held box is within 6 cm (xy) of the remembered tower top, its hand is within 5 cm of the hand-over height, and it has moved under 1 cm (xy) over the last 2 blocks. Then, if the box is more than 1.5 cm off-centre: lift 1.5 cm, shift the box over the top by dead reckoning, lower 1.5 cm. Once per hold.
  - **B-place v3** (`r8_H_pdr3_a`): v2 with the crossing 6 cm higher (`pm_travel=0.06`).
    - Result (50 episodes vs B at every stage): **−0.12 ± 0.16** (11/25/14, CI −0.44 … +0.20).
    - The higher crossing stops the collapses (0.06 vs 0.10 per episode). Releases that land are centred at 1.0 cm.
    - But placements per episode don't move (2.90 vs 2.88). 64% of its failed releases end > 8 cm away, i.e. boxes lost on the way. Grasp success falls (0.85 vs 0.92), and so does ≥2 boxes (0.88 vs 0.96).
    - **The scripted-carry line (v1–v3) is closed.** Taking the carry away from the policy costs as much as the better aim gains.
  - **`place_fix`** result (`r8_H_pfix_a`, 50 episodes vs B at every stage): **−0.02 ± 0.10** (8/33/9, CI −0.20 … +0.16). Null.
    - It fires 3.1 times per episode: 1.6 boxes are already within 1.5 cm, and 1.4 are shifted (median 2.3 cm).
    - Releases that land are centred as before (1.1 cm), and failed releases don't fall (18 vs 17).
    - The failures still end 3.0 cm off and tilted 15°; 61% of them had a fix shortly before. So the box shifts again after the fix (or the fix aimed wrong), and the tall boxes tilt anyway.
    - Prepared cell `cells/final_I.py` (`final_H` + `place_fix`, equivalence-checked: 300 calls vs `r8h_dev` and 200 calls with the switch off vs `final_H`) is **not** synced.
  - **The release side is closed for training-free work.** Route 2's small correction (round 7), B-place v1–v3 (scripted carry) and the place fix (late centring) all fail to reduce failed releases. The tall-box releases that fail are tilted, and the tilt is invisible at 128 px (route C).

**Prepared cell for promotion: `runs/dev/cells/final_H.py`** = `final_F` + `stage_move` (on by default) and only the code that path needs. Its parameters are `sm_hover` 0.22, `sm_off` (−0.034, 0.006), `sm_up` 0.04 and `sm_v` 0.8; the docstring explains them.
- Closed-loop equivalence (`harness/equiv_loop.py`): identical to `cells/r8c_dev.py` with the screen config over **300 calls** of scene 100038, including stage moves and an escape cycle. With `stage_move=False` it is identical to `final_F` (150 calls, scene 100060).
- Synced into cell 7 after the fresh sets confirmed (see "CONFIRMED and PROMOTED" above).

**Carry to the tower (`place_move`) is harmful: stopped at 17 episodes** (`results/r8_F_bplace_a.jsonl`; it runs on top of B-full).
- Against B at every stage on the same 17 screen episodes: **−0.53 ± 0.27** (3/4/10); drops 0.47 → 1.00 per episode, placements 2.82 → 2.59. Against `final_F`: +0.59 ± 0.26.
- All 17 drops are at the tower. The releases land further off: 9 of 42 releases near the tower are 5–10 cm off (B at every stage: 2 of 39), and releases 2–3 cm off grow the tower only 0.40.
- Diagnosis (privileged logs, 48 hand-overs):
  - **The policy doesn't move the box after the hand-over.** The hand travels a median 0.6 cm (xy) before the release, and the release offset equals the hand-over offset (placed 1.4 → 1.5 cm, failed 4.5 → 4.3 cm). **So the misses are aiming errors.**
  - **Where the box sits in the hand is very consistent** under B at every stage: box − hand point = (−0.9, −2.6) cm, 90th-percentile spread 0.7 cm, for short and tall boxes alike.
  - On median the aim is right: the box ends ~0.9 cm from the tower top.
  - The misses are all onto an existing tower (none onto the empty zone). Their tower-top estimate is off by a median 1.1 cm (75th percentile 2.3), against 0.5 cm for releases that landed. The hand-centroid measurement at the start of the carry adds occasional outliers (75th percentile 1.4 cm vs 0.4).
  - A second version would need two things: the hand position by dead reckoning from the first frame (exact wrist increments, as the escape does) instead of a fresh triangulation, and the top box's position remembered from where the agent released it. Not built.

**Queued screens** (50 episodes, val idx 100–149, seed 0): `r8_F_bfull_a` (`stage_move` + `drop_move` + `esc_move`; `cells/r8e_dev.py`, sha 9f5ee930e7ce) and `r8_F_bplace_a` (the same + `place_move`; `cells/r8f_dev.py`, sha 1698c9f2f736). Fresh confirmation sets of B at every stage: `r8_F_sm_s1` (idx 200–299, seed 1) and `r8_F_sm_s0b` (idx 200–299, seed 0).

## Report of 2026-11-27 (round 7): ideas tested on top of `final_F`, and what the logs showed

**Bottom line.** **Cell 7 is unchanged today: `final_F` (2.14 boxes vs 1.34 for the original baseline, +0.80 ± 0.08 over 300 paired episodes).** About 20 training-free ideas were tested on top of it. None beat it on episodes that played no part in choosing it, so nothing was promoted.

Four ideas looked good on the 50-episode screen and failed on fresh sets:

| Idea | Screen | Fresh sets |
|---|---|---|
| Terminal-window cost | +0.36 | −0.09 ± 0.13 (105) |
| Coherence over 2 blocks | +0.18 | −0.03 ± 0.10 (128) |
| Reset coherence at subgoal switches | +0.34 | −0.31 ± 0.14 (48, harmful) |
| Combined lift and grip rules | — | −0.13 ± 0.29 (16, speculative) |

About a dozen arms were screened on the same 50 episodes, so the best screen is expected near +0.3 by chance alone. Only fresh-set results decide.

The day's main output is a sharper picture of where `final_F` loses boxes, and why the obvious fixes don't work. Training-free fixes on the selection side look close to exhausted.

### What the logs showed (privileged, analysis only; details in "Round 7")

1. **Box rotation drives a failure cascade.** Grasp success is 0.82 on boxes within 5° of their start orientation and 0.23–0.33 on rotated ones; the hand has no wrist rotation. One failed grasp rotates its box by ≥ 5° in 55% of cases, so a miss makes the next misses likely. Attempts on rotated boxes account for about half of all failed grasps. In 215 of 230 such attempts an unrotated box was available.
2. **Stalls are mostly lost carries.** In 61% of stalled episodes the agent lifts a box and never places it. Stall carries end in early slips (88 per 300 episodes) and failed releases at the tower (63).
3. **Early slips and failed grasps come with sideways wrist motion, but the motion is a symptom.** The association is strong: top-quartile slip rate 39% vs 7%, grasp success 43% vs 84–91%. Rules that removed the sideways motion did not change slips or grasp success.
4. **The camera images can measure grasp misalignment, but only its size.** Closes more than 8 px off succeed 25% vs 77%. Near the box the estimated correction direction is noise (cosine ≈ 0 to the needed one), because the hand hides the box at 128 px. That is why the direct wrist correction scored −0.50. Aborting a misaligned close also fails: the policy comes back down to the same spot.
5. **First-box choice.**
   - **The association is strong.** Within the same scene, a tall first box goes with ~0.85–0.91 fewer boxes; 13.5% of episodes start on one.
   - **The world-model cost cannot see which box a candidate heads for** (AUC ≈ 0.5 against any early subgoal).
   - **Steering didn't pay.** 64 opening candidates halved tall-first starts but did not add boxes (−0.18 ± 0.16, 80 fresh episodes), so the association may be mostly a symptom of an episode already going badly.
   - **A rule that refused a tall first box was harmful** (−0.13 ± 0.09, 56 episodes). After being sent home, the policy picked the same tall box again 7 times in 8: its first-box choice is set by the scene.

### Ideas tested today (all on top of `final_F`; paired, Δ boxes)

| Idea | Result | Verdict |
|---|---|---|
| Finger-smoothness term (round-6 lead), confirmation | +0.02 ± 0.13 (140) | no: coherence already removes that jitter |
| Wrist-smoothness term | +0.10 screen, +0.06 fresh (48) | no |
| 20 policy Euler steps | 0.00 (50), 1.45× slower | no |
| Prefer slower wrist motion | −0.24 (33) | harmful |
| Escape right after an empty lift | −0.13 (39) | no |
| Medoid pick | +0.02 (48) | no |
| Terminal-window cost (last 3 imagined latents) | screen +0.36, fresh −0.09 ± 0.13 (105) | no (winner's curse) |
| Coherence over 2 blocks | screen +0.18, fresh −0.03 ± 0.10 (128) | no |
| Reset coherence at subgoal switches | screen +0.34, fresh −0.31 ± 0.14 (48) | harmful |
| Grasp-alignment gate (don't close while misaligned) | 0.00 (50) | no |
| Gate + wrist servo through candidate selection | −0.07 (43) | no |
| Direct wrist correction toward alignment | −0.50 (24) | harmful (direction estimate is noise near the box) |
| Lift straight up first / hold wrist still while closing / both | +0.10 (48) / +0.05 (41) / −0.15 (48) | no (sideways motion was a symptom) |
| Hold wrist still while releasing | −0.42 (24) | harmful |
| Abort a misaligned close and re-approach | −0.01 ± 0.09 (72, three sets) | no (the policy repeats the same misalignment) |
| 64 / 128 candidates for the opening 16 replans | −0.18 ± 0.16 (80 fresh) / +0.16 ± 0.19 (50 screen) | no |
| No tall box first (image-classified; escape home and re-choose) | −0.13 ± 0.09 (56, three sets) | harmful (the policy re-picks the same box from home) |
| Imagined-path plausibility (latent jerk), weight 1.0 / 0.5 | −0.13 ± 0.17 (72, three sets) / −0.17 (24) | no |
| World-model disagreement penalty (2- vs 3-frame context) | −0.29 ± 0.20 (48, three sets) / −0.63 (16) | harmful |

### What to try next before training

Today's arms all changed which candidate the planner picks, and that direction looks used up. The routes below instead fix what the agent can sense from the images, or how it recovers after a failure. All four target the root problem the logs point at: where the hand lands on the box.

1. **Remembered positions for the alignment direction.** The direct wrist correction failed because, near the box, the hand hides it. The box's blob centroid in the image shifts, and the direction estimate becomes noise (cosine ≈ 0 to the needed correction; +0.86 mid-approach, where the box is still visible). A box doesn't move until it is touched, so the agent can keep each box's centroid from the last frame where it was clearly visible and compare it with the hand centroid, which stays visible. Misaligned grasps cause the grasp failures, most slips and the rotated-box cascade, so this has the largest upside. First check: offline, on episodes saved with frames, whether this makes the direction near the grasp reliable. If it does, a small correction just before closing becomes viable again.
2. **The same for releases on the tower.** About 25 releases per 100 episodes miss the tower by 2–8 cm. In the worst offset quarter (> 2.3 cm) only 39% land, against 99% within 1 cm. The tower top is visible until the held box arrives above it, so a remembered tower-top position and the visible hand give a target. Same offline check first.
3. **Escape after a failed grasp only when the failed box looks rotated.** Quick retries on boxes that stayed aligned succeed 64% (11); on rotated ones, 19% (21). After an escape home, the policy's next attempt goes to a different box 83% of the time. Escaping after every failed grasp (`escape_fast`) cost −0.13 because it also cut off the good retries. Rotation is only partly visible in the images (blob-angle change catches 59% of boxes turned ≥ 10° with 8% false alarms), so check the detector on failed grasps first.
4. **Escape sooner when the hand wanders.** In 37 of 241 stalls no grasp is attempted at all, and those stalls wait out the full 500-step timer. Trigger: no box blob near the hand in either view for N calls while nothing is held. Cheap to build and to check offline (how often it fires in normal transit vs in stalls).

Realistic ceiling if routes 1–3 work: about +0.1 to +0.2 boxes, not another +0.5. A risk for 1 and 2: the policy may partly undo a correction, since it returns to its preferred landing spot (seen with `abort_mis`).

**Outcome (tested 2026-11-27 evening; details in the Round 7 tables): none of the four routes helps, so nothing was promoted and cell 7 stays `final_F`.**

| Route | Offline check | Closed loop (paired Δ boxes) | Verdict |
|---|---|---|---|
| 1. Grasp alignment correction | Remembered box positions were worse (boxes drift and get nudged before the grasp). The *live* measurement points the right way for large errors (cosine +0.84 … +0.98 with label-free references). But the predicted payoff is +0.02 grasp success, because large errors are rare and small ones can't be fixed. | Screen +0.06 ± 0.15 (50); fresh −0.13, −0.29; **pooled −0.02 ± 0.10 (82)**; grasp success flat | no |
| 2. Placement correction over the tower | Hand minus the remembered tower top measures the needed correction well (cosine +0.85). But releases already land ~85% and the misses are rare large offsets, so the predicted payoff is +0.013 placement rate. | Screen +0.06 ± 0.08 (50); fresh +0.02, −0.02; **pooled +0.02 ± 0.05 (139)**; failed releases unchanged | no |
| 3. Escape after a rotated failed grasp | The detector flags 59% of rotated vs 25% of unrotated boxes after failed grasps. | **−0.02 ± 0.07 (50)**; ~15 forced escapes per 24 episodes | no |
| 4. Escape when the hand wanders | Wander streaks of ≥ 60 calls never led to a placement. | Screen −0.04 ± 0.09 (50); fresh −0.13 (24); **pooled −0.07 ± 0.07 (74)** | no |

What this adds to the picture:
- **The image cues are good enough to measure** hand–box and box–tower misalignment, at least for large errors.
- **The measurement isn't the limit.** The misalignments a correction could fix are small, and success barely depends on them (grasps 0.86–0.93 below 1.5 cm). The large errors that do matter are rare, or (at the grasp) too entangled with occlusion and the policy's own landing preference to fix reliably.
- **Recovery triggers don't change outcomes.** A wandering hand or a rotated failed box goes with an episode that is already stuck, and sending the hand home sooner doesn't unstick it.
- **Training-free options are exhausted for now.** The two consistency terms in cell 7 remain the only training-free wins. The next real gains need the capabilities the report's next steps name: a model that sees box pose and rotation, or a policy that can be steered. *(Update 2026-11-28: one training-free direction is still untested, choosing which box to attempt; see "What to try next before training (2026-11-28)" at the top. It worked: route B at every stage is now cell 7 (`final_H`, +1.02 ± 0.10 on 200 fresh episodes); see the round-8 report at the top.)*


### Next steps (for whoever continues)

- Selection-side ideas are close to exhausted. The two consistency terms (inverse-dynamics penalty, coherence) are the only wins in rounds 5–7. Everything that tries to see or steer centimetre-level grasp geometry through the latent or through 128 px images has failed.
- The remaining large losses need capabilities the planner doesn't have: rotated boxes (the hand can't rotate), cm-level alignment (the latent can't see it, and the images can't resolve its direction), and slips of poorly placed grasps. A world model or policy trained to see box pose, or a higher camera resolution near the gripper, would be the lever. Both are outside this track's training-free scope.
- Statistics: screen on 50 episodes, but decide only on ≥ 100 fresh paired episodes. With ~12 arms per screen set, a +0.3 screen is expected by chance.

## Report of 2026-11-26 (rounds 5 and 6): what changed in cell 7 and what it did to boxes stacked

**Bottom line.** Cell 7 changed twice today: `final_C` → `final_E` → **`final_F`**. Both changes are training-free terms in the planner's selection score. Neither adds a policy sample nor touches the world model, the policy, the goals or cell 8.

On 300 paired validation episodes (val idx 100–299, sample seeds 0 and 1; every planner on the same episodes):

| Planner | Mean boxes (of 4) | ≥1 | ≥2 | ≥3 | All 4 | Grasp success | Lifts / placements / drops per episode | Δ vs original baseline |
|---|---|---|---|---|---|---|---|---|
| Policy alone, no planning (val 101–200) | 0.97 | | | | | | | |
| Original baseline (git-HEAD cell 7) | 1.34 | 0.85 | 0.38 | 0.09 | 0.02 | 0.62 | 1.64 / 1.23 / 0.42 | — |
| `final_C` (cell 7 at the start of the day) | 1.64 | 0.91 | 0.54 | 0.16 | 0.03 | 0.64 | 2.07 / 1.48 / 0.65 | +0.30 ± 0.07 |
| `final_E` = `final_C` + inverse-dynamics penalty 1.0 | 1.88 | 0.90 | 0.63 | 0.27 | 0.07 | 0.67 | 2.30 / 1.66 / 0.72 | +0.54 ± 0.08 |
| **`final_F` = `final_E` + coherence 1.0 (current cell 7)** | **2.14** | **0.94** | **0.70** | **0.37** | **0.12** | **0.72** | 2.55 / 1.92 / 0.75 | **+0.80 ± 0.08** (95% CI +0.65 … +0.95) |

Today's two changes add **+0.50 boxes** on top of the start-of-day cell (1.64 → 2.14). Most of it comes from episodes reaching a third and fourth box: ≥3 boxes 16% → 37%, all four 3% → 12%. Per-set numbers are in "Summary of round 6".

### What changed in cell 7 (`runs/dev/cells/final_F.py`)

Every replan still samples 16 policy chunks, imagines them with the world model and scores each by its terminal latent distance to the active subgoal. Two terms are now added to that score, each z-scored across the 16 candidates and scaled by the spread of their costs:

1. **Inverse-dynamics consistency penalty** (`inv_penalty=1.0`, idea 27). The world model's own inverse-dynamics head reads an action back from each pair of consecutive imagined latents of a candidate. The mismatch with the candidate's commanded blocks is penalized, which disfavours imagined futures the model can't explain with their own actions.
   - Weight 1.0 was picked from round-5 screens, then confirmed on three paired sets that played no part in choosing it: **+0.24 ± 0.09 over 268 episodes** (bootstrap CI +0.07 … +0.41). Weight 0.5 was null (−0.006 ± 0.10, 168 episodes) and 2.0 was smaller (+0.19 ± 0.14).
   - Mechanism, measured offline: it largely suppresses the policy's finger flip-flopping before grasps (5.6–6.0 → 4.3 sign flips per window before failed grasps).
2. **Coherence with the previous plan** (`coherence=1.0`, `coh_k=4`, idea 31, BID-style). This penalizes the mismatch between a candidate's first 4 blocks and the 4 blocks the previously chosen chunk had lined up next. It favours continuing the current plan over switching on world-model noise. It is reset after scripted escape blocks.
   - **+0.30 ± 0.15** on the first set; **replicated on 200 fresh paired episodes at +0.24 ± 0.09** (CI +0.06 … +0.42). Weight 0.5 was only +0.045 ± 0.09 (200 episodes).

Checks:
- Each cell is action-identical to the dev arm that was measured. `final_E`: 60 frame-stream replans (`harness/equiv_check.py`). `final_F`: 200 closed-loop calls in the real environment, including carries (`harness/equiv_loop.py`), plus 60 frame-stream replans.
- With coherence off, `final_F` is identical to `final_E` (150 closed-loop calls).
- Only cell 7 differs from git HEAD, and the notebook runs end to end (`runs/r6-final-E-inv10/`, `runs/r6-final-F-coh10/`).
- Backups of the notebook before each change are in `runs/dev/backups/`.
- To go back one step: `cd runs/dev && ../../.venv/bin/python harness/sync_cell7.py cells/final_E.py`; two steps: `cells/final_C.py`.

### Everything else tried today

Each test was paired against a control on the same episodes. "Screen" = 32 fresh episodes, too noisy to decide anything alone (SE ~0.2).

| Idea | Result | Verdict |
|---|---|---|
| Inverse-dynamics penalty 0.5 / 0.25 / first 4 blocks only | −0.006 ± 0.10 (168) / 0.00 (screen) / −0.17 ± 0.13 (100) | no |
| Anchored goal (57); idle-hand escape trigger; 8 or 4 candidates | −0.03; −0.06; +0.03; −0.28 (screens) | no |
| Score the latent after 8 imagined blocks instead of 16 | −0.42 ± 0.16 (53, stopped) | harmful: the hand rushes |
| τ = 0.25 with the stage jump | −0.07 ± 0.11 (100): the index is more accurate, boxes don't follow | no |
| Coherence 0.5 | +0.18 ± 0.11 on `final_C`, +0.045 ± 0.09 on `final_E` (200) | no; 1.0 adopted |
| **Grip squeeze** after a visible hold (+0.4 rad of finger closure; v2 adds a false-hold gate and hands the closure back over the tower) | Grip +35 N as designed, but v1 −0.10 ± 0.10 (99), v2 −0.07 ± 0.18 (48); drops don't fall | closed: the force–drop link in the logs is not causal |
| **Finger-smoothness term** (penalize swings of the finger command) on `final_E` | **+0.22 ± 0.15** (100; flips before failed grasps 4.3 → 2.5) | promising, unconfirmed |
| On `final_F`: coherence 2.0 instead of 1.0 | −0.03 ± 0.13 (100) | no; 1.0 stays (0.5 too weak, 2.0 no better) |
| On `final_F`: coherence over the wrist commands only | −0.06 ± 0.13 vs all-dims coherence (100); +0.24 ± 0.13 vs `final_E` | no gain over all dims. But it shows **the coherence gain comes from the wrist (a consistent approach path)**, not the fingers |
| On `final_F`: coherence over 8 blocks instead of 4 | −0.25 ± 0.22 (40, stopped for time) | no sign of a gain |
| On `final_F`: finger-smoothness term added | **+0.22 ± 0.19** (64 of 100, stopped for time; ≥3 boxes 0.39 → 0.47) | **the lead**: same size as on `final_E`, but no interval excludes 0 yet. Not promoted |

### What the logs showed today (privileged, analysis only; details in "Round 6", offline checks)

- **Grasps are decided by hand placement.** Success is 88–95% when the hand is within ~1 cm of the typical successful hand–box offset at the start of the attempt, and 12–25% in the worst-aligned quarter. Failures are geometric misses (1.5 fingers touching the box vs 5), not too little closing.
  - The world-model latent can't see this misalignment (correlation 0.08), so no latent-side term can fix it. **This is the biggest remaining lever.** It needs an image-based hand–box alignment measure and a wrist correction or a "don't close yet" gate.
- **Drops are slips** (24% of carries; tall boxes 41%, short 13%). The policy isn't commanding a release; carries with a weaker grip at lift drop far more often. But adding grip force (squeeze) did not reduce drops, so the grip strength is a symptom of how the hand sits on the box.
- **`final_F` isn't short of time.** The median box takes ~400 steps (placements at steps 306 / 694 / 1098 / 1578 of 1,795). Episodes that miss a box stall for a median of 959 steps after their last placement; 27% of those stalls contain no grasp attempt at all (the empty hand stays high).
- Ruled out offline earlier in round 6: carrying without planning (planning reduces drops per lift); a holding → carry index jump; a finger-flip rule; "lower before release" (its ceiling is ~+0.05).

### Notebook demo scene and compute

- **Notebook demo scene** (val scene 100038, default seed). Rerun with `final_F` on idle GPUs (`runs/r6-final-F-coh10-idle/`): no planning **3** boxes, planner **1** (0.5 and 0.8 min); the same as with shared GPUs (`runs/r6-final-F-coh10/`). On this machine the original baseline also gets 1 there and the policy alone 3 (round 1). The notebook's own text quotes 1 and 2 for the course's GPUs. A single episode on one scene is not representative: across the 300 paired episodes above `final_F` averages 2.14 vs 1.34. On the demo scene itself, over 8 sample seeds (dev harness, `results/r6_F_demo100038.jsonl`), `final_F` stacks 1, 1, 2, 1, 1, 3, 2, 4 boxes (mean 1.9). The notebook's default seed (sample seed 0, also 1 box in the harness) is one of the unlucky ones. The original baseline stacks exactly 1 box on all 8 of those seeds (`results/r6_orig_demo100038.jsonl`), so on the demo scene too `final_F` is ahead, 1.9 vs 1.0 on average.
- **Compute.** `final_F` takes **117.7 ms per replan** vs 117.0 for `final_E` and 116.3 for `final_C` (median of 55 replans, idle A5000, `harness/time_step.py`); the original baseline takes ~241 ms (round 1, float32 sampler). The two new terms cost under 1.5 ms per replan, with no extra policy samples or world-model rollouts.

### Next steps

1. **Confirm the finger-smoothness term on top of `final_F`.** Finish its set: 36 episodes left; rerunning the same `harness/launch6.sh r6_F_fs10_s1 cells/r6g_dev.py ...` command resumes it. Then run a second fresh paired set. Promote it (as `fsmooth=1.0` in a `final_G`) only if the confirmation interval excludes 0, as for the two changes above.
2. Image-based grasp alignment: the box blob against the hand mask in both views, compared with the reference grasp subgoal, then a wrist correction or a "don't close yet" gate.
3. Empty-hand stalls: get the index and the hand back to an approach after a failed grasp sooner than the 500-step escape does. Past attempts (index rewind, empty-lift return) failed, so this needs a new trigger.

## Summary (2026-11-23)

**Results.**
- No idea beat the baseline in boxes stacked on new scenes. On 68 held-out scenes, the final planner scored 1.56 mean boxes vs 1.50 for the baseline (Δ +0.06 ± 0.15, not significant).
- Cell 7 held the round-1 final planner: the baseline + switching threshold τ = 0.5 + bf16 policy sampling (superseded in round 3, see its summary below).
  - **Speed:** 2.3× faster per replan (106 vs 241 ms).
  - **Stall fix:** τ = 0.5 removes the baseline's freeze on finished subgoals.
  - **Notebook scene:** 3 boxes vs 1 (a weak signal; bf16 alone also gets 3).
- **Hurt:** skip-ahead/pursuit tracking and the time-aligned path cost.
- **No help:** stall release, abstain, MC dropout, 64 candidates, warm start.
- Details: the table, "Final planner", "Findings".

**Next steps** (details in "Conclusions and what to try next"):
1. Spend the freed compute on a second imagined chunk (ideas 22/41) rather than more samples.
2. Detect when the policy picks a different box than the subgoal images show, and stop steering against it.
3. Judge ideas on several hundred episodes per variant: effects of 0.1–0.2 boxes are invisible at 32–68 scenes.
4. Fix the GPUs' "HW Power Brake Slowdown" (PSU / PCIe power), which slowed every run.

## Summary of round 2 (2026-11-24)

Ideas from `ideasToTest_round2.md` (49–72), plus untried ones from `ideasToTest.md`. All closed-loop tests ran on 100 **fresh** validation scenes (101–200 of the 300-scene file, seed 0), paired against the current cell 7. Details: "Round 2" at the end of this file.

**What the diagnosis found** (privileged logging, analysis only):
- **The world-model latent hardly sees the boxes.** Swapping box colours moves it by 0.2% of a subgoal gap; erasing the box in the hand by 0.6%. The planner can only match hand poses. It cannot tell a successful grasp from an empty hand.
- **The planner already helps grasps, but only of the box the reference is handling.** For box 2 and later: 0.69 grasp success vs 0.53 with no planning. On a different box: 0.48 vs 0.47.
- **Grasp failures, not time, cause the box-2 cliff.** Boxes still at their start position are grasped 79% of the time; dropped boxes only 16–36%. After a miss the policy carries an empty hand on (it does the same with no planning). Half of the misses are never retried.
- **Stuck episodes are idle.** Episodes stuck at one box still had ~1,470 steps left. The subgoal index sat on one subgoal for a median 815 steps and was ahead of the real stack 32% of the time.
- **Drops** are slips of tall/wide boxes, not fast motion. **Releases** near the tower almost always succeed, so wrist-centring ideas have little to fix.

**What was tested:**

| # | Idea | Result |
|---|---|---|
| 52 | Score clipped actions | Irrelevant (offline): 0.01% of action entries clip, the winner changes in 0.2% of states. |
| 51 | Recoloured goals for another box order | Ruled out (offline): the latent ignores box colour. |
| 49 | Rank first blocks over shared-noise futures | The choice was random among the top 4; the futures' own spread is 4× the differences between first blocks. Δ −0.05 ± 0.26 (22 scenes, stopped). |
| 53/60 | Empty-lift recovery from images | Fires after ~40% of misses, never during real lifts, but changes nothing: **Δ 0.00 ± 0.06** (100 scenes, 11/80/9). |
| 46 | Stage-consistent subgoal index, **with oracle state** | **Δ −0.35 ± 0.15** (34 scenes): even a correct index hurts. |
| 35 | Initial-noise scale mixture (0.7 / 1.0) | Not finished: Δ 0.00 ± 0.35 after 12 scenes, stopped for time (notebook scene: 4 boxes, a weak signal). |
| 23 | Diffusion-Forcing pyramid schedule (lag 1) | Not finished: Δ +0.17 ± 0.40 after 6 scenes, stopped for time. |
| 46b | Forward-only stage jump from the images | **Δ +0.07 ± 0.06** (100 scenes, 9/86/5); +0.23 ± 0.20 in the 31 episodes where it fired. The only positive estimate of round 2, **not yet confirmed**. |

**Cell 7 is unchanged** (τ = 0.5 + bf16): no round-2 idea is confirmed better. The forward-only stage jump (46b) is the one candidate. Its switch is ready in `runs/dev/cells/r2_dev.py` (`phase_sync=True, phase_source="vision", phase_mode="behind"`). It should be confirmed on the untouched validation scenes 201–300 before it goes into cell 7.

## Summary of round 3 (2026-11-25)

Remaining ideas from `ideasToTest.md`, `ideasToTest_round2.md` and the teammate's PDF (*Box-aware verifier and search*). Training-free only, by decision. Short 32-episode screens first; only winners got longer trials. Details: "Round 3" at the end of this file.

**Result: cell 7 now stacks more boxes.** The new cell 7 (`final_C`) is the round-1 planner plus two image-triggered switches:
- the forward-only stage jump (46b);
- the PDF's stall escape: after 500 steps with no new box, send the wrist back to its start pose, then resume planning.

On 100 untouched validation scenes (201–300) it stacks **1.54 vs 1.39 mean boxes** for the old cell 7: **Δ +0.15 ± 0.06, 95% CI +0.03 … +0.28**. ≥2 boxes: 0.53 vs 0.41. Replan time 110 vs 103 ms (baseline 241 ms).

**What was tested:**

| Idea | Result |
|---|---|
| PDF C, stall escape to the start pose | **+0.095 ± 0.035** pooled over 200 episodes (CI +0.025 … +0.165). Roughly doubles how often a stalled episode places another box. **Kept.** |
| 46b, forward-only stage jump | +0.07 on two independent 100-episode sets; pooled +0.070 ± 0.040. **Kept.** |
| PDF O2, simulator oracle (diagnostic) | A *perfect* judge of the planner's own 16 candidates gains nothing measurable: +0.04 ± 0.21. The planner already takes 84% of the box progress available within 8 s. So the limit is the policy's proposals, not the selection; this also fails the PDF's gate for its learned verifier (option A). |
| PDF C variant: raise the hand instead | +0.00 ± 0.08. The start pose is what helps. |
| PDF D, stall guard; 56, hand-direction down-weighting | −0.09; −0.19. |
| 15, noise-space CEM; 35, noise-scale mixture; 21, exploration boost | −0.50; −0.34; −0.09. |
| 8, execute 2 blocks per replan | −0.34. |
| 11 further switches (scoring/proposal variants) | Implemented and crash-tested but not run (budget); listed with their configs. ~20 more ideas parked with evidence-based reasons. |

**Continue on:**
1. Tune the escape timer, earlier and stage-dependent (it first fires at a median step of ~800–1,100).
2. Tighten the estimate with another 100–200 episodes.
3. Larger gains need policy-side changes (teacher labels / DAgger), which are out of scope for this track.

## Summary of round 4 (2026-11-25/26, overnight)

Iterated on round 3's winner and combined the leftover ideas with the new cell 7: 19 screens of 32 episodes, cell 7 + one change each, plus control and ladder runs. Details: "Round 4" at the end of this file.

**Where we are.** On the same 100 validation episodes (scenes 101–200):

| Planner | Mean boxes |
|---|---|
| No planning | 0.97 |
| **Original baseline** | **1.46** |
| Old cell 7 (round 1) | 1.54 |
| **Cell 7 now** (stage jump + stall escape) | **1.70** |

- **Cell 7 vs the original baseline:** +0.24 ± 0.12 (95% CI +0.02 … +0.47).
- **Cell 7 vs the old cell 7:** confirmed on two scene sets; pooled **+0.155 ± 0.049** (95% CI +0.06 … +0.25, 200 episodes).

**One possible small gain, unconfirmed: the inverse-dynamics consistency penalty (idea 27) on top of cell 7.**
- It penalizes candidates whose imagined futures the world model's own inverse-dynamics head can't reconcile with their commanded actions.
- Screen: **+0.44 ± 0.18**, with every secondary signal improving.
- 100 episodes: **+0.18 ± 0.13** (CI −0.08 … +0.44). On the 68 episodes that played no part in choosing it, only **+0.06 ± 0.17**. The screen result was mostly the luck of picking the best of ~25 screens.
- Not harmful, possibly a small gain. Ready as `runs/dev/cells/final_D.py`. Run a fresh-seed confirmation (commands in "Round 4 conclusions") before changing cell 7.

**Everything else was neutral or worse:**

| Change on top of cell 7 | Δ |
|---|---|
| Escape timer 350 / 650 / boxes 1–2 only | −0.16 / −0.06 / −0.06 |
| Escape triggers: empty lift / lost box | −0.12 / 0.00 |
| At most one escape / no index reset | +0.03 / −0.06 |
| Go home after every placement | −0.31 |
| Latent-pull proposals | −1.19 |
| W_p = 2 / z-scored distance / reach cost | −0.41 / −0.28 / −0.78 |
| Pyramid / 5 Euler steps × 32 / antithetic noise | −0.62 / −0.28 / +0.03 |

**Lessons:**
- The escape is at a local optimum. Only the first escape pays, and only after a true stall.
- Changes that lean harder on the world model's ranking fail. The one that guards against its errors (idea 27) is at worst neutral.
- At 32 episodes, even a 2.4-SE screen can be luck. Confirm on episodes that played no part in choosing the arm.

## Summary of round 5 (2026-11-26)

**Cell 7 was unchanged in round 5:** stage jump + stall escape (`final_C`). *Round 6 then added the inverse-dynamics penalty at weight 1.0; see its summary.*
- On a fresh seed (seed 1, val 201–300) it averages 1.69 boxes.
- Its gain over the old cell 7 (+0.155 ± 0.049 pooled) stands from rounds 3–4.
- **Over the original baseline: +0.28 ± 0.08 pooled over 200 episodes** (bootstrap CI +0.13 … +0.44): +0.24 ± 0.12 on val 101–200 and +0.32 ± 0.11 on seed 1, val 201–300. That is 1.41 → 1.70 boxes on average.

**Idea 27 (inverse-dynamics penalty) at weight 0.5 showed no effect** (weight 1.0 was later confirmed in round 6).
- On 100 fresh seed-1 episodes: −0.05 ± 0.13.
- Pooled over all 168 episodes that played no part in choosing it: **−0.006 ± 0.10**.
- Round 4's +0.44 screen was selection luck.

**Other round-5 arms**, on fresh screen episodes (val 133–164) on top of cell 7:

| Arm | Δ |
|---|---|
| Penalty weight 0.25 / 1.0 | 0.00 / +0.16 (1.0 then **+0.29 ± 0.14 on 100 fresh seed-1 episodes**; replication running) |
| Penalty over the first 4 imagined blocks only (new) | +0.25 (then −0.17 ± 0.13 on 100 fresh episodes: dropped) |
| Anchored goal (57) | −0.03 |
| Idle-hand escape trigger (new) | −0.06 |
| 8 candidates instead of 16 | see the round-5 table |

All are within noise (SE 0.2).

**The main lesson of rounds 4–5:** a 32-episode screen can't detect the effects that remain (~0.1 boxes), and taking the best of many screens produces false winners. Any further idea needs ~200 fresh paired episodes before it can change cell 7.

## Summary of round 6 (2026-11-26)

**Cell 7 changed twice in round 6. It is now `final_F` = stage jump + stall escape + inverse-dynamics penalty 1.0 + coherence 1.0** (`runs/dev/cells/final_F.py`, 583 lines).

**Step 2 (evening): coherence with the previous plan at weight 1.0** (idea 31, BID-style backward coherence; on top of `final_E`).
- At each replan, add 1.0 × the z-scored mismatch between each candidate's first 4 blocks and the blocks the previously chosen chunk had lined up next, scaled by the cost spread. It favours continuing the current plan over switching to another one on world-model noise.
- Evidence (paired against `final_E` on the same episodes):

  | Set | Δ vs `final_E` |
  |---|---|
  | Seed 0, val 101–200 (the first 1.0 arm, run alongside weight 0.5) | +0.30 ± 0.15 |
  | Seed 1, val 201–300 (replication) | +0.22 ± 0.13 (2.20 vs 1.98 boxes) |
  | Seed 0, val 201–300 (replication) | +0.26 ± 0.13 (2.14 vs 1.88 boxes; +0.47 at 72 episodes, when it was promoted) |
  | **The two replications, 200 episodes** | **+0.24 ± 0.09, bootstrap 95% CI +0.06 … +0.42** |
  | All three sets, 300 episodes | +0.26 ± 0.08, CI +0.11 … +0.41 |

- Secondary signals on every set: ≥3 boxes 0.23–0.29 → 0.37–0.39, placements +0.18 to +0.29 per episode, grasp success 0.65–0.69 → 0.68–0.75.
- Weight 0.5 was only +0.045 ± 0.09 (200 episodes), so the useful range starts around 1. Coherence 2.0 and an 8-block overlap are being tested on top.
- Mechanism: it trims the policy's finger flip-flopping before grasps by a further ~8%, on top of the inverse-dynamics penalty's large cut (offline checks in "Round 6").
- No extra model calls. Checks: closed-loop action-identical to the dev arm (`cells/r6b_dev.py` + `coherence=1.0`) for 200 calls, plus 60 frame-stream steps (`harness/equiv_loop.py`, `equiv_check.py`); with every new switch off, `final_F` is identical to `final_E` (150 calls). Only cell 7 differs from git HEAD. The notebook runs end to end (`runs/r6-final-F-coh10/`, all cells clean). On its single demo scene: no planning 3 boxes, planner **1** (8.0 min). The GPUs were shared with four dev runs, so that one episode is not deterministic; `final_E` got 2 there under the same conditions. One scene says little next to 272 paired episodes; a rerun on idle GPUs is planned.
- **To go back to `final_E`:** `cd runs/dev && ../../.venv/bin/python harness/sync_cell7.py cells/final_E.py` (backup of the notebook before the change: `runs/dev/backups/colab.before_r6_finalF.ipynb`).
- `final_F` also carries the squeeze switches (`squeeze`, `sq_gate`, ...; off by default, tested and not adopted, see below).

**Step 1 (afternoon): `final_E` = stage jump + stall escape + inverse-dynamics penalty at weight 1.0** (idea 27; `runs/dev/cells/final_E.py`).
- Weight 1.0 was picked from round 5's 32-episode weight sweep. It was then confirmed on three paired episode sets that played no part in choosing it:

  | Set | Δ vs cell 7 (`final_C`) |
  |---|---|
  | Seed 1, val 201–300 | +0.29 ± 0.14 |
  | Seed 0, the 68 unscreened episodes of val 101–200 | +0.03 ± 0.18 |
  | Seed 0, val 201–300 | **+0.34 ± 0.14** (1.54 → 1.88 boxes) |
  | **Pooled, 268 episodes** | **+0.24 ± 0.09, bootstrap 95% CI +0.07 … +0.41** |

  The two replications run after it was picked give +0.21 ± 0.11 on their own.
- Secondary signals agree on both large sets: ≥3 boxes 0.19 → 0.29 and 0.12 → 0.30; placements +0.22 to +0.29 per episode; grasp success unchanged.
- Weight 0.5 (round 5) was −0.01 ± 0.10 on 168 fresh episodes, and weight 2.0 +0.19 ± 0.14 on seed 1. So the effect is not cleanly monotonic in the weight, and its true size is uncertain, plausibly +0.1 to +0.3 boxes.
- Cost: about 5–13% more agent time per episode (one inverse-dynamics pass over the 16 imagined chunks per replan).
- Checks: action-identical to the dev arm (`cells/r5_dev.py` + `inv_penalty=1.0`) for 60 replans; only cell 7 differs from git HEAD. The notebook runs end to end (`runs/r6-final-E-inv10/`: no planning 3 boxes, planner 2, with the GPUs shared by dev runs, so that single scene is not deterministic).
- **To go back:** `cd runs/dev && ../../.venv/bin/python harness/sync_cell7.py cells/final_C.py`.

**Cell 7 vs the original baseline (git-HEAD cell 7), measured head to head on the same paired episodes.**
- **Current cell 7 (`final_F`): +0.80 ± 0.08 boxes over 300 paired episodes, bootstrap 95% CI +0.65 … +0.95** (169/79/52), 1.34 → 2.14 boxes.
- `final_E`: +0.54 ± 0.08 over 300 (CI +0.39 … +0.69).
- `final_C`: +0.30 ± 0.07 over 300 (CI +0.17 … +0.43).

| Set (100 paired episodes each) | Original baseline | `final_C` (cell 7 after round 3) | `final_E` | **`final_F` (current cell 7)** |
|---|---|---|---|---|
| Seed 0, val 201–300 (`r6_orig_s0`; untouched by any screen) | 1.19 (≥2 0.31, ≥3 0.06) | 1.54 (+0.35 ± 0.12) | 1.88 (+0.69 ± 0.14) | **2.14 (+0.95 ± 0.14; ≥2 0.71, ≥3 0.36)** |
| Seed 1, val 201–300 (`r5_orig_s1`) | 1.37 | 1.69 (+0.32 ± 0.11) | 1.98 (+0.61 ± 0.13) | **2.20 (+0.83 ± 0.12; ≥3 0.37, all 4 0.13)** |
| Seed 0, val 101–200 (`r4_orig_base`) | 1.46 | 1.70 (+0.24 ± 0.12) | 1.77 (+0.31 ± 0.13) | **2.07 (+0.61 ± 0.14; ≥3 0.39, all 4 0.08)** |
| **Pooled, 300 episodes** | 1.34 | 1.64 (+0.30 ± 0.07) | 1.88 (+0.54 ± 0.08) | **2.14 (+0.80 ± 0.08, CI +0.65 … +0.95)** |

For reference, the policy without planning stacks ~1.0 (0.97 on val 101–200).

**New ideas in round 6** (each on 100 fresh paired episodes, or stopped early when clearly harmful):

| Idea | Result |
|---|---|
| Scoring horizon 8 blocks instead of 16 | **−0.42 ± 0.16** (53 episodes): the hand rushes. Harmful. |
| τ = 0.25 on top of the stage jump (τ = 0.5 was needed only for the freeze the jump now fixes) | **−0.07 ± 0.11**. The index is more often on the right stage (84% vs 78%), but boxes don't follow. Not adopted. |
| Coherence with the previous plan (idea 31, BID-style), weight 0.5 | +0.18 ± 0.11 on top of `final_C` (100 episodes), but on top of `final_E` only **+0.045 ± 0.09** (200 episodes: seed 0 −0.02 ± 0.13, seed 1 +0.11 ± 0.13; CI −0.13 … +0.23). All three sets pooled: +0.09 ± 0.07 (300 episodes, CI −0.05 … +0.23). At most a small gain; **not adopted**. |
| **Coherence, weight 1.0** (on `final_E`) | +0.30 ± 0.15 on the first set; **replications +0.24 ± 0.09** (200 episodes, CI +0.06 … +0.42). **Adopted: cell 7 = `final_F`.** |
| Grip squeeze after a visible hold (v1; v2 with a false-hold gate and a hand-back over the tower) | Grip +35 N as designed, but v1 −0.10 ± 0.10 (99 episodes) and v2 −0.07 ± 0.18 (48); drops don't fall. The force–drop link in the logs is not causal. **Closed.** |
| Finger-smoothness term (penalize finger-command swings) | Cuts flip-flopping far more than the other terms (4.3 → 2.5 flips before failed grasps). On top of `final_E`: **+0.22 ± 0.15** (100 episodes; it read 0.00 at 43). Being tested on top of `final_F`. |
| On top of `final_F` (vs the coherence-1.0 runs): coherence 2.0; coherence over the wrist commands only; coherence over 8 blocks; finger smoothness added | Coherence 2.0 −0.03 ± 0.13 (100). Wrist-only coherence −0.06 ± 0.13 vs all dims (100), i.e. +0.24 vs `final_E`, so the wrist part carries the gain. 8 blocks −0.25 ± 0.22 (40, stopped). **Finger smoothness added +0.22 ± 0.19** (64 of 100, stopped for time). None adopted; finger smoothness is the lead to confirm. |
| Holding → carry-subgoal jump; finger-flip rule; carry without planning | ruled out offline from the logs (see "Round 6") |

## How to run the notebook

1. **Free the GPUs.** Check `nvidia-smi`. If the Qwen LLM server is holding them, stop it with `systemctl --user stop qwen.service`. It comes back with `systemctl --user start qwen.service` and on every reboot.
2. **One-time setup (already done).** `bash scripts/setup.sh` builds `.venv` from the lock file and downloads the hand meshes. Then `.venv/bin/python -m pip install nbconvert ipykernel` so the notebook can run outside Colab.
3. **Edit cell 7, then run the notebook** from the repo root. It takes about 2 minutes:
   ```bash
   .venv/bin/jupyter nbconvert --to notebook --execute assignment/planning/colab.ipynb \
     --output-dir runs/<run-name> --output colab.executed.ipynb --ExecutePreprocessor.timeout=1800
   ```
   The executed copy, with all outputs and both videos, goes to `runs/<run-name>/` (git-ignored), e.g. `runs/idea01-skip-ahead/`. The timeout is per cell, in seconds; raise it for slower planners. The baseline run is in `runs/baseline-notebook/`.
4. **Read the result**, which is the table from cell 8:
   ```bash
   jq -j '.cells[8].outputs[] | select(.output_type=="stream") | .text | if type=="array" then join("") else . end' \
     runs/<run-name>/colab.executed.ipynb | tail -4
   ```

**Reading results**
- The notebook runs one scene (100038) twice: once with the policy alone ("no planning"), then with our planner.
- Runs on this machine are deterministic **when the GPU is not shared**. Unchanged code gives the identical result every time, so a different result comes from the code change. GPU 0 and GPU 1 give identical episodes. But while other GPU jobs run at the same time, an occasional episode takes a different path (seen on 2 of 8 checked scenes), so run the notebook with GPU 0 otherwise idle.
- Baseline here: no planning stacks **3** boxes and the planner stacks **1**. The notebook text says 1 and 2; those numbers came from the authors' GPUs. Rendered images differ by one brightness level on under 1% of pixels between GPUs, and that is enough to send an episode down a different path.
- One scene is one noisy sample, so a change can gain or lose a box by luck. Treat a single-scene win as promising, not proven.

## Dev harness: scoring a planner on many scenes

One scene can't separate ideas: the per-episode spread is about ±0.9 boxes. So every idea is also scored on validation scenes with a harness that runs **cell 7's code verbatim with a copy of cell 8's run loop** (same constructor arguments, environment settings and seeds). It changes no repo file. Everything lives in the git-ignored `runs/dev/`:

- `harness/nbeval.py`: the evaluator. `--source notebook` runs the current cell 7, `--source baseline` the committed (git HEAD) cell 7, or a `.py` file with a cell-7 variant. `--cfg '{...}'` adds keyword arguments to cell 8's constructor call. It writes one JSON line per episode to `results/<name>.jsonl`, and is resumable.
  ```bash
  cd runs/dev && ../../.venv/bin/python harness/nbeval.py --source notebook --first 0 --scenes 32 \
    --gpus 0,1 --workers-per-gpu 1 --out results/<name>.jsonl
  ```
- `harness/compare.py results/base_plan.jsonl results/<name>.jsonl`: a paired comparison on the common episodes. It prints the mean, Δ ± SE, wins/ties/losses, ≥k rates and P(2|1).
- `harness/stop_run.sh <name>.jsonl`: stops a run **including its worker processes**. Killing only the main process leaves orphaned workers that keep using the GPU.
- `harness/make_cell7.py` + `harness/sync_cell7.py` + `harness/run_nb.sh <run-name>`: build the cell-7 source for one idea, write it into the notebook (asserting that only cell 7 changes), and run the notebook into `runs/<run-name>/`.
- `harness/nb_batch.sh <spec>` / `harness/nb_single.sh <run-name> <cell.py>`: run the notebook for a list of ideas or one cell file. They freeze the dev workers on GPU 0 during each run so the notebook result is deterministic. `harness/nb_results.py <run-name>...` prints the table numbers.
- `harness/equiv_check.py A.py B.py '{cfg}'` feeds identical frames to two cell versions and reports the first differing step. `harness/time_step.py` times `agent.step()`.
- Agent versions: `harness/agent_v0.py`…`agent_v5.py` are the dev classes (all knobs). `cells/final_A.py` is exactly what is in cell 7 now. `cells/<run-name>.py` is the cell used for each notebook row.
- Validation: the harness reproduces the notebook exactly on scene 100038 (planner 1 box at step 297; no planning 3 boxes at steps 312/593/1133).
- Dev set: the first 32 validation scenes (sample seed 0) for screens. The final planner is checked on validation scenes 33–100, which no screen used, so choosing the winner can't flatter its score. All 100 are the scenes in the notebook's goals file. The paired SE is about ±0.25 boxes on 32 scenes and ±0.16 on 68.
- Speed on this machine: a baseline planner episode takes about 70 s of GPU time. Both GPUs report "HW Power Brake Slowdown" since boot (SM clock ~800–1600 MHz of 2100), so everything is slower than it should be. That's a hardware or PSU signal worth checking. CUDA MPS made throughput worse here, so each GPU is simply time-shared.

## The only thing we change

**Only `GoalPlanningAgent` in cell 7 of `assignment/planning/colab.ipynb`. Nothing else may be changed.**

- Keep its interface:
  - `reset(goal_frames, init_frame, seed)`
  - `step(frame)`, returning a `(5, 25)` float32 array in `[-1, 1]`
  - the `self.index` attribute, which cell 8 reads
- It may only use the camera frames and subgoal images it is given, never the simulator's state.
- Everything else stays fixed:
  - Every other cell, including cell 8's run loop and the arguments it passes (`candidates=16, generate=16, execute=1, tau=0.25`). Make setting changes inside the class, e.g. in `__init__`.
  - The downloaded world model, policy, and subgoal files.
  - The rest of the repo, including `assignment/training/planning/agent.py`. Its `LatentPolicyAgent` is the no-planning baseline that our class inherits from. Cell 7 defines its own copy of the planner, so edits to `agent.py` wouldn't reach the notebook anyway.

## What was tried already and its result

Add one row per idea run; idea numbers refer to `ideasToTest.md`. The no-planning run doesn't use our class, so it should always stay at 3 boxes. If it changes, something other than the planner changed.

The three number columns are the notebook run (scene 100038). That scene says little about the ideas: bf16 alone already gives 3 boxes there. The dev-set result in Notes is what separates ideas. Dev result files are in `runs/dev/results/`: `base_plan`, `base_noplan`, `s1_bf16_only` (control), `s2_pursuit_final`, `s3_pursuit_path`, `s4_tau05`, `s5_tau05_path`, `s6_tau05_warm`, `s12_warm`, `s7b_stall`, `s8b_abstain`, `s9b_mc4`, `s10_n64`, plus `ho_final_A` / `ho_bf16` for the held-out check.

| # | Idea | What changed in `GoalPlanningAgent` | Planner boxes | No-planning boxes | Planner min | Notes |
|---|---|---|---|---|---|---|
| 0 | Baseline | Nothing | 1 | 3 | 1.2 | 2026-11-23. Reference for every later row. Dev: 1.38 mean boxes on the 32 screening scenes (no planning: 1.06). |
| eng. | bf16 policy sampler | Run `policy.sample` under bf16 autocast (the baseline samples in float32) | 3 | 3 | 1.0 | `runs/idea-bf16-sampler/`. Sampling is ~4× faster (16 candidates: 209 → 54 ms per replan), with a 1.3% relative difference in the sampled actions. Dev: Δ +0.22 ± 0.19 (32 scenes, 13/11/8); held-out Δ +0.06 ± 0.15 (68 scenes). Neutral on boxes. **Kept** for speed. It is also the control for every later row. |
| 1–2, 30 | Pursuit / skip-ahead tracking + terminal cost | Localize on the subgoal path (window, ×2 rate limit, clock cap), aim one interval ahead | 0 | 3 | 0.9 | `runs/idea02-pursuit-final/`. Dev: Δ −1.00 ± 0.58 vs baseline (6 scenes, stopped early). The target raced ahead on look-alike subgoals; in 100038 it reached subgoal 14 although box 1 was never placed. |
| 1–2, 5 | Pursuit tracking + time-aligned path cost | As above, but score all 16 imagined latents against the interpolated subgoal path | 2 | 3 | 0.9 | `runs/idea02-pursuit-path/`. Dev: Δ −0.80 ± 0.58 (5 scenes, stopped early). |
| 4 | **τ = 0.5 (final planner)** | Switching threshold 0.5 instead of cell 8's 0.25, + bf16 sampler | **3** | 3 | **0.9** | `runs/final-tau05-bf16/`, now in cell 7. Dev: Δ **+0.28 ± 0.27** vs baseline (32 scenes, 14/9/9); +0.06 ± 0.22 vs the bf16 control. Episodes reaching ≥1/≥2/≥3/4 boxes: 29/13/9/2, vs 27/13/4/0 for the baseline and 30/14/7/0 for the bf16 control. **Held-out (68 new scenes): Δ +0.06 ± 0.15 vs baseline, +0.00 ± 0.13 vs bf16 control**, so the third-box gain did not replicate. Held-out result in "Final planner" below. |
| 4 + 5 | τ = 0.5 + path cost | Final planner + time-aligned path cost | 2 | 3 | 0.9 | `runs/idea05-tau05-path/`. Dev: Δ −0.69 ± 0.33 vs bf16 control (13 scenes, 2/4/7). **Harmful.** |
| 4 + 7 | τ = 0.5 + warm start | Final planner + incumbent plan (Diffusion-Forcing inpainted tail, guard 10%) | 2 | 3 | 1.2 | `runs/idea07-tau05-warm/`. Dev: Δ −0.22 ± 0.46 vs bf16 control (9 scenes, stopped early). |
| 7 | Warm start | bf16 + incumbent plan with a 10% guard, baseline tracker | 2 | 3 | 1.2 | `runs/idea07-warm/`. Dev: Δ −0.19 ± 0.26 vs bf16 control (16 scenes, 4/5/7); it read +0.22 at 9 scenes. Not helpful. |
| 3 | Stall release | bf16 + advance after 24 calls farther than 1.3·gap from the subgoal | 3 | 3 | 0.9 | `runs/idea03-stall-release/`. Dev: Δ −0.08 ± 0.08 vs bf16 control (12 scenes, 0/11/1). It fired in 7/12 episodes, but only around steps 975–1225, too late to add a box. |
| 13 | Abstain when the target is out of reach | bf16 + execute the policy's own sample after 24 calls farther than 1.5·gap | 3 | 3 | 1.0 | `runs/idea13-abstain/`. Dev: Δ −0.08 ± 0.08 vs bf16 control (12 scenes, 0/11/1). It fired in 3/12, late. |
| 14 | MC-dropout scoring | bf16 + mean cost over 4 dropout rollouts per candidate | 2 | 3 | 1.0 | `runs/idea14-mc-dropout4/`. Dev: Δ −0.44 ± 0.25 vs bf16 control (18 scenes, 2/8/8). Not helpful. |
| 6 | 64 candidates | bf16 + 64 candidates (about the baseline's time per replan) | 1 | 3 | 1.4 | `runs/idea06-64-candidates/`. Dev: Δ −0.25 ± 0.37 vs bf16 control (12 scenes, 5/2/5; stopped). No sign of a gain. |
| 17 | z-scored latent metric | (offline only) | – | – | – | Replayed on 41 closed-loop traces, it made subgoal tracking no more box-aware than raw L2 (τ = 0.5: 6.5% vs 2.0% "behind" calls), so it was not run. |
| 25 | CUDA graphs / MPS | (benchmark only) | – | – | – | Graphs gave 1.1× (sampler) and 1.5× (rollout) on this throttled GPU; MPS lowered throughput. Not used. |

## Final planner of round 1 (cell 7 until 2026-11-25)

*Superseded: cell 7 now holds the round-3 planner (this one plus the stage jump and the stall escape). See "Final planner of round 3" at the end.*


`GoalPlanningAgent` in cell 7 is the baseline loop plus two changes. Both are keyword arguments with the baseline value documented in the docstring:

1. **`switch_tau=0.5`**: switch to the next subgoal once `||z − g_m||² < 0.5·gap_m` (the baseline uses cell 8's 0.25).
2. **`bf16_sampling=True`**: the policy sampler runs under bf16 autocast, about 4× faster. On GPUs without native bf16 (e.g. a Colab T4, where autocast would mean float16) it falls back to float32.

**Compute:** `agent.step()` takes **106 ms per replan vs 241 ms for the baseline** (2.3× faster). This is the median over 55 replans on the same frames, on an otherwise idle A5000 (`runs/dev/harness/time_step.py`). Adding 4-way MC dropout would cost 117 ms.

The cell also contains the other tested mechanisms as switches that are off by default: stall release, path cost, warm start, `n_candidates`, MC dropout. Changing their defaults in `__init__` reproduces those rows of the table (cell 8's call can't pass them). With every switch at its baseline value, the class gives action-for-action the same episode as the committed baseline (checked on 40 closed-loop blocks of scene 100038: identical md5 of the actions).

**Held-out check (68 scenes never used for screening: validation scenes 33–100, sample seed 0, finished 2026-11-23 21:29):**

| Planner | Mean boxes | Δ vs baseline (paired) | ≥1 / ≥2 / ≥3 / 4 boxes |
|---|---|---|---|
| Baseline (committed cell 7) | 1.50 | – | 59 / 32 / 9 / 2 |
| bf16 sampler only | 1.56 | +0.06 ± 0.15 (20/26/22) | 60 / 33 / 11 / 2 |
| **Final planner (τ = 0.5 + bf16)** | **1.56** | **+0.06 ± 0.15** (23/21/24), 95% CI −0.24 … +0.36 | 60 / 34 / 10 / 2 |

Final vs the bf16-only control: +0.00 ± 0.13 (19/30/19). Over all 100 dev scenes (screen + held-out; the screen half was used to pick the winner, so this is slightly optimistic): final 1.59 vs baseline 1.46, Δ +0.13 ± 0.14. Files: `runs/dev/results/ho_final_A.jsonl`, `ho_bf16.jsonl`, `base_plan.jsonl`.

**Verdict.**
- The final planner stacks **the same number of boxes as the baseline within noise**, and replans **2.3× faster**.
- The third-box effect that τ = 0.5 showed on the 32 screening scenes (9 vs 4 episodes with three boxes) **did not replicate** on the held-out scenes (10 vs 9).
- τ = 0.5 does remove the measured index freeze. The subgoal index ends 55% of the way through the sequence on average, vs 36% for the baseline. That just doesn't turn into more boxes at this sample size.
- No idea tried here produced a statistically confirmed increase in boxes. The baseline planner is already about +0.3 boxes better than no planning on these scenes (+0.31 ± 0.19, 32 scenes), and the remaining failures (box 2+, box-order conflicts) are not ones the subgoal rule, cost shape or candidate count could fix.

## Findings

Dev numbers are paired against the baseline planner on the same scenes and seeds. "Δ" is the mean difference in boxes, ± its SE. One run per scene gives a paired SE of about ±0.25 at 32 scenes. Readings swing a lot below ~30 scenes: τ = 0.5 read −0.46 at 13 scenes, +0.04 at 25 and +0.28 at 32. Every bf16 variant is also compared with the bf16-only control, which shares its sampler numerics and therefore diverges from it later (more ties, smaller SE).

**1. Why the baseline stalls (measured on traced runs, not assumed).** The subgoal index freezes because the policy never gets within `τ·gap` of the scripted frame around a placement. In every traced stall, the closest the agent got to the frozen subgoal was 1.4–2.6× the threshold. Example: scene 100057 places box 2 at step 693, but the index stays on subgoal 7 ("box 2 being lowered") for the remaining ~1,100 steps. The planner keeps steering back toward a configuration that is already in the past, and box 3 never comes. Consecutive-subgoal gaps vary about 9× (squared L2 of 15–136), so a fixed `τ = 0.25` is very strict in slow phases.

**2. τ = 0.5 removes the stall, but the gain in boxes did not hold up on new scenes.** Replayed on the baseline traces, τ = 0.5 cut the calls where the target sits behind an already-finished placement from 11% to 0%, while racing ahead of the real box count on only 3–4% of calls. In closed loop (32 scenes), boxes 1–2 are unchanged: ≥1 box in 29 episodes and ≥2 in 13, vs 27 and 13 for the baseline and 30 and 14 for the bf16 control. On the screen, the gain was the third and fourth box: 9 episodes reached three boxes (baseline 4, bf16 control 7), and 2 stacked all four (both references: none). On the 68 held-out scenes this disappeared: 10 vs 9 episodes with three boxes, Δ +0.06 ± 0.15 overall. So the screen result was most likely noise, or an effect too small to measure here. Stall release and abstain target the same stall but fire only after the agent has hovered far from the subgoal for 24 calls, which happens around steps 975–1225: too late to add a box.

**3. The latent is dominated by the hand, so lenient tracking races ahead.** The hand goes through similar poses for every box. For half of the subgoals, a non-adjacent subgoal is closer than 0.3× the subgoal's own gap. Retrying box 1 therefore looks like "doing box 2" in latent space. Pursuit / skip-ahead trackers (ideas 1–2, 30) followed those look-alikes: in scene 100038 the target reached subgoal 14 although box 1 was never placed (Δ −1.00 ± 0.58). τ = 0.5 stays safe because it only ever checks the *next* subgoal, never a window ahead.

**4. Changing the cost shape hurt.** The time-aligned path cost (idea 5: all 16 imagined latents against the interpolated subgoal path) scored Δ −0.69 ± 0.33 vs the bf16 control. Likely reasons, not verified here: interpolated latents are not real states, and the extra terms dilute the one comparison that matters, where the chunk ends.

**5. More candidates, averaged scores and plan commitment did not show a gain.** With 64 candidates (affordable at the baseline's time per replan thanks to bf16): Δ −0.25 ± 0.37 (12 scenes). MC-dropout scoring with 4 rollouts: −0.44 ± 0.25 (18 scenes). A likely reason, not verified here: picking the best of many noisy world-model scores mostly picks the noise (the "winner's curse" warned about in `ideasToTest.md` §2.6). Warm start (committing to the previous plan unless a fresh candidate is 10% better) did not help either: −0.19 ± 0.26 (16 scenes).

**6. Box-order conflict, a failure mode no subgoal rule fixes.** In scene 100038 the reference's box 2 is the blue box, but the policy goes for the other orange box. The baseline planner then spends ~1,000 steps scoring candidates against "blue box being placed", fighting the policy's own choice. The policy alone stacks 3 boxes there; the baseline planner stacks 1. The subgoal images encode one box order, and the planner has no way to accept a different but equally good one.

**7. Compute.**
- The bf16 sampler is the only free speedup: 4× on sampling and 2.3× per replan overall (106 vs 241 ms). On the notebook scene the whole planner episode takes 0.9 vs 1.2 min, because physics and rendering don't change.
- CUDA graphs gave 1.1–1.5× on this throttled GPU, so the work is compute-bound, not launch-bound.
- MPS reduced total throughput.
- Both A5000s report "HW Power Brake Slowdown" since boot, which caps the clocks. Fixing that (PSU / PCIe power) would speed up every run on this machine.

## Conclusions and what to try next

**What ended up working.**
- **bf16 policy sampling:** replanning is 2.3× faster (106 vs 241 ms), with no measurable change in boxes (held-out Δ +0.06 ± 0.15). It is free compute for whatever comes next.
- **τ = 0.5 subgoal switching:** it fixes a real, measured pathology. After a placement the baseline's subgoal index froze on a finished subgoal for the rest of the episode; with τ = 0.5 the index keeps advancing. On new scenes this did not translate into more boxes (+0.00 ± 0.13 vs its bf16 control).

**What did not.** Lenient or skip-ahead tracking, path costs, stall release, abstaining, MC dropout, 64 candidates and warm start (see the table). The likely reasons, from the traces:
1. The latent is dominated by the hand, so trackers can't tell "retrying box 1" from "doing box 2".
2. The remaining failures are physical: placing box 2 and later boxes, and box-order conflicts with the scripted subgoals. Neither a subgoal rule nor a different ranking of the same 16 policy samples changes those much.

**Next steps if more time is spent on this track:**
1. **Use the freed compute for lookahead, not more samples.** A second chunk imagined from the end of each first chunk (idea 22) or a small beam over chunk sequences (idea 41) would let the planner see the box-1 → box-2 transition. The risk is world-model drift past 16 blocks.
2. **Handle box-order conflicts.** Detect when the policy is working on a different box than the subgoal images show (the subgoal stays far while the policy's samples agree with each other), and stop steering until they agree again. "Abstain" was a first, too-late version of this.
3. **Measure before tuning.** At ±0.15 boxes per 68 scenes, effects of 0.1–0.2 are invisible. Confirming one would take several hundred episodes per arm (e.g. 100 scenes × 3 seeds: about 1.5 h per bf16 arm and 3 h for the float32 baseline on this machine).
4. **Fix the GPUs' "HW Power Brake Slowdown"** (PSU / PCIe power). The SM clock sat at roughly 40–80% of its 2100 MHz maximum throughout these runs, which slowed every experiment.

## Round 2 (2026-11-24): diagnose first, then test

Idea numbers 49–72 refer to `ideasToTest_round2.md`; 1–48 to `ideasToTest.md`. Control = the current cell 7 (`final_A`: τ = 0.5 + bf16).

### Setup

- **Fresh scenes.** All round-2 arms run on validation scenes 101–200 of the 300-scene goals file (index 100–199, sample seed 0), which no earlier run touched. Scenes 201–300 stay unused for a final confirmation.
- **Control on these scenes:** 1.54 ± 0.09 mean boxes (≥1/≥2/≥3/4: 0.88/0.49/0.15/0.02, P(2|1) 0.56). `runs/dev/results/r2_ctrl.jsonl`.
- **Privileged logging, analysis only.** `nbeval.py --privlog` stores every step's object state (pose, contacts, support) and labels events with the repo's own `signals.events()` (grasp attempt, lift, grasp failure, placement, drop, collapse). The agent never sees any of it. `--frame-scenes` also saves the live frames of chosen scenes, which were used to check the image cues against the truth.
- **New dev class** `runs/dev/cells/r2_dev.py`: the final cell plus off-by-default switches. With all switches off it gives action-for-action the same episode as cell 7 (`equiv_check.py`).

### Diagnosis: where the remaining boxes are lost (control, 100 episodes)

Tools: `harness/taxonomy.py`, `grasps.py`, `fail_kinds.py`, `after_fail.py`, `attempts.py`.

1. **The world-model latent hardly sees the boxes.** Swapping two box colours in a subgoal image moves the 192-D latent by 0.2% of a subgoal gap (median; `diag_recolor.py`). Erasing the box held in the hand moves it by 0.6% (`diag_erase.py`). Candidate costs at one replan differ by far more. So the L2 planner cannot tell a successful grasp from an empty hand, or which box is held. This explains why round 1's scoring and tracking tweaks were neutral, and it rules out idea 51 (recoloured goal images).
2. **Grasps.** Real grasp attempts succeed 70% of the time (after removing a labeler artifact, see below). Boxes still at their start position: 79%; boxes that were dropped earlier: 16% upright, 36% tipped. With no planning, boxes at their start position: 66%. So the planner already helps grasps.
3. **After a failed grasp the hand rises ~27 cm within 50 steps and heads on as if carrying.** The policy does the same with no planning. The next attempt comes a median 180 steps later, and about half of the failures are never retried. At the moment of failure the active subgoal is usually already a carry/place subgoal (70%).
4. **Drops are mid-air slips** (73% with the box more than 5 cm up), mostly of tall, wide boxes (about 60% of their carries end in a drop). Wrist speed and jerk before a drop equal those of successful carries, so "carry more gently" ideas (61, 69) have nothing to act on.
5. **Release geometry.** A box released within 3 cm of the tower-top centre grows the tower 92–100% of the time, and never beyond 3 cm. But most drops happen far from the tower (median 24 cm), so centring (idea 50) has little to fix.
6. **Stuck episodes are idle, not busy.** Episodes stuck at 1 box still had a median 1,474 steps left after their box, enough for 3–4 more reference cycles. They made only ~1.3 grasp attempts in that time. Meanwhile the subgoal index sat on one subgoal for a median 815 steps, even with τ = 0.5. Over all steps of all episodes, the active subgoal belonged to a later stage of the reference than the agent's real stack 32% of the time, and to an earlier one 5%. Grasp attempts made while the index was ahead succeeded 37%, vs 78% when aligned.
7. **The planner does not fight the policy on other boxes; it helps when the agent follows the reference.** Policy alone on the same 100 scenes: 0.97 mean boxes, so the final planner adds +0.57 ± 0.11 here (`results/r2_noplan.jsonl`). The planner makes the reference's first box the first one lifted 77% of the time vs 51% without planning. For box 2 and later, attempts on the reference's next box succeed 0.69 with the planner vs 0.53 without. Attempts on a different box succeed 0.48 vs 0.47, so the subgoal pull does not hurt them. "Stop steering during a box-order conflict" would therefore only remove help.
8. **Labeler artifact.** `signals.events()` sometimes opens a new "grasp attempt" while the fingers still touch a box that was just set down. That loses the placement event and logs a fake grasp failure (8 of 95 failures). `attempts.py` filters these out.

### What was tried in round 2 and its result

The three number columns are the notebook run (scene 100038, `runs/<run-name>/`); as before, one scene says little. The closed-loop result in Notes is paired against the control on the 100 fresh scenes (`runs/dev/results/r2_*.jsonl`).

| # | Idea | What changed in `GoalPlanningAgent` | Planner boxes | No-planning boxes | Planner min | Notes |
|---|---|---|---|---|---|---|
| 52 | Clipping audit | (offline) | – | – | – | 0.01% of sampled action entries exceed [−1, 1], none on the wrist. Scoring the clipped chunk instead changes the chosen candidate in 0.2% of 960 real states. The world model was also finetuned on unclipped sampled chunks, as the planner uses them. **Irrelevant; not run.** (`diag_clip.py`) |
| 51 | Recoloured goal for an alternate box order | (offline) | – | – | – | The latent barely registers box colour (0.2% of a gap), so a recoloured goal can't change the planner's choice. **Ruled out; not run.** |
| 49 | Rank first blocks by their mean result over 3 shared-noise futures | Top-4 candidates by cost. For each, 3 fresh 15-block policy continuations from the predicted latent after its first block, with the same noise for all 4. Execute the first block with the lowest mean terminal cost (`futures=3`). | 2 | 3 | 1.5 | `runs/r2-49-futures/`. The chosen candidate's ordinary rank was uniform over 0–3 (2097/1922/1977/1827 of 7,823 replans), so the choice is essentially random among the top 4. The 3 futures of one first block differ far more (std 4.07) than the mean costs of different first blocks (0.91). The first block barely affects the 8-s outcome; separating them would take ~25× more futures. Closed loop: Δ −0.05 ± 0.26 (22 scenes, 7/6/9), at 1.8× the control's compute. **Stopped; not supported.** |
| 53/60 | Empty-lift recovery from the images | `regrasp`, `regrasp_return` (development notes below) | 3 | 3 | 1.0 | `runs/r2-53-regrasp/`. It fires after ~40% of real failed grasps (6 of 13 in a checked subset) and, after the fixes, not during real lifts. But it changes nothing. Over 100 scenes: lifts 1.96 vs 2.04 per episode, placements 1.39 vs 1.41, drops 0.46 vs 0.51, grasp success 0.68 vs 0.70. Mean boxes 1.54 vs 1.54, **Δ 0.00 ± 0.06** (11/80/9); ≥1/≥2/≥3/4 0.89/0.52/0.10/0.03 vs 0.88/0.49/0.15/0.02. It needs 2.2× the control's agent time per episode, mostly the image work at 16 workers (~10 ms per replan alone). **Not supported.** (`results/r2_r1v3.jsonl`) |
| 46 | Stage-consistent subgoal index, **oracle state** (headroom test) | `phase_sync` with the dev-only `--oracle` (true stack size, gripped box, reference timing) | – | – | – | Can't run in the notebook (needs privileged state). **Δ −0.35 ± 0.15** (34 scenes, 5/13/16): even a correct index hurts; see below. The image-only version was stopped. |
| 35 | Initial-noise scale mixture | 8 candidates from noise × 0.7, 8 from noise × 1.0 (`noise_scales`); no extra compute | 4 | 3 | 0.9 | `runs/r2-35-noise-mix/`. **Not finished:** Δ 0.00 ± 0.35 after 12 scenes (3/5/4); stopped to wrap up. The notebook's 4 boxes is one scene. (`results/r2_n35.jsonl`) |
| 23 | Diffusion-Forcing pyramid schedule | `lag = 1` in the policy sampler (`pyramid_lag=1`): block i trails block i−1 by one Euler step; 2.5× sampler cost | 2 | 3 | 1.3 | `runs/r2-23-pyramid/`. **Not finished:** Δ +0.17 ± 0.40 after 6 scenes; stopped to wrap up. (`results/r2_p23.jsonl`) |
| 46b | Forward-only stage jump from the images | If the tower visibly holds more boxes than the active subgoal's stage, jump the index forward to that stage's nearest approach subgoal; never back, no cap (`phase_sync=True, phase_source="vision", phase_mode="behind"`) | 3 | 3 | 0.9 | `runs/r2-46b-forward-jump/`. Mean boxes 1.61 vs 1.54, **Δ +0.07 ± 0.06** (100 scenes, 9/86/5). ≥1/≥2/≥3/4: 0.87/0.51/0.19/0.04 vs 0.88/0.49/0.15/0.02; lifts 2.10 vs 2.04 per episode. Fired 36 times in 31 episodes, all after a placement; there Δ +0.23 ± 0.20 (9/17/5). The other 69 episodes are exact ties. About 1.2 SE, so **promising but unconfirmed**. Agent time 84 vs 71 s per episode (image work only, no extra model calls). (`results/r2_behind.jsonl`) |
| 50, 61, 62, 69, 71 | Centre the carried box; brake/smooth the carry; gate the release; deadline-aware box choice | (not run) | – | – | – | The diagnosis left little for them to fix. Releases within 3 cm already succeed 92–100%, and most drops happen far from the tower. Drops don't follow faster or jerkier carries. Stuck episodes had ~1,470 steps left, so time isn't binding. |
| 22/41 | Second-chunk lookahead / beam | (not run) | – | – | – | The idea-49 measurements show the 8-s terminal cost is dominated by continuation noise; a longer imagined horizon adds more of it (plus world-model drift past 16 blocks). |
| 3/13 (re-check) | Abstain or release when the index stalls | (offline) | – | – | – | A plain "index unchanged for 200 steps" trigger fires in 98/100 control episodes (first at a median step of 582), so stalls can't be told apart from normal slow progress this way. |

### Two image-based mechanisms built in round 2 (development notes)

Both live in `runs/dev/cells/r2_dev.py` behind switches. The image cues are plain HSV thresholds on the two camera views: white hand, saturated orange/blue/purple boxes, green goal zone; connected components via `scipy.ndimage`, a declared repo dependency. They take ~10 ms per frame on the CPU.

**A. Empty-lift recovery (`regrasp`, `regrasp_return`; ideas 53/60 in spirit).**
- *Grasp moment:* the hand touches a box that is still at its start position, in both views. The subgoal index at that moment is remembered.
- *Empty lift:* afterwards the hand rises ≥ 8 px in both views while that box is still at its start position and clear of the hand in both views, for 3 calls. The index is then set back (at most 2 subgoals) and held there.
- *Return:* while the index is held, one extra candidate moves the wrist back by the agent's own issued wrist increments since the grasp moment, to 2 cm above it. The world model scores it like the others.
- Checked offline against privileged lift labels on saved frames (`replay_regrasp.py`): it fires after ~40% of real failed grasps, never during real lifts, and a few times after aborted approaches.
- Two versions failed and were fixed before the full run:
  - v1 also reopened the fingers and used a looser "box still there" test. During a real lift the fingers hid the top of the box, the test misfired, and the return dropped the box (scene 101123: 0 boxes vs 1).
  - v2 kept offering the return after the wrist was back. As a "hold still" chunk it beat every policy sample against the grasp subgoal, so the hand froze above the box and no new attempt followed.
  - v3 (final) moves only the wrist and hands control back to the policy once the wrist is within 1.5 cm.

**B. Progress-synced subgoal index (`phase_sync`; idea 46 in spirit).** It keeps the index inside the stage of the reference that matches the stack really built, instead of letting hand-pose matching race ahead or freeze. First tested with an **oracle** as a headroom check. The harness's dev-only `--oracle` flag passes the true stack size, a "box gripped and moved" flag and the reference placement times; the agent can never use these. If even the oracle doesn't help, the image version won't.
- v1 (react to the raw signals at once) flickered: the true stack count drops whenever the hand touches the tower, so the index jumped back to box 1.
- v2 added debouncing, but it confined the index to the approach subgoals until the box had visibly moved. That held the target at a hover-above-the-box pose and slowed the grasp of box 2 (grasp success 0.54 vs 0.60 on the same scenes; Δ −0.17 ± 0.21 at 12 scenes, stopped).
- v3 (final) intervenes only in the measured failure cases:
  - jump forward when the stack grew but the index is still before that placement;
  - rewind when the index is in a later stage than the stack;
  - go back to the approach part after a held box was lost without a placement.
  - Normal tracking is unchanged, except that it can't pass the end of the current stage.

**Result of B with perfect information (oracle v3, dev-only):** Δ **−0.35 ± 0.15** vs control (34 scenes, 5/13/16), significantly worse. ≥2 boxes 0.44 vs 0.62, ≥3 0.03 vs 0.15. On the same scenes it made fewer lifts (66 vs 76) and fewer placements (46 vs 56), and held boxes at the tower longer before releasing (mean 230 vs 175 steps per episode). So even a *correct* stage-consistent index hurt. The control's free-running τ index, which passes the placement subgoal as the hand arrives and is often "ahead" of the true stack, evidently gives useful guidance; the release cue is one example. Keeping the index honest takes that away. The image-only version (same rules, noisier state; the image stack count agreed with the true count on 90.6% of steps after debouncing, the reference stages on 77% of subgoals) was stopped before it finished, because it can only do worse than its oracle. (`results/r2_ps3_oracle.jsonl`; earlier versions `r2_ps2_oracle_capA.jsonl`, `r2_ps_oracle_v1_nohyst.jsonl`)

**Why the oracle sync hurt** (same 34 scenes):
- It made fewer grasp attempts: 95 vs 110.
- After box 1, 7 episodes never tried another grasp, vs 2 for the control.
- Most of its actions (103 in 34 episodes) were rewinds of the target to the approach part of the current stage after a held box was lost.

Together with the empty-lift recovery's null result, the pattern is consistent: **sending the subgoal index backwards hurts or does nothing; this planner works best when the index keeps moving forward**, even past the stage the stack has really reached.

### Forward-only stage jump from the images (46b), running at the end of the session

`phase_sync=True, phase_source="vision", phase_mode="behind"`: the only rule kept from B is "jump forward". If the tower visibly holds more boxes than the stage of the active subgoal (debounced image stack count), the index jumps to the nearest approach subgoal of the matching stage. There's no cap and no rewinds, and normal τ tracking is unchanged. No extra model compute (~10 ms of image work per replan).

It targets the frozen-index episodes, where the agent has placed a box but the index never passes the reference's placement subgoal (7 of 86 episodes that stopped short in the control; e.g. scene 102031 held subgoal 2 for ~1,480 steps).

- **Smoke test** on two such hand-picked scenes: 102031 got 4 boxes (control 1) and 101995 got 2 (control 1). These scenes were chosen because the mechanism targets them, so this says nothing about the average.
- **100-scene run (finished):** mean boxes **1.61 vs 1.54, Δ +0.07 ± 0.06** (9/86/5). The jump fired in 31 episodes (+0.23 ± 0.20 there); the other 69 are exact ties because nothing differs until a jump. Reaching 3 boxes: 0.19 vs 0.15; all 4: 0.04 vs 0.02. This is the only positive estimate in round 2, at ~1.2 SE.
- **Next step:** confirm on validation scenes 201–300, which no run has used. That takes about 70 min on this machine: the control plus this arm, 100 scenes each, with `--first 200 --scenes 100`. Only then put it into cell 7 (`mkcell.py` bakes the switches into the `__init__` defaults).

### Round 2 conclusions and what to try next

1. **The binding limit is the world-model latent, not the planner's rules.** It encodes the hand and almost nothing about the boxes. So the L2 planner can only steer the hand along the reference trajectory, and it helps only when the agent is handling the same box as the reference. Every latent-side change tried in two rounds (scoring, tracking, candidate count, dropout, warm start, first-block futures) was neutral or worse.
2. **Image cues are reliable** (stack count from tower height ~96% on clear frames; empty-lift detection with no false triggers during real lifts after the fixes). But **using them to pull the subgoal index back did not help**, even with perfect information.
3. **The one positive lead is forward-only.** Jumping the index ahead when the images show a new box (46b) gave +0.07 ± 0.06. Confirm it on scenes 201–300.
4. **Promising, untested directions:**
   - Use image cues to **score candidates** rather than to move the index, e.g. a per-episode map from latent to hand image position so candidates can be compared on box-relative geometry.
   - **Box-aware subgoal retrieval:** when the agent heads for a different box than the reference, use the reference subgoals where that box is grasped. The planner currently helps only reference-box grasps (+0.16 grasp success); on other boxes it does nothing. Estimated ceiling about +0.07 boxes.
   - Finish 35 (noise-scale mixture) properly; it is free in compute.
5. **Statistics.** At 100 paired scenes the SE is ±0.06–0.10 when trajectories diverge early, and smaller when a mechanism rarely fires (many exact ties). Effects under ~0.1 boxes stay invisible. Confirm any winner on validation scenes 201–300, which are still untouched.

## Round 3 (2026-11-25): every remaining idea, plus the teammate's PDF

Sources: `ideasToTest.md` (ideas 1–48), `ideasToTest_round2.md` (49–72), and the teammate's PDF *Box-aware verifier and search: experiment plan for the planning track* (options A–D, tests E0/T0/O1/O2/E1/E2). Control = the current cell 7 (`final_A`: τ = 0.5 + bf16).

### Scope (user decisions, 2026-11-25)

- **Training-free only.** Nothing fitted goes into cell 7. So the PDF's option A (learned box-progress verifier), option B (teacher-agreement head), their data tests E0/E1/E2, the teacher oracle O1, policy retraining, and ideas 43/44 are out of scope. The PDF's **simulator oracle O2** still runs, as a dev-only diagnostic. It measures how much *any* verifier could gain by picking among the planner's own 16 candidates.
- **Broad, short screens first** (~5 h budget). Longer trials only for ideas that show an immediate gain.

### Protocol

- **Screen:** 32 episodes per arm, val idx 100–131 (scenes 101–132), sample seed 0. Paired against the round-2 control on the same episodes (`results/r2_ctrl.jsonl`, same code as cell 7). At this size the paired SE is ~0.2 boxes when trajectories diverge early, and less for mechanisms that fire rarely (exact ties until the first firing). Secondary signals from the privileged event log (lifts, placements, grasp success, P(2|1)) help read small screens.
- **Promote** an arm whose Δ is clearly positive and whose secondary signals agree: 100 episodes (idx 100–199), then confirmation on idx 200–299.
- **Confirmation set** idx 200–299 seed 0. Its control is `results/r3_ctrl200.jsonl`, run together with the 46b confirmation.
- **Tools** (all in git-ignored `runs/dev/`):
  - `cells/r3_dev.py`: round-1/2 switches plus the round-3 switches. All off == cell 7: `equiv_check.py` gives 40/40 identical steps. Its explicit-noise decoder `_decode` is bit-identical to `policy.sample` (40/40), so noise-based ideas share the control's candidates until they act.
  - `harness/nbeval3.py`: `nbeval.py` plus `--sim-oracle` (O2). The oracle's state restore is exact: 0 mismatches in 39 replays (`harness/oracle_smoke.py`).
  - `harness/queue3.sh cells/screen3.spec`: runs the screen arms in order. `harness/smoke3.py` crash-tests every switch with lowered triggers.

### Triage of every remaining idea

**Run in the screen (closed loop):**

| # | Idea | Switch in `r3_dev.py` |
|---|---|---|
| PDF C | Stall escape: no new box (images) for 500 steps and no box visibly held → 4.5 cm lift probe (abort if a box rose with the hand) → wrist retreat (`home`: back to the start position, over the top; `raise`: up 12 cm); index reset to the next box's first subgoal. Wrist-only, because finger targets saturate (dead-reckoning drifts p90 26 units), while at empty-hand stalls the fingers are only ~12% of their range from the open start posture. | `escape="home"` / `"raise"` |
| PDF D, 9 | Stall guard: after 48 replans without a new index high, skip 2 subgoals ahead once the imagined futures pass within one gap of it on two consecutive replans. Forward-only. | `guard_skip=2` |
| 8 | Execute 2 blocks per replan, 32 candidates (same compute) | `n_execute=2, n_candidates=32` |
| 15 | Noise-space CEM: perturb the 4 elites' initial noise (σ 0.5), project each block back to the Gaussian shell, decode, score; best of 32 (2× compute) | `noise_iters=2` |
| 21 | Exploration boost when stalled: 48 candidates at noise scales 0.8/1.0/1.25 for 16 replans | `boost=48` |
| 35 | Noise-scale mixture 0.7 / 1.0 (unfinished in round 2) | `noise_scales` |
| 23 | Pyramid schedule, lag 1 (unfinished in round 2) | `pyramid_lag=1` |
| 24 | Antithetic noise pairs (ε, −ε) | `noise_scheme="antithetic"` |
| 68 | Persistent proposal noise (each noise lives for two replans) | `noise_scheme="persist"` |
| 13 | Medoid of the near-best candidates' end latents | `select="medoid"` |
| 17 | z-scored latent distance in the cost | `metric="zscore"` |
| 18 | World-model context W_p = 2 | `wm_context=2` |
| 27 | Inverse-dynamics consistency penalty | `inv_penalty=0.5` |
| 29 (≈ PDF D ordered cost) | Reach g_m at any block + terminal distance to g_{m+1} | `reach_cost=1.0` |
| 56 | Down-weight the scene's hand-motion directions (SVD of approach-subgoal differences) | `hand_proj=3` |
| 57 | Anchor the goal to where this stage was entered | `anchor=0.5` |
| 26 | 5 Euler steps, 32 candidates | `euler_steps=5, n_candidates=32` |
| 45 | Inverse-dynamics latent-servoing candidates | `servo=2` |
| 46b | Forward-only image stage jump: confirmation on idx 200–299 | round 2 |
| O2 | Simulator oracle (diagnostic): judge each candidate's real 8-s chunk, execute 1 block | `nbeval3.py --sim-oracle` |

**Not run, with the reason:**

| # | Idea | Why not |
|---|---|---|
| 1, 2, 30, PDF D "aligned tracking" | Skip-ahead / pursuit / clock tracking | Tested in round 1: −1.00 and −0.80. Look-alike subgoals make lenient localization race ahead. |
| 3, 13 (abstain) | Stall release, abstain | Tested in round 1: −0.08 each, fired too late. The PDF's C and D are their stronger successors. |
| 4 (entry-relative) | Entry-relative switching | τ = 0.5 already removed the measured freeze (index fraction 0.36 → 0.55) without a box gain. |
| 5, 28 | Path / contouring costs | Path cost tested: −0.69 ± 0.33. |
| 6, 36 | More candidates, draft-and-prune | 64 candidates: −0.25 ± 0.37. The PDF: 64 = 16 on 100 shared released scenes (0.00, CI ±0.28). |
| 7, 10, 31, 34, 67 | Warm start / committed prefixes / coherence / portfolios / sibling reuse | Warm start: −0.19 ± 0.26. The others are softer forms of the same commitment. |
| 11, 12 | HMM index, surprise rewinds | Lenient localization races ahead (round 1). Rewinds hurt even with an oracle (round 2, −0.35). |
| 14 | MC-dropout scoring | Tested: −0.44 ± 0.25. |
| 16 | SDEdit elite refinement (partial re-noising of the best chunks) | Same family as idea 15 (search around the elites on the policy's manifold), which round 3 found harmful: −0.50 ± 0.21. |
| 19 | Hysteresis | Built into each rule above. |
| 20, 33 | Adaptive compute / commit length | Variants of 8 and 21; only worth building if those move. |
| 22, 41, PDF beam/MCTS | Lookahead / tree search | Idea 49: continuation noise is 4× the first-block differences. The PDF: block 1 explains 1.2% of the 8-s outcome variance. |
| 25 | CUDA graphs | Benchmarked: 1.1–1.5×. |
| 32 | Within-mode action averaging | Averages policy samples into an off-policy block; low prior. |
| 37–40, 47 | Particles, gradient guidance, noise gradients, streaming DF | Large effort. LeWM, DINO-WM and "What Drives Success" find gradient planners worse than sampling; the PDF parks guided sampling for the same block-1 reason. |
| 42 | Likelihood prior | Its cheap proxy, the noise norm, is nearly constant for i.i.d. Gaussian noise (√2000 ± 1). |
| 43, 44, PDF A, B, E0–E2, O1, retraining | Fitted or offline-searched components | Out of scope (training-free). |
| 48 | Finish-and-protect | Too few episodes reach the final subgoal. |
| 54, 55, 58, 59, 72 | Offset correction, policy similarity, finger counterfactuals, brightness robustness, closure timing | The latent barely sees boxes or fingers (round 2: erasing the held box moves it 0.6% of a gap). None of these has a measured failure behind it. |
| 63, 64, 65, 66, 70 | Tower clearance, departure direction, uncovering moves, finger reuse, base choice | Collapses are rare: 15 events in 11/100 control episodes. None of those episodes set a new peak afterwards, so collapses do end progress, but preventing all of them would add at most ~0.03–0.05 boxes. The clearance rules would need a projected hand sweep for that small ceiling. Occlusion and base choice have no measured failure. |
| PDF T0 | Stall branch study | Replaced by the closed-loop C arms. They share random numbers with the control until the first escape, so they are paired by state. |

### Round 3 results

Screens: 32 episodes (val idx 100–131, seed 0), paired against the round-2 control on the same episodes (control mean on these 32: 1.75). "After firing" compares the arm with the control's own continuation from the step where the mechanism first fired. Both are identical up to that step, so this is a T0-style comparison paired by state. Files: `runs/dev/results/s3_<name>.jsonl`; `harness/compare3.py` and `harness/after_trigger.py` print the tables. The three number columns are the notebook run (scene 100038).

| # | Idea | Planner boxes | No-planning boxes | Planner min | Closed-loop result |
|---|---|---|---|---|---|
| 46b | **Forward-only image stage jump: confirmation on untouched val idx 200–299** | **3** | 3 | **1.0** | `runs/r3-46b-stage-jump/`. **Δ +0.07 ± 0.05** (100 episodes, 10/85/5), the same estimate as round 2's +0.07 ± 0.06 on idx 100–199. In the 28 episodes where it fired: +0.25 ± 0.19, and the next box came within 600 steps of the jump in 46% vs 21%. **Pooled over 200 paired episodes: +0.070 ± 0.040** (95% CI −0.01 … +0.15; 19/171/10). It replicated, it costs no model compute (~5 ms of image work per replan), and it never moves the index back. **Kept** as `stage_jump=True` (`runs/dev/cells/final_B.py`: the old cell 7 + this one switch, 325 lines). Checked action-identical to the round-2 46b cell on 60 normal and 70 stage-jumping steps, and to the old cell 7 with the switch off. It was in cell 7 from 17:00 until the stall escape joined it (row "46b + PDF C" below). |
| PDF C | **Stall escape, `home`** (screen) | – | – | – | **Δ +0.12 ± 0.10** (7/22/3). Fired in 31/32 episodes (54 escapes, first at a median step of 1,105). After the first escape the next box came within 600 steps in 23% vs 10% (+0.13 ± 0.10 boxes added). Lifts 2.19 vs 2.03, placements 1.72 vs 1.62, ≥2 boxes 0.72 vs 0.62. Safety check with the privileged log: of 54 probes, none fired with a box off the table, and no drop followed a probe. **Promoted** to 100 episodes. |
| 46b + PDF C | **Final planner of round 3 (cell 7 until round 6): stage jump + stall escape (`home`)**, confirmation on untouched val idx 200–299 | **3** | 3 | **0.9** | `runs/r3-final-C-escape/`. **vs the stage-jump cell: Δ +0.08 ± 0.05** (100 episodes, 13/82/5; bootstrap 95% CI −0.02 … +0.18), close to the escape's +0.11 on idx 100–199. **vs the old cell 7 (τ 0.5 + bf16): Δ +0.15 ± 0.06** (22/69/9; CI **+0.03 … +0.28**): 1.54 vs 1.39 mean boxes, ≥2 boxes 0.53 vs 0.41, P(2\|1) 0.62 vs 0.49, lifts 1.98 vs 1.68, placements 1.39 vs 1.22. **The escape's effect pooled over 200 episodes (idx 100–299): +0.095 ± 0.035, 95% CI +0.025 … +0.165.** 180 retreats in 97 episodes, 5 probes aborted on a held box. Drops rise (0.66 vs 0.47 per episode) along with the extra lifts. Compute: 109.8 ms per replan vs 102.5 ms for the old cell 7 and 241 ms for the original baseline (median of 55 replans, idle A5000, `time_step.py`). |
| PDF D | Stall guard (skip 2 when the WM predicts it reachable) | – | – | – | **Δ −0.09 ± 0.08** (2/25/5). Fired 64 times in 28 episodes. After the first skip the control's own continuation added more boxes (0.32 vs 0.21). The imagined futures "reach" look-alike later subgoals, as with round 1's skip-ahead. **Not supported.** |
| O2 | **Simulator oracle** (diagnostic, privileged): at every replan, run each of the 16 candidates' full 8-s chunks in the simulator; execute 1 block of the one with the best real outcome (new peak, then boxes at the window's end, then fewer ground contacts; the planner's own cost breaks ties) | – | – | – | **Δ +0.04 ± 0.21** (24 episodes, 5/14/5; ~50 min per episode, 7.9 s per decision). Some candidate adds a box within 8 s in 9.8% of decisions; the planner's own pick does in 8.2%, i.e. it already takes 84% of the available box progress. The oracle overrode the planner in only 3.5% of decisions. It drops fewer boxes (0.17 vs 0.46 per episode), but that doesn't turn into more boxes. **A perfect judge of the planner's own candidates gains nothing measurable**, the same as the PDF's local 4-block oracle (+0.03). This passes the PDF's gate for dropping option A (< +0.15), and it says the limit is what the policy proposes, not how the planner picks. One caveat: in the ~90% of decisions without box progress, the oracle falls back to the planner's cost, so it doesn't bound changes to that cost. (`results/o2_e1.jsonl`) |
| 8 | Execute 2 blocks per replan, 32 candidates | – | – | – | **Δ −0.34 ± 0.23** (8/11/13). Grasp success 0.56 vs 0.68, lifts 1.69 vs 2.03. Committing to 2 blocks costs reaction at contact (the PDF: long commits lose boxes even with known outcomes). **Harmful.** |
| 15 | Noise-space CEM: perturb the 4 elites' initial noise (σ 0.5), project each block onto the Gaussian shell, decode, score; best of 32 (2× compute) | – | – | – | **Δ −0.50 ± 0.21** (4/14/14). ≥2 boxes 0.25 vs 0.62. Searching harder against the world-model cost picks chunks that exploit its errors (the winner's curse in `ideasToTest.md` §2.6; the same direction as 64 candidates in round 1, and O2 shows there's nothing to gain from better selection). **Harmful.** |
| 21 | Exploration boost when stalled (48 candidates at noise scales 0.8/1.0/1.25 for 16 replans after 48 replans without a new index high) | – | – | – | **Δ −0.09 ± 0.12** (3/23/6). Fired 87 times in 31 episodes. After the first boost the control's own continuation added more boxes (0.32 vs 0.23). Resampling more widely in a stall doesn't find a way out (the PDF: stuck states rarely contain a candidate that reaches the subgoal); the physical retreat (PDF C) does better. **Not supported.** |
| PDF C | **Stall escape, `home`: 100 episodes** (idx 100–199) | – | – | – | **Δ +0.11 ± 0.05** (17/76/7); scene-bootstrap 95% CI **+0.01 … +0.21**. ≥2 boxes 0.57 vs 0.49, P(2\|1) 0.63 vs 0.56, lifts 2.12 vs 1.94, placements 1.55 vs 1.41. Drops rise to 0.64 vs 0.51 per episode and grasp success falls to 0.64 vs 0.70, because more (and harder) attempts get made. 171 retreats in 97 episodes (1.7 per episode; 4 probes aborted on a held box). After the first escape (median step 910) the arm adds 0.25 boxes vs 0.13 in the control's continuation; the next box ever comes in 23% vs 12%. **The strongest single result of rounds 1–3.** Confirmation together with 46b on idx 200–299 below. |
| PDF C | Stall escape, `raise` (wrist up 12 cm instead of home; same trigger, probe and index reset) | – | – | – | **Δ +0.00 ± 0.08** (3/26/3) on the 32 episodes where `home` scored +0.12 ± 0.10. After the first escape it adds 0.10 boxes vs 0.10 in the control (`home`: 0.23 vs 0.10). Both variants reset the index, so the reset is not what helps. **Putting the memoryless policy back in its start pose is**: a state every demonstration began in (the PDF's "return to a familiar in-distribution state", RaC). **Not supported** as a variant. |
| 56 | Down-weight the scene's hand-motion directions in the terminal distance (top-3 SVD directions of approach-subgoal differences, weight 0.5) | – | – | – | **Δ −0.19 ± 0.21** (11/7/14). Checked first that it acts: the 3 directions carry a median 57–84% of each subgoal step's squared length in every checked scene. It diverges early (7 ties), and ≥2 boxes fall to 0.50 vs 0.62. Making the cost less hand-dominated doesn't help when the world model's box signal is this weak. **Not supported.** |
| 35 | Initial-noise scale mixture (8 candidates at 0.7, 8 at 1.0); finishes round 2's unfinished arm | – | – | – | **Δ −0.34 ± 0.21** (8/12/12). On its first 12 episodes it reads 0.00, exactly where round 2 stopped it (0.00 ± 0.35). Colder samples crowd the candidate set near the policy's mode. **Not supported.** |

**Implemented but not run (budget).** The ~5 h budget was cut at 18:20, and the screen was stopped at the user's wrap-up request at 18:50. Each arm below is a working switch in `runs/dev/cells/r3_dev.py`: it passed the crash test (`harness/smoke3.py`), and its config line is in `cells/screen3.spec` / `cells/screen3b.spec`. Run the remaining lines with `harness/queue3.sh` (32 episodes each, ~12 min alone on both GPUs).

| # | Idea | Config | Why it ranked low |
|---|---|---|---|
| 18 | World-model context W_p = 2 | `{"wm_context": 2}` | Scoring change; O2 shows little to gain from better selection. Literature-backed ("What Drives Success"), so the best remaining scoring arm. |
| 24 | Antithetic noise pairs | `{"noise_scheme": "antithetic"}` | Free, but more or different candidates didn't help (64 candidates, CEM, boost). |
| 17 | z-scored latent distance | `{"metric": "zscore"}` | Scoring change; offline in round 1 it didn't make tracking box-aware. |
| 29 | Reach at any block + continuation to g_{m+1} | `{"reach_cost": 1.0}` | Scoring change; path-cost family hurt in round 1. |
| 13 | Medoid of the near-best candidates | `{"select": "medoid"}` | Selection change; O2: selection has no headroom. |
| 27 | Inverse-dynamics consistency penalty | `{"inv_penalty": 0.5}` | Selection change; the head was trained on real, not predicted, latents. |
| 68 | Persistent proposal noise | `{"noise_scheme": "persist"}` | Commitment family (warm start) was null. |
| 57 | Anchored goal | `{"anchor": 0.5}` | No measured failure behind it. |
| 26 | 5 Euler steps, 32 candidates | `{"euler_steps": 5, "n_candidates": 32}` | More candidates didn't help; CEM showed harder selection hurts. |
| 45 | Inverse-dynamics servo candidates | `{"servo": 2}` | Off-manifold actions. |
| 23 | Pyramid schedule, lag 1 | `{"pyramid_lag": 1}` | Sharpens block 1, which explains ~1% of the 8-s outcome (PDF); 1.7× slower. |

### Final planner of round 3 (cell 7 until round 6; round 6 added the inverse-dynamics penalty, `final_E`, then coherence, `final_F`)

Cell 7 = `runs/dev/cells/final_C.py` (~500 lines): the round-1 cell (τ = 0.5 + bf16 sampling) plus two image-based switches, both on by default. Neither adds a model call.

1. **`stage_jump=True` (idea 46b):** if the tower in the live frame holds more boxes than the reference stage of the active subgoal, jump the index forward to the nearest approach subgoal of the matching stage. Never back.
2. **`escape="home"` (the PDF's option C):** if the images show no new box for `escape_d=500` control steps and no box is visibly held:
   - lift the wrist 4.5 cm as a probe, and abort if a box rose with the hand;
   - otherwise move the wrist back to its start position (up, across, down; exact dead-reckoning of the issued wrist increments), fingers held;
   - then hand back to the planner with the index at the first subgoal of the reference stage that matches the image stack count.
   - At most `escape_max=3` escapes per episode.

Checks: action-identical to the dev-class configuration on 250 steps that include an escape; with the escape off it equals `final_B`; with both off it equals the old cell 7. Notebook: planner 3 boxes, no planning 3. Replan time 109.8 ms (old cell 7 102.5 ms, original baseline 241 ms). **Result on the untouched val idx 200–299: 1.54 vs 1.39 mean boxes for the old cell 7, Δ +0.15 ± 0.06 (95% CI +0.03 … +0.28).** To go back, `harness/sync_cell7.py cells/final_A.py` (old cell 7) or `cells/final_B.py` (stage jump only).

### Round 3 conclusions and what to continue on

**What worked (both are image-triggered state resets, not planner tweaks):**
- **Stall escape to the start pose** (PDF C): +0.11 ± 0.05 on idx 100–199 and +0.08 ± 0.05 on the fresh idx 200–299; pooled **+0.095 ± 0.035** (CI +0.025 … +0.165). It roughly doubles how often a stalled episode places another box (0.23 vs 0.12 on idx 100–199). Raising the hand instead of sending it home does nothing (+0.00 ± 0.08), and both variants reset the index. So the gain comes from putting the memoryless policy back in a state every demonstration started from.
- **Forward-only stage jump** (46b): +0.07 on two independent 100-episode sets; pooled +0.070 ± 0.040.
- Together: **+0.15 ± 0.06 over the old cell 7 on fresh scenes**, at +7% replan time.

**What didn't:**
- **Choosing among the candidates:** stall guard (skip-ahead on predicted reachability) −0.09, hand-direction down-weighting −0.19.
- **Generating more or different candidates:** noise-space CEM −0.50, noise-scale mixture −0.34, exploration boost when stalled −0.09.
- **Commitment:** executing 2 blocks per replan −0.34.
- **The diagnostic** explains why: the simulator oracle O2 shows a *perfect* judge of the planner's 16 candidates gains nothing measurable (+0.04 ± 0.21). The planner already takes 84% of the available 8-s box progress. Over three rounds every change to how candidates are ranked, generated or committed to was neutral or harmful. The two winners act on the agent's *state* (where the index and the hand are), triggered by image evidence of the tower.

**What to continue on (in order):**
1. **Tune the escape.** It's the only knob with a measured effect.
   - Timer `escape_d`: 500 now. Try 350 / 650, and the PDF's stage-dependent 745 / 650 / 575.
   - Its first firing comes at a median step ~800–1,100, late in the episode. An earlier trigger leaves more time for the next box.
   - Also try `escape_max` > 3, and the escape without the index reset (`escape_reset=False` in `r3_dev.py`) to see whether the reset is needed at all.
   - Screen each on 32–64 episodes with `harness/queue3.sh`; compare against `results/r3_combo200.jsonl` on idx 200–299 or rerun the control.
2. **Tighten the final estimate.** The escape's pooled CI is +0.025 … +0.165. Another 100–200 episodes (e.g. seed 1 on idx 100–299: ~35 min per 100 per arm) would show whether it's nearer +0.05 or +0.15. If the course benchmark is ever run, the combination is the arm to report.
3. **A better "home"?** Returning the wrist works; the fingers stay where they are (finger targets saturate, so dead-reckoning them drifts). If the hand often stalls with closed fingers, an "open" pattern taken from the policy's own release blocks in the same episode could help. That needs a diagnosis of finger state at escapes first.
4. **The 11 implemented-but-unrun switches** (table above), lowest priority. O2 says selection can't add much, so the scoring arms there are long shots.
5. **Bigger gains need the policy** (out of scope by decision; the team's call). The PDF's teacher gap (3.16 vs ~1.42 mean boxes) and O2 both say the proposals are the limit. The PDF's options are retraining on the teacher's clean labels (DART-style), DAgger with the teacher, or a goal-conditioned policy. Any of these means refitting the world model (Stage 4) afterwards.

## Round 4 (2026-11-25 evening): tune the escape, combine ideas on top of the new cell 7

Round 3 found that only image-triggered state resets help: the stage jump (46b) and the stall escape (PDF C). Selection and proposal changes are bounded by O2 and were mostly harmful. Round 4 therefore iterates on the escape and tests leftover ideas **on top of the new cell 7**, so any winner is directly usable.

**Protocol.**
- New control `results/r4_ctrl.jsonl`: the cell-7 configuration (`final_C` == `r4_dev.py` with stage jump + escape) on val idx 100–199, seed 0. It is also a second estimate of the new cell 7 against the old one (`r2_ctrl`, same episodes).
- Screens: 32 episodes (idx 100–131) of cell 7 + one change, paired with the control. Winners go to 100 episodes; the final check uses **sample seed 1 on idx 200–299**, since seed 0 there was spent on the round-3 confirmation.
- New dev class `cells/r4_dev.py` = `r3_dev.py` + three switches (all off == `r3_dev.py`):
  - `escape_fast`: escape right after an image-detected empty lift. This is round 2's regrasp detector driving round 3's retreat, instead of the index rewind that did nothing.
  - `escape_loss`: escape when a visibly held box is lost without a placement.
  - `escape_d`: may be a per-stack-count list.
- Queue: `harness/queue4.sh cells/screen4.spec`.

### Round 4 diagnosis: which escapes pay (round-3 escape runs, 200 episodes; `harness/escape_stats.py`)

- **Only the first escape pays.**
  - A new box follows 21% / 16% of first escapes (idx 100–199 / 200–299).
  - It follows 3–4% of second escapes and 0% of third escapes.
- **Escapes work for boxes 1–2.** A new box follows 14–23% of escapes at image count 0 and 10–15% at count 1, but only 3–5% at count 2.
- **After a successful escape the next box arrives a median 310–356 steps later** (q25 ~280, q75 ~480). So an escape after step ~1,450 can rarely pay.
- **16–20% of escapes follow a missed placement:** the image stack count lagged the true stack. These fire a median ~170 steps after the last real box and are harmless but useless. In the 34 such episodes the result equals the control exactly (Δ 0.00).
- **The whole gain comes from escapes after true stalls** (a median ~535 steps without a box): Δ +0.13 ± 0.06 (84 episodes) and +0.11 ± 0.06 (75 episodes).
- Round-4 arms that follow from this:
  - escape earlier (`escape_d=350`), or right after an image-detected empty lift (`escape_fast`);
  - at most one escape (`escape_max=1`);
  - escape only for boxes 1–2 at 400 steps (`escape_d=[400, 400, off…]`);
  - "up to 6 escapes" was dropped.

### Round 4 results

Screens: cell 7 + one change, 32 episodes (idx 100–131, seed 0), paired against the cell-7 control `results/r4_ctrl.jsonl` (1.94 mean boxes on these 32 episodes, vs 1.75 for the old cell 7). Files: `runs/dev/results/s4_<name>.jsonl`.

| # | Change on top of cell 7 | Closed-loop result |
|---|---|---|
| 53/60 + C | Escape right after an image-detected empty lift (`escape_fast`) | **Δ −0.12 ± 0.10** (2/25/5). 32 of its 69 escapes came from the new trigger. After them the next box took a median ~515 steps (timer escapes: ~330). Going home right after a missed grasp cuts the policy's own retries short. **Not supported.** |
| C | Escape timer 350 steps instead of 500 (`escape_d=350`) | **Δ −0.16 ± 0.11** (3/22/7). More lifts (2.22 vs 2.19) but fewer placements (1.59 vs 1.81) and more drops (0.66 vs 0.44). It interrupts slow attempts that would have worked. **Not supported.** |
| C | At most one escape per episode (`escape_max=1`) | **Δ +0.03 ± 0.03** (1/31/0). The first escape is the same in both, and later escapes rarely change an outcome (round-4 diagnosis), so the cap barely matters. **Neutral**; not adopted. |
| C | Also escape when a visibly held box is lost without a placement (`escape_loss`) | **Δ +0.00 ± 0.04** (1/30/1). 38 of its 65 escapes came from the new trigger, yet 30 of 32 episodes end with the same box count. Going home after a lost box neither helps nor hurts. **Neutral**; not adopted. |
| C | Escape only for boxes 1–2, at 400 steps (`escape_d=[400, 400, off, off, off]`) | **Δ −0.06 ± 0.10** (3/25/4). An earlier timer costs more than skipping box-3 escapes saves. **Not supported.** |
| C | Escape timer 650 steps instead of 500 (`escape_d=650`) | **Δ −0.06 ± 0.09** (3/24/5). The first escape comes later (median step 1,012) and the next box less often (0.23 vs 0.33 within 600 steps of it). With 350 at −0.16, **500 is at least as good as either neighbour**; not changed. |
| C | Escape without the index reset (`escape_reset=False`) | **Δ −0.06 ± 0.09** (3/24/5). After the first escape the next box comes within 600 steps in 23% vs 32%. Round 3's `raise` had the reset but no home pose and gained nothing, so **both parts matter**: back to the start pose, and tracking restarted at the first subgoal of the current stage. **Not supported**; the reset stays. |
| C | Up to 6 escapes (`escape_max=6`) | **Skipped**: second and third escapes almost never pay (round-4 diagnosis), and at most one escape was neutral. |
| 18 | World-model context W_p = 2 instead of 3 (`wm_context=2`), on top of cell 7 | **Δ −0.41 ± 0.22** (7/8/17). Drops 0.88 vs 0.44 per episode, grasp success 0.55 vs 0.69, placements 1.28 vs 1.81. This world model was trained with 3 context frames. "What Drives Success" found W_p = 2 best for their models, but here dropping the oldest frame degrades the predictions. **Harmful.** |
| cell 7 | **Second estimate of the round-3 cell 7** (`r4_ctrl`: stage jump + escape, val idx 100–199, 100 episodes) | **vs the old cell 7 on the same episodes: Δ +0.16 ± 0.075** (22/68/10; 95% CI +0.02 … +0.31). On idx 200–299 (round 3) it was +0.15 ± 0.064. **Pooled over 200 episodes: +0.155 ± 0.049, 95% CI +0.06 … +0.25.** Ladder on the same 100 episodes: no planning 0.97 → old cell 7 1.54 → stage jump only 1.61 → escape only 1.65 → **new cell 7 1.70**. The stage jump adds +0.05 ± 0.06 on top of the escape. |
| ladder | **The original baseline on the same 100 episodes** (git-HEAD cell 7: τ 0.25, float32; `results/r4_orig_base.jsonl`, `harness/ladder.py`) | No planning 0.97 → **original baseline 1.46** → old cell 7 1.54 → **new cell 7 1.70** (≥2 boxes: 23% → 42% → 49% → 57%). **New cell 7 vs the original baseline: Δ +0.24 ± 0.12** (35/39/26; 95% CI +0.02 … +0.47). New cell 7 vs no planning: +0.73 ± 0.12; the original baseline's own planning gain: +0.49 ± 0.12. |
| C | Also go home right after every image-detected placement (`escape_place=2`, up to 6 escapes; `cells/r4b_dev.py`) | **Δ −0.31 ± 0.18** (6/11/15). ≥2 boxes 0.53 vs 0.72, ≥3 0.09 vs 0.22. Home is **not** a better launch point in general: after a placement the policy carries on from the tower to the next box, and breaking that costs boxes. The home reset pays only when the agent is genuinely stuck. **Harmful.** |
| new | **Latent-pull proposals**: 8 of the 16 candidates sampled from the policy conditioned on z + 0.3·(g_m − z), the latent nudged toward the active subgoal; all scored from the real frames (`pull=0.3`; `cells/r4c_dev.py`) | **Catastrophic: 0.75 vs 1.94 mean boxes** (32 episodes); ≥2 boxes in 3% of episodes. The world model prefers the pulled candidates, since they were drawn as if nearer the subgoal, but they are actions for a state the robot is not in. Off-support exploitation, as `ideasToTest.md` §2.6 warns. The 0.6 arm was stopped at its start. **Harmful.** |
| 24 | Antithetic noise pairs (ε, −ε), on top of cell 7 | **Δ +0.03 ± 0.27** (13/6/13). The candidate stream diverges at once (6 ties), so a 32-episode screen can't separate it from noise. ≥3 boxes 0.31 vs 0.22, ≥2 boxes 0.62 vs 0.72. **No signal**; not adopted. |
| 17 | z-scored latent distance in the cost, on top of cell 7 | **Δ −0.28 ± 0.17** (5/16/11). Drops 0.84 vs 0.44 per episode, placements 1.47 vs 1.81. Scaling every latent dimension to unit variance amplifies the low-variance, noisy ones. **Harmful.** |
| 29 (≈ PDF D ordered cost) | Reach g_m at any imagined block + terminal distance to g_{m+1}, both per gap (`reach_cost=1.0`), on top of cell 7 | **Δ −0.78 ± 0.20** (3/12/17). ≥2 boxes 0.31 vs 0.72. The same lesson as round 1's path cost (−0.69): rewarding a chunk for touching the subgoal at any time, and aiming at the next one at its end, picks chunks that pass look-alike poses and race ahead. **Harmful.** |
| 23 | Diffusion-Forcing pyramid schedule, lag 1 (`pyramid_lag=1`), on top of cell 7; round 2 left it unfinished | **Δ −0.62 ± 0.18** (2/15/15). ≥2 boxes 0.31 vs 0.72, grasp success 0.55 vs 0.69. Round 2's +0.17 ± 0.40 after 6 scenes was small-sample luck: on the same 6 scenes this run also reads +0.33. **Harmful.** |
| 26 | 5 Euler steps, 32 candidates (same sampler cost), on top of cell 7 | **Δ −0.28 ± 0.25** (10/8/14). It diverges early, so the screen is noisy. Consistent with more but coarser candidates not helping (64 candidates, CEM, O2). **Not supported.** |
| 27 | **Inverse-dynamics consistency penalty on top of cell 7** (`inv_penalty=0.5`). For each candidate, the world model's own inverse-dynamics head reads the action back from each pair of consecutive imagined latents. The mismatch with the commanded block (per-dimension MSE, z-scored across the 16 candidates) is added to the selection score at 0.5 × the cost spread. | **Δ +0.44 ± 0.18** (17/9/6; bootstrap 95% CI +0.09 … +0.78); vs the old cell 7 +0.62 ± 0.22. **Every secondary signal agrees:** lifts 2.62 vs 2.19, placements 2.03 vs 1.81, grasp success 0.73 vs 0.69, ≥2 boxes 0.88 vs 0.72, ≥3 0.44 vs 0.22, P(2\|1) 0.93 vs 0.74. Drops rise (0.69 vs 0.44) with the extra lifts. **The largest screen effect of all four rounds**, and a plausible mechanism: it disfavours candidates whose imagined futures the world model can't explain with their own actions, i.e. the exploited predictions behind CEM's, latent pull's and the cost changes' failures. But it is one of ~25 round-3/4 screens, so a 2.4-SE result can still be luck (~1 in 5 across that many). **Promoted** to 100 episodes. |
| 27 | **Inverse-dynamics penalty on top of cell 7: 100 episodes** (idx 100–199) | **Δ +0.18 ± 0.13** (42/29/29; 95% CI −0.08 … +0.44): 1.88 vs 1.70. On the 68 episodes that played no part in choosing it (idx 132–199) **only +0.06 ± 0.17** (CI −0.28 … +0.40), against +0.44 on the 32 screen episodes. **The screen effect mostly didn't replicate**: the winner's curse of picking the best of ~25 screens. Secondary signals stay mildly positive (≥3 boxes 0.27 vs 0.18, lifts 2.26 vs 2.10, placements 1.68 vs 1.56; drops 0.72 vs 0.62). **Unconfirmed, possibly a small gain; not put into cell 7.** |
| 13, 68, 57, 45; pull 0.6 | Medoid selection, persistent noise, anchored goal, servo candidates; latent pull 0.6 | **Skipped or stopped at their start**, for the ~5 h budget and to give the GPUs to the idea-27 promotion. Medoid: O2 shows selection has no headroom. Persistent noise: the commitment family was null. Servo: actions the policy didn't propose but the world model can score highly, the failure mode that sank latent pull. The anchor (57) is the only one with no direct evidence against it. Their configs are in `cells/screen4.spec` / `cells/screen4d.spec`. |

### Round 4 conclusions and what to continue on

1. **Cell 7 holds up on a second scene set.**
   - vs the old cell 7: +0.16 ± 0.075 on val 101–200 and +0.15 ± 0.064 on val 201–300.
   - Pooled: **+0.155 ± 0.049** (95% CI +0.06 … +0.25, 200 episodes).
   - It stays in cell 7.
2. **The stall escape is at a local optimum.** Every variant was at most equal to the current setting (timer 500, back to the start pose, index reset, ≤ 3 escapes):
   - timer 350 / 650 / boxes 1–2 only;
   - extra triggers (empty lift, lost box);
   - one escape only; no index reset;
   - home after every placement.

   Only the first escape pays, and only after a true stall. Home helps when stuck, but as a routine it costs boxes (−0.31).
3. **Leaning harder on the world model's ranking keeps failing:**

   | Change | Δ |
   |---|---|
   | W_p = 2 | −0.41 |
   | z-scored distance | −0.28 |
   | reach cost | −0.78 |
   | pyramid schedule | −0.62 |
   | 5 Euler steps × 32 candidates | −0.28 |
   | latent-pull proposals | −1.19 |

   This matches O2: the ranking itself isn't the limit, and changes that let the world model's errors drive the choice hurt.
4. **The exception is the one change that guards against those errors: the inverse-dynamics consistency penalty (idea 27)**, +0.44 ± 0.18 on its screen. It penalizes candidates whose imagined futures the world model's own inverse-dynamics head can't reconcile with their commanded actions. It was the strongest screen result of all four rounds (+0.44), but on 68 fresh episodes it fell to +0.06 ± 0.17 (100 episodes: +0.18 ± 0.13). Unconfirmed; cell 7 is unchanged.

**Continue on, in order:**
1. **Confirm idea 27 on fresh episodes.** Run sample seed 1 on val idx 200–299: cell 7 (`final_C`) vs `final_D` (cell 7 + `inv_penalty=0.5`). That's 200 episodes, ~70 min on both GPUs:
   ```bash
   cd runs/dev && ../../.venv/bin/python harness/nbeval3.py --source cells/final_C.py --first 200 --scenes 100 --sample-seeds 1 --gpus 0,1 --workers-per-gpu 4 --privlog --out results/r5_c7_s1.jsonl
   ../../.venv/bin/python harness/nbeval3.py --source cells/final_D.py --first 200 --scenes 100 --sample-seeds 1 --gpus 0,1 --workers-per-gpu 4 --privlog --out results/r5_inv_s1.jsonl
   ../../.venv/bin/python harness/compare3.py results/r5_c7_s1.jsonl results/r5_inv_s1.jsonl
   ```
   If it holds, `harness/nb_single.sh <run-name> cells/final_D.py` writes it into cell 7 and runs the notebook; then time a replan with `harness/time_step.py`.
   `final_D.py` (516 lines) is verified: action-identical to `r4_dev.py` + `inv_penalty=0.5` on 250 steps (including an escape), and with `inv_penalty=0` identical to `final_C` (40 steps).
2. **Tune idea 27:** weight 0.25 / 1.0, and a variant without the z-scoring (raw mismatch).
3. **Leave the escape as is.** Its remaining weak spot is the image stack counter (16–20% of escapes follow a missed placement); those escapes are harmless, so fixing it is low priority.
4. **Untested:** only the anchored goal (57) lacks evidence against it.
5. **Policy-side changes** (retraining, out of scope) remain the large unexplored lever.

## Round 5 (2026-11-26): settle idea 27, test its variants on fresh episodes

- **Confirmation:** cell 7 (`final_C`) vs cell 7 + inverse-dynamics penalty (`final_D`), sample **seed 1** on val idx 200–299. No run has used these episodes. Files: `results/r5_c7_s1.jsonl`, `results/r5_inv_s1.jsonl`.
- **Screens on fresh episodes:** idx 132–163, seed 0. No round-3/4 screen used these, so the selection effect that inflated idea 27 is avoided. Each is paired with the cell-7 control `r4_ctrl` (and with `s4_c7_x27_inv` for the 0.5 weight). Arms:
  - penalty weight 0.25 and 1.0;
  - **new** `inv_blocks=4`: check consistency only over the first 4 imagined blocks, closest to what gets executed (`cells/r5_dev.py`);
  - anchored goal (57), the last built idea with no evidence against it.
- Runner: `harness/queue5.sh cells/screen5.spec`.
- **New idea: idle-hand escape trigger** (`escape_idle`, `cells/r5b_dev.py`). Escape early when the hand's image centroid has moved less than `idle_px` over the last 30 calls, at least 250 steps after the last box, with nothing held.
  - Calibration on the 9 episodes with saved live frames: stalls are mostly *not* a still hand. The 30-call hand range in stalled stretches has a median of 39 px (p10 3.7), vs 52 px in active stretches.
  - A 10-px threshold fires in 13% of stalled windows but only 2% of active ones: specific, but it covers only the still subset of stalls. Screened at 10 px.

### Round 5 results

| # | Arm | Result |
|---|---|---|
| 27 | **Confirmation: cell 7 + inverse-dynamics penalty (0.5) vs cell 7**, seed 1, val idx 200–299 (100 episodes each) | **Δ −0.05 ± 0.13** (32/33/35); cell 7 alone 1.69. **Pooled over all 168 episodes that played no part in choosing it: −0.006 ± 0.10.** Round 4's +0.44 screen was entirely selection luck. **Settled: no effect; cell 7 unchanged.** |
| 27 | Penalty weight sweep on fresh screen episodes (idx 132–163, vs `r4_ctrl`) | weight 0.25: **+0.00 ± 0.22** (9/13/10); 0.5: +0.06 ± 0.24; 1.0: **+0.16 ± 0.19** (12/13/7). A mild trend with weight, all within noise. |
| 27 (new variant) | Consistency checked over the first 4 imagined blocks only (`inv_blocks=4`) | **Δ +0.25 ± 0.24** (14/8/10); ≥2 boxes 0.69 vs 0.56. Not distinguishable from noise. After weight 0.5 went from +0.44 to −0.01 on fresh episodes, a 32-episode +0.25 is weak evidence. |
| 57 | Anchored goal: g_m + 0.5·(z_entry − g_{m−1}), capped, on top of cell 7 (fresh episodes) | **Δ −0.03 ± 0.19** (10/12/10). **No effect.** It was the last built idea with no evidence against it. |
| new | Idle-hand escape trigger (`escape_idle=30, idle_px=10`; `cells/r5b_dev.py`) | **Δ −0.06 ± 0.04** (0/30/2). It fired only 8 times among 63 escapes, as the calibration predicted (stalls are mostly a wandering hand, not a still one). Both episodes it changed lost a box. **Not supported.** |
| new | 8 candidates instead of 16, on top of cell 7 (fresh episodes idx 132–163) | **Δ +0.03 ± 0.27** (14/9/9). No measurable difference. Halving the candidates (about half the sampler and rollout cost) doesn't hurt at this sample size, consistent with O2's "selection has little headroom". **Neutral.** |
| new | 4 candidates instead of 16, on top of cell 7 (fresh episodes idx 132–163) | **Δ −0.28 ± 0.21** (8/11/13); grasp success 0.58 vs 0.65. Together with 8 (+0.03), 16 (cell 7), 64 (round 1, −0.25 vs its control) and no planning (~−0.6): **the planner's gain needs about 8 candidates and then levels off.** |
| 27 | **Penalty weight 1.0 on 100 fresh episodes** (seed 1, val idx 200–299, vs cell 7 `r5_c7_s1`; `results/r5_inv10_s1.jsonl`) | **Δ +0.29 ± 0.14** (49/26/25); 1.98 vs 1.69 boxes; ≥2 boxes 0.68 vs 0.52, ≥3 0.29 vs 0.19, P(2nd box \| 1st) 0.75 vs 0.54; grasp success unchanged (0.69 vs 0.68). Against weight 0.5 on the same episodes: +0.34 ± 0.13. About 13% slower per episode. The first 33 episodes showed only +0.06, so the estimate moved a lot. **The first fresh-episode positive since round 3, but this weight was picked from a sweep, so it needs a replication before cell 7 changes** (running: 68 unused seed-0 episodes of `r4_ctrl`, `results/r5_inv10_rep68.jsonl`). |
| 27 (variant) | **First-4-blocks penalty (0.5) on 100 fresh episodes** (same set; `results/r5_first4_s1.jsonl`) | **Δ −0.17 ± 0.13** (30/35/35); grasp success 0.60 vs 0.68. Its +0.25 screen was luck. **Dropped.** |
| ladder | **Original baseline on seed 1, val idx 200–299** (git-HEAD cell 7; `results/r5_orig_s1.jsonl`) vs cell 7 (`r5_c7_s1`) | Original baseline **1.37** → cell 7 **1.69**: **Δ +0.32 ± 0.11** (43/38/19). ≥2 boxes 0.42 → 0.52, ≥3 0.07 → 0.19; lifts 1.61 → 2.13, placements 1.22 → 1.50. **Pooled with val idx 100–199 (+0.24 ± 0.12): +0.28 ± 0.08 over 200 episodes (bootstrap 95% CI +0.13 … +0.44)**, i.e. 1.41 → 1.70 boxes (+20%). Cell 7's gain over the original baseline is confirmed on two independent episode sets. |
| 27 | **Replication of weight 1.0** on the 68 seed-0 episodes of val idx 100–199 that no screen used (vs `r4_ctrl`; `results/r5_inv10_rep68.jsonl`) | **Δ +0.03 ± 0.18** (27/19/22). **Did not replicate.** Pooled over the 168 confirmation episodes (seed 1 + these): **+0.19 ± 0.11** (95% CI −0.03 … +0.40). Over all 100 episodes of idx 100–199, weight 1.0 is +0.07 ± 0.14 and weight 0.5 +0.18 ± 0.13 (both include their own screen), i.e. 1.0 − 0.5 = −0.11 ± 0.12 there vs +0.34 ± 0.13 on seed 1: **no consistent dose-response**. A third set is running (val idx 200–299 seed 0 vs `r3_combo200`, the cell-7 config; `results/r5_inv10_s0b.jsonl`). |
| 27 | **Dose arm: weight 2.0** on the seed-1 episodes (val idx 200–299; `results/r5_inv20_s1.jsonl`) | **Δ +0.19 ± 0.14** (40/29/31); 1.88 boxes, ≥3 boxes 0.29 vs 0.19. vs weight 1.0 on the same episodes −0.10 ± 0.12. Seed-1 dose curve: 0.5 → −0.05, 1.0 → +0.29, 2.0 → +0.19 (all share one control, whose noise, ±0.08, is common to all three). Not monotonic, but weights ≥ 1 are both positive there. |

### Round 5 conclusions and what to continue on

1. **No change to cell 7.** Idea 27 is null on fresh episodes. None of its variants, nor the anchored goal, the idle trigger or fewer candidates, showed an effect a 32-episode screen can trust.
2. **Screens are near their limit.**
   - What remains is at most ~0.1–0.2 boxes; a 32-episode screen has an SE of ~0.2.
   - Round 4's best screen (+0.44) regressed to −0.01 on 168 fresh episodes.
   - Future candidates should go straight to ≥ 100 fresh paired episodes, or the screen should be used only to rule out large harms.
3. **If anything is worth a longer run**, it's the two mildest positives: penalty weight 1.0 (+0.16) and the first-4-blocks variant (+0.25). Each needs ~200 fresh episodes (~70 min per arm on both GPUs) to separate +0.1 from 0. Expect them to regress like weight 0.5 did.
4. **Coverage:** every built idea has now been run. 30 ideas remain parked by reasoning. The large unexplored lever is still the policy itself (out of scope for this track).

## Round 6 (2026-11-26): new training-free ideas, each on 100 fresh paired episodes

Rounds 4–5 showed that 32-episode screens can't see the effects that remain, so every round-6 arm runs on 100 episodes, paired with an existing cell-7 control on the same episodes:
- `r5_c7_s1`: seed 1, val idx 200–299;
- `r3_combo200`: the cell-7 config, seed 0, val idx 200–299;
- `r4_ctrl`: seed 0, val idx 100–199.

### Offline checks (no runs)

| Question | Finding | Consequence |
|---|---|---|
| Does planning cause drops during the carry, so the policy alone should carry? | Placements per lift: no plan **0.63**, original baseline 0.74–0.76, cell 7 0.70–0.74. Planning *reduces* drops per lift. | "Carry without planning" ruled out. |
| While a box is carried, does the subgoal index sit on the reference's *approach* subgoals, so the planner steers the loaded hand back toward the grasp spot? (A forward-only "holding → carry subgoals" jump has never been tested.) | Measured from the timelines of 3 cell-7 runs (~210 carries each). 10 steps after a lift, the index is on the right stage's carry subgoals in **82–88%** of carries. The rule would fire in ~15% of carries. Those place 0.31–0.52 vs 0.71–0.75, but they are mostly bad grasps (the slow lift is why the index lags), so the causation likely runs the other way. Best case ≈ +0.04 boxes. | **Parked**; below what 100 episodes can detect. |
| Does the planner make the fingers flip-flop before grasps? | Sign flips of the closing-direction finger command in the 18 blocks around a grasp attempt: failed attempts **~6.0** vs successful **~4.2** in cell 7. The same pattern holds without planning (5.2 vs 4.5) and in the original baseline (6.0 vs 4.3). | The jitter is the policy's own, not the planner's. It motivates a **coherence** term (idea 31, BID-style backward coherence) instead of a finger rule. Idea 31 was parked as "a softer warm start", but warm start had only been tested on 9 scenes (−0.22 ± 0.46), which is no evidence. |
| With the stage jump in place, is τ = 0.5 still needed? τ = 0.5 was adopted to stop the index freezing behind finished placements, which the stage jump (46b) now fixes on its own. | Share of blocks where the subgoal's reference stage is behind / ahead of the true stack count. Original baseline (τ 0.25): behind 14–15%, ahead 13–16%. Old cell 7 (τ 0.5): behind 5%, ahead 32%. τ 0.5 + jump: behind 0.4%, ahead 34%. Cell 7 (+ escape, whose index reset pulls the index back): behind 1–2.5%, ahead 21–23%. **τ 0.5 traded 'behind' for 'ahead'.** | Test τ = 0.25 on top of cell 7. The jump should keep 'behind' near zero while 'ahead' falls back toward ~14%. |
| Drops are ~0.7–0.8 per episode (a quarter of all carries). What makes a carry end in a drop, and can the agent change it? (Round 2 found drops are mid-air slips and not faster or jerkier carries.) | 620 carries of the three `final_E` control runs. Tall boxes (8.5 cm) drop in **41%** of carries, short ones (5.5 cm) in **13%**; width doesn't matter. In drop carries the policy is **not** commanding a release: its finger command along the closing direction stays ≈ 0 to the end, while placements end with a clear opening. The grip at lift time predicts the drop. Short boxes: total hand–box normal force 23 N in drop carries vs 52 N in placed ones; weaker-grip half 22–25% drops vs 4% for the stronger half; 4.3 vs 5.2 fingers in contact. Tall boxes: 49 vs 67 N, 48% vs 32–37%. The finger actions are increments on a persistent joint target (`targets += a · 0.15 rad`), so the closure the policy has commanded by the lift can be rebuilt from the actions. It explains most of the grip force (r = 0.79 on short boxes, ~84 N per rad along the closing direction). Lower-closure carries drop 19% vs 8% (short) and 47% vs 35% (tall). Only 7% of the closing joints are at their limits (~1.9 rad of room). | Test a **squeeze**: once the images show a held box, deepen the grasp along the policy's own closing direction, and hand it back when the policy starts to open or the hold ends (`squeeze`, below). (`runs/dev/harness/drop_fingers.py`, `drop_grip.py`, `drop_closure.py` with `harness/hand_limits.npz`, `sq_dir.py`) |
| Do grasps fail because the policy closes too little before lifting? (That would call for squeezing before the lift.) | 1,137 real grasp attempts in the three `final_E` control runs. The commanded closure at the end of the attempt is about the same in failures and successes (short boxes 1.50 vs 1.53 rad; tall 1.49 vs 1.61). But failures end with 1.5 fingers touching the box vs 5.0, and 8–20 N of grip vs 65–103 N. **Failed grasps are geometric misses (the hand is in the wrong place), not under-closure.** | A pre-lift squeeze has nothing to fix. The squeeze acts after a visible hold, against drops only. (`runs/dev/harness/grasp_closure.py`) |
| How do the inverse-dynamics penalty and coherence act? Finger-command sign flips along the closing direction in the 18 blocks around each grasp attempt (the finger-flip check above), on the same paired episodes. | Before failed / successful grasps. Original baseline 5.3 / 4.4. `final_C` 5.6–6.0 / 4.1–4.2. **`final_E` (inverse-dynamics penalty) 4.3 / 3.6–3.7**, on both val 201–300 sets. Coherence on top of `final_E`: 3.8–3.9 / 3.4 (weights 0.5 and 1.0 alike). **The inverse-dynamics penalty works largely by suppressing the policy's finger jitter**: candidates whose finger commands flip back and forth are the ones the world model's inverse head can't read back from the imagined latents. Coherence trims a further ~8%. | Mechanism for idea 27. The policy's jitter (above) was reachable through selection after all. (`runs/dev/harness/finger_flips.py`) |
| What decides a grasp? (Failures are geometric misses, above.) | 1,129 real attempts in the three `final_E` control runs. The wrist only translates, so a typical successful hand–box offset exists. The xy deviation from it at the attempt start decides the outcome. Short boxes: success **88%** within 1 cm, 76% at 1–1.8 cm, **25%** beyond. Tall boxes: **95%** within 0.6 cm, 88% at 0.6–1.3 cm, 59% at 1.3–3.2 cm, **12%** beyond. Attempts on previously moved or dropped boxes (15%) succeed 20% of the time vs 75%. Does the world-model latent see the misalignment? On the 34 attempts of the episodes saved with frames, the live latent's distance to its nearest subgoal correlates **+0.08** with the actual misalignment. | **The biggest remaining lever, out of the latent's reach.** A fix needs an image-based hand–box alignment measure (the box blob against the hand mask in both views, compared with the reference grasp subgoal) and a wrist servo or 'don't close yet' gate. Several hours of vision work with an uncertain payoff, so it was not attempted in round 6. (`runs/dev/harness/align_latent.py`) |
| Do releases over the tower fail because the box is let go too high? | Control runs, releases within 5 cm of the tower, height of the box bottom above the tower top when the policy starts opening. Short boxes: placed 0.7 cm, dropped 1.4 cm (n=12). Tall: placed **0.3 cm**, dropped **1.1 cm** (n=43; 10–90% −0.1 … 5.2 cm). The dropped ones are also further off-centre (1.7 vs 1.0 cm tall, 2.6 vs 0.9 cm short). | Near-tower tall drops are ~7% of carries, so 'lower before release' is worth at most ~+0.05 boxes. It would need the box height from the images. Parked. |
| What still limits `final_F`? (300 episodes of the coherence-1.0 runs, 2.14 boxes; final counts 0/1/2/3/4 = 18/71/99/76/36) | **Not time.** Median placement steps are 306 / 694 / 1098 / 1578, about 400 steps per box out of 1,795. **Long stalls**: episodes that miss a box spend a median of **959 steps** after their last placement without placing another (59% idle ≥ 800). Per stall: 1.7 grasp attempts (1.05 failed), 0.58 drops, 1.5 escapes. Breakdown of the 244 stalls of ≥ 400 steps: **27% make no grasp attempt at all** (the hand travels as much as usual but stays high, median 23 cm, and never gets within ~4.5 cm of a free box: round 2's empty-carry pattern); 32% only try other boxes than the reference's next one (round 2: the planner neither helps nor hurts those, ceiling ~+0.07); 41% try the right box and fail. The reference's next box is still at its start position in 70% of stalls. | Remaining gains are in (a) grasp alignment (above) and (b) getting out of empty-hand stalls. For (b), the oracle-index rewind (−0.35) and empty-lift recovery (0.00) failed in round 2; only the escape helped. No cheap lever left on the selection side. |

### New switches

- **`horizon`** (`cells/r6_dev.py`): score the latent after `horizon` imagined blocks instead of all 16.
  - 1 block = 5 env steps, and subgoals are ~77 env steps apart, so 16 blocks ≈ one subgoal gap.
  - Idea 49 showed the 8-s outcome is dominated by continuation noise. A shorter horizon is less noisy and depends more on the first blocks.
- **`coherence`, `coh_k`** (`cells/r6b_dev.py`): add `coherence` × the z-scored mismatch between each candidate's first `coh_k` blocks and the blocks the previous plan had lined up next, scaled by the cost spread (the same normalisation as the inverse-dynamics term).
  - It is reset after every scripted escape block.
  - No extra model calls.
- **`squeeze`, `sq_blocks`, `sq_release`** (`cells/r6c_dev.py`): when the debounced image hold cue (`ph_hold`, the same one the escape and the stage jump use) switches on, add `squeeze` rad of finger-target closure along the policy's mean closing direction. That direction is the unit vector of its mean finger command in the 30 env steps before a lift, over 690 lifts. The closure is spread over `sq_blocks` = 2 blocks. When the policy's own block command along that direction drops below `sq_release` = −0.15 (it starts opening to release), or the hold cue ends, the same amount is opened again within one block. Only the executed finger commands change (the world model sees the modified block as executed); the agent uses only its images and its own actions.
  - Mechanism check on the first 16 episodes (`runs/dev/harness/sq_check.py`). It switches on a median of **20 steps after the lift** (10–90%: 14–94). The grip force of the carried box rises from 52 to 86 N and from 63 to 96 N (median per-carry change **+34 to +36 N**, as predicted from ~84 N/rad). It is handed back at the policy's release in most carries. About 12 of 57 triggers are false holds (empty hand, no contact, mostly late in an episode after failed grasps); those are undone 4–13 blocks later, when the hold cue ends. About 6 more fire during a grasp attempt.
- **`fsmooth`, `fs_k`** (`cells/r6d_dev.py` = r6c + this): add `fsmooth` × the z-scored total variation of each candidate's finger command along the closing direction over its first `fs_k` = 8 blocks, starting from the last executed block, × the cost spread. It targets directly the finger jitter that the inverse-dynamics penalty turned out to suppress (offline checks). No model calls.
- **`sq_gate`, `sq_win`** (`cells/r6e_dev.py` = r6d + this): allow a squeeze only if the agent's own executed finger commands have closed the hand by more than `sq_gate` rad along the closing direction since its most open point in the last `sq_win` = 60 blocks. It is computed from the agent's own actions, so it needs no joint limits. Offline on the first 16 squeeze episodes: real carries trigger at ≥ 1.7 rad (10th percentile), false holds at a median ~0.05. A gate of 1.0 keeps **100% of real triggers and 20% of false ones**. A window over the last 30–60 steps doesn't work: the closing happens 40–100 steps before the hold becomes visible.
  - Interim diagnosis at ~34 episodes per set: Δ −0.03 (seed 1) and +0.11 (seed 0). The drop rate per carry is unchanged overall (0.294 vs 0.292), because the two box sizes move in opposite directions. Short boxes improve (0.11 vs 0.16). Tall boxes don't (0.56 vs 0.51), and their drops move to the tower: 56–71% of tall-box drops happen within 5 cm of the tower's xy, at stack height, vs 33–44% in the control. 24 of 27 came ~23 steps after the squeeze was handed back at the policy's release (box ~2 cm from the tower). Drops also come later after the squeeze starts (median 170–206 steps vs ~100). **The squeeze carries tall boxes to the tower, but releasing the extra closure together with the policy's own opening makes the tall-box release fail.**
- **`sq_tower`, `sq_back`** (`cells/r6f_dev.py` = r6e + this; squeeze v2): hand the squeeze back gradually over `sq_back` = 2 blocks as soon as the images show something above the tower (tower taller than its last clear measurement, the cue the hold detector already uses), i.e. before the policy starts its release; and don't start a squeeze while that cue is on. It was designed from the val 201–300 squeeze episodes, so it is tested on val 101–200.
- **`coh_dims`** (`cells/r6g_dev.py` = r6f + this): compute the coherence mismatch over the wrist commands only (`"wrist"`, 3 dims), the finger commands only (`"fingers"`, 22) or all 25 (`"all"`, as in `final_F`). It tests how coherence helps: the finger-smoothness term cut jitter hard without a clear gain, which points at the wrist (a consistent approach path) rather than the fingers.

### Round 6 results

| # | Arm (on top of cell 7) | Result |
|---|---|---|
| 27 | **Weight 1.0, third confirmation set** (seed 0, val idx 200–299, vs `r3_combo200` = the cell-7 config; `results/r5_inv10_s0b.jsonl`) | **Δ +0.34 ± 0.14** (45/26/29): 1.54 → 1.88 boxes, ≥2 0.53 → 0.63, ≥3 0.12 → 0.30, placements 1.39 → 1.61, grasp success 0.59 → 0.66. **Pooled over the 268 confirmation episodes: +0.24 ± 0.09, bootstrap 95% CI +0.07 … +0.41.** **Promoted: cell 7 = `final_E`** (`final_C` + `inv_penalty=1.0`), see the round-6 summary. |
| new | **Scoring horizon 8 blocks instead of 16** (`horizon=8`; seed 1, val idx 200–299 vs `r5_c7_s1`; `results/r6_h8_s1.jsonl`) | **Δ −0.42 ± 0.16** (13/14/26) after 53 episodes, bootstrap 95% CI −0.72 … −0.09; stopped early as clearly harmful. Lifts 1.92 vs 2.21, placements 1.38 vs 1.68, ≥3 boxes 0.08 vs 0.28. Scoring at 8 blocks asks the hand to reach a subgoal ~one gap away in half the time, so it rushes. The 16-block terminal cost (≈ one subgoal gap) is the right match. **Harmful.** |
| 4 (revisited) | **τ = 0.25 on top of the stage jump + escape** (`switch_tau=0.25`, i.e. cell 8's own τ; on top of `final_C`; seed 1, val idx 200–299 vs `r5_c7_s1`; `results/r6_tau025_s1.jsonl`) | **Δ −0.07 ± 0.11** (25/46/29; bootstrap 95% CI −0.29 … +0.15). The mechanism worked as predicted: the index is on the right stage in 84% of blocks vs 78%, ahead 13.6% vs 20.6%, behind 2.3% vs 1.1%. But boxes did not follow, and grasp success fell from 0.68 to 0.61. Like round 2's oracle index (−0.35), **a more accurate subgoal index does not produce more boxes**; τ 0.5's leniency costs nothing. **Not adopted.** |
| 31 (BID-style) | **Coherence with the previous plan, weight 0.5** (`coherence=0.5, coh_k=4`; on top of `final_C`; seed 0, val idx 100–199 vs `r4_ctrl`; `results/r6_coh05.jsonl`) | **Δ +0.18 ± 0.11** (39/35/26; bootstrap 95% CI −0.04 … +0.40). ≥2 boxes 0.57 → 0.68, P(2\|1) 0.63 → 0.73, placements 1.56 → 1.70, grasp success 0.65 → 0.66. It changes the pick in ~36% of replans. **Promising, not yet significant.** Then tested on top of `final_E` (next row). |
| 31 (BID-style) | **Coherence 0.5 on top of `final_E`, two sets** (seed 0 and seed 1, val idx 200–299, vs `r5_inv10_s0b` / `r5_inv10_s1`; `results/r6_E_coh05_s0.jsonl`, `results/r6_E_coh05_s1.jsonl`) | Seed 0: **Δ −0.02 ± 0.13** (32/31/37); seed 1: **Δ +0.11 ± 0.13** (32/39/29). Pooled over 200 episodes **+0.045 ± 0.091** (bootstrap 95% CI −0.13 … +0.23). At halfway both sets read +0.2, then regressed. With the `final_C` set: +0.09 ± 0.07 over 300 episodes (CI −0.05 … +0.23). Secondary signals are mixed (seed 1: ≥3 boxes 0.29 → 0.36, placements 1.79 → 1.92; seed 0: placements 1.61 → 1.71 but P(2\|1) 0.72 → 0.68). **Not adopted**: if it helps at all, the gain is below ~0.1 boxes. (Pooled with `runs/dev/harness/pool.py`.) |
| 31 (BID-style) | **Coherence 1.0 on top of `final_E`** (`coherence=1.0`; seed 0, val idx 100–199 vs `r5_inv10_s0all`; `results/r6_E_coh10_s0a.jsonl`) | **Δ +0.30 ± 0.15** (47/23/30; bootstrap 95% CI +0.02 … +0.58): 1.77 → 2.07 boxes, ≥2 0.58 → 0.67, ≥3 0.23 → 0.39, P(2\|1) 0.64 → 0.72, lifts 2.22 → 2.45, placements 1.58 → 1.87, grasp success 0.65 → 0.68 (drops 0.66 → 0.77 with the extra lifts). Weight 0.5 gave only +0.045 on 200 episodes of the other sets, so weight 1.0 is **being replicated** on seed 0 and seed 1, val idx 200–299 (`results/r6_E_coh10_s0b.jsonl`, `results/r6_E_coh10_s1.jsonl`) before any change to cell 7. |
| new (drops) | **Grip squeeze v1, 0.4 rad** (`squeeze=0.4`; seed 1 and seed 0, val idx 200–299 vs `r5_inv10_s1` / `r5_inv10_s0b`; `results/r6_E_sq04_s1.jsonl`, `results/r6_E_sq04_s0b.jsonl`) | Physically it works: it starts ~20 steps after the lift and adds +34–36 N of grip. But at ~50 episodes per set **Δ −0.15 ± 0.16 and −0.06 ± 0.12, pooled −0.10 ± 0.10** (99 episodes, CI −0.29 … +0.09), drifting down. **Stopped** (no realistic chance of a clear gain). Diagnosis (see `squeeze` under New switches): short boxes drop less (0.11 vs 0.16 per carry), but tall boxes now reach the tower and fail there (56–71% of their drops within 5 cm of the tower, ~23 steps after the hand-back at the policy's release). → squeeze v2 (`sq_tower`) on val 101–200. |
| new (drops) | **Grip squeeze v2** (`squeeze=0.4, sq_gate=1.0, sq_tower=true`; seed 0, val idx 100–199 vs `r5_inv10_s0all`; `results/r6_E_sqv2_s0a.jsonl`) | Works as designed: 123 squeezes, 96 handed back over the tower before the release, 45 false holds gated out, 32 skipped because the box was already over the tower; grip +35 N. **But drops don't fall**: 0.25 vs 0.24 per carry (tall 0.44 vs 0.42, short 0.17 vs 0.11). **Δ −0.07 ± 0.18** after 48 episodes. **Stopped.** Together with v1: **the force–drop link in the logs is not causal.** A firmly placed grasp produces both high force and few slips, and adding force to a poorly placed grasp doesn't stop the slip. This closes the squeeze line (drops trace back to the grasp geometry, like grasp failures). |
| 31 (BID-style) | **Coherence 1.0 on top of `final_E`, replication** (seed 1 and seed 0, val idx 200–299, vs `r5_inv10_s1` / `r5_inv10_s0b`; `results/r6_E_coh10_s1.jsonl`, `results/r6_E_coh10_s0b.jsonl`) | Seed 1 (100 episodes): **Δ +0.22 ± 0.13** (42/31/27), 1.98 → 2.20 boxes, ≥3 0.29 → 0.37, placements 1.79 → 1.97, grasp success 0.69 → 0.75. Seed 0 (100 episodes): **Δ +0.26 ± 0.13** (44/29/27; +0.47 at 72 episodes, when it was promoted), ≥3 0.30 → 0.36, placements 1.61 → 1.91, grasp success 0.66 → 0.72. **Pooled over the 200 replication episodes +0.24 ± 0.09, bootstrap 95% CI +0.06 … +0.42**; with the first set +0.26 ± 0.08 over 300 (CI +0.11 … +0.41). **Promoted: cell 7 = `final_F`** (see the round-6 summary). |
| new (jitter) | **Finger-smoothness term 1.0 on top of `final_E`** (`fsmooth=1.0, fs_k=8`; seed 0, val idx 100–199 vs `r5_inv10_s0all`; `results/r6_E_fs10_s0a.jsonl`) | **Δ +0.22 ± 0.15** (41/31/28; bootstrap 95% CI −0.08 … +0.52): 1.77 → 1.99 boxes, ≥3 0.23 → 0.36, placements 1.58 → 1.81, grasp success 0.65 → 0.72. Pre-grasp finger flips 4.3 → 2.5 (failed grasps) and 3.7 → 3.0 (successful ones), far below what coherence does. On the same episodes coherence 1.0 gave +0.30. **Promising, unconfirmed.** The relevant question is whether it adds to coherence, so it is being tested on top of `final_F` (`results/r6_F_fs10_s1.jsonl` vs `r6_E_coh10_s1`). |
| 31 (dose) | **Coherence 2.0 instead of 1.0, on top of `final_F`** (seed 1, val idx 200–299 vs `r6_E_coh10_s1`; `results/r6_F_coh20_s1.jsonl`) | **Δ −0.03 ± 0.13** (37/25/38; bootstrap 95% CI −0.28 … +0.22): 2.17 vs 2.20 boxes, ≥3 0.38 vs 0.37, grasp success 0.68 vs 0.75. Doubling the weight changes nothing measurable. With 0.5 at +0.045, **1.0 is the right weight. Not adopted.** |
| 31 (overlap) | **Coherence over 8 blocks instead of 4, on top of `final_F`** (`coh_k=8`; seed 0, val idx 200–299 vs `r6_E_coh10_s0b`; `results/r6_F_cohk8_s0b.jsonl`) | **Δ −0.25 ± 0.22** after 40 episodes (12/8/20). Stopped for time (end of the day's budget), no sign of a gain. |
| 31 (mechanism) | **Coherence over the wrist commands only, on top of `final_F`** (`coh_dims="wrist"`; seed 0, val idx 100–199 vs `r6_E_coh10_s0a`; `results/r6_F_cohwr_s0a.jsonl`) | **Δ −0.06 ± 0.13** vs all-dims coherence (31/29/40; CI −0.32 … +0.20), and **+0.24 ± 0.13 vs `final_E`** on the same episodes (all-dims coherence: +0.30). The 3 wrist dims carry essentially the whole coherence effect, so **it works by keeping the approach path consistent**, not by smoothing the fingers. Not adopted (no gain over all dims). |
| new (jitter) | **Finger-smoothness term added to `final_F`** (`fsmooth=1.0` + coherence 1.0; seed 1, val idx 200–299 vs `r6_E_coh10_s1`; `results/r6_F_fs10_s1.jsonl`) | **Δ +0.22 ± 0.19** after 64 episodes (29/16/19; CI −0.16 … +0.59), stopped at the end of the day: 2.41 vs 2.19 boxes, ≥3 0.39 → 0.47, placements 1.94 → 2.06, grasp success 0.75 → 0.76. Same size as on `final_E` (+0.22 ± 0.15), so it seems to add to coherence. Naively pooled over the two sets (different bases, 164 episodes) about +0.22 ± 0.12. **Not promoted** (no confirmation interval excludes 0). **First thing to confirm:** finish this set (`harness/launch6.sh` resumes it) and run a second one. |

### Final planner of round 6 (now in cell 7)

Cell 7 = `runs/dev/cells/final_F.py` (583 lines) = `final_E` + **`coherence=1.0`**. `final_E` = `final_C` (round-1 τ 0.5 + bf16, stage jump, stall escape) + **`inv_penalty=1.0`**.

At each replan, after the world-model cost of the 16 candidates:
1. **Inverse-dynamics penalty.** The world model's own inverse-dynamics head (`encoder.inverse`) reads an action back from every pair of consecutive imagined latents of each candidate, starting from the current latent. The mean squared mismatch with the candidate's commanded blocks is z-scored across the 16 candidates and added at 1.0 × the standard deviation of the candidates' costs. This disfavours imagined futures the world model can't explain with their own actions. In practice it largely suppresses the policy's finger jitter.
2. **Coherence.** The mean squared mismatch between each candidate's first 4 blocks and the 4 blocks the previously chosen chunk had lined up next is z-scored and added at 1.0 × the same cost spread. This favours continuing the current plan. It is reset after the scripted escape blocks.

No extra policy samples; one batched inverse pass per replan.

Checks:
- `final_E`: 60 replans action-identical to `cells/r5_dev.py` with `inv_penalty=1.0`.
- `final_F`: closed-loop action-identical to `cells/r6b_dev.py` with `coherence=1.0` for 200 calls (`harness/equiv_loop.py`), plus 60 frame-stream steps. With `coherence=0`, it is identical to `final_E` for 150 calls.
- Only cell 7 differs from git HEAD. Notebook runs: `runs/r6-final-E-inv10/`, `runs/r6-final-F-coh10/`.
- Backups of the notebook before each change: `runs/dev/backups/colab.before_r6_finalE.ipynb`, `runs/dev/backups/colab.before_r6_finalF.ipynb`.
- To revert one step: `cd runs/dev && ../../.venv/bin/python harness/sync_cell7.py cells/final_E.py` (or `cells/final_C.py` for two steps).

Controls for arms on top of `final_F` already exist on every dev set (the coherence-1.0 runs): `results/r6_E_coh10_s1.jsonl` (seed 1, val idx 200–299), `results/r6_E_coh10_s0b.jsonl` (seed 0, val idx 200–299), `results/r6_E_coh10_s0a.jsonl` (seed 0, val idx 100–199). Controls on top of `final_E`: `results/r5_inv10_s1.jsonl`, `results/r5_inv10_s0b.jsonl`, `results/r5_inv10_s0all.jsonl`.

## Round 7 (2026-11-27): confirm the finger-smoothness lead, screen new ideas on top of `final_F`

Cell 7 = `final_F` at the start (inverse-dynamics penalty 1.0 + coherence 1.0). Controls on the same episodes are the coherence-1.0 runs: `results/r6_E_coh10_s1.jsonl` (seed 1, val idx 200–299), `results/r6_E_coh10_s0b.jsonl` (seed 0, val idx 200–299) and `results/r6_E_coh10_s0a.jsonl` (seed 0, val idx 100–199).

Protocol (per the user): new ideas first get a **50-episode screen** (val idx 100–149, seed 0, vs `r6_E_coh10_s0a`; SE ≈ 0.15–0.18). Only promising ones are extended to 100 episodes and a second fresh set. Promotion into cell 7 still requires a confirmation interval that excludes 0 on episodes that played no part in choosing the idea. Launcher: `runs/dev/harness/launch7.sh NAME SOURCE CFG FIRST SEED SCENES [WAIT_FOR WAIT_N]`.

### New switches

- **`wsmooth`, `ws_k`** (`cells/r6h_dev.py` = r6g + this): like `fsmooth`, but over the wrist. Add `wsmooth` × the z-scored total variation of the per-block mean wrist command (3 dims) over the first `ws_k` = 8 blocks, starting from the last executed block, × the cost spread. Motivation: the wrist-only coherence arm showed that coherence works through the wrist (a consistent approach path).
- **`wspeed`, `wsp_k`** (`cells/r7a_dev.py` = r6h + this): prefer slower wrist motion. Add `wspeed` × the z-scored mean wrist-command magnitude over the first `wsp_k` = 4 blocks × the cost spread. Motivation: `final_F` is not short of time, and grasps fail on centimetre misalignment, so a steadier approach might align better.
- **Medoid pick** (`select="medoid"`, built in round 3, never run): among the candidates whose score (cost + both terms) is within 0.25 × (median − best) of the best, pick the one whose imagined end latent is most central. A consensus choice that is robust to world-model noise, in the same spirit as the consistency terms that worked.
- **`term_win`** (`cells/r7b_dev.py` = r7a + this): score each candidate by its mean distance to the active subgoal over the last `term_win` imagined latents instead of only the final one. This makes the score less sensitive to the imagined timing (`term_win=3` = blocks 14–16). It differs from the harmful horizon-8 arm, which moved the target time itself.
- Coherence over 2 blocks (`coh_k=2`): 8 blocks read −0.25 at 40 episodes, so try shorter.
- **`align`, `al_T`** (`cells/r7c_dev.py` = r7b + this): **grasp-alignment gate from the images.** Reference vectors: for each box colour, the hand-minus-blob pixel vector (both views) in the first subgoal frame where a box of that colour touches the hand and has left its start position. At each replan with no visible hold, if a box touches the (dilated) hand mask in both views and its live vector deviates from its colour's reference vector by more than `al_T` px (8), add `align` × the z-scored first-block finger-closing amount × the cost spread. This penalizes closing the fingers while misaligned, so the world-model cost (which pulls the hand to the reference grasp pose) gets time to align it. It does nothing when the candidates agree about closing (spread < 0.02). Trace events: `al: gate` / `al: flat`.
- **`servo_al`, `sv_B`** (`cells/r7d_dev.py` = r7c + this): **wrist servo toward alignment.** Each step, the last executed block's summed wrist command (3D) and the hand-mask centroid's pixel motion in both views (4D) form a pair. A ridge fit over the last 80 pairs of the current episode (no cross-episode fitting) gives a pixel-per-command map. In pre-grasp (same trigger as `align`), each candidate's first `sv_B` = 2 blocks of wrist command predict the hand's pixel motion; add `servo_al` × the z-scored predicted remaining deviation from the reference hand-minus-box vector × the cost spread. Check on one 150-replan episode (`harness/sv_debug.py`): the map explains **94–97% of the hand's pixel motion** (R² per image axis), with a physically sensible structure (wrist height moves both views vertically).
- **`al_act`** (`cells/r7e_dev.py` = r7d + this): **direct wrist correction toward grasp alignment.** In pre-grasp (box touching the hand in both views, no visible hold, chosen block not yet closing, pixel misalignment > `al_T` = 6 px), solve the in-episode pixel-per-command map for the 3D wrist move that cancels the pixel error. Add only its horizontal part, capped at `al_act` = 0.3 command units per env step (≈0.45 cm), to the executed block; the height stays with the policy. A first version solved for horizontal only and misread height errors as sideways ones; fixed before any run. Check on one episode (`harness/ac_debug.py`): three corrections take the misalignment 22.7 → 9.5 → 6.1 px, after which it leaves the hand alone.
- **`coh_reset_switch`** (`cells/r7f_dev.py` = r7e + this): drop the coherence reference whenever the subgoal index changes, so the plan can adapt to the new target at once instead of being pulled toward a plan aimed at the old subgoal.
- **`lift_xy`, `lx_n`, `lx_z`, `lx_close`** (`cells/r7g_dev.py` = r7f + this): **lift straight up first.** A lift streak is a run of executed blocks whose mean clipped wrist-z command is above `lx_z` = 0.25. If the streak starts right after a grasp (net finger closing over the last 8 executed blocks > `lx_close` = 4, along the squeeze code's closing direction, and a colour blob touching the hand in either view), the horizontal wrist command of its first `lx_n` = 5 blocks is multiplied by `lift_xy` (0 = vertical only). The world model is given the executed (modified) block. Replay on 8 episodes saved with frames (`harness/lx_replay.py`): it covers 20 of 23 real lifts and changes 7% of blocks. Of its 24 false starts, 13 are empty lifts right after a failed grasp, where holding the wrist level does no harm.
- **`grip_xy`, `gx_close`, `gx_n`** (same file): **hold the wrist still while grasping.** When the executed block closes the fingers (closing amount > `gx_close` = 1) while a box touches the hand, multiply the horizontal wrist command of that block and of the next `gx_n` = 4 blocks by `grip_xy`. A lift streak that qualifies for `lift_xy` takes over. Replay (`harness/gx_replay.py`): it fires on 6% of blocks, 136 of 178 of them inside real grasp-attempt windows, and covers 42 of 43 attempts.
- **`rel_xy`, `rx_open`, `rx_n`** (`cells/r7h_dev.py` = r7g + this): **hold the wrist still while releasing.** When the executed block opens the fingers (closing amount < −1) while a box touches the hand, multiply the horizontal wrist command of that block and the next 2 by `rel_xy`. Logs: failed releases at the tower carry a few large sideways commands (means 0.22–0.49 vs 0.05–0.10 cm per block for placements; similar medians).
- **`abort_mis`, `ab_lift`, `ab_max`** (`cells/r7i_dev.py` = r7h + this): **abort a misaligned grasp.** When the executed block would start closing (closing amount > 1 after a block that did not close), no box is visibly held, and the image misalignment of the box touching the hand exceeds `abort_mis` px, replace the block by a straight lift (wrist z `ab_lift` = 0.5 per step, about 3.75 cm; fingers held). The planner then re-approaches with coherence reset. At most `ab_max` = 2 aborts until the next visible hold or stack change. The misalignment is the same image measure as `align`: |hand-minus-box vector − the colour's reference vector|. Smoke: it fires on scene 100169 at the call the replay predicted.
- **`start_cands`, `sc_calls`** (`cells/r7j_dev.py` = r7i + this): **more candidates for the opening approach.** For the first `sc_calls` = 16 replans (80 steps, the window in which the first box is chosen), sample `start_cands` candidates (64 or 128) instead of 16; after that it is the normal 16. Cost: 182 ms (64) or 293 ms (128) per replan during those 16 replans. Mechanism readout: `harness/first_box.py` (share of first attempts on the reference's first box, and on a tall box).
- **`first_short`, `fs_max`, `fs_hw`** (`cells/r7k_dev.py` = r7j + this): **no tall box first.**
  - **Trigger:** nothing is stacked yet, and the executed block would start closing on a box whose init-frame blob looks tall (height/width averaged over the views > `fs_hw` = 1.2).
  - **Action:** replace the block by a straight lift and force the stall escape (probe, home, index reset), so the policy chooses its first box again.
  - **Limits:** at most `fs_max` = 2 times per episode. Each use allows one extra escape, so the stall-escape budget is unchanged; `reset()` restores it.
  - **Smoke:** fires on scene 100060 (lift, then escape probe/retreat/reset).
- **`ljerk`** (`cells/r7l_dev.py` = r7k + this): **imagined-path plausibility.** Add `ljerk` × the z-scored mean squared second difference of each candidate's imagined latent path (current latent prepended) × the cost spread. Same family as the inverse-dynamics penalty, the one kind of term that has worked: disfavour imagined futures that jump.
- **`wm_dis`, `wd_ctx`** (`cells/r7m_dev.py` = r7l + this): **world-model disagreement penalty.** Imagine every candidate a second time with only the last `wd_ctx` = 2 real latents as context. Add `wm_dis` × the z-scored mean squared difference between the two imagined paths × the cost spread. This disfavours futures whose prediction depends on the context, i.e. uncertain ones, where the planner can exploit model errors (uncertainty-penalized planning, as in MOPO). One extra rollout per replan (160 ms per replan on an idle GPU).
- **Routes 1, 3, 4** (`cells/r7n_dev.py` = r7m + these; all off by default):
  - **`al2`, `al2_T`, `al2_cap`** (route 1). In pre-grasp (a box blob touches the hand, nothing held, the block not closing, the hand descending): take the blob nearest the hand and its colour's expert reference, and compute est = −M⁺(v − v_ref) with the in-episode map. If |est| > `al2_T` = 3 cm, add `al2` × |est|, capped at `al2_cap` = 1 cm, in est's direction to the block. At most once per approach.
  - **`esc_rot`, `er_ang`, `er_wait`** (route 3). At a closing onset, remember the box under the hand: its colour and its init-frame blob per view. If no visible hold follows within `er_wait` = 12 calls, and the box sits free of the hand, compare its blob's principal-axis angle with the init blob. A change > `er_ang` = 15° in either view forces the stall escape (probe, home, index reset). The first version also judged blobs still touching the hand, and forced one escape while the box was in fact held (the probe caught it and aborted); fixed before any run.
  - **`wander_n`, `wander_px`** (route 4). If nothing is held and no free box blob (outside the tower column) is within `wander_px` = 12 px of the hand centroid in either view for `wander_n` consecutive calls, force the escape. The counter is reset during escape blocks.
- **`pl2`, `pl2_T`, `pl2_cap`, `pl2_when`** (route 2; `cells/r7o_dev.py` = r7n + this): **placement correction.** The tower top is remembered per view from the last frame where the hand was clear of the tower. Trigger: a box visibly held, the hand over the tower column in both views, and (`pl2_when="over"`) the tower cue showing the box lowered onto the tower. Then v = hand − remembered tower top, est = −M⁺(v − v_ref[stack height]) with the expert reference. If |est| > `pl2_T`, add `pl2` × |est|, capped at `pl2_cap` cm, once per carry.
- Existing switches screened on top of `final_F`: `euler_steps=20` (policy sampler with 20 Euler steps instead of 10, 1.4× slower per replan: 155 vs 108 ms); `escape_fast=true` (also escape right after an image-detected empty lift; round 4 screened it on `final_C` at −0.12 ± 0.2, inconclusive).

- **Prepared cell `runs/dev/cells/final_G.py`** = `final_F` + `term_win=3` (default), only if the terminal-window confirmation holds. Closed-loop equivalence (`harness/equiv_loop.py`): identical to `cells/r7b_dev.py` with the `r7_F_tw3` config over 200 calls (with an escape cycle); with `term_win=1` identical to `final_F` over 120 calls. **Not synced into cell 7.**
- **Screen-set caution.** Nine arms were screened on the same 50 episodes (val idx 100–149, seed 0). Their deltas average about +0.03 with a spread of ~0.18, which is what noise at SE ~0.19 looks like. The best of nine is expected near +0.3 by chance alone, so the top screens (terminal window +0.36, 2-block coherence +0.28) must be judged on fresh sets only.

### Offline check (round 7)

- **Is a slower approach better for grasps?** (Motivation for `wspeed`.) 1,064 real attempts in the three `final_F` runs. **No: the reverse.** Wrist speed in the 10 blocks before the attempt is 0.43 cm/step for successes vs 0.37 for failures; attempts in the slower half succeed 61% vs 78%. The same holds over the last 3 blocks (0.33 vs 0.27). Hesitant, slow approaches are more often the failing retries. The `wspeed` screen still tests it causally, but the logs give it a negative prior.

- **Can the images measure grasp misalignment?** (The latent can't: r = 0.08.) On the 34 grasp attempts of the episodes saved with frames (`results/val_frames.jsonl`, an older cell, failure-heavy at 29–32% success), in both views: the vector from the attempted box's colour blob to the white hand mask's centroid. **Yes.** Compared with the median vector of successful attempts: Spearman **+0.86** with the true xy misalignment; successes deviate 2.9 px and failures 11.6 px; success is 60% below the median deviation and 6% above (`harness/align_pixels.py`). **Training-free version:** the target vector is taken from the reference subgoal frame where the reference holds a box of that colour. Spearman +0.78, 4.3 vs 10.6 px, again 60% vs 6% (`harness/align_ref.py`). Inside the agent class (`cells/r7c_dev.py`, `harness/al_validate.py`): measured on 30 of 34 attempts, Spearman +0.80; attempts above 8 px succeed 7% (14 attempts) vs 56% below.

- **Why boxes slip right after the lift** (motivation for `lift_xy`). 780 carries in the three `final_F` control runs (`r6_E_coh10_*`, privileged logs). The 143 boxes that fall more than 8 cm from the goal (slips) fall early: a median of 6 blocks after the lift (quartiles 3–10). The hand has risen 14.5 cm by then and moved sideways a median of only 3.1 cm. The lift is very regular: mean wrist-z command +0.37…+0.40 for blocks 0–4. **The horizontal wrist command during the first 2–4 blocks of the carry predicts the slip:**
  - median 0.60 vs 0.17 cm per block for carries that survive;
  - slip rate by quartile 0.07, 0.07, 0.13, 0.39.

  This holds within every stratum:
  - grip force low or high;
  - tall or short box;
  - tilted or level box;
  - hand–box offset low or high.

  In the offset × grip table the slip rate with above- vs below-median sideways commands is 0.03 → 0.09, 0.04 → 0.18, 0.04 → 0.11 and 0.19 → 0.47. Carries that survive lift almost straight up for ~4 blocks (0.40, 0.18, 0.10, 0.09 cm per block) and only then move toward the tower (1.8–3.3 cm per block from block 5). Slips wobble sideways from the start (0.80, 0.58, 0.51, 0.57). Analysis scripts: `carry_kin.py`, `carry_early.py`, `carry_early2.py`, `carry_profile.py` (scratchpad, analysis only).
- **The same for grasp attempts** (motivation for `grip_xy`). 1,160 real attempts, 72% success. The horizontal wrist command during the attempt is 0.12 cm per block for successes vs 0.30 for failures; success by quartile 0.84, 0.91, 0.72, 0.43. It already differs in the first blocks of contact (0.04–0.05 vs 0.10–0.25 cm per block). Within misalignment strata it still predicts: well-aligned attempts 0.94 vs 0.76, misaligned ones 0.78 vs 0.45. Part of this may be a symptom (a failing attempt moving off) rather than the cause. Only the closed-loop arm can tell.
- **What the stalls after the last placement consist of** (241 of the 300 control episodes end below 4 boxes with ≥ 500 steps left after their last placement).
  - What happens in the stall: in 148 the agent lifts a box but never places it; in 56 it attempts grasps but never lifts; in 37 it makes no attempt at all.
  - Grasps during stalls succeed far less often than overall (72%): 187/367 on upright boxes, 10/55 on boxes lying on their side, 4/30 on the tower's own top box.
  - Stall carries end in: early slip within 10 blocks of the lift 88, failed release at the tower 63, still held at the end 30, late slip 20.
  - Early slips are the largest single loss in stalls, which is the target of `lift_xy`.
- **Where boxes are lost under `final_F`** (`harness/taxonomy.py` on `r6_E_coh10_s1`, 100 episodes): 385 grasp attempts → 261 lifts → 197 placements. Losses:
  - 100 grasp failures;
  - 71 drops: about 34 slips in transit and about 25 releases 2–8 cm off the tower top (tower growth 0.77 at 2–3 cm, 0.06 at 3–5 cm, 1.00 within 1 cm);
  - 15 collapses.

- **Box rotation drives the grasp-failure cascade** (1,174 attempts, three `final_F` control runs). Boxes start axis-aligned, and the hand cannot rotate (3 translational wrist commands).

  | Box rotation from its start (mod 90°) | Attempts | Success |
  |---|---|---|
  | under 5° | 944 | 0.82 |
  | 5–15° | 83 | 0.33 |
  | 15–30° | 82 | 0.32 |
  | 30–46° | 65 | 0.23 |

  Boxes dropped earlier: 0.26 vs 0.77.
  - **What rotates the boxes.** One failed grasp rotates its box by ≥ 5° in 55% of cases (median 6°). Of the 230 attempts on rotated boxes, the box's last event was a failed grasp in 101, a drop in 81, a placement it was later knocked off in 25 and a bump in 18.
  - **Alternatives existed.** An unrotated free box was available in 215 of those 230 attempts, and 45% of episodes have at least one attempt on a rotated box.
  - **Steering through subgoals is weak.** After an escape the agent's next attempt is on a different box than the stage's reference box 83% of the time, so subgoal steering can't reliably move it to another box.
  - **Rotation is only partly visible.** Blob-angle change vs the init frame detects 59% of boxes rotated ≥ 10°, with 8% false alarms per sample.
- **Why the direct alignment correction (`al_act`) failed** (offline replay on the 20 episodes saved with frames, `harness/ac_replay.py`). In the blocks just before an attempt on that box, the needed horizontal correction is about 0.7–1.0 cm. The image + in-episode map estimate is 1.9–3.0 cm, with median cosine −0.24 … +0.03 to the needed direction, i.e. no directional information. Mid-approach (far from the box) the direction is right (cos +0.86), but that is where the policy needs no help. The images rank misalignment *magnitude* well, but at the grasp the hand occludes the box too much to give a usable correction *direction*. This closes the correction line.
- **Magnitude at the closing onset** (`harness/close_mis.py`, 72 attempts): when the policy starts closing on a box, image misalignment > 8 px → success 0.25 (16 attempts) vs 0.77 below; > 10 px → 0.20 vs 0.73. This motivates `abort_mis`. Replay of its trigger (`harness/ab_replay.py`, threshold 8): it fires 29 times in 20 episodes. 14 of those fires come right before a real attempt, and 11 of those 14 attempts failed. In total it would intercept 11 of the 35 failed attempts at the cost of 3 successful ones.

- **Stacking order matters** (300 control episodes).

  | First box placed | Episodes | Mean boxes |
  |---|---|---|
  | The reference's first box | 177 | 2.53 |
  | Another short box | 58 | 2.14 |
  | A tall box | 47 | 1.49 |

  Releasing a tall box onto the tower succeeds 0.63–0.67, against 0.95 for short on short. The reference order stacks short boxes first.
  - **The choice is made on the very first approach.** The first grasp attempt comes at median step 67 (90% by step 80). It is on the reference's first box in 204 of 300 episodes (2.30 boxes), on a tall box in 42 (1.43) and on another short box in 54 (2.02).
  - **It isn't proximity:** only 86 of 300 first attempts go to the box nearest the hand's start.
  - **Motivation for `start_cands`:** if more of the opening candidates head for the reference box, the subgoal cost can pick them.

- **Can the planner steer the first box?** Instrumented the first 12 replans of 8 scenes with 64 candidates (`harness/open_diag.py`; wrist command axes = world axes, 1.5 cm per unit per step, checked against the logged hand motion).
  - Only 18% of candidates head for the reference's first box (within 30° over their first 4 blocks). 70% of replans contain at least one.
  - **The world-model cost does not prefer them.** The 4 lowest-cost candidates head there 19% of the time. Against any of the first 8 subgoals as the target, the AUC of "ref-heading candidate scores better" is 0.46–0.57 (chance). The latent does not see which box a candidate is going for.
- **The first-box effect is causal-looking.** Within the same scene (across runs and seeds), a tall first box costs **0.85 ± 0.10 boxes** vs the reference box (137 pairs); a different short first box costs nothing (+0.02 ± 0.11, 163 pairs). With the `final_F` controls only, short-first minus tall-first is +0.91 ± 0.26 (22 scenes). Over all logged runs, 13.5% of episodes start on a tall box (1.21 boxes vs 1.94).
  - **Tall vs short is visible in the images.** The init-frame blob height/width, averaged over both views (> 1.2 = tall), is 91% accurate: tall recall 0.88, short called tall 0.07. Threshold chosen offline with the size labels.
  - **Replay of the `first_short` trigger** (`harness/fs_replay.py`, closing onsets before the first placement): tall attempts flagged 4/5, short ones wrongly flagged 4/24.

- **Route checks (offline, 20 + 32 episodes saved with frames: `results/r7_F_frames.jsonl`, `results/r7_F_frames2.jsonl`).**
  - **Route 1, remembered box position** (`harness/mem_replay.py`). Worse than the live measurement (held-out R² x −0.82; cosine +0.32). Boxes drift and get nudged before the grasp, so the remembered spot is stale. **The live hand-minus-blob vector does carry the direction:** a held-out linear map fitted on the simulator's labels gives cosine +0.89 … +0.93 where the needed correction is > 1 cm. That fit uses privileged labels, so it is only a ceiling. Label-free versions (`harness/selfcal_replay.py`) use the in-episode pixel-per-command map plus a reference: the expert's frames, or this episode's earlier successful grasps. For needed corrections > 1 cm they point the right way (cosine +0.84 … +0.98) but overshoot 2–3×, and for small errors they are noise.
  - **Route 1, predicted payoff** (`harness/align_policy_eval.py`, success-vs-deviation curve from the controls: 0.93 below 0.5 cm, 0.72 at 1.5–2, 0.45 at 2.5–3, 0.07 beyond 4 cm). On 158 attempts (52 episodes, 2 blocks before contact) the best thresholded, damped correction raises expected grasp success by only **+0.02** (0.68 → 0.70). All the best policies use the cross-episode reference; the per-scene expert reference is no better and goes negative (−0.02 … −0.03) with stronger damping. Large errors are few, and the small ones can't be fixed. The closed-loop screen (`al2`) tests it anyway.
  - **Route 2** (`harness/tower_replay.py`). Hand minus the remembered tower top predicts the needed placement correction well: 20 episodes R² +0.94 / +0.83, cosine +0.96. On all 52 episodes (66 releases onto a tower), median cosine +0.85, and +0.95 where the need is > 1.5 cm (23 releases). The magnitudes are noisier (R² x +0.31, y −0.66). Unlike at the grasp, nothing is hidden: the hand stays visible and the tower top doesn't move.
  - **Route 2, predicted payoff** (`harness/place_policy_eval.py`, 66 releases onto a tower, 2 blocks before release). Placement rate vs offset: 1.00 below 0.5 cm, 0.88–0.83 at 1–2.5 cm, 0.62 at 2.5–3, 0.29 beyond 3 cm.
    - The label-free expert reference (the expert's hand minus its tower top in its last frame before the release at the same stack height) is available for 86% of releases. It points the right way (cosine +0.85; +0.88 where the need is > 1.5 cm) and overshoots mildly (1.7 vs 1.2 cm).
    - **Best expected gain: +0.013 placement rate** (threshold 1 cm, damping 0.5, cap 1.5 cm). The cross-episode reference gives +0.026; this episode's earlier placements give +0.003.
    - Releases already land 82–85%, and the misses come from rare offsets > 3 cm, so even a good correction moves little. Screened in closed loop anyway (`pl2`).
  - **Route 3** (`harness/rot_after_fail.py`, 34 failed grasps). 65% leave the box rotated ≥ 5°. Blob-angle change > 15° in either view flags 59% of those and 25% of the unrotated ones. So rotation-filtered escapes land on rotated boxes ~81% of the time, against ~65% for escaping after every failed grasp.
  - **Route 4** (`harness/wander_replay.py`; nothing held, no free box within 12 px of the hand). Streak lengths: median 8 calls, 90th percentile 42. Streaks of ≥ 40 calls: 26, followed by a placement within 100 blocks in 15%. Streaks of ≥ 60 calls: 13, **never** followed by one. Trigger chosen: 40 calls.

### Round 7 results

| # | Arm (on top of `final_F`) | Result |
|---|---|---|
| new (jitter) | **Finger-smoothness term on top of `final_F`, confirmation** (seed 1, val idx 200–299 vs `r6_E_coh10_s1`, 100 episodes, completed; plus seed 0, val idx 200–299 vs `r6_E_coh10_s0b`, stopped at 40; `results/r6_F_fs10_s1.jsonl`, `results/r6_F_fs10_s0b.jsonl`) | Seed 1: **Δ +0.09 ± 0.15** (44/24/32; +0.22 at 64 episodes, then regressed), ≥3 0.37 → 0.41, drops 0.71 → 0.62. Seed 0: −0.15 ± 0.26 (40). **Pooled +0.02 ± 0.13 (140 episodes, CI −0.24 … +0.28).** On top of `final_E` it was +0.22 ± 0.15; on top of coherence it adds nothing measurable. Coherence and the inverse-dynamics penalty already suppress most of the finger jitter that this term targets. **Not adopted; the second set was stopped to free the GPU for screens.** |
| new (wrist) | **Wrist-smoothness term 1.0** (`wsmooth=1.0`; screen, val idx 100–149 seed 0 vs `r6_E_coh10_s0a`; `results/r7_F_ws10_a.jsonl`) | **Δ +0.10 ± 0.19** (50 episodes, 16/20/14): placements 1.90 → 2.04, drops 0.92 → 0.80, grasp success 0.72 → 0.74, ≥3 0.36 → 0.38. Mildly positive, within noise; below the +0.15 bar for extending. **Maybe.** |
| 26 (variant) | **20 policy Euler steps instead of 10** (`euler_steps=20`; screen vs `r6_E_coh10_s0a`; `results/r7_F_eul20_a.jsonl`) | **Δ 0.00 ± 0.19** (50 episodes, 19/14/17); 1.45× the agent time (840 vs 577 s per episode). Better-converged policy samples don't help. **No.** |
| new (wrist) | **Prefer slower wrist motion** (`wspeed=0.5`; screen; `results/r7_F_wsp05_a.jsonl`) | **Δ −0.24 ± 0.18** after 33 episodes (7/15/11), ≥3 0.36 → 0.21; stopped. Matches the offline finding that slow approaches go with failed grasps. **Harmful.** |
| PDF C (variant) | **Also escape right after an image-detected empty lift** (`escape_fast=true`; screen; `results/r7_F_escf_a.jsonl`) | **Δ −0.13 ± 0.10** after 39 episodes (4/27/8); stopped. Same direction as round 4 on `final_C` (−0.12). Escaping sooner after a failed grasp interrupts retries that would have worked. **No.** |
| new (grasp) | **Grasp-alignment gate from the images** (`align=1.0, al_T=8`; screen vs `r6_E_coh10_s0a`; `results/r7_F_al8_a.jsonl`) | **Δ 0.00 ± 0.08** (50 episodes, 5/39/6): grasp success 0.72 vs 0.71, placements 1.94 vs 1.90. Active: ~8 penalties and ~12 'flat' cases (candidates agreeing about closing) per episode, present before about half of all grasp attempts, at a median 16 px of misalignment. **Delaying the close while misaligned doesn't realign the hand**; the world-model cost doesn't correct centimetre errors either. **No.** The servo arm tests actively steering the wrist. |
| 13 | **Medoid pick** (`select="medoid"`; screen vs `r6_E_coh10_s0a`; `results/r7_F_medoid_a.jsonl`) | **Δ +0.02 ± 0.17** after 48 episodes (17/16/15), stopped; it read +0.50 at 16 episodes (early noise). Grasp success 0.72 → 0.67. **No.** |
| new (grasp) | **Grasp-alignment gate + wrist servo** (`align=1.0, al_T=8, servo_al=1.0`; screen vs `r6_E_coh10_s0a`; `results/r7_F_alsv_a.jsonl`) | **Δ −0.07 ± 0.11** after 43 episodes (9/23/11), stopped; vs the gate alone −0.05 ± 0.12. The servo was active 840 times (~20 per episode) with a well-fitting in-episode map, but grasp success fell 0.72 → 0.68. The policy's 16 candidates seldom contain a wrist motion that fixes a centimetre offset, and preferring the best of them doesn't produce better grasps. **No.** The misalignment is measurable from the images but not fixable through candidate selection; it would need direct wrist corrections (off the policy's distribution, which failed before, e.g. latent pull) or a policy that can be steered. |
| new (cost) | **Terminal-window cost: mean distance over the last 3 imagined latents** (`term_win=3`; screen vs `r6_E_coh10_s0a`; `results/r7_F_tw3_a.jsonl`) | **Δ +0.36 ± 0.21** (50 episodes, 22/13/15): 2.08 → 2.44 boxes; ≥2 0.68 → 0.80, ≥3 0.36 → 0.50, P(2\|1) 0.72 → 0.85, placements 1.90 → 2.20, drops 0.92 → 0.70, grasp success 0.72 → 0.77. Every secondary signal agrees. **The best screen of the day, so promoted to confirmation**: the remaining 50 episodes of val idx 150–199, plus two fresh 100-episode sets (seed 1 and seed 0, val idx 200–299; `results/r7_F_tw3_s1.jsonl`, `results/r7_F_tw3_s0b.jsonl`). It is the best of ~8 screens, so the screen value is inflated (winner's curse); only the fresh sets count. |
| 31 (overlap) | **Coherence over 2 blocks instead of 4** (`coh_k=2`; screen vs `r6_E_coh10_s0a`; `results/r7_F_cohk2_a.jsonl`) | **Δ +0.18 ± 0.18** (50 episodes, 14/21/15): ≥3 0.36 → 0.42, lifts 2.52 → 2.84, placements 1.90 → 2.10, grasp success 0.72 → 0.74. Second-best screen of nine, so it goes straight to a fresh set (seed 1, val idx 200–299 vs `r6_E_coh10_s1`; `results/r7_F_cohk2_s1.jsonl`). |
| new (cost) | **Terminal-window cost, confirmation** (`term_win=3`; the screen set extended to 100 episodes, plus fresh seed 1 and seed 0, val idx 200–299; `results/r7_F_tw3_a.jsonl`, `results/r7_F_tw3_s1.jsonl`, `results/r7_F_tw3_s0b.jsonl`) | **Did not replicate.** Fresh seed 1: −0.08 ± 0.20 (52); fresh seed 0: −0.09 ± 0.16 (53); **pooled fresh −0.09 ± 0.13** (105 episodes, CI −0.33 … +0.17). The screen set itself fell from +0.36 (first 50) to +0.06 ± 0.14 over all 100. **The screen was the winner's curse** (best of nine on the same 50 episodes). Stopped; `final_G` is not synced. |
| new (grasp) | **Direct horizontal wrist correction toward alignment** (`al_act=0.3, al_T=6`; screen; `results/r7_F_ac03_a.jsonl`) | **Δ −0.50 ± 0.17** after 24 episodes (2/11/11), stopped. Grasp success 0.68 → 0.55, lifts 2.42 → 1.96. It fired ~26 times per episode at a median *estimated* 6.1 cm horizontal error (90th percentile 13 cm), far beyond real misalignments. At run time the trigger often locks onto the wrong situation (another box touching the hand, a same-colour box of another size, or a mid-approach pose) and pushes a good grasp off target. The measurement works when the attempted box is known (offline, Spearman +0.80); **picking that box reliably at run time is the unsolved part.** **Harmful.** |
| 31 (overlap) | **Coherence over 2 blocks, confirmation** (`coh_k=2`; fresh seed 1 and seed 0, val idx 200–299, vs `r6_E_coh10_s1` / `r6_E_coh10_s0b`; `results/r7_F_cohk2_s1.jsonl`, `results/r7_F_cohk2_s0b.jsonl`) | **Did not replicate.** Seed 1: −0.09 ± 0.11 (80 episodes, 18/37/25), ≥3 0.39 → 0.31. Seed 0: +0.06 ± 0.18 (48). **Pooled fresh −0.03 ± 0.10** (128 episodes, CI −0.21 … +0.15); with the screen +0.03 ± 0.08 (178). Stopped. Second winner's-curse case after `term_win`. **No.** |
| new (wrist) | **Wrist-smoothness term, fresh set** (`wsmooth=1.0`; seed 0, val idx 200–299 vs `r6_E_coh10_s0b`; `results/r7_F_ws10_s0b.jsonl`) | **Δ +0.06 ± 0.20** after 48 episodes (20/11/17); drops 0.71 → 0.58; with the screen +0.07 ± 0.14 (98). No sign of an effect worth 200 more episodes; stopped to free the GPU. **No.** |
| new (coherence) | **Reset coherence when the subgoal index changes** (`coh_reset_switch=true`; screen vs `r6_E_coh10_s0a`; `results/r7_F_cohrs_a.jsonl`) | **Δ +0.34 ± 0.17** (50 episodes, 17/24/9): 2.08 → 2.42 boxes; ≥2 0.69 → 0.83, ≥3 0.35 → 0.46, P(2\|1) 0.72 → 0.85, lifts 2.52 → 2.73, placements 1.94 → 2.17, drops 0.88 → 0.62, grasp success 0.72 → 0.79. Every secondary signal agreed, but so did `term_win`'s, and this was the best of ~11 screens on the same 50 episodes. **Fresh sets** (seed 1 and seed 0, val idx 200–299; `results/r7_F_cohrs_s1.jsonl`, `results/r7_F_cohrs_s0b.jsonl`): −0.21 ± 0.19 and −0.42 ± 0.20 after 24 episodes each. **Pooled −0.31 ± 0.14** (48, bootstrap 95% CI −0.58 … −0.06). Grasp success 0.72 → 0.62 and 0.74 → 0.65, placements 1.79 → 1.54 and 2.21 → 1.67. **Harmful on fresh episodes; stopped.** The third screen winner in a row that was noise (after `term_win` and `coh_k=2`). Keeping the old plan's pull across a subgoal switch is not what hurts. |
| new (slips) | **Lift straight up first** (`lift_xy=0`; screen vs `r6_E_coh10_s0a`; `cells/r7g_dev.py`, `results/r7_F_lift0_a.jsonl`) | **Δ +0.10 ± 0.18** (48 episodes, 15/18/15), stopped at 48. The rule acts: sideways command in blocks 0–2 of a lift 0.37 → 0.03 cm per block. **But early slips barely move** (0.21 → 0.18 per carry over 41 common episodes; grasp success 0.72 → 0.71). The sideways wobble was a *symptom* of a poor grasp (low grip, tilt, offset), not the cause. **No.** |
| new (grasps) | **Hold the wrist still while closing** (`grip_xy=0`; screen; `results/r7_F_grip0_a.jsonl`) | **Δ +0.05 ± 0.20** (41 episodes), stopped. Sideways command during attempts 0.25 → 0.03 cm per block, **grasp success unchanged** (0.72 → 0.69). Same lesson: in failed grasps the hand's sideways motion follows the failure rather than causing it. **No.** |
| new (both) | **Lift straight + hold still while closing** (`lift_xy=0, grip_xy=0`; screen plus a speculative fresh set, seed 1, val idx 200–299; `results/r7_F_lg0_a.jsonl`, `results/r7_F_lg0_s1.jsonl`) | Screen **Δ −0.15 ± 0.18** (48 episodes); fresh −0.13 ± 0.29 (16), both stopped. Grasp success 0.72 → 0.79 and early slips 0.21 → 0.15, but failed releases at the tower 0.09 → 0.17 per carry and placements 1.98 → 1.73. **No.** |
| new (grasps) | **Abort a misaligned grasp** (`abort_mis=8`; `cells/r7i_dev.py`; screen + fresh seed 1 and seed 0, val idx 200–299, run together; `results/r7_F_ab8_a.jsonl`, `results/r7_F_ab8_s1.jsonl`, `results/r7_F_ab8_s0b.jsonl`) | +0.13 ± 0.09, +0.17 ± 0.16 and −0.33 ± 0.20 after 24 episodes each. **Pooled −0.01 ± 0.09** (72, CI −0.18 … +0.15), stopped. It fires in two thirds of episodes, ~1.5–2 times each, and often twice in a row. Grasp success does not improve (0.71/0.66/0.64 vs 0.68/0.72/0.74). After the lift the policy comes back down to the same misaligned spot, so the misalignment is a consistent error of the policy in that state, not sampling noise, and re-rolling the approach can't fix it. **No.** |
| new (releases) | **Hold the wrist still while releasing** (`rel_xy=0`; `cells/r7h_dev.py`; screen; `results/r7_F_rel0_a.jsonl`) | **Δ −0.42 ± 0.24** after 24 episodes (4/9/11): placements 2.04 → 1.50. Stopped. **Harmful.** |
| new (box order) | **64 candidates for the opening 16 replans** (`start_cands=64`; `cells/r7j_dev.py`; screen 24 + fresh seed 1 and seed 0, val idx 200–299, 40 each; `results/r7_F_sc64_*.jsonl`) | **The mechanism works:** the first placed box is tall in 13% vs 26% (seed 1) and 6% vs 18% (seed 0) of episodes, and is the reference box in 0.71 vs 0.53 and 0.82 vs 0.61. **Boxes don't follow:** fresh −0.25 ± 0.22 and −0.10 ± 0.23, **pooled −0.18 ± 0.16** (80, CI −0.49 … +0.14); screen −0.13 at 24. The streams diverge from the first call (no ties), so these comparisons are noisy. If the within-scene tall-first cost (≈ 0.85 boxes) were causal, halving tall-first starts should give about +0.13; the result sits ~1.9 SE below that. Stopped. Either the tall-first association is mostly a symptom of an episode already going badly, or harder opening selection costs something else (as 64 candidates and CEM did before). The `first_short` arms test the first of these with a sharper, tie-preserving design. **No.** |
| new (box order) | **128 candidates for the opening 16 replans** (`start_cands=128`; screen; `results/r7_F_sc128_a.jsonl`) | **Δ +0.16 ± 0.19** (50 episodes, 19/17/14); tall first placements 0.13 → 0.04 at 24 episodes. Not significant, and 64 was negative on fresh sets. **No.** |
| new (box order) | **No tall box first** (`first_short=true`; `cells/r7k_dev.py`; screen 24 + fresh seed 1 and seed 0, 16 each; `results/r7_F_fs_*.jsonl`) | −0.17 ± 0.08 (0/20/4), −0.06 ± 0.23, −0.13 ± 0.16. **Pooled −0.13 ± 0.09** (56, 3/45/8; CI −0.29 … +0.04). Stopped. In 7 of the 8 tall-first episodes it redirected, the policy went home and **picked the same tall box again**: its first-box choice is set by the scene, not re-drawn on a restart. The image tall/short call also fired on short boxes 5 times (3 of them the correct reference box), and those episodes lost boxes. **Harmful.** Together with the 64-candidate arm, the first-box choice can't be steered from the selection side, and the within-scene tall-first association is probably not causal. |
| new (selection) | **Imagined-path plausibility (latent jerk)** (`ljerk=1.0` and `0.5`; `cells/r7l_dev.py`; screen + fresh seed 1 and seed 0, 24 each; `results/r7_F_lj10_*.jsonl`, `results/r7_F_lj05_a.jsonl`) | Weight 1.0: +0.13 ± 0.33, −0.21 ± 0.26, −0.29 ± 0.29, **pooled −0.13 ± 0.17** (72, CI −0.46 … +0.21). Weight 0.5: −0.17 ± 0.25 (24). Stopped. **No.** |
| new (selection) | **World-model disagreement penalty** (`wm_dis=1.0` and `0.5`; `cells/r7m_dev.py`; screen + fresh seed 1 and seed 0, 16 each; `results/r7_F_wd10_*.jsonl`, `results/r7_F_wd05_a.jsonl`) | Weight 1.0: 0.00 ± 0.37, −0.06 ± 0.34, −0.81 ± 0.31, **pooled −0.29 ± 0.20** (48, CI −0.67 … +0.06). Weight 0.5: −0.63 ± 0.32 (16). Seed 0 set: grasp success 0.79 → 0.61, lifts 2.81 → 1.94. Stopped. Penalizing context-sensitive futures removes useful candidates rather than model exploits. **Harmful.** |
| route 4 | **Escape when the hand wanders** (`wander_n=40`; `cells/r7n_dev.py`; screen + fresh seed 1; `results/r7_F_wn40_a.jsonl`, `results/r7_F_wn40_s1.jsonl`) | Screen **−0.04 ± 0.09** (50, 4/38/8); fresh −0.13 ± 0.11 (24, stopped to free the GPU). **Pooled −0.07 ± 0.07** (74, CI −0.19 … +0.07). It fires ~1 time per episode and drives most escapes in those episodes. Going home sooner from a wandering hand doesn't produce boxes; long wanders are a symptom of an episode that is already stuck. **No.** |
| route 3 | **Escape after a failed grasp only when the box looks rotated** (`esc_rot=true`; screen; `results/r7_F_er_a.jsonl`) | **Δ −0.02 ± 0.07** (50, 2/45/3). About 2 checks per episode and 15 forced escapes in the first 24 episodes, but outcomes hardly change: going home after a rotated failure is no better than letting the policy carry on. **No.** |
| route 1 | **Damped alignment correction** (`al2=0.3, al2_T=3, al2_cap=1`; screen + fresh seed 1 and seed 0; `results/r7_F_al2_a.jsonl`, `results/r7_F_al2_s1.jsonl`, `results/r7_F_al2_s0b.jsonl`) | Screen +0.17 ± 0.16 at 24 episodes (grasp success 0.68 → 0.79), then **+0.06 ± 0.15 at 50** (grasp success 0.72 → 0.74). Fresh sets −0.13 ± 0.19 (15) and −0.29 ± 0.16 (14), grasp success 0.73 → 0.73 and 0.79 → 0.74; stopped. **Pooled −0.02 ± 0.10** (82, CI −0.22 … +0.17). The early jump was noise; the real effect is ~0, as the offline payoff estimate (+0.02 grasp success) predicted. **No.** |
| route 2 | **Placement correction over the tower** (`pl2=0.5, pl2_T=1, pl2_cap=1.5`, expert reference, trigger when the box is lowered onto the tower; `cells/r7o_dev.py`; screen + fresh seed 1 and seed 0, val idx 200–299; `results/r7_F_pl2_a.jsonl`, `results/r7_F_pl2_s1.jsonl`, `results/r7_F_pl2_s0b.jsonl`) | Screen **+0.06 ± 0.08** (50; +0.09 at 44). Failed releases at the tower 0.08 → 0.10, the opposite of what it targets. **Fresh sets +0.02 ± 0.09 and −0.02 ± 0.10** (44 each), **pooled 0.00 ± 0.07** (88, CI −0.13 … +0.13). Failed releases 0.091 → 0.080 and 0.124 → 0.123. With the screen: +0.02 ± 0.05 (139). The offline estimate (+0.013 placement rate) was right: releases already land ~85%, and the misses come from rare large offsets. **No.** |
