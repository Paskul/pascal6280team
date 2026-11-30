# Final results: the planning track (four-box stacking with a latent world model)

## Official results (30 Nov 2026): 300 validation scenes × sample seeds 0, 2 and 3

**On the official benchmark, `final_H` stacks 3.09 boxes per episode: 2.2× the original planner (1.41) and 2.4× the policy alone (1.27).** It stacks all four boxes in 49% of episodes; the original planner did so in 2.4%. We ran the course's own `evaluate.py` with the training README's Stage 5 command (`--scenes 300 --sample-seeds 0 2 3`). The scenes, seeds, horizon, target count and metric are unchanged. The only change is how `evaluate.py` builds the agent: it loads `GoalPlanningAgent` from cell 7 of the notebook.

| Selection | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes |
|---|---|---|---|---|---|---|
| one sample, no goal (`LatentPolicyAgent`): official baseline | 81.4% | 35.7% | 8.6% | 1.1% | 99.4% | 1.27 |
| 16 samples, subgoals every 80 steps, τ = 0.25 (`GoalPlanningAgent`): official baseline | 85.2% | 41.4% | 11.8% | 2.4% | 99.1% | 1.41 |
| **`final_H`, ours (cell 7)** | **98.7%** | **91.8%** | **70.1%** | **48.9%** | **100.0%** | **3.09** |

The columns are the README's. ≥1 to 4 give the share of episodes whose goal-zone stack reaches at least that many boxes at some point. Grasp is the share of episodes in which the hand grasps a box, and Mean boxes is the average peak stack. The baseline rows are the README's numbers. Recomputed from the authors' per-episode reports (Hugging Face, `eval/planning-val300/`), they match to the last digit.

- **+1.69 boxes per episode over the original planner** (± 0.05 SE; 95% CI +1.58 … +1.79). Paired by scene and seed over all 900 episodes, `final_H` stacks more boxes in 720 pairs, the same in 113 and fewer in 67. Over the policy alone the gain is +1.83 (CI +1.72 … +1.93). The CIs come from a scene bootstrap. The same bootstrap reproduces the README's own planning gain exactly: +0.14 (0.06–0.22).
- **By seed:**

  | Sample seed | `final_H` | ≥1 / ≥2 / ≥3 / 4 | Original planner (official) | Policy alone (official) |
  |---|---|---|---|---|
  | 0 | 3.17 | 98.7 / 93.3 / 73.0 / 51.7% | 1.44 | 1.21 |
  | 2 | 3.04 | 98.3 / 90.7 / 67.3 / 47.3% | 1.41 | 1.28 |
  | 3 | 3.08 | 99.0 / 91.3 / 70.0 / 47.7% | 1.37 | 1.31 |
  | **All 900** | **3.09** (95% CI 3.01 … 3.18) | 98.7 / 91.8 / 70.1 / 48.9% | 1.41 | 1.27 |

- **The fresh seeds score slightly lower.** Development used sample seeds 0 and 1 only. On seeds 2 and 3 (600 episodes, used before only for the demo scene) `final_H` scores **3.06** (CI 2.96 … 3.15), against 3.17 on seed 0. Our development estimate of 3.16 (CI 3.05 … 3.27) was therefore about 0.1 optimistic. The gap is within the seed-to-seed spread of the baselines (1.21–1.31 and 1.37–1.44).
- **It is the same agent we developed.** 250 of the seed-0 episodes (val idx 0–149 and 200–299) were also run in the dev harness, and the official run reproduces all of them exactly: same box count, same placement steps, same episode length.

### Config
- **Agent:** `final_H`, the `GoalPlanningAgent` class in cell 7 of `assignment/planning/colab.ipynb` (sha256 `81a869dd…`; identical to `runs/dev/cells/final_H.py`).
- **Frozen files, as downloaded:**
  - policy `checkpoints/policy/df-smwm-c1-sigma04/policy.pt`;
  - world model `checkpoints/jepa/smwm-c3/model.pt`;
  - subgoals `dataset/goals/scripted-val300-every80/goals.npz`.
- **Constructor arguments** (`--configs`, the same as the README's row 2 and notebook cell 8): `{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}`.
- **Settings inside the class.** These are its defaults; every report also stores them under `agent_source.defaults`. Section 6 describes each.

  | Setting | Value | Role |
  |---|---|---|
  | `switch_tau` | 0.5 | subgoal switching threshold, used instead of τ = 0.25 |
  | `bf16_sampling` | on | policy sampler in bf16 |
  | `stage_jump` | on | jump the subgoal index forward when the images show a taller tower |
  | `escape`, `escape_d`, `escape_max` | `"home"`, 500 steps, 3 | stall escape to the start pose |
  | `inv_penalty` | 1.0 | inverse-dynamics consistency penalty |
  | `coherence`, `coh_k` | 1.0, 4 blocks | coherence with the previous plan |
  | `stage_move` (`sm_hover`, `sm_off`, `sm_up`, `sm_v`) | on (22 cm, (−3.4, +0.6) cm, 4 cm, 0.8) | choose the next box and put the hand above it |
  | candidates per decision | 16 | as the baseline |
  | off | — | stall release, path cost, warm start, MC dropout, grip squeeze (tested, not adopted) |

- **Benchmark settings (unchanged):**
  - the first 300 validation scenes from seed 100000 (100035 … 103240);
  - sample seeds 0, 2 and 3 (episode seed = scene + 10⁶ × sample seed);
  - target count 4 and horizon 1,795 control steps;
  - metric: the peak number of stacked boxes.

### Compute ratio: 0.56
- **Definition.** The compute ratio compares wall-clock time per decision (per `agent.step` call): `final_H` divided by the official planner (`agent.py`'s `GoalPlanningAgent`, the README's row 2). This is the time `evaluate.py` itself logs as `agent_s`.
- **Measurement.** Both agents ran through the same `evaluate.py`, back to back, with one worker each on the same otherwise idle A5000. They played the same 3 validation scenes (100035, 100038, 100057) with sample seed 0. Files are in `runs/official-val300-timing/`.

  | Agent | Time per decision | Decisions timed | Planning time per episode | Boxes (3 scenes) |
  |---|---|---|---|---|
  | Original planner (README row 2) | 176.2 ms | 1,077 | 63 s | 3, 1, 2 |
  | **`final_H`** | **98.6 ms** | 904 | 30 s | 4, 3, 4 |
  | **Ratio** | **0.56** | | 0.47 | |

- **Same model work, less time.**
  - Each planning call does the same model work as the baseline: 16 candidate chunks from the policy (10 denoising steps each) and 16 world-model rollouts of 16 blocks. The only extra is one small inverse-dynamics pass over the imagined latents, so counted in model calls the ratio is about 1.0.
  - It takes less time because the policy samples in bf16, and because the scripted hand moves (stage moves, escapes) skip the models entirely.
  - The image processing runs on the CPU, at a few milliseconds per call.
  - Box identification at `reset` costs about 0.4 s per episode, outside `agent_s`.
  - Planning time per episode falls further (0.47×) because successful episodes end early.
- **Cross-checks.**
  - The earlier microbenchmark (`runs/dev/harness/time_step.py`: a fixed frame stream, median per call) gave 110 vs 241 ms, a ratio of 0.46.
  - Under the benchmark's full load (32 workers on two GPUs), `final_H` averaged 1.43 s per decision. The original planner wasn't run under that load, so this number isn't used for the ratio.
  - The whole benchmark took **3 h 58 min** for 900 episodes on two power-braked RTX A5000s.

### How the run was made
- **Command** (`runs/official-val300/launch.sh`): the README's row-2 command plus `--agent-source`, this machine's GPUs and workers, and an output folder:
  ```bash
  python -m assignment.training.planning.evaluate \
    checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt \
    --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
    --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
    --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
    --agent-source assignment/planning/colab.ipynb \
    --gpus 0,1 --workers 32 --out-dir runs/official-val300
  ```
- **`evaluate.py` changes.** These are the only repo change. They were committed right after the run, together with the results, so the reports carry `code: d9f9a7b…-dirty` (commit d9f9a7b plus this change).
  1. `--agent-source PATH`: with `--kind goal`, the agent is built from the notebook code cell that defines `GoalPlanningAgent` (cell 7) instead of `agent.py`. Without the flag, nothing changes.
  2. Each report records that source (path, sha256 of the cell, the class's settings), and its file name gets `.agent-colab`.
  3. Each finished episode is also printed and appended to `<report>.episodes.jsonl`, for progress and crash safety. Jobs are submitted exactly as `pool.map` did, and results keep the same order.

  Scenes, seeds, horizon, target count, the metric and the summary code are untouched.
- **Checks before the run:**
  - the world model is md5-identical to the one the dev runs used, and the policy weights are identical;
  - the goals file covers all 300 scenes;
  - a 3-scene smoke test through `evaluate.py` reproduced the dev episodes exactly.
- **Files:**
  - `runs/official-val300/`: the three reports, per-episode logs, `run.log` and `summary.txt`;
  - `runs/official-val300-timing/`: the compute-ratio runs;
  - `runs/dev/harness/official_summary.py`: computes every number in this section.

---

*Written 2026-11-28. The final planner is `final_H`: the `GoalPlanningAgent` class in cell 7 of `assignment/planning/colab.ipynb` (source copy: `runs/dev/cells/final_H.py`). Every number below comes from logged runs; the running log with all details is `notesForRunning.md`.*

**Contents**
1. Bottom line
2. The task, the rules, and how we measured
3. Where we started
4. How we got here, round by round
5. What the history taught us
6. The final planner: what `final_H` does
7. Results in full
8. Why we did not train
9. Pros and cons
10. Why this is a much stronger result than where we started
11. Why little room is left for non-learned improvement
12. Other notes

Appendix A lists every idea we tested; Appendix B is a glossary.

---

## 1. Bottom line

- **Official benchmark (30 Nov; top of this document): 3.09 boxes per episode over 300 scenes × seeds 0, 2 and 3, against 1.41 for the original planner and 1.27 for the policy alone** (+1.69, 95% CI +1.58 … +1.79). The bullets below are the development results of 28 Nov.
- **`final_H` stacks 3.18 boxes per episode on average, against 1.32 for the planner we started from** (250 paired validation episodes, +1.86 ± 0.08). It stacks all four boxes in **52%** of episodes; the original planner did so in **1%**.
- On 100 episodes from scenes not used since round 1 (val idx 0–99), it stacks **3.13 vs 1.46** (+1.67 ± 0.15, 95% CI +1.38 … +1.96; all four boxes 54% vs 2%).
- **It is training-free.** Only cell 7 changed. The agent uses only what the notebook gives it: the camera frames, the subgoal images, and fixed constants of this environment (camera geometry, box colours). The world model and policy are used frozen, as downloaded. Each step takes about 110 ms, against about 241 ms for the original planner.
- **For scale:** the privileged teacher that generated the 20,000 training demonstrations sees the exact simulator state, and it averages 3.16 boxes. `final_H` reaches that level from two 128-pixel camera views.
- **The story in one sentence:** most attempts to make the planner *choose better* among the policy's proposals failed, because the world model barely sees the boxes. What worked was using the images to put the policy into situations it handles well. The decisive step (round 8) was to choose which box to stack next and place the hand directly above it.
- **Why we stopped:** every remaining loss is a behaviour of the frozen policy itself, mainly where it releases boxes and how tall boxes slip. Every training-free attempt to override those behaviours failed. Training could address them, but it breaks the track's rules and, by our analysis, could not realistically reach 3.5 boxes (Section 8).

---

## 2. The task, the rules, and how we measured

### The task
A simulated hand with 22 finger joints and a moving wrist must stack four boxes on a goal zone: two short ones (5.5 cm) and two tall ones (8.5 cm), with varying widths and weights. Every 5 control steps the agent receives one RGB frame: two fixed camera views (front and side), 128 × 128 pixels each, side by side. It returns the next 5 actions, each with 25 numbers: 3 wrist translations and 22 finger-joint targets. An episode lasts 1,795 control steps (about 359 agent calls). The score is the **peak** number of boxes stacked in the goal zone during the episode; "mean boxes" averages it over episodes.

### The baseline planner (cell 7 at the start)
At every call it:
1. encodes the frame into a 192-dimensional latent `z` with the world model's encoder;
2. advances the subgoal index once `‖z − g_m‖² < τ · gap_m`, with τ = 0.25. The subgoals are frames of a scripted reference run of the same scene, one every 80 control steps (about 18–22 per scene);
3. samples 16 candidate action chunks from the frozen diffusion policy, each 16 blocks (8 s) long;
4. imagines each chunk with the frozen world model and picks the one whose final imagined latent is closest to the active subgoal;
5. executes that chunk's first block (0.5 s), then replans.

### The rules we worked under
- **Planning track:** the world model, the policy and the subgoal files stay frozen. Only `GoalPlanningAgent` (cell 7) may change, and cell 8's run loop and arguments stay fixed. The agent may use only the frames and subgoal images it receives, never the simulator's state.
- **Our own decisions:**
  - Training-free, from round 3 on.
  - No full benchmark run during development (300 scenes × 3 seeds); we used paired comparisons on the validation scenes instead. The official benchmark was run once, at the end (30 Nov; top of this document).
  - Every result logged in `notesForRunning.md`.
  - An idea enters cell 7 only if it wins on fresh paired episodes.

### How we measured
- **Dev harness** (`runs/dev/`, git-ignored). It runs cell 7's code verbatim with a copy of cell 8's run loop, over many validation scenes in parallel on both GPUs. It reproduces the notebook exactly on the demo scene.
- **Paired arms.** A new arm and its control run on the same scenes with the same policy seeds. We report the mean difference in boxes Δ ± its standard error, wins/ties/losses (W/T/L) and a scene-bootstrap 95% CI.
- **Noise.** One episode's box count swings by about ±1 box. A paired per-episode difference has a standard deviation of about 1.25 boxes. So 32 episodes give an SE of about 0.2, and 200 episodes about 0.09. An effect of 0.1 boxes needs several hundred paired episodes to see.
- **Screens, then fresh sets.** A short screen (32–50 episodes) catches large effects and large harms. Promotion needed confirmation on ≥ 100 **fresh** paired episodes that played no part in choosing the idea.
- **Privileged logs, for diagnosis only.** The harness can record the simulator's object poses and contacts, plus the repo's own event labels (grasp attempt, lift, drop, placement, collapse). We used them to understand failures and to check image cues against the truth. The agent never sees them.
- **Offline replays and oracle tests.**
  - Many ideas were sized or killed by replaying saved logs before any GPU time was spent.
  - An *oracle* arm gives a mechanism perfect, privileged information to measure its ceiling. If the oracle can't win, the real version won't either.
- **Equivalence checks.** Every promoted cell was checked action for action against the dev arm that was measured. With its new switch off, each cell is also identical to the cell before it.

---

## 3. Where we started

- **Official benchmark** (300 scenes × 3 seeds, from the README): baseline planner **1.41** boxes, policy alone 1.27. Planning added only +0.14.
- **Locally:**
  - The original planner scored 1.32–1.46, depending on the scene set. The policy alone scored 0.97–1.06.
  - On the notebook's demo scene (100038), the planner stacked **1** box and the policy alone 3. Per-episode results differ from the authors' runs, because rendered pixels differ by one brightness level on under 1% of pixels. Distributions match.
- **The first diagnosis:**
  - The subgoal index froze after placements: the policy never matched the scripted pose closely enough to advance.
  - Most episodes stalled at one box.
  - Scene 100038 showed a box-order conflict: the policy went for a different box than the reference, and the planner fought it for about 1,000 steps.

---

## 4. How we got here, round by round

Nine rounds over six days (23–28 November): about 7,800 simulated episodes in 183 runs, 81 cell variants and about 130 analysis scripts. Each round started from what the previous round's logs showed. The ideas came from three lists: `ideasToTest.md` (ideas 1–48, with a literature review), `ideasToTest_round2.md` (ideas 49–72) and the teammate's plan *Box-aware verifier and search* (PDF in the repo root, options A–D). Later rounds added new ideas taken from our own diagnoses.

### Round 1 (23 Nov): tune the planner's own knobs
**Thinking going in.** The baseline is a sample–imagine–select loop with a handful of knobs: when to switch subgoals, how to score candidates, how many to sample, whether to commit to a plan. The idea list suggested standard model-predictive-control improvements.

**Tried:**
- pursuit and skip-ahead subgoal tracking;
- a time-aligned path cost;
- stall release and abstain;
- MC-dropout scoring;
- 64 candidates;
- warm start;
- a looser switching threshold, τ = 0.5;
- bf16 policy sampling.

**Found:**
- **The index freeze is real.** In every traced stall, the agent's closest approach to the frozen subgoal was 1.4–2.6× the threshold. τ = 0.5 removes the freeze: the index ends 55% of the way through the subgoals instead of 36%.
- **But no idea raised boxes on new scenes.** Final round-1 planner: 1.56 vs 1.50 on 68 held-out scenes (+0.06 ± 0.15). τ = 0.5's third-box gain on the 32 screening scenes vanished on new ones. This was our first encounter with the **winner's curse**: the best of several noisy screens looks better than it is.
- **Lenient trackers were harmful** (−1.00 and −0.80). The latent is dominated by the hand, and the hand passes through similar poses for every box. So "retrying box 1" looks like "doing box 2", and the tracker races ahead.
- **bf16 sampling made each replan 2.3× faster** (106 vs 241 ms), with no change in boxes. We kept it as free compute.

**What it led to.** We had been tuning blind. Round 2 would diagnose before testing.

### Round 2 (24 Nov): diagnose first
**Thinking.** Before more ideas, find out with privileged logs where the boxes are lost.

**Diagnosis:**
- **The world model's latent hardly sees the boxes.** Swapping two box colours in a subgoal image moves the latent by 0.2% of a subgoal gap; erasing the box held in the hand moves it by 0.6%. The planner can match hand poses, but it cannot tell a successful grasp from an empty hand. This explained round 1.
- **Grasp failures cause the "box-2 cliff".** Boxes still at their start position are grasped 79% of the time; boxes dropped earlier only 16–36%. After a miss the policy carries an empty hand on, and half of the misses are never retried.
- **Stuck episodes are idle, not short of time.** They still had a median of ~1,470 steps left. The subgoal index sat on one subgoal for a median of 815 steps.
- **Drops are mid-air slips of tall or wide boxes,** not the result of fast motion.
- **The planner helps grasps only on the box the reference is handling** (0.69 vs 0.53 without planning).

**Tried:**
- Empty-lift recovery from image cues: 0.00 ± 0.06 (100 episodes).
- A stage-consistent subgoal index **given the true state (an oracle)**: −0.35 ± 0.15. Even a *correct* index hurts. Pulling the target back removes the guidance the free-running index gives as it runs ahead.
- A forward-only stage jump: when the images show the tower holding more boxes than the active subgoal's stage, jump the index forward; never back. +0.07 ± 0.06, the round's only positive.

**Lesson.** Image cues (colour blobs, tower height above the green zone) are reliable. Moving the subgoal index backward hurts; only forward moves helped.

### Round 3 (25 Nov): the teammate's plan and every remaining idea
**Thinking.** Bring in the teammate's PDF and every untried idea, training-free only. Screen broadly, then confirm the winners.

**Results:**
- **Stall escape (the PDF's option C):** when the images show no new box for 500 steps and nothing is held:
  - lift the wrist 4.5 cm as a probe;
  - if no box came up with the hand, move the wrist back to its start pose by exact dead reckoning;
  - restart tracking at the current stage's first subgoal.

  It scored +0.11 ± 0.05 on 100 episodes, **pooled +0.095 ± 0.035** over 200. Raising the hand instead of sending it home gained nothing (+0.00). So the gain comes from putting the memoryless policy back in the state every demonstration starts from.
- **The stage jump replicated:** pooled +0.070 ± 0.040 over 200 episodes.
- **Both together (`final_C`):** +0.15 ± 0.06 over the round-1 cell on untouched scenes.
- **The simulator oracle (the PDF's test O2):** a *perfect* judge of the planner's own 16 candidates gained +0.04 ± 0.21. It ran every candidate in the real simulator and kept the one with the best real outcome. The planner already took 84% of the box progress available within 8 s. **So the limit is what the policy proposes, not how the planner picks.** That also failed the PDF's gate for building a learned verifier (option A).
- **Searching harder against the world model's score hurt:**

  | Change | Δ |
  |---|---|
  | Noise-space CEM | −0.50 |
  | Noise-scale mixture | −0.34 |
  | Executing 2 blocks per replan | −0.34 |

**Lesson.** Both winners change the agent's *state*: where the index points and where the hand is. Both are triggered by image evidence. Neither changes how candidates are ranked.

### Round 4 (25–26 Nov): tune the escape, try combinations
- **The escape sits at a local optimum.** Variants scored:

  | Variant | Δ |
  |---|---|
  | Timer 350 steps | −0.16 |
  | Timer 650 steps | −0.06 |
  | Extra triggers (empty lift, lost box) | −0.12 / 0.00 |
  | No index reset | −0.06 |
  | Go home after every placement | −0.31 |

  Home helps only when the agent is truly stuck.
- **Every change that leaned harder on the world model's ranking failed:**

  | Change | Δ |
  |---|---|
  | Latent-pull proposals | −1.19 |
  | Reach cost | −0.78 |
  | Pyramid sampling schedule | −0.62 |
  | 2-frame context | −0.41 |
  | z-scored distance | −0.28 |

  Each lets the model's prediction errors choose the action.
- **An inverse-dynamics consistency penalty** scored +0.44 ± 0.18 on its screen, the best of about 25 screens. On the 68 episodes not used to pick it, it scored +0.06. Winner's curse again.
- **The new cell 7 against the original planner** on the same 100 episodes: +0.24 ± 0.12.

### Round 5 (26 Nov): settle the penalty, size the candidate set
- **The penalty at weight 0.5 was null** on 168 fresh episodes (−0.006 ± 0.10). At weight 1.0 it scored +0.29 ± 0.14 on 100 fresh episodes; the replication was mixed and still running.
- **Candidate count:** 8 candidates do as well as 16 (+0.03), and 4 are worse (−0.28). The planner's gain needs about 8 samples and then levels off.
- **`final_C` vs the original planner was confirmed:** +0.28 ± 0.08 over 200 episodes (1.41 → 1.70 boxes).
- **Lesson:** a 32-episode screen cannot see the ~0.1-box effects that remain. Candidates go straight to ≥ 100 fresh paired episodes.

### Round 6 (26 Nov): two consistency terms
- **Inverse-dynamics penalty at 1.0, confirmed** on a third fresh set: pooled +0.24 ± 0.09 over 268 episodes. This became cell 7 as `final_E`. The world model's own inverse-dynamics head reads an action back from each pair of imagined latents. Candidates whose imagined future the model can't reconcile with their own commanded actions are penalized.
- **Coherence with the previous plan at 1.0** (bidirectional-decoding style): +0.24 ± 0.09 on 200 replication episodes. This became `final_F`. It penalizes candidates whose first 4 blocks disagree with what the previously chosen chunk had lined up next, so the planner doesn't switch plans on world-model noise.
- **Mechanism.** The penalty cut the policy's finger flip-flopping before grasps (5.6–6.0 → 4.3 sign flips before failed grasps); coherence trims about 8% more. Coherence works through the wrist: it gives a consistent approach path.
- **`final_F` vs the original planner:** **+0.80 ± 0.08** over 300 paired episodes (1.34 → 2.14 boxes).
- **A grip "squeeze"** (+35 N of grip force once a hold is seen) did not reduce drops (−0.10, −0.07). The link between grip force and drops in the logs was not causal.
- **The key diagnosis of the round.** Grasps are decided by where the hand lands relative to the box: 88–95% success when it lands close to the typical successful offset, 12–25% in the worst quarter. The latent cannot see this misalignment (correlation 0.08). We wrote it down as the biggest remaining lever.

### Round 7 (27 Nov): attack the alignment through the images
**Thinking.** If misalignment decides grasps and the latent can't see it, measure it in the images directly.

**Results:**
- **About 20 ideas were tested on top of `final_F`; none survived fresh episodes.** Four looked good on the 50-episode screen and failed on fresh sets:

  | Idea | Screen | Fresh |
  |---|---|---|
  | Terminal-window cost | +0.36 | −0.09 |
  | Coherence over 2 blocks | +0.18 | −0.03 |
  | Reset coherence at subgoal switches | +0.34 | −0.31 |
  | Lift and grip rules combined | — | −0.13 |

  Nine screens on the same 50 episodes spread with a standard deviation of 0.18, so the best of a dozen screens is expected near +0.3 by chance alone.
- **The images measure the size of a grasp misalignment** (rank correlation +0.80 to +0.86), **but not its direction near the box**, where the hand hides it at 128 px. Correcting it scored −0.50, gating the close 0.00, aborting and retrying −0.01.
- **The rotation cascade.** The hand can't rotate its wrist. Grasp success is 0.82 on boxes within 5° of their start orientation and 0.23–0.33 on rotated ones. A failed grasp rotates its box 55% of the time, so one miss makes the next misses likely.
- **Sideways wrist motion predicted slips, but it was a symptom.** Rules that removed the motion changed nothing.
- **First-box choice:**
  - A tall first box goes with −0.85 boxes within the same scene.
  - Steering it with 64 opening candidates halved tall-first starts but added no boxes.
  - A "no tall first" rule was harmful: after being sent home, the policy picked the same tall box again.
- **Four "before training" routes were all null:** grasp alignment, placement correction, escaping after a rotated failure, escaping when the hand wanders.

**Conclusion at the time.** Training-free work on the selection side looked exhausted.

### Round 8 (28 Nov, morning): choose the box, then put the hand above it
**Thinking.** We re-read the logs for a loss no round had tried to fix: **which box the agent attempts**.
- Per episode there were 0.57 attempts on a rotated box while an unrotated one was free, and 0.50 on a tall box while a short one was free.
- The planner helped only with the reference's next box: grasp success 0.72 without planning vs 0.88 with it. On other fresh boxes it didn't help.
- The policy never sees the subgoal images; they act only through which candidate gets picked. And the world model can't tell which box a candidate heads for (AUC ≈ 0.5).

So instead of steering the policy through the latent, **decide the box ourselves and move the hand there.**

**New perception: the scene in 3D from the two fixed cameras.**
- Colour blobs and the white hand mask are triangulated with the cameras' constants.
- We found the field of view is **58°**, not the 44° written in `cube_pick/sharpa.py`. With 58°, true box centres project to within 0.8 px, and the triangulated hand tracks the true hand to about 1 cm.
- The four boxes always start on a fixed 2 × 2 grid of slots, so a box can be identified by its start slot.
- The reference's box order can be read from the subgoal frames: a box is picked up when its start position empties. This got 208 of 208 boxes right on 52 episodes.

**Routes:**
- **A — retarget the subgoals to whichever box the hand heads for:** +0.06 ± 0.09. The help didn't transfer. Closed.
- **B at the opening only.** A 16-episode test came first: does the policy grasp the box it is placed above? It did, 0.94 of the time vs 0.75. Full screen: +0.30 ± 0.18.
- **B at every stage (`stage_move`):** screen **+1.06 ± 0.21** (2.08 → 3.14 boxes); fresh **+1.02 ± 0.10 over 200 episodes** (95% CI +0.81 … +1.22). Promoted as **`final_H`**.
- **C — let tall boxes settle before releasing:** closed at its check. A held box's tilt is invisible at 128 px.

**Why B works.** From a hover at the measured grasp offset above a fresh box, the policy only descends and closes.
- Grasp success on fresh boxes rose to 0.96–0.97 (`final_F`: 0.70–0.85).
- Attempts on rotated boxes fell from about 1.0 to 0.27 per episode, and transit slips nearly disappeared.
- This removes the centimetre misalignment that round 7 could not correct. That error came from the policy's own approach, and the scripted hover replaces the approach.

**Then we tried the release, and it failed:**

| Idea | Δ | What went wrong |
|---|---|---|
| Scripted carry to the tower, aimed from the images | −0.53 | aiming errors |
| The same, aimed by dead reckoning | −0.37 | better aim, but towers collapsed |
| The same, crossing 6 cm higher | −0.12 | collapses gone, placements flat |
| A late "place fix" that centres the box just before the release | −0.02 | the policy carried the box back |

### Round 9 (28 Nov, evening): exhaust the training-free list on top of `final_H`
**Where `final_H` still loses boxes.**
- **24% of releases onto an existing tower fail** (597 releases in 250 episodes). The box's offset from the tower top at the moment the hand starts to open decides it:

  | Offset at opening | Tower grows |
  |---|---|
  | 0–1.5 cm | 95% |
  | 3–5 cm | 7% |

- **The policy aims its releases at a fixed point near the zone centre**, not at the actual tower: a regression slope of about 0.2, where following the tower would give 1. It does this with or without planning.
- Part of the failures are tall-box slips, concentrated on the first tall box placed onto two short ones.

**Closed offline:**
- recovering dropped boxes (only 1 of 140 drops lands upright and unrotated);
- tall box first;
- reordering boxes within a size class;
- a settle pause before release;
- vetoing early releases;
- planning only with an empty hand;
- more time (failed episodes stall a median of 1,135 steps after their last placement).

**Tested:**
- **Calibrated hover (`sm_cal`).** The logs suggested shifting each hover by a few millimetres per start slot. In closed loop it was **harmful**: −0.48 ± 0.18 on fresh episodes, grasp success 0.91 → 0.78. The original grasp offset already encoded each slot's bias, and small within-sample gradients did not extrapolate.
- **Release gate (`rg`).** Re-centre the box at the policy's opening onset, by dead reckoning: null (−0.04 ± 0.04). Its own aiming error (~1.2 cm) is as large as the offsets it fires on, and tower collapses rose.
- **Diagnostic: `final_H` with planning switched off:** −0.84 ± 0.19. The world-model planner still contributes most of a box on top of the scripted moves.
- **Fresh check of `final_H`:** 3.13 vs 1.46 for the original planner (+1.67 ± 0.15).

### The training question (28 Nov, late)
We costed the training options and decided against them; see Section 8.

---

## 5. What the history taught us

1. **The world model's latent sees the hand, not the boxes.** Anything that asked the latent about boxes (scoring, tracking, candidate search) could not work. Changes that leaned harder on its ranking let its errors choose, which is why CEM, latent pull and the reach cost all hurt.
2. **Choosing among the policy's own proposals had almost no headroom.** A perfect judge of the 16 candidates gained +0.04. The proposals are the limit.
3. **The selection terms that worked are guards, not new objectives.** The inverse-dynamics penalty distrusts imagined futures the model can't explain. Coherence refuses to switch plans on noise.
4. **The big wins changed the policy's situation, using image evidence.** That covers the forward stage jump, the escape to the start pose and, above all, the stage move. The policy is memoryless and imitates demonstrations that start from a fixed pose and approach boxes from above. Putting it back into such states works.
5. **Override the policy only where it behaves well afterwards.** Placing the hand above a box works, because the policy then simply descends and closes. Overriding the carry or the release failed: the policy undid corrections, and the overrides disturbed the tower.
6. **Diagnose, size, then test.** Privileged logs located the losses. Offline replays and oracle arms bounded each idea before it cost GPU time. A cheap 16-episode check ("does the policy grasp the box it is placed above?") is what opened route B.
7. **The winner's curse is real.** Screen results of +0.44, +0.36 and +0.34 became about 0, −0.09 and −0.31 on fresh episodes. Only fresh paired sets decided promotions.
8. **Natural experiments in the logs can mislead.** Within-sample gradients over ±2 mm did not predict the effect of 3–10 mm interventions (`sm_cal`).
9. **Reframing beat tuning.** Rounds 1–7 kept asking how to pick a better chunk. The breakthrough came from asking where the policy should *start* each grasp.

---

## 6. The final planner: what `final_H` does

`final_H` is the baseline loop with seven changes enabled. Each change is a keyword argument whose baseline value is documented in the class docstring.

### At the start of an episode (`reset`)
1. Encode the subgoal frames and the first frame, as the baseline does.
2. **Read the scene in 3D from the first frame.**
   - The colour blobs of the boxes in both views are paired and triangulated with the fixed camera constants. Each box is identified by its colour and its triangulated start position on the table.
   - The white hand mask gives the hand's position.
3. **Read the reference from the subgoal images.**
   - The order in which the scripted reference picks the boxes up, from when each start position empties. The reference stacks short boxes first.
   - Each subgoal's stage, from the tower height above the green goal zone.

### At every call (every 5 control steps)
1. **Encode the frame and update the subgoal index.**
   - Advance when `‖z − g_m‖² < 0.5 · gap_m` (τ = 0.5).
   - **Stage jump:** if the live frame shows the tower holding more boxes than the active subgoal's stage, jump forward to that stage. Never back.
2. **Stage move**, pending at the opening and after every image-counted placement.
   - Choose the first box in the reference's order that is still at its start position.
   - Issue scripted wrist blocks with the fingers held: up 4 cm (after a placement), across at that height, then down. The hand ends 22 cm above the box, at the grasp offset (−3.4, +0.6) cm measured from the policy's own successful grasps. The move is exact by dead reckoning: 1.5 cm per wrist command unit per step.
   - If the chosen box isn't the reference's box for this stage (because that one is gone), point the subgoal index at the chosen box's pickup frames. Once the hold is seen, move it to the stage's carry frames.
   - Then hand back to the planner.
3. **Stall escape.** If the images show no new box for 500 steps and nothing is held:
   - probe by lifting 4.5 cm, and abort if a box rose with the hand;
   - otherwise send the wrist home by dead reckoning;
   - restart tracking at the current stage.

   At most 3 escapes per episode.
4. **Otherwise, plan.**
   - Sample 16 chunks from the policy in bf16 and imagine each with the world model.
   - Score = terminal latent distance to the active subgoal + inverse-dynamics consistency penalty (weight 1.0) + coherence with the previous plan (weight 1.0, over 4 blocks). Both terms are z-scored across the 16 candidates and scaled by the spread of the costs.
   - Execute the first block of the best chunk.

### The seven changes and the evidence for each

| Change | What it fixes | Evidence (paired, fresh episodes) | Round |
|---|---|---|---|
| τ = 0.5 switching | the index froze on finished subgoals | removes the freeze; boxes unchanged | 1 |
| bf16 policy sampling | speed | 2.3× faster per step; boxes unchanged | 1 |
| Forward stage jump | the index stuck before a placement that already happened | +0.070 ± 0.040 (200) | 2–3 |
| Stall escape to the start pose | idle, stuck episodes | +0.095 ± 0.035 (200) | 3 |
| Inverse-dynamics consistency penalty | exploited world-model predictions; finger flip-flopping | +0.24 ± 0.09 (268) | 6 |
| Coherence with the previous plan | plan switching on world-model noise | +0.24 ± 0.09 (200) | 6 |
| **Stage move** | which box is attempted, and where the grasp starts | **+1.02 ± 0.10 (200)** | 8 |

### Size, cost and safeguards
- **Code.** Cell 7 grew from 77 lines to 797: 51 original lines kept, 746 new or changed, 711 lines of actual code. The class also carries switches for ideas that were tested and not adopted (stall release, path cost, warm start, MC dropout, grip squeeze, candidate count). They are off by default and documented in the docstring.
- **Compute.**
  - About 110 ms per step on an idle A5000, against about 241 ms for the original planner, thanks to bf16 sampling. Measured closed loop through `evaluate.py`: 98.6 vs 176.2 ms per decision, a compute ratio of 0.56 (top of this document).
  - Box identification adds 0.42 s once per episode, at reset.
  - The few calls that plan a move take 5.7 ms extra.
  - The notebook runs end to end in about 2 minutes.
- **Fallback.** If the first frame shows no plausible boxes, or the hand can't be triangulated, no stage moves are made and the cell behaves as `final_F`.
- **Fixed constants it relies on:**
  - the camera geometry from `cube_pick/sharpa.py`, with the 58° field of view;
  - HSV colour thresholds;
  - the 22 cm hover height and the grasp offset (measured once from development logs, then fixed in the code);
  - the wrist's 1.5 cm per command unit.
- **Verification.**
  - Only cell 7 differs from the original notebook (checked against git HEAD).
  - Cell 7 is action-identical to the measured dev arm over 300 closed-loop calls.
  - With `stage_move=False`, it is identical to `final_F` over 150 calls.

---

## 7. Results in full

### How cell 7 improved, version by version
On 300 paired validation episodes (val idx 100–299, seeds 0 and 1), every planner was run on the same episodes:

| Planner | Mean boxes | ≥1 | ≥2 | ≥3 | All 4 | Grasp success | Δ vs original |
|---|---|---|---|---|---|---|---|
| Policy alone, no planning (val idx 100–199) | 0.97 | | | | | | |
| Original planner (git-HEAD cell 7) | 1.34 | 0.85 | 0.38 | 0.09 | 0.02 | 0.62 | — |
| `final_C` (stage jump + escape; 25 Nov) | 1.64 | 0.91 | 0.54 | 0.16 | 0.03 | 0.64 | +0.30 ± 0.07 |
| `final_E` (+ inverse-dynamics penalty; 26 Nov) | 1.88 | 0.90 | 0.63 | 0.27 | 0.07 | 0.67 | +0.54 ± 0.08 |
| `final_F` (+ coherence; 26 Nov) | 2.14 | 0.94 | 0.70 | 0.37 | 0.12 | 0.72 | +0.80 ± 0.08 |

On the 250 paired episodes where the original planner, `final_F` and `final_H` all ran (val idx 100–149 seed 0, plus val idx 200–299 with seeds 0 and 1):

| Planner | Mean boxes | ≥1 | ≥2 | ≥3 | All 4 |
|---|---|---|---|---|---|
| Original planner | 1.32 | 0.84 | 0.39 | 0.08 | 0.01 |
| `final_F` | 2.15 | 0.94 | 0.71 | 0.36 | 0.13 |
| **`final_H` (final)** | **3.18** | **1.00** | **0.93** | **0.73** | **0.52** |

`final_H` vs the original planner: **+1.86 ± 0.08**, and between +1.66 and +2.01 on each of the three sets. `final_H` vs `final_F`: +1.02 ± 0.10 on the 200 fresh episodes. Compared with `final_F`, grasp success rose from 0.72–0.75 to 0.89–0.90, and placements from 1.9–2.0 to 2.9 per episode.

### Fresh confirmation
On val idx 0–99, seed 0 (scenes not used since round 1, and never by `final_H` before this check), against the original planner on the same episodes:
- **3.13 vs 1.46 boxes, +1.67 ± 0.15** (95% CI +1.38 … +1.96; W/T/L 78/12/10).
- ≥1/≥2/≥3/all 4: 0.97/0.91/0.71/0.54, against 0.86/0.45/0.13/0.02.

### How precise these numbers are
- **`final_H` ran on 350 episodes in four independent sets, covering 250 distinct scenes.** The set means agree within 0.07:

  | Set | Episodes | Mean boxes |
  |---|---|---|
  | Screen, val idx 100–149, seed 0 | 50 | 3.14 |
  | Fresh, val idx 200–299, seed 1 | 100 | 3.17 |
  | Fresh, val idx 200–299, seed 0 | 100 | 3.20 |
  | Fresh, val idx 0–99, seed 0 | 100 | 3.13 |
  | **Pooled** | **350** | **3.16** (scene-bootstrap 95% CI 3.05 … 3.27) |

- **Its gains are far outside the noise.** +1.67 ± 0.15 over the original planner and +1.02 ± 0.10 over `final_F` are each about 10 standard errors from zero. The ≥ 100-fresh-episode rule existed for effects of 0.1–0.2 boxes, not for one of this size.
- **More episodes would only narrow the interval on the mean,** from ±0.11 now to about ±0.07 at 900 episodes. 900 episodes is the official benchmark's format (300 scenes × seeds 0, 2 and 3). *Update, 30 Nov: that run took 3 h 58 min (not the 11 h once estimated here) and gave 3.09, 95% CI 3.01 … 3.18; 3.06 on the fresh seeds 2 and 3 (top of this document).*

### The notebook's demo scene (100038)
- With the notebook's default seed: `final_H` stacks **3** boxes. `final_F` and the original planner stack 1; the policy alone stacks 3.
- Over 8 sample seeds of that scene:
  - `final_H`: 3, 3, 2, 4, 4, 4, 3, 2 (mean 3.12);
  - `final_F`: mean 1.88;
  - the original planner: 1 box on all eight seeds.

### Reference points

| Agent | Mean boxes | All 4 | Source |
|---|---|---|---|
| Policy alone (official benchmark) | 1.27 | 1.1% | README |
| Original planner (official benchmark) | 1.41 | 2.4% | README |
| **`final_H` (ours, local paired sets)** | **3.13–3.18** | **52–54%** | this document |
| **`final_H` (ours, official benchmark: 300 scenes × seeds 0, 2, 3)** | **3.09** | **48.9%** | top of this document |
| Privileged teacher that generated the training data (sees the exact state) | 3.16 | 50.5% | authors' evaluation file on Hugging Face (200 val episodes) |
| Scripted expert behind the subgoal images (exact state, scripted motions) | 3.98 | 98% (293 of 300 scenes) | `goals.npz` |

---

## 8. Why we did not train

1. **The track's rules.** The planning track keeps the world model and policy frozen and asks for a better *test-time planner*. Retraining the policy is the training track. A learned add-on inside cell 7 would leave the frozen models alone, but its weights would have to ship as an extra file or be pasted into the cell. The README says to keep the three downloaded files fixed and announces the submission format later, so that would need the course staff's confirmation. We also chose to stay training-free from round 3 on.
2. **What training would cost on this machine.** These times are at the GPUs' current, throttled speed (Section 12):

   | Option | Fits a cell-7-only change? | Rough cost here |
   |---|---|---|
   | Learned release check: an image network that estimates how far the held box is off the tower top, feeding the round-9 release gate | yes, plus its weights | 4–6 h of data on training scenes, < 1 h of training, ~2 h of testing; ~2 days with coding |
   | The PDF's option A: a verifier that scores the imagined candidates | yes, plus weights | ½–1 day for the pilot data; 3–5 days in all |
   | The PDF's option B: a head that predicts the teacher's action, used to pick the closest candidate | yes, plus weights | ½–1 day of data (or a 187 GB download), ~1 h of training |
   | Retrain or fine-tune the policy (teacher's clean labels, or DAgger with the teacher) | **no**: replaces `policy.pt`, and the world model's last stage must be redone (`model.pt`) | ~19 h to train from scratch on one GPU (2–5 h to fine-tune), plus several days to redo the world model; about a week |
3. **The ceiling against the bar we set.** We would train only if it could plausibly lift the mean above **3.5** boxes. None of the options can:
   - **The best learned add-on for cell 7 tops out at about 3.33.** That's the release check: even with *perfect* information, the round-9 replay gives at most +0.18 placements per episode. Options A and B read the same box-blind latent, and option A's own oracle only tied the planner.
   - **Retraining the policy is capped by its teacher.** The teacher that generated the demonstrations sees the exact simulator state and still averages 3.16 boxes, the same as `final_H`. A camera-based student trained on its data can't be expected to beat it by 0.35.
   - **Only the scripted expert is above 3.5** (3.98), and it reads the exact state. Learning from it means new demonstrations plus retraining the image encoder, the policy and the world model: the whole pipeline. That's weeks of machine time here, and its 722 GB image cache doesn't fit in the 593 GB free on this disk.

**Decision:** no training. Cell 7 stays `final_H`.

---

## 9. Pros and cons

### Of the final planner (`final_H`)
**Pros**
- A large, consistent gain: +1.86 boxes over the original planner, positive on every scene set, all four boxes in about half the episodes.
- Every component was confirmed on fresh paired episodes that played no part in choosing it.
- Training-free: no new weights or files, and the world model and policy are used as given.
- Uses only allowed inputs: frames, subgoal images and fixed constants of this environment.
- Cheaper per step than the original planner (≈110 vs ≈241 ms).
- Interpretable: each part has a measured failure it fixes and a measured mechanism.
- Falls back gracefully to `final_F` behaviour if its 3D perception fails.

**Cons and risks**
- **Tied to this environment.** The stage move relies on the fixed camera geometry, the box colours, the 2 × 2 start grid, the goal position and the wrist's action scaling. If the held-out evaluation changed any of these, the move would switch itself off, or misplace the hand, and performance would drop toward `final_F` (~2.1).
- **Some constants were measured on validation scenes** (grasp offset, hover height, escape timer, term weights). Fresh-set confirmations guard against overfitting, but the competition's held-out scenes were never seen.
- **It does not fix the policy's own failure modes:** releases aimed at a fixed point, tall-box slips, and rotated boxes the hand can't grasp.
- **It is a large cell** (797 lines), including switches for tested ideas that are off by default.
- **It follows the reference's box order** (short boxes first). That order is good on average but not necessarily best for every scene.
- **Developed on two sample seeds.** Our development estimates came from 100–300 paired validation episodes per comparison, all with sample seeds 0 and 1. On the official benchmark's fresh seeds 2 and 3 it scores 3.06, against 3.17 on seed 0, so the development estimates ran about 0.1 high (top of this document).

### Of staying training-free
**Pros:** within the track's rules; no extra artifacts; fast to iterate (a confirmed result in hours, not days); every mechanism is inspectable; no learned component that could overfit the validation scenes.
**Cons:** it cannot change what the policy does once it has control. The remaining losses are exactly those behaviours, so the approach has reached its ceiling.

---

## 10. Why this is a much stronger result than where we started

- **Size.** 1.32 → 3.18 mean boxes (2.4×). All four boxes 1% → 52%; three or more 8% → 73%; two or more 39% → 93%. On the official benchmark, the original planner added only +0.14 boxes over the policy alone; `final_H` adds +1.86 on top of that planner.
- **Consistency.** It wins on every scene set we measured, by +1.66 to +2.01 per set. On the cleanest fresh check it wins 78 episodes, ties 12 and loses 10.
- **Rigour.** No change entered cell 7 on a screen result. Each one needed a paired, fresh confirmation whose confidence interval excluded zero, and several attractive screen results were rejected for failing that test.
- **Level.** From camera images, it matches the 3.16-box teacher that sees the exact simulator state and generated the training data.
- **Cost.** It is cheaper per step than the planner it replaces and needs no training, extra files or changes outside cell 7.

---

## 11. Why little room is left for non-learned improvement

- **Selection is saturated.** A perfect judge of the planner's own candidates gained +0.04, and the PDF's own oracle tied the planner. `final_H`'s planner already adds +0.84 boxes on top of its scripted moves.
- **The remaining failures are the policy's own behaviour,** and the images can't fully observe them:
  - releases aimed at a fixed point rather than at the tower;
  - tall boxes slipping or tilting at the release (tilt is invisible at 128 px);
  - rotated boxes that a hand without wrist rotation can't grasp;
  - dropped boxes landing rotated (1 of 140 was recoverable).
- **Every way of overriding those behaviours without learning has been tried and failed:**
  - scripted carries to the tower (−0.53, −0.37, −0.12);
  - late centring (−0.02);
  - the release gate (−0.04);
  - placement correction (+0.02);
  - holding still while releasing (−0.42);
  - hover calibration (−0.48);
  - grip squeeze (−0.10).
- **Time isn't the constraint.** Failed episodes stall a median of 1,135 steps after their last placement, and only 8 of 121 were mid-attempt when time ran out.
- **What remains unexplored is small.** Each idea still on the training-free list has an estimated ceiling of about +0.02 to +0.05 boxes. That is below the ~0.1-box effect that even 200 paired episodes can detect, so further gains would be both small and very expensive to verify.
- **The teacher comparison says the same.** A policy imitating a teacher that scores 3.16 now gets 3.13–3.18 with our planner. The gap to 4 is mostly physical and policy skill, not the planner's reasoning.

The realistic path beyond `final_H` is learned: a policy or perception model that sees box pose and the tower. As Section 8 explains, that is outside this track and would not plausibly reach 3.5 here.

---

## 12. Other notes

- **The GPUs are power-braked.**
  - Both RTX A5000s report "HW Power Brake Slowdown" continuously since boot. We first noticed it on day 1, and it is still active.
  - Under load the GPU clock stays at about 660 MHz (maximum 2,100). Plain fp32 matrix math runs at 3.3 TFLOPS against the card's rated 27.8. Policy training would run at 2.9 steps/s, against 39 in the authors' log.
  - It affects speed only, not results. Every run in this project was slower than it needed to be.
  - The cause is probably system-level (power supply, cabling or BIOS) and is worth having whoever manages the machine check.
- **Reproducibility.** Local runs are deterministic on an otherwise idle GPU. Per-episode results differ from the authors' (rendering differs slightly), but the distributions match. Compare planners only on paired local runs.
- **The official benchmark** (300 scenes × 3 seeds) was run on 30 Nov: 3.09 mean boxes in 3 h 58 min (top of this document). `evaluate.py` builds `agent.py`'s planner by default. The run used a new flag, `--agent-source assignment/planning/colab.ipynb`, so that it builds cell 7's `final_H` instead.
- **The held-out evaluation.** The course will score held-out scenes under compute limits still to be announced. `final_H` costs less per step than the original planner. Its main risk is any change to the camera setup or scene layout (Section 9).
- **Files:**

  | Path | Contents |
  |---|---|
  | `assignment/planning/colab.ipynb` | cell 7 = `final_H`, the only cell changed (not yet committed) |
  | `runs/dev/cells/final_H.py` | source copy of cell 7; earlier versions `final_A` … `final_F`, and prepared-but-unadopted `final_D`, `final_G`, `final_I` |
  | `runs/dev/harness/` | evaluator (`nbeval3.py`), comparison (`compare3.py`), equivalence checks, launchers and analysis scripts |
  | `runs/dev/results/` | one JSON line per episode for every run |
  | `runs/dev/backups/` | the notebook before each change of cell 7 |
  | `notesForRunning.md` | the full running log, with each round's report at the top |
  | `ideasToTest.md`, `ideasToTest_round2.md`, the PDF | the idea sources |

  `runs/` is git-ignored, so the harness, results and backups exist only on this machine.
- **To revert cell 7 to an earlier version:** `cd runs/dev && ../../.venv/bin/python harness/sync_cell7.py cells/final_F.py` (or `final_E.py`, `final_C.py`, `final_A.py`). The script asserts that only cell 7 changes.
- **How this was produced.** The experiments were designed, run and analysed with an AI coding assistant (Claude Code), working under the rules in Section 2. Every number traces to a results file in `runs/dev/results/` and an entry in `notesForRunning.md`.

---

## Appendix A. Every idea we tested

Δ = paired difference in mean boxes against the cell 7 of the time (n = episodes). "Screen" results are small-sample; the verdicts rest on fresh sets where they exist. Numbers like (27) refer to the idea lists.

### Subgoal tracking: which subgoal to aim at
| Idea | Result | Verdict |
|---|---|---|
| τ = 0.5 switching (4) | fixes the index freeze; held-out +0.06 ± 0.15 (68) | **kept** (harmless, fixes a real pathology) |
| Pursuit / skip-ahead tracking (1, 2, 30) | −1.00 ± 0.58 (6), −0.80 (5) | harmful: look-alike subgoals |
| Stall release (3); abstain (13) | −0.08 each (12); fire too late | no |
| Stage-consistent index with oracle state (46) | −0.35 ± 0.15 (34) | harmful even when correct |
| **Forward-only stage jump (46b)** | +0.070 ± 0.040 (200) | **kept** |
| Stall guard skip-ahead (PDF D) | −0.09 ± 0.08 (32) | no |
| τ = 0.25 with the stage jump | −0.07 ± 0.11 (100) | no |
| Anchored goal (57) | −0.03 (32) | no |
| Retarget subgoals to the hand's box (route A) | +0.06 ± 0.09 (50) | no |
| Clamp the reference stage reading | offline: fixes 6 of 8 bad scenes (~2% of scenes) | documented, not adopted |

### Scoring the candidates
| Idea | Result | Verdict |
|---|---|---|
| Time-aligned path cost (5) | −0.69 ± 0.33 (13) | harmful |
| MC-dropout scoring (14) | −0.44 ± 0.25 (18) | no |
| Hand-direction down-weighting (56) | −0.19 ± 0.21 (32) | no |
| z-scored latent distance (17) | −0.28 ± 0.17 (32) | harmful |
| Reach cost / ordered cost (29, PDF D) | −0.78 ± 0.20 (32) | harmful |
| World-model context of 2 frames (18) | −0.41 ± 0.22 (32) | harmful |
| Scoring horizon 8 blocks | −0.42 ± 0.16 (53) | harmful |
| Terminal window (last 3 imagined latents) | screen +0.36, fresh −0.09 ± 0.13 (105) | no (winner's curse) |
| Latent-jerk plausibility term | −0.13 ± 0.17 (72) | no |
| World-model disagreement penalty | −0.29 ± 0.20 (48) | harmful |
| Medoid selection (13) | +0.02 (48) | no |
| **Inverse-dynamics consistency penalty (27)** | weight 0.5: −0.006 ± 0.10 (168); **weight 1.0: +0.24 ± 0.09 (268)**; 2.0: +0.19 (100); first 4 blocks only: −0.17 (100) | **kept at 1.0** |
| **Coherence with the previous plan (31)** | 0.5: +0.045 ± 0.09 (200); **1.0: +0.24 ± 0.09 (200)**; 2.0: −0.03 (100); 8 blocks −0.25; 2 blocks −0.03 (128); reset at switches −0.31 (48); wrist-only = all dims | **kept at 1.0** |
| Finger-smoothness term | +0.22 on `final_E` (100); +0.02 ± 0.13 on `final_F` (140) | no |
| Wrist-smoothness term; prefer slower wrist | +0.06 (48); −0.24 (33) | no |
| Simulator oracle O2: a perfect judge of the 16 candidates | +0.04 ± 0.21 (24) | diagnostic: no headroom in selection |

### Generating candidates and searching
| Idea | Result | Verdict |
|---|---|---|
| **bf16 policy sampling** | 4× faster sampling, boxes unchanged | **kept** |
| 64 candidates (6); 8; 4 | −0.25 (12); +0.03 (32); −0.28 (32) | gain levels off at ~8 |
| Warm start (7) | −0.19 ± 0.26 (16) | no |
| First-block futures (49) | −0.05 ± 0.26 (22) | no |
| Noise-space CEM (15) | −0.50 ± 0.21 (32) | harmful |
| Noise-scale mixture (35) | −0.34 ± 0.21 (32) | no |
| Exploration boost when stalled (21) | −0.09 ± 0.12 (32) | no |
| Pyramid sampling schedule (23) | −0.62 ± 0.18 (32) | harmful |
| 5 Euler steps × 32 candidates (26); 20 Euler steps | −0.28 (32); 0.00 (50) | no |
| Antithetic noise (24) | +0.03 ± 0.27 (32) | no signal |
| Latent-pull proposals | 0.75 vs 1.94 boxes (32) | catastrophic |
| Execute 2 blocks per replan (8) | −0.34 ± 0.23 (32) | harmful |
| 64 / 128 opening candidates | −0.18 ± 0.16 (80) / +0.16 (50, screen) | no |
| Clipping audit (52) | 0.01% of entries clip | irrelevant |

### Recovering from stalls and failures
| Idea | Result | Verdict |
|---|---|---|
| Empty-lift recovery (53/60) | 0.00 ± 0.06 (100) | no |
| **Stall escape to the start pose (PDF C)** | +0.095 ± 0.035 (200) | **kept** |
| Escape by raising the hand instead | +0.00 ± 0.08 (32) | no: the home pose is what helps |
| Escape tuning: timer 350 / 650; boxes 1–2 only; at most 1; no index reset | −0.16 / −0.06; −0.06; +0.03; −0.06 | the default is at a local optimum |
| Escape after an empty lift; after a lost box; when the hand is idle | −0.12; 0.00; −0.06 | no |
| Go home after every placement | −0.31 ± 0.18 (32) | harmful |
| Escape after a rotated failed grasp (route 3); when the hand wanders (route 4) | −0.02 (50); −0.07 ± 0.07 (74) | no |
| Stage moves after drops and escapes too (B-full) | +0.02 (50) | no |
| Stage move after a failed grasp | rejected offline (13 false fires in 52 episodes) | no |
| Recover dropped boxes | offline: 1 of 140 drops recoverable | closed |

### Grasps, slips and finger control
| Idea | Result | Verdict |
|---|---|---|
| Grip squeeze v1 / v2 | −0.10 ± 0.10 (99) / −0.07 ± 0.18 (48) | no: force–drop link not causal |
| Alignment gate (don't close while misaligned) | 0.00 (50) | no |
| Gate + wrist servo through selection | −0.07 (43) | no |
| Direct wrist correction toward alignment | −0.50 (24) | harmful: direction is noise near the box |
| Abort a misaligned close and re-approach | −0.01 ± 0.09 (72) | no: the policy repeats the misalignment |
| Grasp alignment correction (route 1) | −0.02 ± 0.10 (82) | no |
| Lift straight up first / hold still while closing / both | +0.10 (48) / +0.05 (41) / −0.15 (48) | no: the motion was a symptom |
| Calibrated hover per start slot (`sm_cal`) | −0.48 ± 0.18 (50, fresh) | harmful |

### Choosing the box and placing the hand
| Idea | Result | Verdict |
|---|---|---|
| No tall box first (escape home and re-choose) | −0.13 ± 0.09 (56) | harmful: the policy re-picks the same box |
| Stage move at the opening only (route B) | +0.30 ± 0.18 (50) | subsumed by the next row |
| **Stage move at every stage (route B)** | screen +1.06 ± 0.21 (50); fresh **+1.02 ± 0.10 (200)** | **kept (`final_H`)** |
| Tall box first; reorder within a size class | offline: short-on-tall grows 0.30; reorder ≈ +0.02 | closed |

### The release at the tower
| Idea | Result | Verdict |
|---|---|---|
| Hold still while releasing | −0.42 (24) | harmful |
| Placement correction over the tower (route 2) | +0.02 ± 0.05 (139) | no |
| Scripted carry to the tower v1 / v2 / v3 | −0.53 (17) / −0.37 (30) / −0.12 (50) | harmful or null |
| Late centring before the release ("place fix") | −0.02 ± 0.10 (50) | no |
| Let tall boxes settle (route C) | the tilt check failed: tilt invisible at 128 px | closed |
| Release gate by dead reckoning (`rg`) | −0.04 ± 0.04 (50) | no |
| Settle pause; early-release veto; centring the first box on the policy's aim point | offline: no difference / ≤ +0.03 / ≈ +0.03 | closed or parked |
| Plan only while the hand is empty | offline: the policy alone also ignores the tower | closed |

### Diagnostics (not candidates for cell 7)
| Test | Result | What it told us |
|---|---|---|
| Policy alone, no planning | 0.97 boxes (val idx 100–199) | planning matters |
| Latent sensitivity to box colour / held box | 0.2% / 0.6% of a subgoal gap | the latent is box-blind |
| Simulator oracle O2 | +0.04 ± 0.21 | selection has no headroom |
| Oracle stage-consistent index | −0.35 ± 0.15 | backward index moves hurt |
| `final_H` with planning off | −0.84 ± 0.19 | the planner still adds most of a box |

---

## Appendix B. Glossary

| Term | Meaning |
|---|---|
| Latent | The world model's 192-number summary of a camera frame. |
| Subgoal | A frame from a scripted reference run of the same scene, one every 80 control steps. |
| Subgoal index | Which subgoal the planner currently aims at. |
| τ | The threshold for advancing to the next subgoal, relative to the gap between consecutive subgoals. |
| Block | 5 control steps (0.5 s), the unit the planner executes before replanning. |
| Chunk | 16 blocks (8 s): one candidate plan proposed by the policy. |
| Candidate | One sampled chunk; the planner samples 16, imagines each with the world model and keeps the best. |
| Imagine | Predict the latents a chunk would produce, using the world model. |
| Paired Δ | The mean difference in boxes between two planners run on the same scenes and seeds. |
| W/T/L | Episodes where the new planner stacked more, the same, or fewer boxes than the control. |
| Screen / fresh set | A small first test vs a confirmation on episodes not used to choose the idea. |
| Winner's curse | The best of many noisy screens overstates its true effect. |
| Privileged log | Simulator ground truth recorded for analysis only; never given to the agent. |
| Oracle arm | A dev-only test that gives a mechanism perfect information, to measure its ceiling. |
| Dead reckoning | Computing the hand's position by summing the wrist commands already issued (1.5 cm per unit per step). |
| Stage move | `final_H`'s scripted move that places the hand 22 cm above the next box to stack. |
