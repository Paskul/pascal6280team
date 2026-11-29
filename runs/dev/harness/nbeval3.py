#!/usr/bin/env python
"""Multi-scene dev evaluation of the notebook's GoalPlanningAgent (cell 7).

The agent class is exec'd from the source text of cell 7 of assignment/planning/colab.ipynb
(--source notebook), from the committed baseline notebook (--source baseline, via git HEAD), or
from a .py file holding a cell-7 variant. Each episode copies cell 8's `run()` loop exactly:
same constructor args (candidates=16, generate=16, execute=1, tau=0.25), same TaskConfig, same
reset, same render/step cadence, same `placed`/`grasp` bookkeeping. The episode seed is
scene + 1e6 * sample_seed (sample seed 0 == the notebook's `seed=SEED`).

Extra per-block logging (placed count, agent.index) is read from env info for analysis only and
is never passed to the agent. Nothing in the repo is modified.

Round 3 adds --sim-oracle (PDF test O2, DEV-ONLY diagnostic): at every replan the harness saves the
simulator, runs each candidate's whole chunk (16 blocks = 8 s) in the simulator, restores it, and makes
the agent execute the candidate with the best real outcome: (new peak boxes in the window, boxes placed
at the window's end, fewer new ground contacts), ties broken by the planner's own world-model cost.
It reads simulator state, so it is a headroom measurement, never an agent.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
NB = REPO/'assignment/planning/colab.ipynb'
CKPT = Path('/tmp/stack-baseline')
POLICY = Path(__file__).resolve().parents[1]/'ckpt'/'df-smwm-c1-sigma04.pt'  # private copy (cell 3 re-saves the original)
# Identical to the notebook's goals-every80.npz (val100) for the first 100 scenes; holds 300.
GOALS = REPO/'dataset/goals/scripted-val300-every80/goals.npz'
HORIZON = 1795
_state = {}


def cell_source(nb, i=7):
    return ''.join(nb['cells'][i]['source'])


def load_source(spec):
    if spec == 'notebook':
        return cell_source(json.loads(NB.read_text())), 'notebook:cell7'
    if spec == 'baseline':
        text = subprocess.run(['git', 'show', 'HEAD:assignment/planning/colab.ipynb'], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout
        return cell_source(json.loads(text)), 'git-HEAD:cell7'
    return Path(spec).read_text(), str(Path(spec).resolve())


def init_worker(counter, gpus, source, zdir=None, privdir=None, frame_scenes=(), oracle=False, sim_oracle=False):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import torch
    torch.set_num_threads(1)
    ns = {'__name__': 'cell7'}
    exec(compile(source, 'cell7', 'exec'), ns)
    _state.update(ns=ns, gpu=gpu, rank=rank, agents={}, zdir=zdir, privdir=privdir, frame_scenes=set(frame_scenes),
                  oracle=oracle, sim_oracle=sim_oracle)
    with np.load(GOALS) as f:
        _state['goals'] = {k: f[k] for k in ('seeds', 'sub_frames', 'sub_count', 'init_frames', 'steps')}
        _state['sub_steps'] = f['sub_steps']
    _state['row'] = {int(s): i for i, s in enumerate(_state['goals']['seeds'])}


def make_sim_oracle(env, agent, st, log):
    """DEV-ONLY (O2): pick hook that judges every candidate chunk by its real simulated outcome."""
    import mujoco
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.recording import STATE_SPEC
    sim = env.env

    def snap():
        state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC), np.float64)
        mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
        return dict(state=state, targets=sim.targets.copy(), elapsed=sim.elapsed_steps, status=sim.status,
                    stop=sim.stop_reason, fin=sim.finalization_steps, hist=list(sim.history),
                    task=dict(steps=env.steps, hold=env.hold, members=np.array(env.members, copy=True),
                              phi=env.phi, levels=np.array(env.levels, copy=True),
                              ground=np.array(env.ground, copy=True)))

    def restore(s):
        mujoco.mj_setState(sim.model, sim.data, s['state'], STATE_SPEC)
        mujoco.mj_forward(sim.model, sim.data)
        sim.targets = s['targets'].copy()
        sim.data.ctrl[:] = sim.targets
        sim.elapsed_steps, sim.status, sim.stop_reason = s['elapsed'], s['status'], s['stop']
        sim.finalization_steps = s['fin']
        sim.history.clear()
        sim.history.extend(s['hist'])
        sim.data.warning.number[:] = 0
        for k, v in s['task'].items():
            setattr(env, k, v.copy() if isinstance(v, np.ndarray) else v)

    def hook(blocks, cost, best):
        n = len(blocks)
        raw = np.clip(blocks.cpu().numpy() * agent.a_std + agent.a_mean, -1, 1).reshape(n, -1, STRIDE, blocks.shape[-1] // STRIDE)
        s0, peak0, t0 = snap(), st['most'], time.time()
        res = []
        for c in range(n):
            restore(s0)
            peak, end, ground = peak0, int(st['placed']), 0
            try:
                for b in range(raw.shape[1]):
                    for a in raw[c, b]:
                        _, _, _, _, info = env.step(a)
                        peak, end = max(peak, int(info['placed'])), int(info['placed'])
                        ground += int(info['ground'])
            except RuntimeError:          # time limit reached inside the window
                pass
            res.append((peak - peak0, end, -ground, -float(cost[c])))
        restore(s0)
        pick = max(range(n), key=lambda c: res[c])
        log.append((int(sum(r[0] > 0 for r in res)), int(res[best][0] > 0), int(pick != best),
                    int(res[pick][1] > res[best][1]), round(time.time() - t0, 2)))
        return pick
    hook.snap, hook.restore = snap, restore
    return hook


def run_job(job):
    kind, scene, sample_seed, cfg, video = job
    save_frames = scene in _state.get('frame_scenes', ())
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    ns, g = _state['ns'], _state['goals']
    i = _state['row'][scene]
    n = int(g['sub_count'][i])
    goal_frames = g['sub_frames'][i, :n].copy()
    init_frame = g['init_frames'][i].copy()
    key = (kind, json.dumps(cfg, sort_keys=True))
    agent = _state['agents'].get(key)
    if agent is None:
        _state['agents'].clear()
        if kind == 'plan':
            agent = ns['GoalPlanningAgent'](str(POLICY), 'cuda', candidates=16, generate=16, execute=1,
                                            tau=0.25, **{k: v for k, v in cfg.items() if not k.startswith('_')})
        else:
            agent = ns['LatentPolicyAgent'](str(POLICY), 'cuda', generate=16, execute=1)
        _state['agents'][key] = agent
    episode_seed = scene+1_000_000*sample_seed
    if kind == 'plan':
        agent.reset(goal_frames, init_frame, seed=episode_seed)
        if _state.get('oracle'):   # DEV-ONLY headroom experiment: privileged reference timing
            agent.oracle_ref = dict(ref_steps=[int(x) for x in g['steps'][i] if x > 0],
                                    sub_steps=[int(x) for x in _state['sub_steps'][i, :n]])
    else:
        agent.reset(seed=episode_seed)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=HORIZON, terminate_on_ground=False), scene)
    env.reset(('init', scene))
    env.env.resolution = 128
    st, olog = dict(most=0, placed=0), []
    if _state.get('sim_oracle') and kind == 'plan':
        agent.pick_hook = make_sim_oracle(env, agent, st, olog)
    frames, info, grasped, most, live = [], {}, False, 0, []
    start_xy = env.env.history[-1]['object_pose'][:, :2].copy()
    stage_steps, placed_tl, index_tl, count_tl = [], [], [], []
    privdir = _state.get('privdir')
    priv, hands, wrist, acts = ([env.env.history[-1]], [], [], []) if privdir else (None, None, None, None)
    started, agent_s = time.time(), 0.
    for step in range(HORIZON):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            if _state.get('oracle') and kind == 'plan':   # DEV-ONLY: privileged stack count + gripped box
                row = env.env.history[-1]
                parts = row_hand_parts(row)[0]
                moved = np.linalg.norm(row['object_pose'][:, :2] - start_xy, axis=1) > .02
                agent.oracle_state = dict(count=int(info.get('count', 0)), holding=bool(((parts >= 2) & moved).any()))
            t0 = time.time()
            block = agent.step(frame)
            agent_s += time.time()-t0
            if save_frames:
                live.append(frame.copy())
            if video:
                frames.append(frame if kind != 'plan' else np.concatenate(
                    [frame, goal_frames[min(agent.index, len(goal_frames)-1)]], axis=0))
            index_tl.append(int(getattr(agent, 'index', -1)))
            if privdir:   # analysis only: hand point + wrist joints at each block boundary
                from assignment.training.data.signals import hand_point
                hands.append(hand_point(env.env))
                wrist.append(env.env.data.qpos[env.env.qids[:3]].copy())
                acts.append(np.asarray(block, np.float32).copy())
            placed_tl.append(int(info.get('placed', 0)))
            count_tl.append(int(info.get('count', 0)))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        most = max(most, int(info['placed']))
        st['most'], st['placed'] = most, int(info['placed'])
        while len(stage_steps) < most:
            stage_steps.append(step+1)
        grasped = grasped or bool((row_hand_parts(env.env.history[-1])[0] >= 2).any())
        if privdir:
            priv.append(env.env.history[-1])
        if terminated or truncated:
            break
    env.close()
    if video:
        from assignment.training.data.recording import write_video
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        write_video(Path(video), [f[None] for f in frames], STRIDE)
    out = dict(kind=kind, scene=scene, sample_seed=sample_seed, placed=most, grasp=int(grasped),
               stage_steps=stage_steps, steps=step+1, final_placed=int(info.get('placed', 0)),
               index=int(getattr(agent, 'index', -1)), goals=n, ref_steps=[int(s) for s in g['steps'][i]],
               agent_s=round(agent_s, 1), seconds=round(time.time()-started, 1), gpu=_state['gpu'],
               timeline=dict(placed=placed_tl, index=index_tl, count=count_tl))
    if privdir:
        from assignment.training.data.signals import events
        objs = env.env.config.objects
        truth = {k: np.stack([r[k] for r in priv]) for k in priv[0] if k.startswith('object_')}
        out['events'] = events(truth, env.goal, env.half)
        out['ref_order'] = sorted(range(len(objs)), key=lambda j: (objs[j].size[2], -objs[j].mass))
        out['objects'] = [dict(size=[float(x) for x in o.size], material=o.material, mass=float(o.mass),
                               xy=[float(x) for x in o.xy]) for o in objs]
        out['goal_xy'], out['half'] = [float(x) for x in env.goal], float(env.half)
        ppath = Path(privdir)/f'{kind}.s{scene}.ss{sample_seed}.npz'
        ppath.parent.mkdir(parents=True, exist_ok=True)
        small = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in truth.items()}
        np.savez_compressed(ppath, hand=np.stack(hands).astype(np.float32), wrist=np.stack(wrist).astype(np.float32),
                            actions=np.stack(acts), **small)
        out['privfile'] = str(ppath)
        if live:
            np.savez_compressed(Path(privdir)/f'{kind}.s{scene}.ss{sample_seed}.frames.npz', frames=np.stack(live))
    if olog:
        a = np.array(olog, float)
        out['sim_oracle'] = dict(decisions=len(a), any_gain=float((a[:, 0] > 0).mean()),
                                 planner_gain=float(a[:, 1].mean()), changed=float(a[:, 2].mean()),
                                 end_better=float(a[:, 3].mean()), sec_per_decision=float(a[:, 4].mean()))
        agent.pick_hook = None
    if getattr(agent, 'trace', None):
        out['trace'] = agent.trace
    if getattr(agent, 'zlog', None) and _state.get('zdir'):
        zpath = Path(_state['zdir'])/f'{kind}.s{scene}.ss{sample_seed}.npz'
        zpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(zpath, z=np.stack(agent.zlog), R=agent.R.float().cpu().numpy())
        out['zfile'] = str(zpath)
    return out


def val_scenes():
    with np.load(GOALS) as f:
        return [int(s) for s in f['seeds']]


def summarize(rows):
    p = np.array([r['placed'] for r in rows])
    s = dict(episodes=len(rows), mean=float(p.mean()), se=float(p.std(ddof=1)/np.sqrt(len(p))) if len(p) > 1 else 0.,
             reached={k: float((p >= k).mean()) for k in range(1, 5)},
             p2_given_1=float((p >= 2).sum()/max(1, (p >= 1).sum())),
             agent_s=float(np.mean([r['agent_s'] for r in rows])))
    if rows and rows[0]['kind'] == 'plan':
        s['index_frac'] = float(np.mean([r['index']/(r['goals']-1) for r in rows]))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', default='notebook', help="'notebook', 'baseline' (git HEAD cell 7), or a .py file")
    ap.add_argument('--kind', choices=('plan', 'noplan'), default='plan')
    ap.add_argument('--cfg', default='{}', help='JSON kwargs added to the cell-8 constructor call')
    ap.add_argument('--first', type=int, default=0, help='index of the first val scene')
    ap.add_argument('--scenes', type=int, default=32)
    ap.add_argument('--scene-list', type=int, nargs='*', default=None)
    ap.add_argument('--sample-seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--gpus', default='0,1')
    ap.add_argument('--workers-per-gpu', type=int, default=2)
    ap.add_argument('--videos', type=int, default=0, help='write videos for the first N episodes')
    ap.add_argument('--out', required=True, help='output .jsonl (one line per episode, then a summary line)')
    ap.add_argument('--frame-scenes', type=int, nargs='*', default=[],
                    help='with --privlog: also save the live frames of these scenes (analysis only)')
    ap.add_argument('--oracle', action='store_true',
                    help='DEV-ONLY headroom experiment: give the agent privileged stack count / gripped flag')
    ap.add_argument('--sim-oracle', action='store_true',
                    help='DEV-ONLY headroom test (PDF O2): pick each replan by the candidates\' real simulated outcome')
    ap.add_argument('--privlog', action='store_true',
                    help='analysis only: log privileged object state per step (+ repo event labels); never seen by the agent')
    args = ap.parse_args()
    source, origin = load_source(args.source)
    sha = hashlib.sha256(source.encode()).hexdigest()[:12]
    cfg = json.loads(args.cfg)
    if args.sim_oracle:
        cfg = dict(cfg, _sim_oracle=True)   # keeps oracle rows apart when resuming
    scenes = args.scene_list or val_scenes()[args.first:args.first+args.scenes]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():   # resume: keep finished episodes of the same source + config
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if 'scene' in r and r.get('sha') == sha and r.get('cfg') == cfg and r.get('kind') == args.kind:
                done.add((r['scene'], r['sample_seed']))
    jobs = [(args.kind, s, ss, cfg, str(out.with_suffix(''))+f'.s{s}.ss{ss}.mp4' if k < args.videos else None)
            for k, (ss, s) in enumerate((ss, s) for ss in args.sample_seeds for s in scenes) if (s, ss) not in done]
    gpus = [int(x) for x in args.gpus.split(',')]
    ctx = mp.get_context('spawn')
    print(f'{origin} sha={sha} kind={args.kind} cfg={cfg} jobs={len(jobs)} (resumed {len(done)})', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(len(gpus)*args.workers_per_gpu, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), gpus, source, str(out.resolve().with_suffix('')) + '.z',
                                       str(out.resolve().with_suffix('')) + '.priv' if args.privlog else None,
                                       tuple(args.frame_scenes), args.oracle, args.sim_oracle)) as pool, out.open('a') as f:
        futures = [pool.submit(run_job, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures)):
            r = fut.result()
            r.update(sha=sha, cfg=cfg, origin=origin)
            f.write(json.dumps(r)+'\n')
            f.flush()
            print(f"[{k+1}/{len(jobs)} {time.time()-t0:6.0f}s] scene {r['scene']} ss{r['sample_seed']}: "
                  f"placed {r['placed']} stages {r['stage_steps']} index {r['index']}/{r['goals']-1} "
                  f"agent {r['agent_s']}s", flush=True)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    rows = [r for r in rows if 'scene' in r and r.get('sha') == sha and r.get('cfg') == cfg and r['kind'] == args.kind]
    print(json.dumps(dict(summary=summarize(rows), origin=origin, sha=sha, cfg=cfg,
                          wall_s=round(time.time()-t0))), flush=True)


if __name__ == '__main__':
    main()
