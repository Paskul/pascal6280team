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


def init_worker(counter, gpus, source, zdir=None):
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
    _state.update(ns=ns, gpu=gpu, rank=rank, agents={}, zdir=zdir)
    with np.load(GOALS) as f:
        _state['goals'] = {k: f[k] for k in ('seeds', 'sub_frames', 'sub_count', 'init_frames', 'steps')}
    _state['row'] = {int(s): i for i, s in enumerate(_state['goals']['seeds'])}


def run_job(job):
    kind, scene, sample_seed, cfg, video = job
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
                                            tau=0.25, **cfg)
        else:
            agent = ns['LatentPolicyAgent'](str(POLICY), 'cuda', generate=16, execute=1)
        _state['agents'][key] = agent
    episode_seed = scene+1_000_000*sample_seed
    if kind == 'plan':
        agent.reset(goal_frames, init_frame, seed=episode_seed)
    else:
        agent.reset(seed=episode_seed)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=HORIZON, terminate_on_ground=False), scene)
    env.reset(('init', scene))
    env.env.resolution = 128
    frames, info, grasped, most = [], {}, False, 0
    stage_steps, placed_tl, index_tl, count_tl = [], [], [], []
    started, agent_s = time.time(), 0.
    for step in range(HORIZON):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            t0 = time.time()
            block = agent.step(frame)
            agent_s += time.time()-t0
            if video:
                frames.append(frame if kind != 'plan' else np.concatenate(
                    [frame, goal_frames[min(agent.index, len(goal_frames)-1)]], axis=0))
            index_tl.append(int(getattr(agent, 'index', -1)))
            placed_tl.append(int(info.get('placed', 0)))
            count_tl.append(int(info.get('count', 0)))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        most = max(most, int(info['placed']))
        while len(stage_steps) < most:
            stage_steps.append(step+1)
        grasped = grasped or bool((row_hand_parts(env.env.history[-1])[0] >= 2).any())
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
    args = ap.parse_args()
    source, origin = load_source(args.source)
    sha = hashlib.sha256(source.encode()).hexdigest()[:12]
    cfg = json.loads(args.cfg)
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
                             initargs=(ctx.Value('i', 0), gpus, source, str(out.resolve().with_suffix('')) + '.z')) as pool, out.open('a') as f:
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
