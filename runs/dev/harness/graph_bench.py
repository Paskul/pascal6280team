"""Prototype: CUDA-graph the bf16 DF sampler (Euler loop, noise drawn outside) and the WM rollout.
Checks graph replay == eager on the same inputs and reports the speedup."""
import os
import sys
import time

sys.path.insert(0, '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
os.chdir(sys.path[0])
import torch
from assignment.training.planning.agent import LatentPolicyAgent

a = LatentPolicyAgent('runs/dev/ckpt/df-smwm-c1-sigma04.pt', 'cuda', generate=16, execute=1)
pol, enc, H, STEPS = a.policy, a.encoder, 16, 10


def ac():
    return torch.autocast('cuda', torch.bfloat16, cache_enabled=False)


def euler(z, x):
    for s in range(STEPS):
        t_now = torch.full((len(z), H), 1 - s / STEPS, device='cuda')
        v = pol(z, x, t_now).float()
        x = x - (1 / STEPS) * v
    return x


def roll(ctx, acts):
    return enc.rollout(ctx, enc.action_encoder(acts), H).float()


def capture(fn, *static):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad(), ac():
        for _ in range(2):
            fn(*static)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad(), ac():
        out = fn(*static)
    return g, out


def bench(f, reps=20):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        f()
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000


gen = torch.Generator('cuda').manual_seed(0)
for n in (16, 64):
    z = torch.randn(n, 1, 192, device='cuda', generator=gen)
    x0 = torch.randn(n, H, 125, device='cuda', generator=gen)
    sz, sx = z.clone(), x0.clone()
    g, out = capture(euler, sz, sx)
    with torch.no_grad(), ac():
        ref = euler(z, x0.clone())
    sz.copy_(z); sx.copy_(x0); g.replay()
    print(f'sampler n={n}: graph==eager {torch.equal(out, ref)} (max diff {(out - ref).abs().max().item():.2e})')
    with torch.no_grad():
        def eager():
            with ac():
                return euler(z, x0)
        te = bench(eager)
    tg = bench(lambda: g.replay())
    print(f'   eager {te:6.1f} ms  graph {tg:6.1f} ms  speedup {te / tg:4.1f}x')
    ctx = torch.randn(n, 3, 192, device='cuda', generator=gen)
    acts = torch.randn(n, 18, 125, device='cuda', generator=gen)
    sc, sa = ctx.clone(), acts.clone()
    g2, out2 = capture(roll, sc, sa)
    with torch.no_grad(), ac():
        ref2 = roll(ctx, acts)
    g2.replay()
    print(f'rollout n={n}: graph==eager {torch.equal(out2, ref2)} (max diff {(out2 - ref2).abs().max().item():.2e})')
    with torch.no_grad():
        def eager2():
            with ac():
                return roll(ctx, acts)
        te = bench(eager2)
    tg = bench(lambda: g2.replay())
    print(f'   eager {te:6.1f} ms  graph {tg:6.1f} ms  speedup {te / tg:4.1f}x')
