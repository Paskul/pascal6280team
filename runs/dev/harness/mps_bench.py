"""Throughput of the baseline planner's per-step GPU work (encode + fp32 policy.sample N=16 +
bf16 WM rollout N=16) in one process, for SECONDS seconds. Prints iterations/s."""
import os
import sys
import time

sys.path.insert(0, '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
os.chdir(sys.path[0])
import torch
from assignment.training.planning.agent import LatentPolicyAgent

seconds = float(sys.argv[1])
a = LatentPolicyAgent('runs/dev/ckpt/df-smwm-c1-sigma04.pt', 'cuda', generate=16, execute=1)
g = torch.Generator('cuda').manual_seed(0)
frame = torch.randint(0, 255, (1, 1, 128, 256, 3), dtype=torch.uint8, device='cuda')
ctx = torch.randn(16, 3, 192, device='cuda')
acts_past = torch.randn(16, 2, 125, device='cuda')


def step():
    with a._autocast():
        z = a.encoder.encode(frame)[0, 0].float()
    blocks = a.policy.sample(z[None, None].expand(16, -1, -1), 16, 10, 0, g)
    with a._autocast():
        pred = a.encoder.rollout(ctx, a.encoder.action_encoder(torch.cat([acts_past, blocks], 1)), 16)
    return float(pred[:, -1].float().square().sum(-1).argmin())


for _ in range(3):
    step()
torch.cuda.synchronize()
t, n = time.time(), 0
while time.time() - t < seconds:
    step()
    n += 1
print(f'{n / (time.time() - t):.2f} it/s', flush=True)
