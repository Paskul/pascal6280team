"""Check a per-token-noise Euler sampler against DFPolicy.sample (lag=0) and test prefix inpainting."""
import os, sys
sys.path.insert(0, '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'); os.chdir(sys.path[0])
import torch
from assignment.training.planning.agent import LatentPolicyAgent
a = LatentPolicyAgent(sys.argv[1], 'cuda', generate=16, execute=1)
pol = a.policy

@torch.no_grad()
def denoise(z, x, t0, n_steps=10):
    # t0: (n, h) per-token start noise level; tokens with t0 = 0 never move.
    # Same Euler grid as DFPolicy.sample: t_s = t0 * (1 - s / n_steps).
    for s in range(n_steps):
        t_now, t_next = t0 * (1 - s / n_steps), t0 * (1 - (s + 1) / n_steps)
        v = pol(z, x, t_now).float()
        x = x + (t_next - t_now)[..., None] * v
    return x

n = 16
g = torch.Generator('cuda').manual_seed(3)
z = torch.randn(1, 1, 192, device='cuda', generator=g).expand(n, -1, -1)
g.manual_seed(7); ref = pol.sample(z, 16, 10, 0, g)
g.manual_seed(7); x0 = torch.randn(n, 16, 125, device='cuda', generator=g)
out = denoise(z, x0.clone(), torch.ones(n, 16, device='cuda'))
print('fresh: max |denoise - sample| =', (out - ref).abs().max().item(), '| bit-identical:', torch.equal(out, ref))
# Inpainting: keep a clean 15-block prefix (ref[:, 1:]) and generate one new last block.
prefix = ref[:, 1:]
x = torch.cat([prefix, torch.randn(n, 1, 125, device='cuda', generator=g)], 1)
t0 = torch.zeros(n, 16, device='cuda'); t0[:, -1] = 1
inp = denoise(z, x, t0)
print('prefix kept exactly:', torch.equal(inp[:, :15], prefix))
print('new block std %.3f vs sample block std %.3f' % (inp[:, -1].std().item(), ref[:, -1].std().item()))
