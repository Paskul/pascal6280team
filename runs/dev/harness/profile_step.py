"""Profile planner components: policy.sample (fp32 vs bf16), WM rollout, encode."""
import os, sys, time
os.environ.setdefault("MUJOCO_GL", "egl")
REPO = "/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project"
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, torch
from assignment.training.planning.agent import LatentPolicyAgent

agent = LatentPolicyAgent("/tmp/stack-baseline/df-smwm-c1-sigma04.pt", "cuda", generate=16, execute=1)
pol, enc = agent.policy, agent.encoder
print("policy params %.1fM" % (sum(p.numel() for p in pol.parameters())/1e6),
      "wm params %.1fM" % (sum(p.numel() for p in enc.parameters())/1e6))
g = torch.Generator("cuda").manual_seed(0)
z = torch.randn(1, 1, 192, device="cuda")

def timeit(fn, reps=10):
    fn(); torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps): fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000

for n in (16, 32, 64, 128):
    zz = z.expand(n, -1, -1)
    t32 = timeit(lambda: pol.sample(zz, 16, 10, 0, g))
    def bf():
        with torch.autocast("cuda", torch.bfloat16):
            return pol.sample(zz, 16, 10, 0, g)
    tbf = timeit(bf)
    print(f"policy.sample n={n:4d}: fp32 {t32:7.1f} ms | bf16 autocast {tbf:7.1f} ms")

# accuracy of bf16 sampler vs fp32 from the same noise
n = 16
zz = z.expand(n, -1, -1)
g.manual_seed(1); a32 = pol.sample(zz, 16, 10, 0, g)
g.manual_seed(1)
with torch.autocast("cuda", torch.bfloat16):
    abf = pol.sample(zz, 16, 10, 0, g)
print("bf16 vs fp32 sample: rel err %.4f, max abs %.4f, sample std %.3f" % (
    ((abf - a32).norm() / a32.norm()).item(), (abf - a32).abs().max().item(), a32.std().item()))

# WM rollout cost
frames = torch.randn(n, 3, 192, device="cuda")
acts = torch.randn(n, 18, 125, device="cuda")
def roll():
    with torch.autocast("cuda", torch.bfloat16):
        return enc.rollout(frames, enc.action_encoder(acts), 16)
for n2 in (16, 64, 128):
    frames = torch.randn(n2, 3, 192, device="cuda"); acts = torch.randn(n2, 18, 125, device="cuda")
    print(f"WM rollout n={n2}: {timeit(roll):.1f} ms")
x = torch.randint(0, 255, (1, 1, 128, 256, 3), dtype=torch.uint8, device="cuda")
def encode():
    with torch.autocast("cuda", torch.bfloat16):
        return enc.encode(x)
print(f"encode 1 frame: {timeit(encode):.1f} ms")
print("tf32 matmul allowed:", torch.backends.cuda.matmul.allow_tf32, "cudnn tf32:", torch.backends.cudnn.allow_tf32)
