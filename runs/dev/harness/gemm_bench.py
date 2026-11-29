import time, torch, subprocess, threading
def bench(m, k, n, dtype, tf32=False, reps=50):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    a = torch.randn(m, k, device='cuda', dtype=dtype); b = torch.randn(k, n, device='cuda', dtype=dtype)
    for _ in range(5): a @ b
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps): a @ b
    torch.cuda.synchronize(); dt = (time.time() - t) / reps
    return 2 * m * k * n / dt / 1e12
clk = []
def poll():
    for _ in range(6):
        clk.append(subprocess.run(['nvidia-smi', '--query-gpu=clocks.sm,clocks.max.sm,power.draw,pstate', '--format=csv,noheader', '-i', '0'], capture_output=True, text=True).stdout.strip())
        time.sleep(0.5)
th = threading.Thread(target=poll); th.start()
for shape in [(272, 512, 2048), (272, 512, 3072), (4096, 4096, 4096)]:
    print(shape, 'fp32 %.1f TFLOPS' % bench(*shape, torch.float32, reps=200),
          '| tf32 %.1f' % bench(*shape, torch.float32, True, reps=200),
          '| bf16 %.1f' % bench(*shape, torch.bfloat16, reps=200))
th.join(); print('\n'.join(clk))
