import os, sys
dev = sys.argv[1]
os.environ['MUJOCO_GL'] = 'egl'; os.environ['PYOPENGL_PLATFORM'] = 'egl'; os.environ['MUJOCO_EGL_DEVICE_ID'] = dev
sys.path.insert(0, '.')
import numpy as np
from OpenGL import EGL
from assignment.training.data.task import StackTaskEnv, TaskConfig
env = StackTaskEnv(TaskConfig(target_count=4, horizon=50, terminate_on_ground=False), 100057)
env.reset(('init', 100057)); env.env.resolution = 128
rng = np.random.default_rng(0)
frames = []
for t in range(40):
    if t % 5 == 0:
        frames.append(np.concatenate(list(env.env.render()), axis=1))
    env.step(np.clip(rng.normal(0, 0.3, 25), -1, 1).astype(np.float32))
try:
    print('GL_RENDERER', __import__('OpenGL.GL', fromlist=['glGetString']).glGetString(0x1F01))
except Exception as e:
    print('renderer query failed', e)
np.save(f'/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev/results/egl_dev{dev}.npy', np.stack(frames))
env.close(); print('saved', dev)
