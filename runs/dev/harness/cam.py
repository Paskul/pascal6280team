"""Fixed-camera geometry of the stacking scene (cube_pick/sharpa.py worldbody: cameras 'front' and 'side',
fovy 58 deg in the VariedBoxEnv model, rendered at 128 x 128). project(p, view) -> (row, col) pixel; triangulate(px_front, px_side) ->
world xyz (least squares over the two viewing rays). Constants of the environment, no simulator state."""
import numpy as np

_CAMS = {'front': ((.48, -.65, .58), (.804, .594, 0), (-.330, .447, .831)),
         'side': ((-.50, -.55, .52), (.740, -.673, 0), (.363, .399, .842))}
RES, FOVY = 128, 58.0          # the VariedBoxEnv model says 58 (sharpa.py source text says 44)
F = (RES / 2) / np.tan(np.radians(FOVY / 2))


def _frame(name):
    pos, x, y = (np.array(v, float) for v in _CAMS[name])
    x = x / np.linalg.norm(x)
    y = y - x * (x @ y)
    y = y / np.linalg.norm(y)
    return pos, x, y, np.cross(x, y)


FR = {k: _frame(k) for k in _CAMS}
VIEWS = ('front', 'side')


def project(p, view):
    pos, x, y, z = FR[VIEWS[view] if isinstance(view, int) else view]
    d = np.asarray(p, float) - pos
    cx, cy, cz = d @ x, d @ y, d @ z
    return np.array([RES / 2 - F * cy / -cz, RES / 2 + F * cx / -cz])   # (row, col)


def ray(px, view):
    pos, x, y, z = FR[VIEWS[view] if isinstance(view, int) else view]
    r, c = px
    d = (c - RES / 2 + .5 * 0) / F * x - (r - RES / 2) / F * y - z
    return pos, d / np.linalg.norm(d)


def triangulate(px_front, px_side):
    """Closest point between the two viewing rays; also returns the ray gap (m) as a consistency check."""
    (p1, d1), (p2, d2) = ray(px_front, 0), ray(px_side, 1)
    A = np.stack([d1, -d2], 1)
    t = np.linalg.lstsq(A, p2 - p1, rcond=None)[0]
    a, b = p1 + t[0] * d1, p2 + t[1] * d2
    return (a + b) / 2, float(np.linalg.norm(a - b))
