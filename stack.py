"""Registered averaging of camera frames. Vibrations of the stand shift the image by a few pixels, and the rolling
shutter (rows read one after another over ~66 ms) also bends it: the shift changes along the rows.
For every frame: shifts on a dense grid of tiles (phase correlation, sub-pixel) -> smooth field
dx, dy = polynomial(y) + linear in x -> Y, U, V warped onto the grid of the reference frame -> mean.
Frames with a large registration residual are rejected."""
import numpy as np
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
import yuyv

def _sub(c, i):
    d = 2 * c[i] - c[i - 1] - c[i + 1]
    return 0.0 if d == 0 else 0.5 * (c[i + 1] - c[i - 1]) / d

def tile_shifts(ref, img, T=256, ny=4, nx=6, marg=150, minstd=1.0):
    """(x, y, dx, dy, q): point (x, y) of the reference lies in `img` at (x+dx, y+dy)."""
    H, W = ref.shape; win = np.outer(np.hanning(T), np.hanning(T)); out = []
    for cy in np.linspace(marg + T / 2, H - marg - T / 2, ny):
        for cx in np.linspace(marg + T / 2, W - marg - T / 2, nx):
            y0, x0 = int(cy - T / 2), int(cx - T / 2)
            a = ref[y0:y0 + T, x0:x0 + T]; b = img[y0:y0 + T, x0:x0 + T]
            if a.std() < minstd:
                continue
            A = np.fft.fft2((a - a.mean()) * win); B = np.fft.fft2((b - b.mean()) * win)
            R = A * np.conj(B); R /= np.sqrt(np.abs(R)) + 1e-9          # partial whitening: more stable with noise
            cc = np.fft.fftshift(np.real(np.fft.ifft2(R))); iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
            if not (2 < ix < T - 3 and 2 < iy < T - 3):
                continue
            dx = ix - T // 2 + _sub(cc[iy], ix); dy = iy - T // 2 + _sub(cc[:, ix], iy)
            out.append((cx, cy, -dx, -dy, cc[iy, ix] / np.abs(cc).sum() * cc.size))
    return np.array(out)

DEG_Y = 6
def _basis(x, y, H, W):
    Y = (y - H / 2) / H; X = (x - W / 2) / W
    return np.stack([Y ** i for i in range(DEG_Y + 1)] + [X, X * Y], -1)

def fit_field(P, H, W):
    """dx, dy as a polynomial of degree DEG_Y in y + X and X*Y terms; robust tile rejection."""
    A = _basis(P[:, 0], P[:, 1], H, W); keep = np.ones(len(P), bool)
    for _ in range(5):
        qx = np.linalg.lstsq(A[keep], P[keep, 2], rcond=None)[0]; qy = np.linalg.lstsq(A[keep], P[keep, 3], rcond=None)[0]
        e = np.hypot(P[:, 2] - A @ qx, P[:, 3] - A @ qy); keep = e < max(0.25, 3 * np.median(e[keep]))
    return qx, qy, float(np.median(e[keep])), int(keep.sum())

def _warp(args):
    f, qx, qy = args
    Y, U, V = yuyv.planes(f)
    U = yuyv.upsample_chroma(U); V = yuyv.upsample_chroma(V)
    H, W = Y.shape
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    Yn = (yy - H / 2) / H; Xn = (xx - W / 2) / W
    py_x = sum(qx[i] * Yn ** i for i in range(DEG_Y + 1)); py_y = sum(qy[i] * Yn ** i for i in range(DEG_Y + 1))
    sx = xx + py_x + qx[DEG_Y + 1] * Xn + qx[DEG_Y + 2] * Xn * Yn
    sy = yy + py_y + qy[DEG_Y + 1] * Xn + qy[DEG_Y + 2] * Xn * Yn
    c = [np.broadcast_to(sy, (H, W)), np.broadcast_to(sx, (H, W))]
    out = [ndi.map_coordinates(Y, c, order=3, mode='nearest', output=np.float32)]
    out += [ndi.map_coordinates(C, c, order=1, mode='nearest', output=np.float32) for C in (U, V)]
    return out

MIN_TILES = 20     # fewer tiles with texture: the frame cannot be registered

def params_for(F, max_res=0.35, log=print):
    """Registration parameters of all frames to a common reference (the frame closest to the median position).
    Frames without enough texture (e.g. a long time with almost everything clipped) get residual inf and are not
    used; if no frame can be registered, `use` is empty."""
    n = len(F)
    Ys = [ndi.gaussian_filter(yuyv.planes(F[k])[0], 1.2) for k in range(n)]
    H, W = Ys[0].shape; sh = []
    zero = lambda: np.zeros(DEG_Y + 3)
    for k in range(n):
        P = tile_shifts(Ys[0], Ys[k], T=160, ny=16, nx=6, marg=90)
        sh.append(np.median(P[:, 2:4], 0) if len(P) >= MIN_TILES else (np.nan, np.nan))
    sh = np.array(sh)
    if np.isnan(sh[:, 0]).all():
        log(f'  registration: not possible (too little texture, e.g. clipped); used 0/{n}')
        return [(k, zero(), zero(), np.inf, 0) for k in range(n)], []
    refk = int(np.nanargmin(np.hypot(*(sh - np.nanmedian(sh, 0)).T)))
    params = []
    for k in range(n):
        if k == refk:
            params.append((k, zero(), zero(), 0.0, 999)); continue
        P = tile_shifts(Ys[refk], Ys[k], T=160, ny=16, nx=6, marg=90)
        if len(P) < MIN_TILES:
            params.append((k, zero(), zero(), np.inf, len(P))); continue
        qx, qy, r, kk = fit_field(P, H, W); params.append((k, qx, qy, r, kk))
    use = [p for p in params if p[3] <= max_res and p[4] >= 40]
    log(f'  registration: reference frame {refk}; shifts up to {np.nanmax(np.abs(sh - sh[refk])):.1f} px; '
        f'median residual {np.median([p[3] for p in params if p[0] != refk]):.2f} px; used {len(use)}/{n}')
    return params, use

def warp_planes(planes, qx, qy, order=None):
    """Warps ready full-resolution planes with the same shift field as _warp. order: spline order for all planes
    (default: 3 for the first plane - luminance - and 1 for the others - chroma)."""
    H, W = planes[0].shape
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    Yn = (yy - H / 2) / H; Xn = (xx - W / 2) / W
    sx = xx + sum(qx[i] * Yn ** i for i in range(DEG_Y + 1)) + qx[DEG_Y + 1] * Xn + qx[DEG_Y + 2] * Xn * Yn
    sy = yy + sum(qy[i] * Yn ** i for i in range(DEG_Y + 1)) + qy[DEG_Y + 1] * Xn + qy[DEG_Y + 2] * Xn * Yn
    c = [np.broadcast_to(sy, (H, W)), np.broadcast_to(sx, (H, W))]
    return [ndi.map_coordinates(pl, c, order=order or (3 if i == 0 else 1), mode='nearest', output=np.float32) for i, pl in enumerate(planes)]

def average(F, use, workers=8):
    """Mean Y, U, V (U, V at full width) of the warped frames `use`."""
    sy = su = sv = 0.0
    with ProcessPoolExecutor(workers) as ex:
        for Yw, Uw, Vw in ex.map(_warp, [(F[p[0]], p[1], p[2]) for p in use]):
            sy = sy + Yw; su = su + Uw; sv = sv + Vw
    k = len(use)
    return sy / k, su / k, sv / k
