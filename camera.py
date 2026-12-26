#!/usr/bin/env python3
"""SVBONY SV205 (UVC camera) access through V4L2 and tone-response calibration.

The camera only delivers a processed 8-bit YUYV image, so all automatic controls are locked and fixed
parameters are set (SETTINGS below). `calibrate` measures the tone response of every channel from a series of
exposure times of a static negative (Debevec-Malik method) and saves it to a JSON file; it is needed once for given
camera settings and light. The other functions are used by scan_roll.py and hdr_merge.py.

Usage:
  camera.py calibrate [--device /dev/videoN (default: SV205 found by name)] [--calibration camera_calibration.json]
"""
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yuyv, crf
from scipy import ndimage as ndi

WIDTH, HEIGHT = 3264, 2160
# Fixed camera settings. gain=54: sensor white lands just below the end of the 8-bit scale
# (with gain=0 the camera tops out at half the range). gamma=100: almost linear response,
# lowest noise in density. sharpness=0: no halos before computing density.
# WB 2800 K: boosts blue the most, which partly balances the orange mask of colour negatives.
SETTINGS = dict(auto_exposure=1, exposure_dynamic_framerate=0, gain=54, gamma=100,
                white_balance_automatic=0, white_balance_temperature=2800, sharpness=0,
                saturation=68, contrast=50, brightness=0, hue=0, backlight_compensation=0,
                focus_automatic_continuous=0)
CALIBRATION_TIMES = [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 64, 80]   # units of 100 µs
SCAN_TIMES = (4, 16, 64)    # fixed roll-scan bracket (100 µs): 4 - base of even a clear B&W film stays
                            # below white; 16 and 64 - progressively denser areas (about 2 D of range together)


def find_camera(name='SV205'):
    """First /dev/videoN device of the camera with the given name that offers YUYV 3264x2160 (numbers change
    after reconnecting)."""
    out = subprocess.run(['v4l2-ctl', '--list-devices'], capture_output=True, text=True).stdout
    block = None
    for line in out.splitlines():
        if line and not line.startswith(('\t', ' ')):
            block = name.lower() in line.lower()
        elif block and line.strip().startswith('/dev/video'):
            dev = line.strip()
            f = subprocess.run(['v4l2-ctl', '-d', dev, '--list-formats-ext'], capture_output=True, text=True).stdout
            if 'YUYV' in f and f'{WIDTH}x{HEIGHT}' in f:
                return dev
    raise SystemExit(f'camera {name} not found (v4l2-ctl --list-devices)')


def v4l2(dev, *args, check=True):
    return subprocess.run(['v4l2-ctl', '-d', dev, *args], check=check, capture_output=True, text=True)


def configure(dev, exposure=None):
    v4l2(dev, f'--set-fmt-video=width={WIDTH},height={HEIGHT},pixelformat=YUYV')
    for k, v in SETTINGS.items():
        r = v4l2(dev, f'--set-ctrl={k}={v}', check=False)
        if r.returncode and 'focus' not in k:
            raise RuntimeError(f'cannot set {k}: {r.stderr.strip()}')
    if exposure is not None:
        v4l2(dev, f'--set-ctrl=exposure_time_absolute={int(exposure)}')


def capture(dev, n, directory, skip=6):
    """n consecutive YUYV frames; the first `skip` are dropped (the camera settles after a settings change)."""
    path = os.path.join(directory, f'frames_{time.time_ns()}.yuyv')
    v4l2(dev, '--stream-mmap=4', f'--stream-skip={skip}', f'--stream-count={n}', f'--stream-to={path}')
    F = yuyv.frames(path, WIDTH, HEIGHT)
    if len(F) != n:
        raise RuntimeError(f'captured {len(F)} of {n} frames')
    return path, F


def mean_frames(F):
    """Mean Y, U, V of the frames (float64, no clipping) and an estimate of per-frame Y noise."""
    sy = su = sv = 0.0
    for f in F:
        Y, U, V = yuyv.planes(f)
        sy = sy + Y.astype(np.float64); su = su + U; sv = sv + V
    n = len(F)
    y0, _, _ = yuyv.planes(F[0]); y1, _, _ = yuyv.planes(F[1])
    noise = float((y1 - y0)[500:1600, 600:2600].std() / np.sqrt(2)) if n > 1 else float('nan')
    return sy / n, su / n, sv / n, noise


def decode(Y, U, V):
    """Limited-range YUYV -> R'G'B' on a 0..255 scale, no clipping (negative values kept)."""
    return yuyv.to_rgb(Y.astype(np.float32), U.astype(np.float32), V.astype(np.float32), full_range=False)


# ---------------------------------------------------------------- calibration
def response_curves(blocks, T, delta, holes, channels='RGB', n_blocks=800):
    """Channel response curves (Debevec) for effective times T+delta. Returns {channel: dict}."""
    Yb = np.stack(blocks['Y'], 1); rng = np.random.default_rng(0); out = {}
    Te = np.asarray(T, float) + delta
    for c in channels:
        Z = np.stack(blocks[c], 1).copy()
        Z[(Yb < 21) | (Yb > 226)] = np.nan            # pixels clipped at camera black or white
        # without perforation holes (direct light): the camera suppresses colour and mixes channels there - cannot be linearised
        Z[holes] = np.nan
        ok = np.where(np.isfinite(Z).sum(1) >= 4)[0]
        sel = rng.choice(ok, min(n_blocks, len(ok)), replace=False)
        Zs = Z[sel]; lo = float(np.nanpercentile(Zs, .5)); hi = float(min(np.nanpercentile(Zs, 99.8), 254))
        Zs = np.where(np.isfinite(Zs), Zs, -1e9)                   # crf.solve skips out-of-range values
        nodes = np.arange(np.floor(lo) - 1, np.ceil(hi) + 2, 1.0)
        n_, g, lnE = crf.solve(Zs, Te, lam=40, zmin=lo, zmax=hi, nodes=nodes)
        g = np.maximum.accumulate(g)                               # monotonicity
        m = (Zs > lo + 2) & (Zs < hi - 2)
        pred = np.interp(Zs[m], n_, g); obs = (np.log(Te)[None, :] + lnE[:, None])[m]
        out[c] = dict(z=n_.tolist(), lnE=g.tolist(), range=[lo, hi], residual=float(np.std(pred - obs)))
    return out


def calibrate(a):
    """Exposure series of a static negative (any frame in the holder) -> channel curves + time offset delta
    (the camera effectively exposes t + delta units of 100 µs; matters at very short times)."""
    configure(a.device)
    blocks = {c: [] for c in 'RGBY'}
    with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
        for t in CALIBRATION_TIMES:
            v4l2(a.device, f'--set-ctrl=exposure_time_absolute={t}')
            path, F = capture(a.device, 3, tmp)
            Y, U, V, _ = mean_frames(F); del F; os.remove(path)
            rgb = decode(Y, U, V)
            for i, c in enumerate('RGB'):
                blocks[c].append(crf.block_means(rgb[..., i], 24).ravel())
            blocks['Y'].append(crf.block_means(Y, 24).ravel())
            print(f'  time {t:3d}: Y median {np.median(Y):.0f}, max {Y.max():.0f}', flush=True)
    T = np.array(CALIBRATION_TIMES, float)
    y0 = blocks['Y'][0].reshape(HEIGHT // 24, WIDTH // 24)              # shortest time: holes are the brightest
    holes = ndi.binary_dilation(y0 > 0.75 * np.percentile(y0, 99.9), iterations=1).ravel()
    # time offset: smallest residual of the G curve
    res = []
    for d in np.arange(0.0, 2.01, 0.25):
        res.append((response_curves(blocks, T, d, holes, 'G', 400)['G']['residual'], d))
    delta = min(res)[1]
    print('  time offset delta (G residual): ' + ', '.join(f'{d:.2f}:{100*r:.1f}%' for r, d in res) + f' -> {delta:.2f}')
    ch = response_curves(blocks, T, delta, holes)
    for c in 'RGB':
        print(f"  channel {c}: z range {ch[c]['range'][0]:.1f}..{ch[c]['range'][1]:.1f}, "
              f"fit residual {100*ch[c]['residual']:.1f}% of exposure")
    out = dict(settings=SETTINGS, times=CALIBRATION_TIMES, time_offset=float(delta), scan_times=list(SCAN_TIMES),
               skipped_hole_blocks=int(holes.sum()), date=time.strftime('%Y-%m-%d %H:%M'), channels=ch)
    json.dump(out, open(a.calibration, 'w'), indent=1)
    print('saved', a.calibration)


def linearise(rgb, cal):
    """R'G'B' -> linear relative exposure of each channel (linear extrapolation outside the calibrated range)."""
    out = np.empty(rgb.shape, np.float32)
    for i, c in enumerate('RGB'):
        k = cal['channels'][c]; z = np.array(k['z']); E = np.exp(np.array(k['lnE']))
        v = rgb[..., i]
        lin = np.interp(v, z, E)
        s0 = (E[3] - E[0]) / (z[3] - z[0]); s1 = (E[-1] - E[-4]) / (z[-1] - z[-4])
        lin = np.where(v < z[0], E[0] + (v - z[0]) * s0, lin)
        lin = np.where(v > z[-1], E[-1] + (v - z[-1]) * s1, lin)
        out[..., i] = lin
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['calibrate'])
    p.add_argument('--device', default=None, help='default: SV205 camera device found by name')
    p.add_argument('--calibration', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'camera_calibration.json'))
    p.add_argument('--tmp', default=None, help='directory for temporary files (raw frames, about 14 MB/frame)')
    a = p.parse_args()
    a.device = a.device or find_camera()
    calibrate(a)
