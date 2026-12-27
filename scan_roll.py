#!/usr/bin/env python3
"""Script 1: scanning a whole roll on the film-advance rig - with the SV205 camera (default) or with a phone
(--camera xiaomi: RAW photos imported from a folder, see phone.py and the end of this text).

Every film frame is ALWAYS photographed the same way: fixed camera settings (camera.SETTINGS, no automatic
controls at all) and a fixed exposure bracket camera.SCAN_TIMES (4, 16, 64 x 100 µs). The script does not adapt
anything to the film - the analysis (film type, base, frame position, colours) belongs to script 2
(develop_roll.py). Thanks to this two different rolls are scanned under identical conditions.

Per frame: half of the shots at time 4, the shots at time 16, the shots at time 64, the second half of the shots at
time 4 (comparing the first and the last shot detects film movement during the series - the series is then repeated
automatically). Raw YUYV frames from the camera are saved (uncompressed, about 0.3 GB per film frame) + frame.json.
After saving: a quick check of the frame position on one shot (local) and a preview ROLL/preview.jpg,
then a 1..10 s countdown to advance the film and the next frame. Edges that cannot be seen (a dark or thin frame
whose borders merge with the film base) are guessed from the previous frames of the roll.

Keys (in the terminal):  q - quit,  space/Enter - scan now,  p - pause/resume,
                         r - delete the last saved frame (the next scan saves it again)

Everything runs locally (v4l2-ctl, numpy, scipy, PIL); no data is sent anywhere.

Usage: scan_roll.py ROLL_DIR [--description "Kodak Gold 200, 2026-12"] [--shots 8] [--countdown 10]
                    [--device /dev/videoN] [--calibration camera_calibration.json]
Then:  develop_roll.py ROLL_DIR

Phone (Xiaomi 17T): take two RAW (DNG) photos of every film frame with fixed settings - ISO 50, white balance
3200 K, 1/250 s for colour film or 1/500 s for black-and-white film - copy them to a folder and run
       scan_roll.py ROLL_DIR --camera xiaomi --source PHOTO_DIR [--max-frames N] [--include-incomplete]
The photos are grouped into film frames by content (two photos of the same frame are almost identical), checked
(settings, number of photos, film advanced, frame position) and hard-linked into the roll (copied if on another
disk). Running it again imports only new photos; the last frame waits until it has all its photos.
"""
import argparse, json, os, re, select, shutil, subprocess, sys, termios, time, tty
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yuyv, camera, dng, phone, frame_geometry as fg
from camera import WIDTH, HEIGHT, SETTINGS, SCAN_TIMES

VERSION = 1
SKIP = 6                     # frames dropped after the stream starts (the camera applies the new time)
MOTION_PX = 1.0              # shift between the first and the last shot regarded as film movement
ATTEMPTS = 3                 # how many times to repeat a series on movement
FRAME_BYTES = WIDTH * HEIGHT * 2
PRIOR_FRAMES = 8             # last frames with visible edges used as the expected frame position


def series(shots):
    """[(file name, time, number of shots)] - the shortest time split into the beginning and the end."""
    n_long = max(4, (3 * shots) // 4)
    return [('t%03d.yuyv' % SCAN_TIMES[0], SCAN_TIMES[0], shots // 2)] + \
           [('t%03d.yuyv' % t, t, n_long) for t in SCAN_TIMES[1:]] + \
           [('t%03d.yuyv' % SCAN_TIMES[0], SCAN_TIMES[0], shots - shots // 2)]


# ------------------------------------------------------------------ camera
def check_settings(dev, exposure):
    expected = dict(SETTINGS, exposure_time_absolute=exposure)
    r = camera.v4l2(dev, '-C', ','.join(expected), check=False)
    actual = {}
    for line in r.stdout.splitlines():
        k, _, v = line.partition(':')
        try: actual[k.strip()] = int(v.strip().split()[0])
        except (ValueError, IndexError): pass
    wrong = {k: (v, actual.get(k)) for k, v in expected.items() if actual.get(k) != v and k != 'focus_automatic_continuous'}
    if wrong:
        raise SystemExit('the camera did not accept the settings (expected, read back): ' + ', '.join(f'{k} {v}' for k, v in wrong.items()))


def capture(dev, exposure, n, path):
    camera.v4l2(dev, f'--set-ctrl=exposure_time_absolute={exposure}')
    camera.v4l2(dev, '--stream-mmap=4', f'--stream-skip={SKIP}', f'--stream-count={n}', f'--stream-to={path}')
    if os.path.getsize(path) != n * FRAME_BYTES:
        raise RuntimeError(f'the camera returned {os.path.getsize(path) / FRAME_BYTES:.1f} of {n} frames')


def thumbnail(f, k=4):
    Y = f[:, 0::2].astype(np.float32)
    return Y[:HEIGHT // k * k, :WIDTH // k * k].reshape(HEIGHT // k, k, WIDTH // k, k).mean((1, 3))


def shift(a, b):
    """Shift of b relative to a (phase correlation of 4x thumbnails) in full-resolution pixels + peak quality."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A = np.fft.rfft2((a - a.mean()) * win); B = np.fft.rfft2((b - b.mean()) * win)
    R = A * np.conj(B); R /= np.abs(R) + 1e-9
    r = np.fft.irfft2(R, s=a.shape); i, j = np.unravel_index(np.argmax(r), r.shape)

    def sub(v0, v1, v2): return 0.5 * (v0 - v2) / (v0 - 2 * v1 + v2 + 1e-12)
    h, w = r.shape
    dy = i + sub(r[i - 1, j], r[i, j], r[(i + 1) % h, j]); dx = j + sub(r[i, j - 1], r[i, j], r[i, (j + 1) % w])
    dy = dy - h if dy > h / 2 else dy; dx = dx - w if dx > w / 2 else dx
    return -4 * dx, -4 * dy, float(r[i, j])


def similarity(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


# ------------------------------------------------------------------ keyboard
class Keyboard:
    def __enter__(self):
        self.tty = sys.stdin.isatty()
        if self.tty:
            self.fd = sys.stdin.fileno(); self.old = termios.tcgetattr(self.fd); tty.setcbreak(self.fd)
        return self

    def __exit__(self, *a):
        if self.tty: termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def read(self, timeout):
        if not self.tty:
            time.sleep(timeout); return None
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.read(1) if r else None

    def pending(self):
        out = []
        while self.tty:
            k = self.read(0)
            if k is None: break
            out.append(k)
        return out


# ------------------------------------------------------------------ roll
def n_frames(n):
    return f'{n} frame' + ('' if n == 1 else 's')


def roll_frames(roll):
    return sorted(int(m.group(1)) for d in os.listdir(roll) if (m := re.fullmatch(r'frame_(\d{3})', d)))


def expected_position(roll_dir, nr):
    """Expected frame position from the last frames of the roll whose edges were detected (their frame.json): the rig
    keeps the height and the angle of the film, the horizontal position depends on advancing by hand.
    None if there is no such frame yet."""
    rows, cols = [], []
    for k in reversed([k for k in roll_frames(roll_dir) if k < nr]):
        try:
            g = json.load(open(os.path.join(roll_dir, f'frame_{k:03d}', 'frame.json')))['framing_check']
            C = np.array(g['corners'], float); e = g['edges']; px = g['pxmm']
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if e['top'] == e['bottom'] == 'detected' and len(rows) < PRIOR_FRAMES:
            rows.append((C[:2, 1].mean(), C[2:, 1].mean(), g['angle'], np.hypot(*(C[3] - C[0])), px))
        if e['left'] == e['right'] == 'detected' and len(cols) < PRIOR_FRAMES:
            cols.append((C[:, 0].mean(), np.hypot(*(C[1] - C[0]))))
        if len(rows) == len(cols) == PRIOR_FRAMES:
            break
    if not rows:
        return None
    # sizes in pixels are steadier than px/mm of single frames: one scale for the expected position
    r = np.median(np.array(rows), 0); c = np.median(np.array(cols), 0) if cols else None; px = float(r[4])
    return dict(pos_y=[float(r[0]), float(r[1])], angle=float(r[2]), centre_x=float(c[0]) if cols else None, pxmm=px,
                size_mm=[float(c[1]) / px if cols else fg.FRAME_MM[0], float(r[3]) / px], frames=len(rows))


REDO_SV205 = 'correct the film position and press r to scan it again'
REDO_PHONE = 'correct the film position and take this frame again (delete the frame directory and its photos)'


def framing_check(lin, frame_dir, roll_dir, nr, log, rig_pxmm=fg.RIG_PXMM, redo=REDO_SV205):
    """Quick check on ONE shot (linear image): position of the frame in the view + preview. Only information for
    the operator - it changes nothing in the way frames are photographed. Edges that are not found are searched
    again with the position of the previous frames and, if still not visible, placed there (guessed)."""
    from PIL import Image, ImageDraw
    g = fg.find(lin, rig_pxmm=rig_pxmm, log=lambda m: None)
    exp = expected_position(roll_dir, nr); used = False
    if exp:
        ys = np.array(g['corners'])[:, 1]; shift_y = max(abs(ys[:2].mean() - exp['pos_y'][0]), abs(ys[2:].mean() - exp['pos_y'][1]))
        size_ok = all(abs(m * g['pxmm'] / (f * exp['pxmm']) - 1) < 0.015 for m, f in zip(g['size_mm'], exp['size_mm']))
        if any(v != 'detected' for v in g['edges'].values()) or not size_ok or shift_y > g['pxmm']:
            g = fg.find(lin, pxmm=exp['pxmm'], size_mm=exp['size_mm'], tol=0.015, centre_x=exp['centre_x'], pos_y=exp['pos_y'],
                        angle=exp['angle'], rig_pxmm=rig_pxmm, log=lambda m: None)
            used = True
    C = np.array(g['corners']); px = g['pxmm']
    x_lo = g['off_film']['left']; x_hi = lin.shape[1] - g['off_film']['right']      # dark rig at the borders
    ml = (min(C[0, 0], C[3, 0]) - x_lo) / px; mr = (x_hi - max(C[1, 0], C[2, 0])) / px
    ed = g['edges']; guessed = [k for k, v in ed.items() if v != 'detected']
    if not guessed:
        how = ''
    elif 'assumed' not in ed.values():
        how = 'from the opposite edges and the frame size'
    elif used:
        how = f'from the previous frames ({exp["frames"]})'
    else:
        how = 'in the middle of the view (no previous frame with visible edges)'
    log(f'  framing: rotation {g["angle"]:+.2f}°, margin left {ml:+.1f} mm, right {mr:+.1f} mm'
        + (f'  (edges not visible: {", ".join(guessed)} - position guessed {how})' if guessed else ''))
    if min(ml, mr) < 0.3:
        log('  WARNING: the frame extends beyond the camera view' + (' (guessed position)' if 'left' in guessed or
            'right' in guessed else '') + ' - ' + redo)
    # preview: inverted density, levels from inside the frame, outline of the detected frame
    k = 4 if lin.shape[1] > 3000 else 3; s = lin[::k, ::k].astype(np.float64); D = -np.log10(np.clip(s, 1e-4, None))
    x0, x1 = int(max(C[:, 0].min(), 0) / k), int(min(C[:, 0].max(), lin.shape[1]) / k)
    y0, y1 = int(max(C[:, 1].min(), 0) / k), int(min(C[:, 1].max(), lin.shape[0]) / k)
    inner = D[y0:y1, x0:x1] if (x1 - x0 > 20 and y1 - y0 > 20) else D
    out = np.empty_like(D)
    for c in range(3):
        lo, hi = np.percentile(inner[..., c], [0.5, 99.5]); out[..., c] = np.clip((D[..., c] - lo) / (hi - lo + 1e-6), 0, 1)
    im = Image.fromarray((out ** (1 / 1.5) * 255 + 0.5).astype(np.uint8)); dr = ImageDraw.Draw(im)
    dr.polygon([tuple(p / k) for p in C], outline=(255, 160, 0) if guessed else (255, 40, 40))   # orange: guessed
    dr.text((8, 8), f'frame {nr:03d}' + (' (position guessed)' if guessed else ''), fill=(255, 255, 0))
    im.save(os.path.join(frame_dir, 'preview.jpg'), quality=85)
    im.save(os.path.join(roll_dir, 'preview.jpg.tmp.jpg'), quality=85)
    os.replace(os.path.join(roll_dir, 'preview.jpg.tmp.jpg'), os.path.join(roll_dir, 'preview.jpg'))
    return dict(corners=g['corners'], angle=g['angle'], edges=ed, margin_mm=[round(ml, 2), round(mr, 2)], pxmm=px,
                pxmm_source=g['pxmm_source'], expected=exp if used else None)


def scan_frame(dev, roll_dir, nr, shots, cal, previous, log):
    d = os.path.join(roll_dir, f'frame_{nr:03d}'); tmp = d + '.tmp'
    for attempt in range(1, ATTEMPTS + 1):
        shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        t0 = time.time()
        for i, (name, exposure, n) in enumerate(series(shots)):
            target = os.path.join(tmp, name)
            if os.path.exists(target):                      # second part of the shortest series: appended to the file
                part = os.path.join(tmp, 'part.yuyv'); capture(dev, exposure, n, part)
                with open(target, 'ab') as fo, open(part, 'rb') as fi: shutil.copyfileobj(fi, fo, 1 << 24)
                os.remove(part)
            else:
                capture(dev, exposure, n, target)
        path0 = os.path.join(tmp, series(shots)[0][0])
        F = yuyv.frames(path0, WIDTH, HEIGHT)
        a, b = thumbnail(F[0]), thumbnail(F[-1]); Ymax = float(np.percentile(F[0][:, 0::2], 99.9))
        clipped = float((F[0][:, 0::2] >= 235).mean()); del F
        dx, dy, q = shift(a, b); bright = float(b.mean() / a.mean() - 1)
        motion = float(np.hypot(dx, dy))
        if motion <= MOTION_PX or attempt == ATTEMPTS:
            break
        log(f'  the film moved during the series ({motion:.1f} px) - repeating ({attempt + 1}/{ATTEMPTS})')
    dt = time.time() - t0
    info = dict(nr=nr, captured=time.strftime('%Y-%m-%d %H:%M:%S'), duration_s=round(dt, 1), attempts=attempt,
                files=[dict(file=n_, time=c_, shots=sum(k for nn, _, k in series(shots) if nn == n_))
                       for n_, c_ in dict((n_, c_) for n_, c_, _ in series(shots)).items()],
                order=[[n_, k_] for n_, _, k_ in series(shots)],
                motion_px=[round(dx, 2), round(dy, 2)], brightness_change=round(bright, 4),
                Y_p999=round(Ymax, 1), clipped_percent=round(100 * clipped, 3))
    if motion > MOTION_PX:
        log(f'  WARNING: the film moved in all {ATTEMPTS} attempts ({motion:.1f} px) - saving anyway (r = delete)')
    if abs(bright) > 0.02:
        log(f'  WARNING: the light brightness changed during the series by {100 * bright:+.1f}%')
    if clipped > 0.005:
        log(f'  WARNING: {100 * clipped:.1f}% of pixels clipped at the shortest time - light brighter than at calibration?')
    if previous is not None:
        p = similarity(previous, a); info['similarity_to_previous'] = round(p, 4)
        if p > 0.985:
            log(f'  WARNING: frame almost identical to the previous one (similarity {p:.3f}) - was the film advanced?')
    try:
        F = yuyv.frames(path0, WIDTH, HEIGHT); Y, U, V = yuyv.planes(F[0]); del F
        info['framing_check'] = framing_check(camera.linearise(camera.decode(Y, U, V), cal), tmp, roll_dir, nr, log)
    except Exception as e:                                   # the check is auxiliary - it does not stop scanning
        log(f'  (framing check failed: {e})')
    json.dump(info, open(os.path.join(tmp, 'frame.json'), 'w'), indent=1)
    os.replace(tmp, d)
    return a, dt


def countdown(kb, seconds):
    """Countdown 1..seconds to advance the film. Returns 'next', 'quit' or 'delete'."""
    while True:                                              # from the start after a pause
        sys.stdout.write('  advance the film - next frame in:'); sys.stdout.flush()
        paused = False
        for i in range(1, seconds + 1):
            sys.stdout.write(f' {i}'); sys.stdout.flush()
            end = time.time() + 1.0
            while (left := end - time.time()) > 0:
                k = (kb.read(left) or '').lower()
                if not k: continue
                if k == 'q': print(); return 'quit'
                if k in (' ', '\n', '\r'): print(' -> now'); return 'next'
                if k == 'r': print(); return 'delete'
                if k == 'p':
                    print('  [paused: p - resume, q - quit]')
                    while True:
                        k2 = (kb.read(3600) or '').lower()
                        if k2 == 'q': return 'quit'
                        if k2 == 'p': break
                    paused = True; break
            if paused: break
        if not paused:
            print(); return 'next'


# ------------------------------------------------------------------ phone: import of RAW photos
def link_or_copy(src, dst):
    """Hard link (no extra space; the original stays untouched), a copy on another disk."""
    src = os.path.realpath(src)
    try:
        os.link(src, dst); return 'hard-linked'
    except OSError:
        shutil.copy2(src, dst); return 'copied'


def import_photos(a, log):
    """New DNG photos of a folder -> frames of the roll (two photos per film frame, see phone.py)."""
    os.makedirs(a.roll, exist_ok=True)
    for d in os.listdir(a.roll):                             # leftovers of an interrupted import
        if re.fullmatch(r'frame_\d{3}\.tmp', d): shutil.rmtree(os.path.join(a.roll, d))
    roll_file = os.path.join(a.roll, 'roll.json'); shading_file = os.path.join(a.roll, 'lens_shading.json')
    names = sorted(f for f in os.listdir(a.source) if f.lower().endswith('.dng'))
    done, last = set(), None
    for k in roll_frames(a.roll):
        try:
            fr = json.load(open(os.path.join(a.roll, f'frame_{k:03d}', 'frame.json')))
            done.update(q['file'] for q in fr['files']); last = os.path.join(a.roll, f'frame_{k:03d}', fr['files'][-1]['file'])
        except (OSError, ValueError, KeyError, IndexError):
            continue
    new = [f for f in names if f not in done]
    log(f'photos in {a.source}: {len(names)}; already in the roll: {len(names) - len(new)}; new: {len(new)}')
    if not new:
        return
    infos = [dng.info(os.path.join(a.source, f)) for f in new]
    now = lambda: time.strftime('%Y-%m-%d %H:%M:%S')
    if os.path.exists(roll_file):
        R = json.load(open(roll_file))
    else:                                    # the first photo defines the crop and the lens shading of the roll
        i0 = infos[0]; crop = phone.crop_box(i0)
        with open(shading_file, 'w') as fo: json.dump(i0['gain_maps'], fo)
        R = dict(version=VERSION, camera='xiaomi', description=a.description, created=now(), settings=phone.settings(i0),
                 film=phone.film_of(i0['exposure']), shots=phone.SHOTS, resolution=[crop[2] - crop[0], crop[3] - crop[1]],
                 crop=crop, lens_shading=os.path.basename(shading_file), lens_shading_from=new[0], rig_pxmm=None)
        log(f'new roll: {i0["model"]}, ISO {i0["iso"]}, {phone.fmt_time(i0["exposure"])} ({dict(colour="colour", bw="black-and-white").get(R["film"], "unknown")} film); '
            f'working image {R["resolution"][0]}x{R["resolution"][1]} px (half resolution, lit window of the rig)')
    if a.description: R['description'] = a.description
    gains = json.load(open(shading_file)) if os.path.exists(shading_file) else None
    thumbs = [dng.thumbnail(i) for i in infos]
    groups = phone.group(thumbs)
    if groups and len(groups[-1]) < phone.SHOTS and not a.include_incomplete:
        held = groups.pop()
        log(f'waiting: {", ".join(new[k] for k in held)} - {len(held)} of {phone.SHOTS} photos of the last frame '
            '(take the rest and run again, or use --include-incomplete)')
    if a.max_frames is not None:
        groups = groups[:a.max_frames]
    prev = dng.thumbnail(dng.info(last)) if last and os.path.exists(last) else None
    how = set()
    for g in groups:
        nr = (roll_frames(a.roll) or [0])[-1] + 1
        d = os.path.join(a.roll, f'frame_{nr:03d}'); tmp = d + '.tmp'; os.makedirs(tmp)
        files = [new[k] for k in g]
        how |= {link_or_copy(os.path.join(a.source, f), os.path.join(tmp, f)) for f in files}
        log(f'frame {nr:03d}: ' + ' + '.join(files))
        warn = [f'{new[k]}: {w}' for k in g for w in phone.check_settings(infos[k], R['settings'])]
        if len(g) != phone.SHOTS:
            warn.append(f'{len(g)} photos instead of {phone.SHOTS}' + (' - was the film advanced?' if len(g) > phone.SHOTS else ''))
        sim_prev = phone.window_similarity(prev, thumbs[g[0]]) if prev is not None else None
        if sim_prev is not None and sim_prev > phone.SAME_FRAME:
            warn.append(f'almost identical to the previous frame (similarity {sim_prev:.3f}) - was the film advanced?')
        clip = phone.clipped(infos[g[0]], R['crop'])
        if clip > 0.15:
            warn.append(f'{100 * clip:.0f}% of the working image clipped (holes alone are 5-8%) - exposure too long?')
        for w in warn:
            log('  WARNING: ' + w)
        info = dict(nr=nr, imported=now(), source=os.path.abspath(a.source),
                    files=[dict(file=new[k], date=infos[k]['date'], **phone.settings(infos[k])) for k in g],
                    similarity=[round(phone.window_similarity(thumbs[g[0]], thumbs[k]), 4) for k in g[1:]],
                    similarity_to_previous=None if sim_prev is None else round(sim_prev, 4),
                    clipped_percent=round(100 * clip, 3), warnings=warn)
        try:
            lin = phone.linear(os.path.join(tmp, files[0]), R['crop'], gains)
            fc = framing_check(lin, tmp, a.roll, nr, log, rig_pxmm=R.get('rig_pxmm') or phone.RIG_PXMM, redo=REDO_PHONE)
            info['framing_check'] = fc
            if not R.get('rig_pxmm') and fc['pxmm_source'] == 'perforation':
                R['rig_pxmm'] = round(fc['pxmm'], 2)        # scale of this phone position, for frames without perforation
        except Exception as e:                               # the check is auxiliary - it does not stop the import
            log(f'  (framing check failed: {e})')
        with open(os.path.join(tmp, 'frame.json'), 'w') as fo: json.dump(info, fo, indent=1)
        os.replace(tmp, d); prev = thumbs[g[-1]]
        R['frames'] = len(roll_frames(a.roll)); R['updated'] = now(); R['source'] = os.path.abspath(a.source)
        with open(roll_file, 'w') as fo: json.dump(R, fo, indent=1)
    if not os.path.exists(roll_file):
        with open(roll_file, 'w') as fo: json.dump(R, fo, indent=1)
    log(f'\ndone: {n_frames(len(groups))} imported' + (f' (photos {" / ".join(sorted(how))})' if how else '') +
        f', {n_frames(R.get("frames", 0))} in the roll. Positives: '
        f'{os.path.join(os.path.dirname(os.path.abspath(__file__)), "develop_roll.py")} {a.roll}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('roll', help='roll directory (created; if it exists, scanning continues)')
    p.add_argument('--camera', choices=['sv205', 'xiaomi'], default=None,
                   help='sv205 (default for a new roll) or xiaomi (RAW photos from the phone, see --source)')
    p.add_argument('--source', default=None, help='xiaomi: folder with the DNG photos copied from the phone')
    p.add_argument('--max-frames', type=int, default=None, help='xiaomi: import at most N frames (e.g. a test)')
    p.add_argument('--include-incomplete', action='store_true',
                   help='xiaomi: also import a last frame that has fewer photos than expected')
    p.add_argument('--description', default='', help='e.g. film name - saved in roll.json')
    p.add_argument('--shots', type=int, default=8, help='shots of the base time per frame (5-10; longer times: 3/4 of it)')
    p.add_argument('--countdown', type=int, default=10, help='seconds to advance the film')
    p.add_argument('--device', default=None, help='default: SV205 camera found by name')
    p.add_argument('--calibration', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'camera_calibration.json'))
    a = p.parse_args(); log = print
    roll_file = os.path.join(a.roll, 'roll.json')
    cam = json.load(open(roll_file)).get('camera', 'sv205') if os.path.exists(roll_file) else (a.camera or 'sv205')
    if a.camera and a.camera != cam:
        sys.exit(f'this roll was scanned with {cam}, not {a.camera} - use a new directory')
    if cam == 'xiaomi':
        if not a.source: p.error('--camera xiaomi needs --source PHOTO_DIR')
        return import_photos(a, log)
    if a.source or a.max_frames is not None or a.include_incomplete:
        p.error('--source, --max-frames and --include-incomplete are for --camera xiaomi')
    if not 2 <= a.shots <= 32: p.error('--shots: 2..32')
    cal = json.load(open(a.calibration))
    if cal['settings'] != SETTINGS:
        sys.exit('the camera calibration was made with different settings - run: camera.py calibrate')
    os.makedirs(a.roll, exist_ok=True)
    for d in os.listdir(a.roll):                             # leftovers of an interrupted scan
        if re.fullmatch(r'frame_\d{3}\.tmp', d): shutil.rmtree(os.path.join(a.roll, d))
    series_desc = [[n, c, k] for n, c, k in series(a.shots)]
    if os.path.exists(roll_file):
        R = json.load(open(roll_file))
        if R['settings'] != SETTINGS or R['times'] != list(SCAN_TIMES):
            sys.exit('this roll was scanned with different camera settings - use a new directory')
        if R.get('shots') != a.shots:
            log(f'  note: the roll was scanned before with --shots {R.get("shots")}, now {a.shots} (only denoising differs)')
    else:
        R = dict(version=VERSION, camera='sv205', description=a.description, created=time.strftime('%Y-%m-%d %H:%M:%S'), settings=SETTINGS,
                 times=list(SCAN_TIMES), shots=a.shots, series=series_desc, resolution=[WIDTH, HEIGHT], skip=SKIP,
                 calibration=dict(file='calibration.json', date=cal.get('date'), source=os.path.abspath(a.calibration)))
        shutil.copy(a.calibration, os.path.join(a.roll, 'calibration.json'))
    if a.description: R['description'] = a.description
    dev = a.device or camera.find_camera()
    camera.configure(dev, SCAN_TIMES[0]); check_settings(dev, SCAN_TIMES[0])
    free = shutil.disk_usage(a.roll).free / 1e9; per_frame = sum(k for _, _, k in series(a.shots)) * FRAME_BYTES / 1e9
    log(f'camera {dev}; fixed times {"/".join(map(str, SCAN_TIMES))} x 100 µs, shots {"+".join(str(k) for _, _, k in series(a.shots))} '
        f'per frame (~{per_frame:.2f} GB); free space {free:.0f} GB (~{int(free / per_frame)} frames)')
    if free < 40 * per_frame:
        log('WARNING: little disk space for a whole roll')
    log('keys: q - quit, space/Enter - now, p - pause, r - delete the last frame\n')
    previous = None; saved = 0
    with Keyboard() as kb:
        if not kb.tty: log('(no terminal - stop with Ctrl+C)')
        try:
            while True:
                nr = (roll_frames(a.roll) or [0])[-1] + 1
                log(f'frame {nr:03d}: scanning...')
                for attempt in range(3):
                    try:
                        previous, dt = scan_frame(dev, a.roll, nr, a.shots, cal, previous, log); break
                    except (RuntimeError, subprocess.CalledProcessError) as e:
                        shutil.rmtree(os.path.join(a.roll, f'frame_{nr:03d}.tmp'), ignore_errors=True)
                        log(f'  camera error: {str(e).strip()[:200]}' + (' - retrying' if attempt < 2 else ''))
                        time.sleep(2); camera.configure(dev, SCAN_TIMES[0])
                else:
                    log('the camera does not respond - stopping (scanning can be resumed with the same command)'); break
                saved += 1
                R['frames'] = len(roll_frames(a.roll)); R['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
                json.dump(R, open(roll_file, 'w'), indent=1)
                log(f'frame {nr:03d} saved ({dt:.1f} s)')
                if 'q' in [k.lower() for k in kb.pending()]:
                    break
                while True:
                    what = countdown(kb, a.countdown)
                    if what != 'delete': break
                    last = roll_frames(a.roll)
                    if last:
                        shutil.rmtree(os.path.join(a.roll, f'frame_{last[-1]:03d}')); previous = None
                        saved = max(0, saved - 1)
                        log(f'  deleted frame {last[-1]:03d} - position it again')
                if what == 'quit':
                    break
        except KeyboardInterrupt:
            print(); log('interrupted (Ctrl+C)')
            for d in os.listdir(a.roll):
                if re.fullmatch(r'frame_\d{3}\.tmp', d): shutil.rmtree(os.path.join(a.roll, d), ignore_errors=True)
    R['frames'] = len(roll_frames(a.roll)); R['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(R, open(roll_file, 'w'), indent=1)
    log(f'\ndone: {n_frames(saved)} in this session, {n_frames(R["frames"])} in the roll. Positives: '
        f'{os.path.join(os.path.dirname(os.path.abspath(__file__)), "develop_roll.py")} {a.roll}')


if __name__ == '__main__':
    main()
