#!/usr/bin/env python3
"""Frame compositor for long-form edits: talking head with zooms, B-roll, graded backgrounds and kinetic text, at any output size.

plan (JSON): {"fps": 30, "frames": N,
  "shots": [{"s": frame, "e": frame, "src": "base" | clip id, "in": seconds (clips), "speed": 1.0, "z": [from, to], "c": [x, y] (0-1, zoom centre),
             "look": "talk" | "clip" | "none", "dim": 0-1 (talk: how far the room is darkened), "dark": 0-1 (clip exposure), "mono": 0-1,
             "pos": [x, y] (0-1, which part to keep when the clip has another shape),
             "blank": "#rrggbb" (instead of src: plain colour)}],
  "blocks": [{"s": frame, "e": frame, "behind": bool, "out": "cut" | "fade",
              "words": [{"t": text, "f": "H" | "S" | "M" | "I", "z": size in 1080p px, "x": left, "y": baseline (1080p px), "at": frame, "col": "#rrggbb",
                         "st": "flat" | "glass" (see-through) | "win" (footage at full light inside the letters) | "3d" (extruded)}]}]}
  A base shot may carry "bin": the frame of the base file it starts on (when pauses were taken out), a clip "crop": [x, y, w, h] (0-1), a block "shade": 0-1 (darkens the picture under it).
usage: render(plan, {"base": path, clip id: path, ...}, out.mp4, W, H)
"""
import os, subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.abspath(__file__))
FONTS = {'H': 'InterTight-900.ttf', 'S': 'Playball.ttf', 'M': 'Montserrat-800.ttf', 'I': 'InstrumentSerif-latin-italic.ttf'}
TRACK = {'H': -0.035, 'S': 0.0, 'M': -0.01, 'I': -0.01}
_fc = {}


def font(f, px):
    k = (f, round(px))
    if k not in _fc:
        _fc[k] = ImageFont.truetype(os.path.join(ROOT, 'fonts', FONTS[f]), max(4, round(px)))
    return _fc[k]


def advance(text, f, px):
    ft = font(f, 200)
    n = len(text)
    return (ft.getlength(text) / 200 + TRACK[f] * (n - 1 if n else 0)) * px


def word_image(text, f, px, col, shadow):
    """RGBA float (premultiplied colour, alpha) of one word plus its offset from (left, baseline)."""
    ft = font(f, px)
    pad = int(px * .55) + 4
    w = int(advance(text, f, px)) + 2 * pad
    asc, desc = ft.getmetrics()
    h = asc + desc + 2 * pad
    m = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(m)
    x = pad
    for i, ch in enumerate(text):          # kerning kept, extra tracking added
        d.text((x + (ft.getlength(text[:i + 1]) - ft.getlength(ch) if f != 'S' else 0) + TRACK[f] * px * i, pad + asc), ch, font=ft, fill=255, anchor='ls') if f != 'S' else None
    if f == 'S':
        d.text((x, pad + asc), text, font=ft, fill=255, anchor='ls', stroke_width=max(0, round(px * .006)), stroke_fill=255)
    a = np.asarray(m, np.float32) / 255
    rgb = np.array([int(col[i:i + 2], 16) for i in (5, 3, 1)], np.float32)  # BGR
    if shadow:
        sh = np.asarray(m.filter(ImageFilter.GaussianBlur(px * .07 + 2)), np.float32) / 255
        off = max(1, int(px * .035))
        sh = np.roll(np.roll(sh, off, 0), off, 1) * .62
    else:
        sh = np.zeros_like(a)
    al = a + sh * (1 - a)
    return a[..., None] * rgb, al[..., None], pad, pad + asc


def style_word(text, f, px, col, shadow, st):
    """A word ready to draw. flat: (rgb premultiplied, alpha, ox, oy); others: a dict of masks for put()."""
    if st == 'flat':
        return word_image(text, f, px, col, shadow)
    _, _, ox, oy = word_image(text, f, px, '#ffffff', False)
    a = word_image(text, f, px, '#ffffff', False)[1][..., 0]
    h, w = a.shape
    rgb = np.array([int(col[i:i + 2], 16) for i in (5, 3, 1)], np.float32)
    blur = lambda m, r: cv2.GaussianBlur(m, (0, 0), max(.6, r))
    move = lambda m, dx, dy: cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h))
    # light from the top left: bright and dark bevel lines on the letter edges
    b = blur(a, px * .010)
    lit = np.clip(b - move(b, px * .014, px * .018), 0, 1) * a
    shd = np.clip(b - move(b, -px * .014, -px * .018), 0, 1) * a
    if st in ('glass', 'win'):
        out = np.clip(blur(a, px * .05) - a, 0, 1)
        return {'st': st, 'a': a, 'lit': lit, 'shd': shd, 'out': out, 'rgb': rgb, 'ox': ox, 'oy': oy, 'bl': px * .035}
    # 3d: the letter pushed back along a diagonal, darker with depth, under a face with a soft top light
    n = max(4, int(px * .075)); dx, dy = .72, .70
    C, A = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    g = blur(move(a, n * dx * 1.6, n * dy * 1.9), px * .06) * .6
    A = g.copy()
    side = rgb * .34 + np.array([16, 14, 12], np.float32)
    for k in range(n, 0, -1):
        m = move(a, k * dx, k * dy)
        c = side * (1.25 - .75 * k / n)
        C = C * (1 - m[..., None]) + c * m[..., None]; A = A * (1 - m) + m
    ys = np.where(a.max(1) > .2)[0]
    y0, y1 = (ys[0], ys[-1]) if len(ys) else (0, h)
    t = np.clip((np.arange(h) - y0) / max(1, y1 - y0), 0, 1)[:, None, None]
    face = np.clip(rgb * (1.06 - .26 * t), 0, 255)
    face = np.clip(face + lit[..., None] * 150 - shd[..., None] * 95, 0, 255)
    C = C * (1 - a[..., None]) + face * a[..., None]; A = A * (1 - a) + a
    return C, A[..., None], ox, oy


def put_glass(frame, im, x, y, alpha):
    x, y = round(x - im['ox']), round(y - im['oy'])
    H, W = frame.shape[:2]; h, w = im['a'].shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    a, lit, shd, out = (im[k][s][..., None] * alpha for k in ('a', 'lit', 'shd', 'out'))
    r = frame[y0:y1, x0:x1].astype(np.float32)
    if im['st'] == 'glass':
        inside = cv2.GaussianBlur(r, (0, 0), max(1, im['bl'])) * .66 + im['rgb'] * .52     # frosted, tinted, footage still moving behind it
    else:
        inside = 255 * np.power(np.clip(r / 255, 0, 1), .42) * 1.15 * (.45 + .55 * im['rgb'] / 255) + im['rgb'] * .14
        inside = np.maximum(inside, im['rgb'] * .42)
    r = r * (1 - out * .55)
    r = r * (1 - a) + inside * a + lit * 235 - shd * 60
    frame[y0:y1, x0:x1] = np.clip(r, 0, 255).astype(np.uint8)


def turned(im, t, how):
    """A word swinging into place in 3D: 'tip' falls forward round its foot, 'spin' turns round its middle, 'slam' comes from the camera. t: frames since it appeared."""
    d = isinstance(im, dict); a = im['a'] if d else im[1]; h, w = a.shape[:2]
    e = np.exp(-.30 * (t + .5)) * np.cos(.46 * (t + .5)); sway = np.radians(5) * np.sin(t * .11) * min(1, t / 12)
    ax, ay, sc = 0., sway, 1.
    if how == 'tip': ax = -1.45 * e
    elif how == 'spin': ay = 1.5 * e + sway
    elif how == 'slam': sc = 1 + 1.5 * max(0, e); ax = .5 * e
    if abs(ax) < .004 and abs(ay) < .004 and abs(sc - 1) < .004:
        return im
    ox, oy = (im['ox'], im['oy']) if d else im[2:]
    m = int(max(.12 * w + .1 * h, (sc - 1) * max(w, h) * .55)); cx = w / 2; cy = oy if how == 'tip' else h / 2; f = 2.2 * max(w, h) ** .5 * max(h, 1) ** .5
    q = []
    for X, Y in ((0, 0), (w, 0), (w, h), (0, h)):
        x, y, z = (X - cx) * sc, (Y - cy) * sc, 0.
        y, z = y * np.cos(ax) - z * np.sin(ax), y * np.sin(ax) + z * np.cos(ax)
        x, z = x * np.cos(ay) + z * np.sin(ay), -x * np.sin(ay) + z * np.cos(ay)
        p = f / max(f * .3, f + z); q.append((x * p + cx + m, y * p + cy + m))
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(q)); sz = (w + 2 * m, h + 2 * m)
    wp = lambda k: cv2.warpPerspective(k, M, sz, flags=cv2.INTER_LINEAR)
    if d:
        return {**im, **{k: wp(im[k]) for k in ('a', 'lit', 'shd', 'out')}, 'ox': ox + m, 'oy': oy + m}
    return wp(im[0]), wp(im[1][..., 0])[..., None], ox + m, oy + m


def ease(x):
    x = min(1., max(0., x))
    return 1 - (1 - x) ** 3


def smooth(x):
    x = min(1., max(0., x))
    return x * x * (3 - 2 * x)


class Reader:
    """Sequential frames of a file from a time, converted to the output rate."""
    def __init__(self, path, start, speed, fps, w, h, crop=True, pos=(.5, .5), cr=None):
        vf = (f'crop=iw*{cr[2]}:ih*{cr[3]}:iw*{cr[0]}:ih*{cr[1]},' if cr else '') + (f'setpts=(PTS-STARTPTS)/{speed},' if speed != 1 else 'setpts=PTS-STARTPTS,') + f'fps={fps}'
        if crop:
            vf += f',scale={w}:{h}:force_original_aspect_ratio=increase:flags=bicubic,crop={w}:{h}:(iw-{w})*{pos[0]}:(ih-{h})*{pos[1]}'
        self.p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{max(0, start):.4f}', '-i', path, '-an', '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3)
        self.w, self.h, self.last = w, h, None

    def next(self):
        b = self.p.stdout.read(self.w * self.h * 3)
        if len(b) == self.w * self.h * 3:
            self.last = np.frombuffer(b, np.uint8).reshape(self.h, self.w, 3)
        if self.last is None:
            raise RuntimeError('no frames')
        return self.last

    def close(self):
        self.p.stdout.close(); self.p.kill(); self.p.wait()


def opts():
    import onnxruntime as ort
    o = ort.SessionOptions()
    if os.environ.get("OMP_NUM_THREADS"):
        o.intra_op_num_threads = int(os.environ["OMP_NUM_THREADS"])
    return o


class Matte:
    def __init__(self, model, w=960, h=540):
        import onnxruntime as ort
        self.s = ort.InferenceSession(model, opts(), providers=['CPUExecutionProvider'])
        self.w, self.h = w, h
        self.reset()

    def reset(self):
        self.rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4

    def __call__(self, bgr):
        x = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        o = self.s.run(None, {'src': x, 'r1i': self.rec[0], 'r2i': self.rec[1], 'r3i': self.rec[2], 'r4i': self.rec[3], 'downsample_ratio': np.array([.6], np.float32)})
        self.rec = o[2:]
        return o[1][0, 0]


def curve(dark, contrast=1.12):
    x = np.arange(256, dtype=np.float32) / 255
    y = np.clip((x - .5) * contrast + .5, 0, 1) * dark
    return (np.clip(y, 0, 1) * 255).astype(np.uint8)


def vignette(w, h, amt):
    yy, xx = np.mgrid[0:h:8, 0:w:8].astype(np.float32)
    r = ((xx / w - .5) ** 2 * 1.5 + (yy / h - .5) ** 2 * 1.7)
    v = 1 - amt * np.clip(r / .55, 0, 1) ** 1.2
    return cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)


def mul(img, m):
    """uint8 image times a float map (single channel)."""
    return cv2.multiply(img, cv2.merge([m, m, m]), dtype=cv2.CV_8U)


def put(frame, im, x, y, alpha, scale=1.):
    col, al, ox, oy = im
    if scale != 1.:
        h, w = al.shape[:2]
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        # keep the word's own middle still while it scales
        x += (w - nw) / 2 - 0; y += (h - nh) / 2 - 0
        col = cv2.resize(col, (nw, nh), interpolation=cv2.INTER_LINEAR); al = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_LINEAR)[..., None]
    x, y = round(x - ox), round(y - oy)
    H, W = frame.shape[:2]
    h, w = al.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    a = al[s] * alpha
    r = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(r * (1 - a) + col[s] * alpha, 0, 255).astype(np.uint8)


def render(plan, files, out, W, H, model=None, crf=18, preset='fast', span=None, maxrate=None, msize=(960, 540), mdir=None):
    """msize: size the matting runs at; mdir: folder that keeps finished mattes, so a re-render with new text skips the matting."""
    fps, k = plan['fps'], (W if H > W else H) / 1080   # text units: 1080p px, on the short side
    shots = sorted(plan['shots'], key=lambda s: s['s'])
    f0, f1 = span or (0, plan['frames'])
    vig = {}
    grain = [cv2.resize(np.random.default_rng(i).normal(0, 1, (540, 960)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for i in range(4)]
    enc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                            '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', preset, '-crf', str(crf),
                            *(['-maxrate', maxrate, '-bufsize', '90M'] if maxrate else []),
                            '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
                            '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    matte = Matte(model, *msize) if model else None
    cache = {}
    try:
        for sh in shots:
            if sh['e'] <= f0 or sh['s'] >= f1:
                continue
            a, b = max(sh['s'], f0), min(sh['e'], f1)
            talk, rd = sh.get('look') == 'talk', None
            if not sh.get('blank'):
                start = sh.get('bin', sh['s']) / fps if sh['src'] == 'base' else sh.get('in', 0)
                rd = Reader(files[sh['src']], start - (.5 / fps if sh['src'] == 'base' and sh.get('bin', sh['s']) else 0), sh.get('speed', 1), fps, W, H, pos=sh.get('pos', (.5, .5)), cr=sh.get('crop'))
                if talk and matte:
                    matte.reset()
                for _ in range(sh['s'], a):
                    rd.next()
            z0, z1 = sh.get('z', [1, 1]); cx, cy = sh.get('c', [.5, .42]); n = sh['e'] - sh['s']
            punch = sh.get('ease', 'linear')
            for f in range(a, b):
                u = (f - sh['s']) / max(1, n - 1)
                u = ease(u * n / 9) if punch == 'punch' else smooth(u) if punch == 'smooth' else u
                z = z0 + (z1 - z0) * u
                if rd:
                    src = rd.next()
                    M = np.array([[z, 0, (1 - z) * cx * W], [0, z, (1 - z) * cy * H]], np.float32)
                    img = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) if z != 1 else src.copy()
                else:
                    c = sh['blank']; img = np.full((H, W, 3), [int(c[i:i + 2], 16) for i in (5, 3, 1)], np.uint8)
                live = [bl for bl in plan['blocks'] if bl['s'] <= f < bl['e']]
                pha = None
                if talk and matte and (sh.get('dim', 0) or any(bl.get('behind') for bl in live)):
                    mp = mdir and os.path.join(mdir, f"{f - sh['s'] + sh.get('bin', sh['s'])}.png")
                    if mp and os.path.exists(mp):
                        p = cv2.imread(mp, 0).astype(np.float32) / 255
                    else:
                        p = matte(src).astype(np.float32)
                        if mp:
                            cv2.imwrite(mp, (np.clip(p, 0, 1) * 255).astype(np.uint8))
                    sx, sy = matte.w / W, matte.h / H
                    M2 = np.array([[z / sx, 0, (1 - z) * cx * W], [0, z / sy, (1 - z) * cy * H]], np.float32)
                    pha = np.clip(cv2.warpAffine(p, M2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0, 1)
                    pha = np.clip((pha - .08) / .84, 0, 1)
                if talk:
                    img = cv2.LUT(img, curve(1.0, 1.10))
                    fg = img
                    if pha is not None:
                        d = 1 - sh.get('dim', 0)
                        bg = cv2.LUT(img, curve(d, 1.05))
                        g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
                        bg = cv2.addWeighted(bg, .7, cv2.merge([g, g, g]), .3, 0)
                    else:
                        bg = None
                elif sh.get('look') == 'clip':
                    img = cv2.LUT(img, curve(sh.get('dark', .72), 1.15))
                    mono = sh.get('mono', .25)
                    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    img = cv2.addWeighted(img, 1 - mono, cv2.merge([g, g, g]), mono, 0)
                    bg = None
                else:
                    bg = None

                def words(dst, which):
                    for bl in live:
                        if bool(bl.get('behind')) != which:
                            continue
                        if bl.get('shade'):
                            dst[:] = cv2.convertScaleAbs(dst, alpha=1 - bl['shade'] * min(1., (f - bl['s'] + 1) / 6))
                        fo = min(1., (bl['e'] - f) / 6) if bl.get('out') == 'fade' else 1.
                        for w in bl['words']:
                            t = f - w['at']
                            if t < 0:
                                continue
                            key = (w['t'], w['f'], round(w['z'] * k, 1), w.get('col', '#ffffff'), not which, w.get('st', 'flat'))
                            if key not in cache:
                                cache[key] = style_word(*key)
                            q = ease((t + 1) / 5)
                            if w.get('in'):
                                wi = turned(cache[key], t, w['in']); al = min(1., (t + 1) / 2) * fo
                                put_glass(dst, wi, w['x'] * k, w['y'] * k, al) if isinstance(wi, dict) else put(dst, wi, w['x'] * k, w['y'] * k, al)
                            elif isinstance(cache[key], dict):
                                put_glass(dst, cache[key], w['x'] * k, (w['y'] + (1 - q) * 14) * k, min(1., (t + 1) / 3) * fo)
                            else:
                                put(dst, cache[key], w['x'] * k, (w['y'] + (1 - q) * 14) * k, min(1., (t + 1) / 3) * fo, 1.)
                if bg is not None:
                    words(bg, True)
                    m3 = cv2.merge([pha, pha, pha])
                    img = cv2.add(cv2.multiply(fg, m3, dtype=cv2.CV_8U), cv2.multiply(bg, 1 - m3, dtype=cv2.CV_8U))
                va = sh.get('vig', .55 if sh.get('look') in ('talk', 'clip') else 0)
                if va:
                    if va not in vig:
                        vig[va] = vignette(W, H, va)
                    img = mul(img, vig[va])
                words(img, False)
                gr = grain[f % 4] * 2.2
                img = cv2.add(img, cv2.merge([gr, gr, gr]), dtype=cv2.CV_8U)
                enc.stdin.write(img.tobytes())
            if rd:
                rd.close()
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('encoding failed')
    except BaseException:
        enc.kill(); raise
    return f1 - f0
