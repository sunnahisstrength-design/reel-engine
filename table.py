"""Ranking table overlay: a 1..N column on the right; each image pops up big on the left when it is named,
then flies into its row and stays there.

job["table"] = {
  "items": [{"row": 10, "file": "data/img/x.png" | "drive": "<id>", "t": <source seconds>}...],
  "start": <source seconds, table slides in> (optional; default 0), "end": <source seconds, table fades out> (optional),
  "x0": 62, "x1": 90, "y0": 8.5, "y1": 63,   # table box, % of frame
  "pop_x": 31, "pop_y": 40, "pop_w": 40, "pop_h": 32,  # big pop-up card: centre, max width and height in %
  "hold": 1.2, "fly": 0.45, "rows": 10
}
Builds keyframe PNGs plus an ffconcat list; render.py overlays it as one input stream.
"""
import math, os

GRAD = ['#1fd41f', '#5fdc22', '#a6e325', '#e6ea1d', '#f7d417', '#f7b417', '#f2901a', '#ec691d', '#e6441f', '#df1f1f']
LIME = (200, 240, 60, 255)


def _hex(c, a=255):
    c = c.lstrip('#'); return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) + (a,)


def _grad(n):
    if n == len(GRAD):
        return [_hex(c) for c in GRAD]
    out = []
    for i in range(n):
        f = i * (len(GRAD) - 1) / max(1, n - 1); k = min(int(f), len(GRAD) - 2); r = f - k
        a, b = _hex(GRAD[k]), _hex(GRAD[k + 1])
        out.append(tuple(int(a[j] + (b[j] - a[j]) * r) for j in range(4)))
    return out


def ease_out_back(p, s=1.6):
    p -= 1; return p * p * ((s + 1) * p + s) + 1


def ease_in_out(p):
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def build(cfg, to_out, out_dur, work, W, H, FPS, font, load_image):
    from PIL import Image, ImageDraw, ImageFilter
    d = os.path.join(work, 'table'); os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    rows = int(cfg.get('rows', 10))
    X0, X1 = int(W * cfg.get('x0', 62) / 100), int(W * cfg.get('x1', 90) / 100)
    Y0, Y1 = int(H * cfg.get('y0', 8.5) / 100), int(H * cfg.get('y1', 63) / 100)
    rh = (Y1 - Y0) / rows
    ncw = int((X1 - X0) * 0.40)
    hold, fly, pop_in = float(cfg.get('hold', 1.2)), float(cfg.get('fly', 0.45)), 0.28
    end = to_out(float(cfg['end'])) if cfg.get('end') is not None else out_dur + 1
    start = to_out(float(cfg['start'])) if cfg.get('start') is not None else 0.0

    # static table
    tb = Image.new('RGBA', (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(tb)
    dr.rounded_rectangle([X0 - 6, Y0 - 6, X1 + 6, Y1 + 6], radius=10, fill=(20, 20, 20, 235))
    cols = _grad(rows); fnum = font(800, int(rh * 0.5))
    for i in range(rows):
        ya, yb = int(Y0 + i * rh), int(Y0 + (i + 1) * rh)
        top, bot = cols[i], tuple(max(0, int(c * 0.8)) for c in cols[i][:3]) + (255,)
        for y in range(ya, yb):  # slight vertical shade inside each number cell
            r = (y - ya) / max(1, yb - ya)
            dr.line([(X0, y), (X0 + ncw, y)], fill=tuple(int(top[j] + (bot[j] - top[j]) * r) for j in range(4)))
        dr.rectangle([X0 + ncw, ya, X1, yb], fill=(16, 16, 16, 240))
        dr.line([(X0, yb), (X1, yb)], fill=(0, 0, 0, 255), width=2)
        txt = str(i + 1); bb = dr.textbbox((0, 0), txt, font=fnum)
        dr.text((X0 + ncw / 2 - (bb[0] + bb[2]) / 2, (ya + yb) / 2 - (bb[1] + bb[3]) / 2), txt, font=fnum, fill=(0, 0, 0, 255))
    dr.line([(X0 + ncw, Y0), (X0 + ncw, Y1)], fill=(0, 0, 0, 255), width=3)
    dr.rounded_rectangle([X0 - 6, Y0 - 6, X1 + 6, Y1 + 6], radius=10, outline=LIME, width=7)

    # items: card images (white rounded card around the picture)
    items = []
    for k, it in enumerate(cfg['items']):
        im = load_image(it).convert('RGBA')
        items.append({'row': int(it['row']), 't': to_out(float(it['t'])), 'im': im, 'k': k})
    items.sort(key=lambda x: x['t'])
    per_row = {}
    for it in items:
        it['col'] = per_row.get(it['row'], 0); per_row[it['row']] = it['col'] + 1

    def card(im, w, h):
        w, h = max(8, int(w)), max(8, int(h))
        c = Image.new('RGBA', (w, h), (255, 255, 255, 255))
        pad = max(2, int(min(w, h) * 0.05))
        p = im.copy(); p.thumbnail((w - 2 * pad, h - 2 * pad), Image.LANCZOS)
        c.alpha_composite(p, ((w - p.width) // 2, (h - p.height) // 2))
        m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], radius=max(3, int(min(w, h) * 0.08)), fill=255)
        c.putalpha(m); return c

    def pop_rect(it):
        a = it['im'].height / it['im'].width
        mh = H * cfg.get('pop_h', 32) / 100
        w = W * cfg.get('pop_w', 40) / 100; h = min(w * a, mh); w = h / a if w * a > mh else w
        return W * cfg.get('pop_x', 31) / 100, H * cfg.get('pop_y', 40) / 100, w, h

    def slot_rect(it):
        sh_ = rh - 10; a = it['im'].height / it['im'].width
        n = per_row[it['row']]; sw = (X1 - X0 - ncw - 8) / n - 4
        h = sh_; w = h / a
        if w > sw:
            w = sw; h = w * a
        cx = X0 + ncw + 6 + (it['col'] + 0.5) * (sw + 4); cy = Y0 + (it['row'] - 0.5) * rh
        return cx, cy, w, h

    thumbs = {}

    def thumb(it):
        if it['k'] not in thumbs:
            _, _, w, h = slot_rect(it); thumbs[it['k']] = card(it['im'], w, h)
        return thumbs[it['k']]

    def state(t):
        if t >= end + 0.3 or t < start:
            return ('gone',)
        enter = min(1.0, (t - start) / 0.3)
        leave = 0.0 if t < end else (t - end) / 0.3
        placed = tuple(it['k'] for it in items if t >= it['t'] + hold + fly)
        act = None
        for it in items:
            if it['t'] <= t < it['t'] + hold + fly:
                lt = t - it['t']
                if lt < pop_in:
                    act = (it['k'], 'pop', round(lt / pop_in, 3))
                elif lt < hold:
                    act = (it['k'], 'hold', 1.0)
                else:
                    act = (it['k'], 'fly', round((lt - hold) / fly, 3))
        anim = enter < 1 or leave > 0 or (act and act[1] != 'hold')
        return ('s', round(enter, 3), round(leave, 3), placed, act, anim)

    def draw(st):
        fr = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        if st[0] == 'gone':
            return fr
        _, enter, leave, placed, act, _ = st
        lay = tb.copy()
        for it in items:
            if it['k'] in placed:
                cx, cy, w, h = slot_rect(it); th = thumb(it)
                lay.alpha_composite(th, (int(cx - th.width / 2), int(cy - th.height / 2)))
        dx = int((1 - ease_in_out(enter)) * (W - X0 + 20))
        alpha = 1 - leave
        if alpha < 1:
            a = lay.getchannel('A').point(lambda v: int(v * alpha)); lay.putalpha(a)
        fr.alpha_composite(lay, (dx, 0)) if dx < W else None
        if act:
            it = next(i for i in items if i['k'] == act[0])
            px, py, pw, ph = pop_rect(it)
            if act[1] == 'pop':
                s = max(0.05, 0.3 + 0.7 * ease_out_back(act[2])); cx, cy, w, h = px, py, pw * s, ph * s
            elif act[1] == 'hold':
                cx, cy, w, h = px, py, pw, ph
            else:
                q = ease_in_out(act[2]); sx, sy, sw, shh = slot_rect(it)
                cx, cy, w, h = px + (sx - px) * q, py + (sy - py) * q, pw + (sw - pw) * q, ph + (shh - ph) * q
            c = card(it['im'], w, h)
            if w > 120:  # soft shadow under the big card
                shd = Image.new('RGBA', (W, H), (0, 0, 0, 0))
                ImageDraw.Draw(shd).rounded_rectangle([cx - w / 2, cy - h / 2 + 12, cx + w / 2, cy + h / 2 + 12], radius=20, fill=(0, 0, 0, 110))
                fr.alpha_composite(shd.filter(ImageFilter.GaussianBlur(16)))
            fr.alpha_composite(c, (int(cx - c.width / 2), int(cy - c.height / 2)))
        return fr

    n = int(math.ceil(out_dur * FPS)) + 1
    runs, prev = [], None
    for f in range(n):
        st = state(f / FPS)
        key = (st, f) if (st[0] == 's' and st[5]) else st
        if runs and key == prev:
            runs[-1][1] += 1
        else:
            runs.append([st, 1]); prev = key
    lines = ['ffconcat version 1.0']
    cache = {}
    for i, (st, cnt) in enumerate(runs):
        ck = st if not (st[0] == 's' and st[5]) else None
        if ck is not None and ck in cache:
            p = cache[ck]
        else:
            p = os.path.join(d, f'k{i:05d}.png'); draw(st).save(p, compress_level=1)
            if ck is not None:
                cache[ck] = p
        # split long holds into short entries: a sparse stream makes ffmpeg buffer the main video until the next frame (OOM)
        while cnt > 0:
            c = min(cnt, 6)
            lines += [f"file '{p}'", f'duration {c / FPS:.5f}']
            cnt -= c
    lines.append(f"file '{p}'")
    lp = os.path.join(d, 'list.ffconcat'); open(lp, 'w').write('\n'.join(lines) + '\n')
    return lp, len(runs)
