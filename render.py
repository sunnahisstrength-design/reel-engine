#!/usr/bin/env python3
"""Reel renderer v2.

jobs/<id>.json
  step "transcribe": word timings aligned to the audio (faster-whisper + WhisperX alignment) -> words.json
  step "render":     cut retakes + dead air, captions, hook -> final.mp4, preview.mp4 (small), sheet.jpg, check
Outputs go to OUT/<id>/ with status.json.
"""
import json, math, os, re, subprocess, sys, time, glob, traceback, difflib

W, H, FPS = 1080, 1920, 30
ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('WORK', '/tmp/reel')
OUT = os.environ.get('OUT', os.path.join(ROOT, 'out'))
FONT_DIR = os.environ.get('FONT_DIR', os.path.join(ROOT, 'fonts'))


def sh(cmd):
    print('+', ' '.join(cmd)[:400], flush=True)
    subprocess.run(cmd, check=True)


def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json', '-show_streams', '-show_format', path], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def get_video(drive_id):
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, f'src-{drive_id}')
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    if os.environ.get('DRIVE_UPLOAD_URL'):
        try:
            from course import drive_get
            drive_get(drive_id, path)
        except Exception as e:
            print('token download failed, trying public link:', e)
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        import gdown
        gdown.download(id=drive_id, output=path, quiet=False)
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        raise RuntimeError('Could not download the Drive file. Is it shared as "anyone with the link"?')
    return path


def load_wav16(src, name):
    import wave, numpy as np
    wav = os.path.join(WORK, name)
    sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vn', '-ac', '1', '-ar', '16000', wav])
    with wave.open(wav, 'rb') as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


# ---------- speech to words (aligned to the audio) ----------
_models = {}

def speech_chunks(audio, sr=16000, min_pause=1.0, max_len=20.0):
    """Split at pauses: returns [(start, end)] seconds covering the speech, each at most max_len."""
    import numpy as np
    hop = int(sr * 0.02)
    n = len(audio) // hop
    if n == 0:
        return [(0, len(audio) / sr)]
    db = 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    floor, loud = np.percentile(db, 15), np.percentile(db, 95)
    voiced = db > floor + 0.3 * (loud - floor)
    runs, start = [], None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append([start, i]); start = None
    if start is not None:
        runs.append([start, n])
    merged = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) * 0.02 < min_pause:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    chunks = []
    for a, b in merged:
        a, b = max(0, a * 0.02 - 0.25), min(len(audio) / sr, b * 0.02 + 0.25)
        if b - a < 0.15:
            continue
        if chunks and b - chunks[-1][0] <= max_len and a - chunks[-1][1] < 0.3:
            chunks[-1][1] = b
        else:
            while b - a > max_len:
                chunks.append([a, a + max_len]); a += max_len
            chunks.append([a, b])
    return [tuple(c) for c in chunks] or [(0, len(audio) / sr)]

def words_from_audio(audio):
    from faster_whisper import WhisperModel
    from whisperx.alignment import load_align_model, align
    if 'asr' not in _models:
        _models['asr'] = WhisperModel(os.environ.get('WHISPER', 'small.en'), device='cpu', compute_type='int8')
        _models['align'] = load_align_model('en', 'cpu')
    # transcribe each stretch of speech on its own, so repeated takes don't get merged or dropped
    segs = []
    for a, b in speech_chunks(audio):
        part, _ = _models['asr'].transcribe(audio[int(a * 16000):int(b * 16000)], language='en', vad_filter=False, condition_on_previous_text=False, beam_size=5)
        for s in part:
            if s.text.strip():
                segs.append({'start': a + s.start, 'end': min(b, a + s.end), 'text': s.text.strip()})
    model, meta = _models['align']
    res = align(segs, model, meta, audio, 'cpu', return_char_alignments=False)
    words = []
    for sg in res['segments']:
        for w in sg.get('words', []):
            t = (w.get('word') or '').strip()
            if t:
                if len(t) > 2 and t.isupper():
                    t = t.lower()
                words.append({'t': t, 's': w.get('start'), 'e': w.get('end')})
    # numbers can come back without times: fill from neighbours
    for i, w in enumerate(words):
        if w['s'] is None or w['e'] is None:
            prev_e = next((words[j]['e'] for j in range(i - 1, -1, -1) if words[j]['e'] is not None), 0)
            next_s = next((words[j]['s'] for j in range(i + 1, len(words)) if words[j]['s'] is not None), prev_e + 0.4)
            w['s'] = w['s'] if w['s'] is not None else prev_e
            w['e'] = w['e'] if w['e'] is not None else max(w['s'] + 0.1, next_s)
        w['s'], w['e'] = round(float(w['s']), 3), round(float(w['e']), 3)
    return words


# ---------- cut list ----------
def keep_segments(words, dur, gap, pad_in, pad_out):
    segs, cur = [], None
    for i, w in enumerate(words):
        if w.get('cut'):
            if cur:
                segs.append(cur); cur = None
            continue
        prev_cut = words[i - 1]['e'] if i > 0 and words[i - 1].get('cut') else 0
        next_cut = words[i + 1]['s'] if i < len(words) - 1 and words[i + 1].get('cut') else dur
        s = max(w['s'] - pad_in, prev_cut, 0)
        e = min(w['e'] + pad_out, next_cut, dur)
        if cur and s - cur[1] <= gap:
            cur[1] = max(cur[1], e)
        else:
            if cur:
                segs.append(cur)
            cur = [s, e]
    if cur:
        segs.append(cur)
    out = []
    for s, e in segs or [[0, dur]]:
        s, e = math.floor(s * FPS) / FPS, math.ceil(e * FPS) / FPS
        if e - s >= 2 / FPS:
            out.append([round(s, 4), round(e, 4)])
    return out


def src_to_out(t, segs):
    o = 0.0
    for s, e in segs:
        if t < s:
            return o
        if t <= e:
            return o + (t - s)
        o += e - s
    return o


def caption_groups(words, n, max_gap=0.5):
    groups, cur = [], []
    def flush():
        nonlocal cur
        if cur:
            groups.append(cur); cur = []
    for w in words:
        if w.get('cut'):
            flush(); continue
        if not w['t'].strip():
            continue
        if cur and w['s'] - cur[-1]['e'] > max_gap:
            flush()
        cur.append(w)
        if len(cur) >= n or re.search(r'[.?!,;:]$', w['t']):
            flush()
    flush()
    return [{'text': re.sub(r'[.,;:]$', '', ' '.join(w['t'] for w in g)), 's': g[0]['s'], 'e': g[-1]['e']} for g in groups]


# ---------- drawing ----------
def font(weight, size, italic=False):
    from PIL import ImageFont
    n = 'inter-latin-800-normal.woff' if weight >= 800 else 'inter-latin-700-normal.woff'
    if italic:
        n = 'inter-latin-800-italic.woff'
    p = os.path.join(FONT_DIR, n)
    if os.path.exists(p):
        return ImageFont.truetype(p, size)
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', size)


def wrap(draw, text, f, max_w):
    lines = []
    for para in text.split('\n'):
        cur = ''
        for word in para.split():
            t = (cur + ' ' + word).strip()
            if cur and draw.textlength(t, font=f) > max_w:
                lines.append(cur); cur = word
            else:
                cur = t
        if cur:
            lines.append(cur)
    return lines


def text_png(path, text, style, size, cy_pct, dark=False, italic=False, cx_pct=50, max_w=None):
    from PIL import Image, ImageDraw
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cy = H * cy_pct / 100
    if style == 'box':
        f = font(800 if italic else 700, size, italic)
        bg, fg = ((0, 0, 0, 255), (255, 255, 255, 255)) if dark else ((255, 255, 255, 255), (17, 17, 17, 255))
        lines = wrap(d, text, f, W - 180)
        lh, padx, r = size * 1.42, size * 0.5, size * 0.22
        y = cy - len(lines) * lh / 2
        for l in lines:
            w = d.textlength(l, font=f) + padx * 2
            d.rounded_rectangle([W / 2 - w / 2, y, W / 2 + w / 2, y + lh + 1], radius=r, fill=bg)
            d.text((W / 2, y + lh / 2 + 1), l, font=f, fill=fg, anchor='mm')
            y += lh
    else:
        f = font(800, size)
        lines = wrap(d, text, f, max_w or W - 200)
        lh = size * 1.18
        y = cy - (len(lines) - 1) * lh / 2
        for l in lines:
            d.text((W * cx_pct / 100, y), l, font=f, fill=(255, 255, 255, 255), anchor='mm', stroke_width=max(2, round(size * 0.075)), stroke_fill=(0, 0, 0, 230))
            y += lh
    img.save(path)


def load_image(it):
    """An item's picture: a repo file or a Drive file id."""
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()  # iPhone HEIC photos
    except ImportError:
        pass
    src = os.path.join(ROOT, it['file']) if it.get('file') else get_video(it['drive'])  # same Drive download path as videos
    return ImageOps.exif_transpose(Image.open(src))


def image_png(it, path):
    """Download the Drive image and place it on a transparent 1080x1920 frame, rounded with a soft shadow."""
    from PIL import Image, ImageDraw, ImageFilter
    im = load_image(it).convert('RGBA')
    if it.get('full'):
        im.resize((W, H)).save(path); return
    w = int(W * float(it.get('w', 80)) / 100); h = int(w * im.height / im.width)
    im = im.resize((w, h), Image.LANCZOS)
    x, y = int(W * float(it.get('x', 50)) / 100 - w / 2), int(H * float(it.get('y', 45)) / 100 - h / 2)
    mask = Image.new('L', (w, h), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=28, fill=255)
    frame = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    shadow = Image.new('RGBA', (W, H), (0, 0, 0, 0)); shadow.paste((0, 0, 0, 90), (x, y + 10), mask)
    frame = Image.alpha_composite(frame, shadow.filter(ImageFilter.GaussianBlur(18)))
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0)); layer.paste(im, (x, y), mask)
    Image.alpha_composite(frame, layer).save(path)


def crop_png(path):
    """Shrink a full-frame transparent PNG to its visible box (keeps ffmpeg memory low). Returns its x, y offset."""
    from PIL import Image
    im = Image.open(path)
    bb = im.getchannel('A').getbbox() if im.mode == 'RGBA' else None
    if not bb:
        return 0, 0
    x0, y0, x1, y1 = bb
    x0, y0 = x0 - x0 % 2, y0 - y0 % 2
    im.crop((x0, y0, x1, y1)).save(path)
    return x0, y0


LAST_EDGE_REPORT = {}
LAST_BEATS = {}


def zoom_filter(zooms, out_dur):
    """zoompan expression for punch-ins / slow pushes. zooms: [{a, b, scale, kind}] in output seconds."""
    zs = sorted((z for z in zooms if z['b'] - z['a'] > 0.1), key=lambda z: z['a'])
    expr = '1'
    for z in reversed(zs):
        sc, a, b = float(z.get('scale', 1.12)), z['a'], z['b']
        v = f"(1+{sc - 1:.4f}*min(1,(it-{a:.3f})/{max(0.3, b - a):.3f}))" if z.get('kind') == 'slow-push' else f'{sc:.4f}'
        expr = f"if(between(it,{a:.3f},{b:.3f}),{v},{expr})"
    return (f"zoompan=z='{expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS}")


def auto_zooms(segs, cfg, out_dur):
    """Punch in on every other cut, at least every_s apart (jump-cut style), holding until the next cut."""
    every, sc, kind = float(cfg.get('every_s') or 3.0), float(cfg.get('scale') or 1.12), cfg.get('kind') or 'punch-in'
    starts, t = [], 0.0
    for a, b in segs:
        starts.append(t); t += b - a
    starts.append(out_dur)
    out, last, flip = [], -99, False
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        if a - last < every or b - a < 0.6:
            continue
        flip = not flip
        if flip:
            out.append({'a': a, 'b': b, 'scale': sc, 'kind': kind}); last = a
    return out


RECOVERED = []


def recover_missed(words, audio, sr=16000, min_gap=0.5):
    """Where there's sound between two kept words, re-listen with Whisper: real words are added back
    (kept + captioned), noise (camera handling, breaths) stays out."""
    import numpy as np
    from faster_whisper import WhisperModel
    if 'asr' not in _models:
        _models['asr'] = WhisperModel(os.environ.get('WHISPER', 'small.en'), device='cpu', compute_type='int8')
    hop = sr // 100; n = len(audio) // hop
    db = 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-5)
    kept_idx = [i for i, w in enumerate(words) if not w.get('cut')]
    idx = [int(t * 100) for i in kept_idx for t in np.arange(words[i]['s'], words[i]['e'], 0.05) if int(t * 100) < n]
    speech = float(np.median(db[idx])) if idx else -25.0
    thr = max(float(np.percentile(db, 10)) + 8, speech - 22)
    junk = re.compile(r'^(thank you|thanks for watching|you|bye|okay|oh|uh|um|hmm|mm)[.!?,]*$', re.I)
    added = []
    RECOVERED.clear()
    for x in range(len(kept_idx) - 1):
        i, j = kept_idx[x], kept_idx[x + 1]
        if j != i + 1:
            continue  # cut words in between: that was a deliberate cut
        a, b = words[i]['e'] + 0.04, words[j]['s'] - 0.04
        if b - a < min_gap:
            continue
        v = db[int(a * 100):int(b * 100)] > thr
        if v.sum() < 25:  # under 0.25 s of sound: nothing to recover
            continue
        clip = audio[int(max(0, a - 0.3) * sr):int((b + 0.3) * sr)]
        segs, _ = _models['asr'].transcribe(clip, language='en', vad_filter=False, condition_on_previous_text=False, beam_size=5, word_timestamps=True)
        got = []
        for sg in segs:
            if sg.no_speech_prob > 0.6 or sg.avg_logprob < -1.0 or junk.match(sg.text.strip()):
                continue
            for wd in (sg.words or []):
                ws, we = max(0, a - 0.3) + wd.start, max(0, a - 0.3) + wd.end
                if wd.probability < 0.4 or ws < a - 0.05 or we > b + 0.05 or not wd.word.strip():
                    continue
                got.append(({'t': wd.word.strip(), 's': round(ws, 3), 'e': round(we, 3)}, wd.probability))
        if len(got) >= 2 and sum(p_ for _, p_ in got) / len(got) >= 0.6:
            for w_, _ in got:
                added.append(w_); RECOVERED.append([w_['s'], w_['t']])
    return sorted(words + added, key=lambda w: w['s'])


def refine_segs(segs, words, audio, sr=16000, tail=0.45, head=0.2):
    """Stretch each kept segment to where the voice actually stops/starts, so words aren't clipped.
    Never reaches into cut words or the next segment."""
    import numpy as np
    hop = sr // 100  # 10 ms
    n = len(audio) // hop
    if n == 0:
        return segs
    db = 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-5)
    kept = [w for w in words if not w.get('cut')]
    idx = [int(t * 100) for w in kept for t in np.arange(w['s'], w['e'], 0.05)]
    idx = [i for i in idx if i < n]
    speech = float(np.median(db[idx])) if idx else float(np.percentile(db, 70))
    thr = max(float(np.percentile(db, 10)) + 8, speech - 22)
    cut_spans = [(w['s'], w['e']) for w in words if w.get('cut')]
    out = []
    for k, (a, b) in enumerate(segs):
        nxt = segs[k + 1][0] if k + 1 < len(segs) else len(audio) / sr + 0.04
        lim_b = min(b + (tail if k + 1 < len(segs) else 1.5), nxt - 0.04)
        for cs, ce in cut_spans:
            if cs >= b - 0.05:
                lim_b = min(lim_b, cs - 0.02)
        t = b
        while t + 0.01 <= lim_b and db[min(n - 1, int(t * 100))] > thr:
            t += 0.01
        b2 = max(b, min(lim_b, t + 0.06))
        prv = out[-1][1] if out else 0.0
        lim_a = max(a - head, prv + 0.04)
        for cs, ce in cut_spans:
            if ce <= a + 0.05:
                lim_a = max(lim_a, ce + 0.02)
        t = a
        while t - 0.01 >= lim_a and db[max(0, int((t - 0.01) * 100))] > thr:
            t -= 0.01
        a2 = min(a, max(lim_a, t - 0.03))
        out.append((a2, b2))
    loud = [round(b, 2) for a, b in out[:-1] if db[min(n - 1, int(b * 100))] > thr]
    LAST_EDGE_REPORT.clear(); LAST_EDGE_REPORT.update({'cuts': len(out) - 1, 'cuts_on_voice': len(loud), 'at_src': loud[:10], 'thr_db': round(thr, 1)})
    return out


# ---------- render ----------
def render(job, src, outdir):
    info = probe(src)
    dur = float(info['format']['duration'])
    has_audio = any(s['codec_type'] == 'audio' for s in info['streams'])
    words = job['words']
    segs = keep_segments(words, dur, float(job.get('gap', 0.2)), float(job.get('pad_in', 0.06)), float(job.get('pad_out', 0.12)))
    if has_audio and job.get('cut_mode', 'natural') == 'natural':
        # natural cutting: keep each sentence's ending + ~0.5s, keep short pauses, trim only dead air
        import cutter
        audio16 = load_wav16(src, 'refine.wav')
        if job.get('recover', True):
            words = recover_missed(words, audio16)
            job['words'] = words
        wav48 = os.path.join(WORK, 'nat.wav'); cutter.decode_wav(src, wav48)
        db = cutter.energy(wav48); os.remove(wav48)
        cutset = {i for i, w in enumerate(words) if w.get('cut')}
        voice = cutter.Voice(db, words, [i for i in range(len(words)) if i not in cutset])
        segs, _ = cutter.build_segs(words, cutset, voice, dur, 0.0, (), float(job.get('sent_pause', 0.6)), float(job.get('mid_pause', 0.6)), bool(job.get('missed_speech', False)), float(job.get('keep_upto', 1.15)))
        segs = refine_segs(segs, words, audio16, tail=float(job.get('tail', 0.8)), head=0.25)
        segs = [[round(a, 4), round(b, 4)] for a, b in segs]
    elif has_audio and job.get('refine', True):
        segs = refine_segs(segs, words, load_wav16(src, 'refine.wav'))
    out_dur = round(sum(e - s for s, e in segs), 4)

    tmp = os.path.join(WORK, 'png'); os.makedirs(tmp, exist_ok=True)
    for p in glob.glob(os.path.join(tmp, '*.png')):
        os.remove(p)
    overlays, cap_list = [], []
    hook = job.get('hook') or {}
    if (hook.get('text') or '').strip():
        p = os.path.join(tmp, 'hook.png')
        text_png(p, hook['text'].strip(), 'box', int(hook.get('size', 58)), float(hook.get('y', 14)), hook.get('bg') == 'black', bool(hook.get('italic')))
        secs = float(hook.get('secs', 0) or 0)
        overlays.append((p, 0, secs if secs > 0 else out_dur + 1, crop_png(p)))
    cap = job.get('cap') or {}
    style = cap.get('style', 'plain')
    if style != 'none':
        G = caption_groups(words, int(cap.get('n', 3)))
        for i, g in enumerate(G):
            a = src_to_out(g['s'], segs)
            nxt = src_to_out(G[i + 1]['s'], segs) if i + 1 < len(G) else out_dur
            b = min(nxt, src_to_out(g['e'], segs) + 0.25)
            if b - a < 0.05:
                continue
            p = os.path.join(tmp, f'c{i:04d}.png')
            text_png(p, g['text'], 'box' if style == 'box' else 'plain', int(cap.get('size', 52)), float(cap.get('y', 72)), cx_pct=float(cap.get('x', 50)), max_w=int(cap['maxw']) if cap.get('maxw') else None)
            overlays.append((p, a, b, crop_png(p))); cap_list.append({'text': g['text'], 'a': round(a, 3), 'b': round(b, 3)})

    # image overlays: full-frame transparent PNGs so they can slide
    imgs = []
    for k, it in enumerate(job.get('items') or []):
        typ = it.get('type', 'image')
        if not ((typ == 'image' and (it.get('drive') or it.get('file'))) or (typ == 'card' and (it.get('html') or it.get('text')))):
            continue
        a, b = src_to_out(float(it['s']), segs), src_to_out(float(it['e']), segs)
        if b - a < 0.2:
            continue
        p = os.path.join(tmp, f'img{k:03d}.png')
        if typ == 'card':
            import cards
            cards.card_png(it, p, W, H, WORK)
        else:
            image_png(it, p)
        dxy = ((float(it.get('fx', it.get('x', 50))) - float(it.get('x', 50))) * W / 100, (float(it.get('fy', it.get('y', 45))) - float(it.get('y', 45))) * H / 100)
        imgs.append((p, a, b, it.get('anim', 'fade'), dxy, crop_png(p)))

    # ranking table: one keyframed PNG stream (ffconcat) laid over the whole video
    table = None
    if job.get('table'):
        import table as tbl
        print('building table overlay', flush=True)
        table, _n = tbl.build(job['table'], lambda t: src_to_out(t, segs), out_dur, WORK, W, H, FPS, font, load_image)

    # every kept piece is its own input, trimmed on its own, so sound and picture can't drift apart
    cmd = ['ffmpeg', '-y', '-v', 'error', '-stats']
    for s, e in segs:
        cmd += ['-ss', f'{s:.4f}', '-t', f'{e - s + 0.2:.4f}', '-i', src]
    if table:
        cmd += ['-f', 'concat', '-safe', '0', '-i', table]
    for p, a, b, an, _, _o in imgs:
        cmd += ['-i', p]  # single still frame: overlay repeats it, nothing is buffered
    for p, a, b, _o in overlays:
        cmd += ['-i', p]
    fc, cat = [], ''
    for i, (s, e) in enumerate(segs):
        d = e - s
        fc.append(f"[{i}:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,trim=duration={d:.4f},setpts=PTS-STARTPTS[v{i}]")
        if has_audio:
            fc.append(f"[{i}:a]aresample=48000,atrim=duration={d:.4f},asetpts=PTS-STARTPTS,afade=t=in:d=0.008,afade=t=out:st={max(0, d - 0.012):.4f}:d=0.012[a{i}]")
            cat += f'[v{i}][a{i}]'
        else:
            cat += f'[v{i}]'
    fc.append(f"{cat}concat=n={len(segs)}:v=1:a={1 if has_audio else 0}[vc]" + ('[aout]' if has_audio else ''))
    last, base = 'vc', len(segs)
    zooms = [{'a': src_to_out(float(z['s']), segs), 'b': src_to_out(float(z['e']), segs), 'scale': z.get('scale', 1.12), 'kind': z.get('kind')}
             for z in (job.get('zooms') or [])]
    if job.get('zoom_auto'):
        zooms += auto_zooms(segs, job['zoom_auto'], out_dur)
    if zooms:
        fc.append(f"[vc]{zoom_filter(zooms, out_dur)},setsar=1[vz]")
        last = 'vz'
    if table:
        fc.append(f"[{base}:v]fps={FPS},format=rgba[tbl]")
        fc.append(f"[{last}][tbl]overlay=0:0:eof_action=pass[vt]")
        last, base = 'vt', base + 1
    for k, (p, a, b, an, dxy, (ox, oy)) in enumerate(imgs):
        d = b - a
        fc.append(f"[{base + k}:v]format=rgba[im{k}]")
        x = '0'
        y = f"if(lt(t,{a:.3f}+0.3),pow(1-(t-{a:.3f})/0.3,3)*90,0)" if an == 'slide' else '0'
        if an == 'fly':
            e = f"pow(1-(t-{a:.3f})/0.45,3)"
            x = f"if(lt(t,{a:.3f}+0.45),{dxy[0]:.1f}*{e},0)"
            y = f"if(lt(t,{a:.3f}+0.45),{dxy[1]:.1f}*{e},0)"
        fc.append(f"[{last}][im{k}]overlay=x='{ox}+{x}':y='{oy}+{y}':eval=frame:enable='between(t,{a:.3f},{b:.3f})'[ii{k}]")
        last = f'ii{k}'
    base += len(imgs)
    for k, (p, a, b, (ox, oy)) in enumerate(overlays):
        fc.append(f"[{last}][{base + k}:v]overlay={ox}:{oy}:enable='between(t,{a:.3f},{b:.3f})'[o{k}]")
        last = f'o{k}'
    fc.append(f'[{last}]split=2[vf][vp0]')
    fc.append('[vp0]scale=540:960[vp]')
    if has_audio:
        fc.append('[aout]asplit=2[af][ap]')
    script = os.path.join(WORK, 'filter.txt')
    open(script, 'w').write(';\n'.join(fc))
    final, preview = os.path.join(outdir, 'final.mp4'), os.path.join(outdir, 'preview.mp4')
    cmd += ['-filter_complex_script', script]
    cmd += ['-map', '[vf]'] + (['-map', '[af]', '-c:a', 'aac', '-b:a', '160k'] if has_audio else [])
    cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26', '-maxrate', '3M', '-bufsize', '6M', '-pix_fmt', 'yuv420p', '-r', str(FPS), '-movflags', '+faststart', final]
    cmd += ['-map', '[vp]'] + (['-map', '[ap]', '-c:a', 'aac', '-b:a', '96k'] if has_audio else [])
    cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '30', '-pix_fmt', 'yuv420p', '-r', str(FPS), '-movflags', '+faststart', preview]
    sh(cmd)
    sh(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vf', f'fps=1/{max(out_dur / 8, 0.5):.3f},scale=270:480,tile=8x1', '-frames:v', '1', os.path.join(outdir, 'sheet.jpg')])
    joins, t = [], 0.0
    for a, b in segs[:-1]:
        t += b - a; joins.append(round(t, 3))
    LAST_BEATS.clear()
    LAST_BEATS.update({'hook': [0.05] if (hook.get('text') or '').strip() else [], 'item-pop': [round(x[1], 3) for x in imgs],
                       'graphic': [round(x[1], 3) for x in imgs], 'zoom': [round(z['a'], 3) for z in zooms], 'transition': joins,
                       'text-in': [c['a'] for c in cap_list], 'emphasis': [], 'other': []})
    for e in job.get('beats') or []:  # hand-placed beats: {"t": source seconds, "on": "emphasis"}
        LAST_BEATS.setdefault(e.get('on', 'emphasis'), []).append(round(src_to_out(float(e['t']), segs), 3))
    json.dump({'segments': segs, 'captions': cap_list, 'out_dur': out_dur, 'zooms': zooms, 'beats': LAST_BEATS},
              open(os.path.join(outdir, 'timeline.json'), 'w'))
    return {'raw_s': round(dur, 2), 'final_s': out_dur, 'pieces': len(segs), 'captions': len(cap_list),
            'final_mb': round(os.path.getsize(final) / 1048576, 1), 'preview_mb': round(os.path.getsize(preview) / 1048576, 1)}, segs


def finish_sound(job, final, outdir, out_dur):
    """SFX matched to the reference (or listed by hand), then the whole mix to -14 LUFS. Rebuilds preview + sheet."""
    import sfx
    ev = []
    if isinstance(job.get('sfx'), list):  # [{"t": output seconds, "tag": "whoosh"} or {"file": "sfx/..."}]
        used = {}
        for e in job['sfx']:
            f = e.get('file') or sfx.pick(e.get('tag', 'whoosh'), used)
            if f:
                ev.append({'t': float(e['t']), 'file': f, 'tag': e.get('tag'), 'gain': float(e.get('gain', 0.32))})
    elif job.get('sfx') == 'auto' and job.get('ref_style'):
        st = dict(job['ref_style']); st.setdefault('ref_duration', (job.get('ref_style') or {}).get('ref_duration'))
        ev = sfx.plan(st, LAST_BEATS, out_dur)
    lufs = job.get('lufs', -14)
    if not ev and lufs is None:
        return {'sfx': 0}
    mixed = final + '.mixed.mp4'
    res = sfx.mix(final, ev, mixed, float(lufs if lufs is not None else -14))
    os.replace(mixed, final)
    res['events'] = ev
    preview = os.path.join(outdir, 'preview.mp4')
    sh(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vf', 'scale=540:960', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '30',
        '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', preview])
    return res


def check(final, words, segs, verify=True):
    """Measure the result: leftover silences, and how far captions sit from the spoken words."""
    r = subprocess.run(['ffmpeg', '-v', 'info', '-i', final, '-af', 'silencedetect=noise=-35dB:d=0.35', '-f', 'null', '-'], capture_output=True, text=True)
    sil = [float(x) for x in re.findall(r'silence_duration: ([\d.]+)', r.stderr)]
    if not verify:  # quick check only: re-transcribing the result takes minutes
        return {'silences_over_0.35s': len(sil), 'longest_silence_s': round(max(sil), 2) if sil else 0}
    heard = words_from_audio(load_wav16(final, 'check16k.wav'))
    expect = [w for w in words if not w.get('cut') and w['t'].strip()]
    norm = lambda t: re.sub(r'[^a-z0-9]', '', t.lower())
    sm = difflib.SequenceMatcher(a=[norm(w['t']) for w in expect], b=[norm(w['t']) for w in heard], autojunk=False)
    diffs = []
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            diffs.append(abs(src_to_out(expect[a + k]['s'], segs) - heard[b + k]['s']))
    diffs.sort()
    pct = lambda q: round(diffs[min(len(diffs) - 1, int(q * len(diffs)))], 3) if diffs else None
    return {'silences_over_0.35s': len(sil), 'longest_silence_s': round(max(sil), 2) if sil else 0,
            'words_matched': f'{len(diffs)}/{len(expect)}', 'caption_offset_median_s': pct(0.5), 'caption_offset_p90_s': pct(0.9), 'caption_offset_max_s': diffs[-1] if diffs else None}


def drive_upload(path, name, folder):
    """Send a finished file to Drive via the owner's Apps Script web app (secret DRIVE_UPLOAD_URL)."""
    import base64, requests
    url = os.environ.get('DRIVE_UPLOAD_URL')
    if not url:
        raise RuntimeError('DRIVE_UPLOAD_URL secret is not set')
    data = base64.b64encode(open(path, 'rb').read())
    r = requests.post(url, params={'name': name, 'folder': folder}, data=data, headers={'Content-Type': 'text/plain'}, timeout=600)
    txt = r.text.strip()
    if r.status_code != 200 or not re.fullmatch(r'[\w-]{20,}', txt):
        raise RuntimeError(f'Drive upload failed ({r.status_code}): {txt[:300]}')
    return txt


def drive_move(fid, parent):
    """Move a Drive file/folder under `parent` (uses the Apps Script's Drive token)."""
    import requests
    r = requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': 'Unsorted'}, data=b'', timeout=120)
    tok = json.loads(r.text)['token']; h = {'Authorization': 'Bearer ' + tok}
    cur = requests.get(f'https://www.googleapis.com/drive/v3/files/{fid}', params={'fields': 'parents'}, headers=h, timeout=60).json().get('parents', [])
    if parent in cur:
        return 'already there'
    r = requests.patch(f'https://www.googleapis.com/drive/v3/files/{fid}', params={'addParents': parent, 'removeParents': ','.join(cur), 'fields': 'id,parents'}, headers=h, timeout=60)
    r.raise_for_status()
    return 'moved'


def drive_parent_of(fid):
    import requests
    r = requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': 'Unsorted'}, data=b'', timeout=120)
    tok = json.loads(r.text)['token']
    return requests.get(f'https://www.googleapis.com/drive/v3/files/{fid}', params={'fields': 'parents'}, headers={'Authorization': 'Bearer ' + tok}, timeout=60).json()['parents'][0]


def main(job_path):
    job_id = os.path.splitext(os.path.basename(job_path))[0]
    job = json.load(open(job_path))
    outdir = os.path.join(OUT, job_id); os.makedirs(outdir, exist_ok=True)
    status = {'job': job_id, 'step': job.get('step'), 'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        if job.get('step') == 'move':
            status['moves'] = []
            for m in job.get('moves', []):
                fid = drive_parent_of(m['parent_of']) if m.get('parent_of') else m['id']
                status['moves'].append({'id': fid, 'result': drive_move(fid, m['to'])})
            if job.get('trash'):
                import requests
                tok = json.loads(requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': 'Unsorted'}, data=b'', timeout=120).text)['token']
                status['trashed'] = [requests.patch(f'https://www.googleapis.com/drive/v3/files/{t}', json={'trashed': True},
                                                    headers={'Authorization': 'Bearer ' + tok}, timeout=60).status_code for t in job['trash']]
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'upload':
            status['drive'] = [{'name': u['name'], 'id': drive_upload(os.path.join(ROOT, u['file']), u['name'], u.get('folder', 'Unsorted'))} for u in job['uploads']]
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'move':  # move Drive files/folders into another folder (uses the Apps Script token)
            import requests
            from course import drive_token
            tok, _ = drive_token('Unsorted'); h = {'Authorization': 'Bearer ' + tok}; done = []
            for fid in job['ids']:
                cur = requests.get(f'https://www.googleapis.com/drive/v3/files/{fid}?fields=parents&supportsAllDrives=true', headers=h, timeout=60).json()
                r = requests.patch(f"https://www.googleapis.com/drive/v3/files/{fid}?addParents={job['to']}&removeParents={','.join(cur.get('parents', []))}&supportsAllDrives=true", headers=h, timeout=60)
                done.append({'id': fid, 'status': r.status_code})
            status['moved'] = done; status['ok'] = all(d['status'] == 200 for d in done)
            raise StopIteration
        if job.get('step') in ('ref', 'transcribe') and (job.get('ref_url') or job.get('ref_drive_id')):
            import refstyle
            try:
                status['ref'] = refstyle.analyse(job, outdir)['suggest']
            except Exception as e:
                status['ref_error'] = str(e)[:500]
            if job['step'] == 'ref':
                status['ok'] = 'ref_error' not in status
                raise StopIteration
        src = get_video(job['drive_id'])
        info = probe(src)
        v = next(s for s in info['streams'] if s['codec_type'] == 'video')
        status['source'] = {'duration': round(float(info['format']['duration']), 2), 'codec': v.get('codec_name'), 'mb': round(os.path.getsize(src) / 1048576, 1)}
        if job.get('step') == 'transcribe':
            words = words_from_audio(load_wav16(src, 'src16k.wav'))
            json.dump(words, open(os.path.join(outdir, 'words.json'), 'w'))
            status['words'] = len(words)
            # small uncut copy for the timeline editor, sized to stay under ~18 MB
            dur = float(info['format']['duration'])
            vk = max(180, min(900, int(18 * 8 * 1024 / dur) - 64))
            sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vf', 'scale=540:960:force_original_aspect_ratio=increase,crop=540:960,fps=30',
                '-c:v', 'libx264', '-preset', 'veryfast', '-b:v', f'{vk}k', '-maxrate', f'{vk * 2}k', '-bufsize', f'{vk * 2}k', '-g', '30',
                '-c:a', 'aac', '-b:a', '64k', '-ac', '1', '-movflags', '+faststart', os.path.join(outdir, 'proxy.mp4')])
            status['proxy_mb'] = round(os.path.getsize(os.path.join(outdir, 'proxy.mp4')) / 1048576, 1)
            # contact sheet of evenly spaced frames, to study a reference's style cheaply
            n = int(job.get('frames', 0))
            if n:
                rows = -(-n // 8)
                sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vf', f'fps={n}/{dur:.3f},scale=220:-2,tile=8x{rows}',
                    '-frames:v', '1', '-q:v', '4', os.path.join(outdir, 'frames.jpg')])
        elif job.get('step') == 'ref':
            pass
        elif job.get('step') == 'render':
            if (job.get('ref_url') or job.get('ref_drive_id')) and not job.get('ref_style'):
                import refstyle
                job['ref_style'] = refstyle.analyse(job, outdir)['suggest']
            status['result'], segs = render(job, src, outdir)
            final = os.path.join(outdir, 'final.mp4')
            status['sound'] = finish_sound(job, final, outdir, status['result']['final_s'])
            if job.get('listen', True) and os.environ.get('GEMINI_API_KEY'):
                try:
                    import listen
                    status['listen'] = listen.check(final, WORK)
                except Exception as e:
                    status['listen'] = {'ok': None, 'error': str(e)[:300]}
            status['check'] = check(os.path.join(outdir, 'final.mp4'), job['words'], segs, bool(job.get('verify')))
            status['edges'] = dict(LAST_EDGE_REPORT)
            status['recovered'] = list(RECOVERED)
            status['segs'] = [[round(a, 3), round(b, 3)] for a, b in segs]
            held = status.get('listen', {}).get('ok') is False and not job.get('deliver_anyway')
            if held:
                status['delivery'] = 'held: the listening check flagged problems (see listen.issues). Fix them, or set deliver_anyway.'
            if job.get('drive_folder') and not held:
                status['drive'] = drive_upload(os.path.join(outdir, 'final.mp4'), job.get('drive_name', job_id + '.mp4'), job['drive_folder'])
                if job.get('drive_parent'):  # put the video's folder where the owner keeps it
                    status['drive_move'] = drive_move(drive_parent_of(status['drive']), job['drive_parent'])
        else:
            raise ValueError('Unknown step: ' + str(job.get('step')))
        status['ok'] = True
    except StopIteration:
        pass
    except Exception as e:
        status['ok'] = False
        status['error'] = f'{type(e).__name__}: {e}'
        status['trace'] = traceback.format_exc()[-3000:]
    status['finished'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    json.dump(status, open(os.path.join(outdir, 'status.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in status.items() if k != 'trace'}, indent=1), flush=True)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        main(p)
