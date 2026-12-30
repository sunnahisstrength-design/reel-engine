#!/usr/bin/env python3
"""Long-form course cutter (horizontal, no captions).

course/<name>.json:
  {"name": "...", "stage": "transcribe" | "render", "folder": "Drive subfolder",
   "parts": [{"drive_id": "..."}, ...], "gap": 0.45, "pad_in": 0.1, "pad_out": 0.2}

stage transcribe (one runner per part): words + Gemini picks the final take of every line
  -> out/<name>/p<k>.words.json, p<k>.cuts.json (word indexes to cut), p<k>.review.txt
stage render (one runner per part): cut with course/<name>/p<k>.cuts.json, upload part to Drive;
  finish: join the parts in order -> one MP4 in Drive, part files trashed.

usage: course.py part <cfg> <k>   |   course.py finish <cfg>
"""
import json, os, re, sys, time, traceback
import render as R

FILLERS = {'um', 'uh', 'erm', 'uhm', 'umm', 'uhh', 'hmm', 'ah', 'er', 'mm'}


# ---------- Drive (token from the owner's Apps Script) ----------
def drive_token(folder):
    import requests
    if folder.endswith('/Spares'):   # a folder inside a finished-videos folder: look it up, never create it
        tok, fid = drive_token(folder[:-7])
        r = requests.get('https://www.googleapis.com/drive/v3/files', headers={'Authorization': 'Bearer ' + tok}, timeout=60, params={
            'q': f"name='Spares' and '{fid}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false", 'fields': 'files(id)'})
        r.raise_for_status(); f = r.json()['files']
        if len(f) != 1:
            raise RuntimeError(f'{len(f)} Spares folders in {folder[:-7]}')
        return tok, f[0]['id']
    r = requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': folder}, data=b'', timeout=120)
    d = json.loads(r.text)
    return d['token'], d['folder']


def drive_put(path, name, folder):
    import requests
    tok, fid = drive_token(folder)
    h = {'Authorization': 'Bearer ' + tok}
    r = requests.post('https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true',
                      headers={**h, 'Content-Type': 'application/json; charset=UTF-8'}, json={'name': name, 'parents': [fid]}, timeout=120)
    r.raise_for_status()
    loc, size, chunk = r.headers['Location'], os.path.getsize(path), 64 * 1024 * 1024
    with open(path, 'rb') as f:
        pos = 0
        while pos < size:
            data = f.read(chunk)
            end = pos + len(data) - 1
            for attempt in range(5):
                try:
                    r = requests.put(loc, headers={'Content-Range': f'bytes {pos}-{end}/{size}'}, data=data, timeout=600)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(5)
            if r.status_code not in (200, 201, 308):
                raise RuntimeError(f'Drive upload failed {r.status_code}: {r.text[:300]}')
            pos = end + 1
    return r.json()['id']


def drive_get(file_id, path):
    import requests
    tok, _ = drive_token('Unsorted')
    with requests.get(f'https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&supportsAllDrives=true',
                      headers={'Authorization': 'Bearer ' + tok}, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(path, 'wb') as f:
            for b in r.iter_content(8 * 1024 * 1024):
                f.write(b)
    return path


def drive_delete(file_id):
    """Permanent delete (doesn't sit in the trash using storage)."""
    import requests
    tok, _ = drive_token('Unsorted')
    requests.delete(f'https://www.googleapis.com/drive/v3/files/{file_id}', headers={'Authorization': 'Bearer ' + tok}, timeout=60)


def drive_trash(file_id):
    import requests
    tok, _ = drive_token('Unsorted')
    requests.patch(f'https://www.googleapis.com/drive/v3/files/{file_id}', headers={'Authorization': 'Bearer ' + tok}, json={'trashed': True}, timeout=60)


def source(drive_id):
    try:
        return R.get_video(drive_id)
    except Exception:
        return drive_get(drive_id, os.path.join(R.WORK, f'src-{drive_id}'))


# ---------- Gemini: pick the final take of every line ----------
def phrases(words):
    out, cur = [], []
    for i, w in enumerate(words):
        if cur and (w['s'] - words[i - 1]['e'] > 0.35 or len(cur) >= 25):
            out.append(cur); cur = []
        cur.append(i)
        if re.search(r'[.?!]$', w['t']) and len(cur) >= 4:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def gemini_models():
    import requests
    key = os.environ['GEMINI_API_KEY']
    r = requests.get('https://generativelanguage.googleapis.com/v1beta/models', params={'key': key, 'pageSize': 200}, timeout=60)
    found = []
    for m in r.json().get('models', []):
        n = m['name'].split('/')[-1]
        mm = re.fullmatch(r'gemini-(\d+(?:\.\d+)?)-(pro|flash)', n)
        if mm and 'generateContent' in m.get('supportedGenerationMethods', []):
            found.append((float(mm.group(1)), mm.group(2) == 'pro', n))
    found.sort(reverse=True)
    names = [n for _, _, n in found]
    return names or ['gemini-2.5-pro', 'gemini-2.5-flash']


PROMPT = """You are editing the raw recording of one lesson of a course. The speaker films in one long take and often:
- says a line, stops, and says it again (sometimes 3-4 times) until he is happy;
- starts a sentence, trails off, and restarts it;
- makes a mistake and corrects himself;
- says filler, talks to himself or to someone off camera ("cut that", "let me redo that", "one more time").

Below is the transcript split into numbered phrases, with the time in seconds.
Return the ids of the phrases to DROP so that the phrases left, read in order, are one clean, natural lesson where every point is said exactly once.
Rules:
- For a line said more than once, keep only the LAST complete, correct take and drop the earlier ones, unless an earlier take is clearly better and complete (say so in "why").
- Drop false starts, abandoned or broken-off sentences, self-corrections that are replaced, notes to the editor, off-camera chatter, and phrases that are only filler.
- Never drop real content that is said only once. When unsure, keep it.
- Do not rewrite anything; only choose.
Return JSON only: {"drop": [{"id": 12, "why": "retake of 15"}, ...]}

Transcript:
"""


def decide(words):
    import requests
    ph = phrases(words)
    lines = [f'{k}: [{words[p[0]]["s"]:.0f}] ' + ' '.join(words[i]['t'] for i in p) for k, p in enumerate(ph)]
    key, last = os.environ['GEMINI_API_KEY'], None
    for model in gemini_models()[:4]:
        for attempt in range(3):
            try:
                r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': key}, timeout=600,
                                  json={'contents': [{'parts': [{'text': PROMPT + '\n'.join(lines)}]}],
                                        'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.1}})
                if r.status_code == 429:
                    time.sleep(30); last = r.text[:200]; continue
                r.raise_for_status()
                txt = r.json()['candidates'][0]['content']['parts'][0]['text']
                drop = json.loads(txt)['drop']
                return model, ph, lines, {int(d['id']): d.get('why', '') for d in drop if 0 <= int(d['id']) < len(ph)}
            except Exception as e:
                last = f'{model}: {e}'
                time.sleep(5)
    raise RuntimeError('Gemini failed: ' + str(last))


# ---------- render one part ----------
def cut_part(src, words, cut, gap, pad_in, pad_out, out):
    info = R.probe(src)
    dur = float(info['format']['duration'])
    v = next(s for s in info['streams'] if s['codec_type'] == 'video')
    ws = [dict(w, cut=(i in cut)) for i, w in enumerate(words)]
    segs = R.keep_segments(ws, dur, gap, pad_in, pad_out)
    fr = 30
    segs = [(round(a * fr) / fr, round(b * fr) / fr) for a, b in segs]
    segs = [(a, b) for a, b in segs if b > a]
    expr = '+'.join(f'between(t,{a - 1 / fr / 2:.4f},{b - 1 / fr / 2:.4f})' for a, b in segs)
    aexpr = '+'.join(f'between(t,{a:.4f},{b - 0.001:.4f})' for a, b in segs)
    w, h = int(v['width']), int(v['height'])
    rot = abs(int(float((v.get('tags') or {}).get('rotate', 0) or 0)))
    for sd in v.get('side_data_list', []) or []:
        if 'rotation' in sd:
            rot = abs(int(sd['rotation']))
    if rot in (90, 270):
        w, h = h, w
    scale = 'scale=1920:-2' if w > 1920 else 'scale=trunc(iw/2)*2:trunc(ih/2)*2'
    # audio: decode once, cut by exact sample positions (timestamps in these files can't be trusted)
    import wave
    wav, cwav, sr = os.path.join(R.WORK, 'full.wav'), os.path.join(R.WORK, 'cut.wav'), 48000
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vn', '-af', 'aresample=48000:async=1:first_pts=0', '-ac', '2', '-ar', str(sr), wav])
    with wave.open(wav, 'rb') as wi, wave.open(cwav, 'wb') as wo:
        wo.setparams(wi.getparams()); n = wi.getnframes()
        for x, y in segs:
            i, j = min(n, round(x * sr)), min(n, round(y * sr))
            wi.setpos(i); data = wi.readframes(j - i)
            need = (round(y * sr) - round(x * sr)) * wi.getsampwidth() * wi.getnchannels()
            wo.writeframes(data + b'\0' * max(0, need - len(data)))
    os.remove(wav)
    fs = os.path.join(R.WORK, 'filter.txt')
    open(fs, 'w').write(f"[0:v]fps={fr},{scale},select='{expr}',setpts=N/{fr}/TB[v]")
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-i', cwav, '-filter_complex_script', fs, '-map', '[v]', '-map', '1:a',
          '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', '-r', str(fr),
          '-c:a', 'aac', '-b:a', '160k', '-ar', '48000', '-movflags', '+faststart', out])
    os.remove(cwav)
    o = R.probe(out)
    return {'raw_s': round(dur, 1), 'kept_s': round(sum(b - a for a, b in segs), 1), 'pieces': len(segs), 'out_s': round(float(o['format']['duration']), 1),
            'out_streams': [(x['codec_type'], x.get('duration'), x.get('nb_frames')) for x in o['streams']],
            'src': {'start': info['format'].get('start_time'), 'streams': [(x['codec_type'], x.get('codec_name'), x.get('start_time'), x.get('duration'), x.get('r_frame_rate'), x.get('avg_frame_rate')) for x in info['streams']]},
            'first_segs': segs[:3]}


REVIEW = """Below is the transcript of a finished, already-edited course video, split into numbered phrases with their time in the final video.
The raw recording had many retakes; most were removed, but some mistakes may be left. Find what a viewer would notice:
- the same sentence or point said twice close together (a leftover retake): keep the better/later one;
- a sentence that breaks off or restarts;
- a slip of the tongue that he then corrects;
- notes to the editor, off-camera talk, or filler-only phrases.
Do not flag normal repetition used for emphasis, or summaries. Only flag real problems.
Return JSON only: {"issues": [{"ids": [12, 13], "time": "12:34", "issue": "said twice", "drop": [12]}]}
"drop" lists the phrase ids to cut to fix it (empty if it can't be fixed by cutting).

Transcript:
"""


def kept_lines(cfg):
    name, off, out, ids = cfg['name'], 0.0, [], []
    for k in range(1, len(cfg['parts']) + 1):
        words = json.load(open(f'course/{name}/p{k}.words.json'))
        cut = set(json.load(open(f'course/{name}/p{k}.cuts.json')))
        ws = [dict(w, cut=(i in cut)) for i, w in enumerate(words)]
        segs = R.keep_segments(ws, words[-1]['e'] + 5, cfg.get('gap', 0.45), cfg.get('pad_in', 0.1), cfg.get('pad_out', 0.2))
        segs = [(round(a * 30) / 30, round(b * 30) / 30) for a, b in segs]
        segs = [(a, b) for a, b in segs if b > a]
        def to_out(t):
            o = 0.0
            for a, b in segs:
                if t < b:
                    return o + max(0.0, t - a)
                o += b - a
            return o
        kept = [i for i in range(len(words)) if i not in cut]
        kw = [words[i] for i in kept]
        for ph in phrases(kw):
            t = off + to_out(kw[ph[0]]['s'])
            out.append(f'{len(out)}: [{int(t // 60)}:{int(t % 60):02d}] ' + ' '.join(kw[i]['t'] for i in ph))
            ids.append([k, [kept[i] for i in ph]])
        off += sum(b - a for a, b in segs)
    return out, ids


def review(cfg_path):
    import requests
    cfg = json.load(open(cfg_path)); name = cfg['name']
    outdir = os.path.join(R.OUT, name); os.makedirs(outdir, exist_ok=True)
    lines, ids = kept_lines(cfg)
    key, res, model = os.environ['GEMINI_API_KEY'], [], None
    models = gemini_models()[:4]
    for c0 in range(0, len(lines), 300):
        chunk = lines[c0:c0 + 300]
        for model in models:
            try:
                r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': key}, timeout=900,
                                  json={'contents': [{'parts': [{'text': REVIEW + '\n'.join(chunk)}]}],
                                        'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.1}})
                if r.status_code == 429:
                    time.sleep(40); continue
                r.raise_for_status()
                res += json.loads(r.json()['candidates'][0]['content']['parts'][0]['text'])['issues']
                break
            except Exception as e:
                print('review failed', model, e, flush=True)
    json.dump({'model': model, 'issues': res, 'map': ids}, open(os.path.join(outdir, 'review2.json'), 'w'))
    with open(os.path.join(outdir, 'review2.txt'), 'w') as f:
        f.write(f'model {model}; {len(res or [])} issues\n')
        for it in res or []:
            f.write(f"\n[{it.get('time')}] {it.get('issue')}  drop={it.get('drop')}\n")
            for i in it.get('ids', []):
                if 0 <= i < len(lines):
                    f.write(('  CUT ' if i in (it.get('drop') or []) else '      ') + lines[i] + '\n')
    json.dump({'stage': 'review', 'ok': res is not None, 'issues': len(res or [])}, open(os.path.join(outdir, 'status.json'), 'w'))


def part(cfg_path, k):
    cfg = json.load(open(cfg_path)); name = cfg['name']
    job = str(k); bits = job.split(':'); k = int(bits[0])
    chunk = (int(bits[1]), int(bits[2])) if len(bits) == 3 else None
    tag = f'p{k}' + (f'c{chunk[0]}' if chunk else '')
    p = cfg['parts'][k - 1]
    outdir = os.path.join(R.OUT, name); os.makedirs(outdir, exist_ok=True)
    st = {'part': k, 'job': job, 'stage': cfg['stage'], 'started': time.strftime('%H:%M:%S')}
    try:
        src = source(p['drive_id'])
        if cfg['stage'] == 'transcribe':
            if cfg.get('whisper'):
                os.environ['WHISPER'] = cfg['whisper']
            audio16 = R.load_wav16(src, 'a.wav')
            if cfg.get('save_audio'):  # small mono copy for checking cuts by ear / energy
                R.sh(['ffmpeg', '-y', '-v', 'error', '-i', os.path.join(R.WORK, 'a.wav'), '-c:a', 'libopus', '-b:a', '24k', os.path.join(outdir, f'p{k}.audio.ogg')])
            words = R.words_from_audio(audio16)
            json.dump(words, open(os.path.join(outdir, f'p{k}.words.json'), 'w'))
            model, ph, lines, drop = decide(words)
            cut = sorted({i for kk in drop for i in ph[kk]} | {i for i, w in enumerate(words) if w['t'].lower().strip('.,?!') in FILLERS})
            json.dump(cut, open(os.path.join(outdir, f'p{k}.cuts.json'), 'w'))
            with open(os.path.join(outdir, f'p{k}.review.txt'), 'w') as f:
                f.write(f'model {model}; {len(drop)} of {len(ph)} phrases dropped\n')
                for kk, l in enumerate(lines):
                    f.write(('DROP ' if kk in drop else '     ') + l + (f'   <{drop[kk]}>' if kk in drop else '') + '\n')
            st.update(words=len(words), phrases=len(ph), dropped=len(drop), model=model)
        else:
            import cutter
            words = json.load(open(f'course/{name}/p{k}.words.json'))
            cut = set(json.load(open(f'course/{name}/p{k}.cuts.json')))
            out = os.path.join(R.WORK, f'p{k}.mp4')
            opts = {'lead_in': cfg.get('lead_in', 0.0) if k == 1 else 0.0,
                    'cards': [c for c in cfg.get('cards', []) if c['part'] == k],
                    'marks': [m for m in cfg.get('marks', []) if m['part'] == k],
                    'missed_speech': cfg.get('missed_speech', True), 'keep_upto': cfg.get('keep_upto', 0.0)}
            if os.path.exists(f'course/{name}/p{k}.segs.json'):
                opts['segs'] = json.load(open(f'course/{name}/p{k}.segs.json'))
            if cfg['stage'] == 'sample':
                opts['sample'] = cfg['sample']
            if chunk:
                opts['chunk'] = chunk
            st['result'] = cutter.cut_part2(src, words, cut, opts, out)
            if cfg['stage'] == 'sample':
                c = cfg['sample']['card']
                st['drive'] = drive_put(out, f'Transition sample (module {c}).mp4', cfg.get('folder', name))
                R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-vf', 'scale=-2:540', '-c:v', 'libx264', '-preset', 'veryfast', '-b:v', '900k',
                      '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', os.path.join(outdir, 'sample-preview.mp4')])
            else:
                st['drive'] = drive_put(out, f'{name} - {tag}.mp4', cfg.get('folder', name) + ' (parts)')
        st['ok'] = True
    except Exception as e:
        st['ok'] = False; st['error'] = f'{type(e).__name__}: {e}'; st['trace'] = traceback.format_exc()[-2500:]
    st['finished'] = time.strftime('%H:%M:%S')
    json.dump(st, open(os.path.join(outdir, f'{tag}.status.json'), 'w'), indent=1)
    print(json.dumps({x: y for x, y in st.items() if x != 'trace'}), flush=True)


def finish(cfg_path, partdir):
    cfg = json.load(open(cfg_path)); name = cfg['name']
    outdir = os.path.join(R.OUT, name); os.makedirs(outdir, exist_ok=True)
    tags = []
    for j in (cfg.get('only') or list(range(1, len(cfg['parts']) + 1))):
        b = str(j).split(':'); tags.append(f'p{b[0]}' + (f'c{b[1]}' if len(b) == 3 else ''))
    sts = [json.load(open(os.path.join(partdir, f'{t}.status.json'))) if os.path.exists(os.path.join(partdir, f'{t}.status.json')) else {'job': t, 'ok': False, 'error': 'no status'}
           for t in tags]
    st = {'stage': cfg['stage'], 'parts': sts}
    try:
        if cfg['stage'] == 'render':
            if not all(s.get('ok') for s in sts):
                raise RuntimeError('Some parts failed; not joining.')
            os.makedirs(R.WORK, exist_ok=True)
            lst = os.path.join(R.WORK, 'list.txt')
            with open(lst, 'w') as f:
                for s in sts:
                    f.write(f"file '{drive_get(s['drive'], os.path.join(R.WORK, 'j_' + str(s['job']).replace(':', '_') + '.mp4'))}'\n")
            final = os.path.join(R.WORK, 'final.mp4')
            R.sh(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', final])
            st['final_s'] = round(float(R.probe(final)['format']['duration']), 1)
            st['final_mb'] = round(os.path.getsize(final) / 1048576)
            off, chap = 0.0, []
            for s_ in sts:
                for m in s_['result'].get('marks', []):
                    chap.append((off + m['t'], m['label']))
                off += s_['result']['out_s']
            def fmt(x):
                x = int(x); return f'{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}' if x >= 3600 else f'{x // 60}:{x % 60:02d}'
            st['chapters'] = '\n'.join(f'{fmt(t)} {l}' for t, l in sorted(chap))
            open(os.path.join(outdir, 'chapters.txt'), 'w').write(st['chapters'] + '\n')
            for s_ in sts:  # free the space first: the pieces are already joined locally
                drive_delete(s_['drive'])
            for f_ in os.listdir(R.WORK):
                if f_.startswith('j_'):
                    os.remove(os.path.join(R.WORK, f_))
            st['drive'] = drive_put(final, cfg.get('file', name + '.mp4'), cfg.get('folder', name))
        st['ok'] = True
    except Exception as e:
        st['ok'] = False; st['error'] = f'{type(e).__name__}: {e}'; st['trace'] = traceback.format_exc()[-2500:]
    json.dump(st, open(os.path.join(outdir, 'status.json'), 'w'), indent=1)
    print(json.dumps({x: y for x, y in st.items() if x != 'trace'})[:3000], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'review':
        review(sys.argv[2])
    elif sys.argv[1] == 'part':
        part(sys.argv[2], sys.argv[3])
    else:
        finish(sys.argv[2], sys.argv[3])
