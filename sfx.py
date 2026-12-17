#!/usr/bin/env python3
"""Sound-effect library: fetch free-licence SFX (Openverse), tag them with CLAP, place them on the beats of a new
edit to match a reference, mix subtly, normalise to -14 LUFS.

Library: sfx/<tag>/<name>.wav (mono 48 kHz, trimmed, -16 LUFS), index sfx/index.json:
  {"files": {"sfx/whoosh/ov-xxx.wav": {"tags": {"whoosh": 0.61, ...}, "top": "whoosh", "dur": 0.8,
             "license": "cc0", "creator": "...", "source": "https://...", "title": "..."}}}

  python sfx.py fetch whoosh,click 6     # needs OPENVERSE_CLIENT_ID / OPENVERSE_CLIENT_SECRET
  python sfx.py tag                      # (re)tag every file with CLAP
"""
import json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(ROOT, 'sfx')
INDEX = os.path.join(LIB, 'index.json')
WORK = os.environ.get('WORK', '/tmp/reel')
LABELS = ['whoosh', 'swoosh', 'click', 'pop', 'typing', 'thud', 'riser', 'ding', 'camera shutter', 'swipe', 'impact',
          'bell', 'notification', 'glitch', 'boom', 'tick']
CLAP_ID = 'laion/clap-htsat-unfused'
OK_LICENSES = ('cc0', 'pdm', 'by')  # usable commercially, attribution kept in the index
# what a reference "kind" maps to in the library
KIND_TO_TAG = {'whoosh': 'whoosh', 'swoosh': 'swoosh', 'click': 'click', 'pop': 'pop', 'typing': 'typing', 'thud': 'thud',
               'riser': 'riser', 'ding': 'ding', 'camera': 'camera shutter', 'other': 'pop'}
LEVEL = {'subtle': 0.32, 'medium': 0.5, 'loud': 0.7}


def sh(cmd):
    subprocess.run(cmd, check=True)


def load_index():
    if os.path.exists(INDEX):
        return json.load(open(INDEX))
    return {'files': {}}


def save_index(idx):
    os.makedirs(LIB, exist_ok=True)
    json.dump(idx, open(INDEX, 'w'), indent=1, sort_keys=True)


# ---------- Openverse ----------
def openverse_token():
    import requests
    cid, sec = os.environ.get('OPENVERSE_CLIENT_ID'), os.environ.get('OPENVERSE_CLIENT_SECRET')
    if not cid or not sec:
        return None  # anonymous works too, at a lower rate limit
    r = requests.post('https://api.openverse.org/v1/auth_tokens/token/',
                      data={'grant_type': 'client_credentials', 'client_id': cid, 'client_secret': sec}, timeout=60)
    r.raise_for_status()
    return r.json()['access_token']


def clean_audio(src, dst, max_s=3.0):
    """Mono 48 kHz WAV, leading silence trimmed, at most max_s long with a short fade, loudness -16 LUFS."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    af = (f'silenceremove=start_periods=1:start_threshold=-45dB,atrim=0:{max_s},'
          f'afade=t=out:st={max_s - 0.08}:d=0.08,loudnorm=I=-16:TP=-1.5:LRA=11')
    sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-ac', '1', '-ar', '48000', '-af', af, dst])
    d = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', dst],
                             capture_output=True, text=True).stdout.strip() or 0)
    return d


def fetch(tags, per_tag=6):
    import requests
    idx = load_index()
    have = {v.get('source') for v in idx['files'].values()}
    tok = openverse_token()
    h = {'Authorization': f'Bearer {tok}'} if tok else {}
    added = []
    for tag in tags:
        got, page = 0, 1
        while got < per_tag and page <= 4:
            r = requests.get('https://api.openverse.org/v1/audio/', headers=h, timeout=60,
                             params={'q': f'{tag} sound effect', 'license': ','.join(OK_LICENSES), 'page_size': 20, 'page': page,
                                     'length': 'shortest', 'mature': 'false'})
            if r.status_code == 429:
                time.sleep(30); continue
            r.raise_for_status()
            res = r.json().get('results') or []
            if not res:
                break
            for it in res:
                if got >= per_tag:
                    break
                src = it.get('foreign_landing_url') or it.get('url')
                dur_ms = it.get('duration') or 0
                if src in have or not it.get('url') or (dur_ms and dur_ms > 8000) or it.get('license') not in OK_LICENSES:
                    continue
                name = re.sub(r'[^a-z0-9]+', '-', tag.lower()).strip('-')
                rel = f'sfx/{name}/ov-{it["id"][:8]}.wav'
                raw = os.path.join(WORK, 'sfxraw', it['id'])
                os.makedirs(os.path.dirname(raw), exist_ok=True)
                try:
                    with requests.get(it['url'], stream=True, timeout=120) as d:
                        d.raise_for_status()
                        with open(raw, 'wb') as fh:
                            for ch in d.iter_content(1 << 16):
                                fh.write(ch)
                    dur = clean_audio(raw, os.path.join(ROOT, rel))
                except Exception as e:
                    print('skip', it.get('id'), e, flush=True); continue
                if dur < 0.08:
                    os.remove(os.path.join(ROOT, rel)); continue
                idx['files'][rel] = {'query': tag, 'dur': round(dur, 2), 'license': it.get('license'),
                                     'license_url': it.get('license_url'), 'creator': it.get('creator'),
                                     'title': it.get('title'), 'source': src, 'provider': it.get('provider')}
                have.add(src); got += 1; added.append(rel)
                print('added', rel, it.get('license'), it.get('title'), flush=True)
            page += 1
    save_index(idx)
    return added


# ---------- CLAP tagging ----------
def tag_all(only_new=False):
    import numpy as np, torch
    from transformers import ClapModel, ClapProcessor
    idx = load_index()
    todo = [f for f, v in idx['files'].items() if not (only_new and v.get('tags')) and os.path.exists(os.path.join(ROOT, f))]
    if not todo:
        return 0
    model, proc = ClapModel.from_pretrained(CLAP_ID).eval(), ClapProcessor.from_pretrained(CLAP_ID)
    with torch.no_grad():
        ti = proc(text=[f'the sound of a {l}' for l in LABELS], return_tensors='pt', padding=True)
        te = model.get_text_features(**ti); te = te / te.norm(dim=-1, keepdim=True)
        for f in todo:
            wav = load_mono(os.path.join(ROOT, f), 48000)
            ai = proc.feature_extractor([wav], sampling_rate=48000, return_tensors='pt')
            ae = model.get_audio_features(**ai); ae = ae / ae.norm(dim=-1, keepdim=True)
            p = (100 * ae @ te.T).softmax(-1)[0].numpy()
            order = np.argsort(-p)
            idx['files'][f]['tags'] = {LABELS[k]: round(float(p[k]), 3) for k in order[:4]}
            idx['files'][f]['top'] = LABELS[order[0]]
            print(f, idx['files'][f]['top'], round(float(p[order[0]]), 2), flush=True)
    save_index(idx)
    return len(todo)


def load_mono(path, sr):
    import numpy as np
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def pick(tag, used=None):
    """Library file whose CLAP tags fit `tag` best; rotates through the best few so repeats vary."""
    idx = load_index()['files']
    used = used if used is not None else {}
    scored = []
    for f, v in idx.items():
        sc = (v.get('tags') or {}).get(tag, 0) + (0.3 if v.get('query') == tag else 0) + (0.2 if v.get('top') == tag else 0)
        if sc > 0 and os.path.exists(os.path.join(ROOT, f)):
            scored.append((sc, f))
    if not scored:
        return None
    scored.sort(reverse=True)
    best = [f for _, f in scored[:3]]
    k = used.get(tag, 0); used[tag] = k + 1
    return best[k % len(best)]


# ---------- placement ----------
def plan(style, beats, out_dur):
    """style: refstyle suggest (sfx_map, sfx_count, ref duration), beats: {kind: [t...]} in output seconds.
    Returns [{t, tag, file, gain}] with at least 0.9 s between sounds and roughly the reference's density."""
    smap = style.get('sfx_map') or {}
    if not smap:
        return []
    ref_dur = float(style.get('ref_duration') or out_dur) or out_dur
    budget = max(1, round((style.get('sfx_count') or len(smap)) * out_dur / ref_dur))
    prio = ['hook', 'emphasis', 'item-pop', 'graphic', 'text-in', 'zoom', 'transition', 'other']  # hand-placed beats win
    cands = []
    for rank, kind in enumerate(prio):
        if kind not in smap:
            continue
        for t in beats.get(kind, []):
            cands.append((rank, t, kind))
    cands.sort()
    out, used = [], {}
    for rank, t, kind in cands:
        if len(out) >= budget:
            break
        if t < 0 or t > out_dur - 0.2 or any(abs(t - o['t']) < 0.9 for o in out):
            continue
        tag = KIND_TO_TAG.get(smap[kind], smap[kind])
        f = pick(tag, used)
        if f:
            out.append({'t': round(t, 3), 'tag': tag, 'on': kind, 'file': f, 'gain': LEVEL.get(style.get('sfx_level', 'subtle'), 0.32)})
    return sorted(out, key=lambda o: o['t'])


# ---------- mixing ----------
def mix(final, events, out, lufs=-14.0):
    """Lay the SFX under the voice, then two-pass loudnorm to `lufs`. Video stream is copied."""
    tmp = out + '.mix.wav'
    cmd = ['ffmpeg', '-y', '-v', 'error', '-i', final]
    fc = []
    for k, e in enumerate(events):
        cmd += ['-i', os.path.join(ROOT, e['file'])]
        ms = int(round(e['t'] * 1000))
        fc.append(f"[{k + 1}:a]aresample=48000,volume={float(e.get('gain', 0.32)):.3f},adelay={ms}|{ms}[s{k}]")
    ins = '[0:a]' + ''.join(f'[s{k}]' for k in range(len(events)))
    fc.append(f"{ins}amix=inputs={len(events) + 1}:duration=first:normalize=0:dropout_transition=0[m]")
    sh(cmd + ['-filter_complex', ';'.join(fc), '-map', '[m]', '-ac', '2', '-ar', '48000', tmp] if events else
       ['ffmpeg', '-y', '-v', 'error', '-i', final, '-vn', '-ac', '2', '-ar', '48000', tmp])
    r = subprocess.run(['ffmpeg', '-v', 'info', '-i', tmp, '-af', f'loudnorm=I={lufs}:TP=-1:LRA=11:print_format=json', '-f', 'null', '-'],
                       capture_output=True, text=True)
    m = json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])
    ln = (f"loudnorm=I={lufs}:TP=-1:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
          f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    sh(['ffmpeg', '-y', '-v', 'error', '-i', final, '-i', tmp, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-af', ln + ',aresample=48000',
        '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out])
    os.remove(tmp)
    return {'input_lufs': float(m['input_i']), 'target_lufs': lufs, 'sfx': len(events)}


if __name__ == '__main__':
    if sys.argv[1] == 'fetch':
        tags = sys.argv[2].split(',') if len(sys.argv) > 2 else ['whoosh', 'swoosh', 'click', 'pop', 'typing', 'thud', 'riser', 'ding']
        print(len(fetch(tags, int(sys.argv[3]) if len(sys.argv) > 3 else 6)), 'added')
        print(tag_all(only_new=True), 'tagged')
    elif sys.argv[1] == 'tag':
        print(tag_all(), 'tagged')
