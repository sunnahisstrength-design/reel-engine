#!/usr/bin/env python3
"""Reference matching: download a reference reel, watch it (Gemini, with sound), list its sound events (earshot),
and turn that into a style log (out/<id>/ref.json) plus suggested job settings.

Never takes music from the reference: only timings and tags of its sound effects are used.
"""
import json, os, re, subprocess

WORK = os.environ.get('WORK', '/tmp/reel')

WATCH_PROMPT = """You are a short-form video editor studying a reference reel so another video can be edited in the same style.
Watch it WITH sound. Return JSON only, with these keys (times in seconds from the start):
{
 "duration": number,
 "captions": {"words_per_group": int, "y_pct": number (0 top..100 bottom, centre of the caption), "size": "small|medium|large",
              "case": "upper|sentence|lower", "style": "plain|box|outline|highlight", "colour": "#hex", "highlight_colour": "#hex or null",
              "font_feel": "short description", "animation": "none|pop|fade|word-by-word"},
 "hook": {"text": "on-screen hook text if any", "style": "box|plain|none", "box_colour": "#hex or null", "text_colour": "#hex",
          "bold": bool, "italic": bool, "y_pct": number, "secs": number (how long it stays, 0 = whole video)},
 "pacing": {"cuts_per_min": number, "keeps_breaths": bool, "avg_shot_s": number, "notes": "short"},
 "zooms": [{"t": number, "end": number, "kind": "punch-in|punch-out|slow-push|shake", "scale": number (1.0 = none), "on": "what it emphasises"}],
 "transitions": [{"t": number, "kind": "hard-cut|jump-cut|whip|flash|zoom|glitch"}],
 "graphics": [{"t": number, "end": number, "kind": "image|emoji|text-card|arrow|progress-bar|list|other", "what": "short", "y_pct": number}],
 "sfx": [{"t": number, "kind": "whoosh|swoosh|click|pop|typing|thud|riser|ding|camera|other", "on": "hook|text-in|item-pop|transition|zoom|graphic|emphasis|other", "level": "subtle|medium|loud"}],
 "music": {"present": bool, "feel": "short", "level": "none|low|medium|high"},
 "summary": "two sentences on what makes this edit feel the way it does"
}
Be precise with times. List every zoom, transition and sound effect you notice, not a sample."""


def download(job, dest_dir):
    """Reference to a local mp4: ref_url via yt-dlp (Instagram/TikTok/YouTube) or ref_drive_id via the Drive path."""
    os.makedirs(dest_dir, exist_ok=True)
    if job.get('ref_drive_id'):
        from render import get_video
        return get_video(job['ref_drive_id'])
    url = job['ref_url']
    out = os.path.join(dest_dir, 'ref.mp4')
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return out
    cmd = ['yt-dlp', '--no-playlist', '-q', '--no-warnings', '-f', 'bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b',
           '--merge-output-format', 'mp4', '-o', out, url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError('Could not download the reference: ' + (r.stderr or r.stdout)[-500:] +
                           ' (Instagram sometimes blocks cloud downloads: send it as a Drive file with ref_drive_id instead.)')
    return out


def earshot_events(path, outdir):
    """earshot timeline: every sound event with time, level and tags. Empty list if earshot is not installed."""
    j = os.path.join(outdir, 'ref.earshot.json')
    r = subprocess.run(['earshot', 'timeline', path, '--json', '--out', j], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(j):
        print('earshot failed:', (r.stderr or r.stdout)[-400:], flush=True)
        return [], {}
    data = json.load(open(j))
    ev = []
    for e in data.get('events') or []:
        tags = e.get('tags') or ([e['tag']] if e.get('tag') else [])
        tags = [t if isinstance(t, str) else (t.get('tag') or t.get('label') or '') for t in tags]
        ev.append({'t': e.get('t'), 'label': e.get('label'), 'prominence_db': e.get('prominence_db'),
                   'tags': [t for t in tags if t][:4], 'kind': e.get('kind')})
    return ev, {'loudness': data.get('loudness'), 'music': {k: v for k, v in (data.get('music') or {}).items() if k not in ('beats', 'downbeats')},
                'cuts': data.get('cuts'), 'summary': data.get('summary')}


def analyse(job, outdir):
    """Download + watch + earshot -> ref.json. Returns the style log."""
    os.makedirs(outdir, exist_ok=True)
    log = {'source': job.get('ref_url') or ('drive:' + job.get('ref_drive_id', ''))}
    url = job.get('ref_url') or ''
    try:
        path = download(job, os.path.join(WORK, 'ref'))
    except Exception as e:
        # the runner can't fetch it; Gemini's API accepts a public YouTube link directly
        if not re.search(r'(youtube\.com|youtu\.be)/', url):
            raise
        path, log['download_error'] = None, str(e)[:300]
    try:
        import gem
        uri, mime = gem.upload(path, 'video/mp4') if path else (url, 'video/mp4')
        log['watch'] = gem.ask_json(WATCH_PROMPT, uri, mime)
    except Exception as e:
        log['watch_error'] = str(e)[:500]
        log['watch'] = {}
    if path:
        log['earshot'], log['earshot_meta'] = earshot_events(path, outdir)
    else:
        log['earshot'], log['earshot_meta'] = [], {'skipped': 'reference not downloaded; sound events come from Gemini only'}
    if not log['watch'] and not path:
        raise RuntimeError('Could not use the reference: ' + log.get('download_error', '') + ' ' + log.get('watch_error', ''))
    log['suggest'] = suggest(log)
    json.dump(log, open(os.path.join(outdir, 'ref.json'), 'w'), indent=1)
    return log


SIZE = {'small': 42, 'medium': 48, 'large': 58}


def suggest(log):
    """Job settings that copy the reference: captions, hook look, zoom rhythm, SFX per beat type."""
    w = log.get('watch') or {}
    cap, hook = w.get('captions') or {}, w.get('hook') or {}
    s = {}
    if cap:
        s['cap'] = {'style': 'box' if cap.get('style') == 'box' else 'plain', 'n': int(cap.get('words_per_group') or 3),
                    'size': SIZE.get(cap.get('size'), 48), 'y': round(float(cap.get('y_pct') or 72), 1)}
    if hook:
        s['hook_look'] = {'bg': 'black' if (hook.get('box_colour') or '').lower() in ('#000', '#000000', 'black') else 'white',
                          'italic': bool(hook.get('italic')), 'y': round(float(hook.get('y_pct') or 14), 1),
                          'secs': float(hook.get('secs') or 0), 'style': hook.get('style')}
    z = w.get('zooms') or []
    dur = float(w.get('duration') or 0) or None
    if z:
        s['zoom_every_s'] = round(dur / len(z), 2) if dur else None
        s['zoom_scale'] = round(sum(float(x.get('scale') or 1.12) for x in z) / len(z), 3)
        s['zoom_kind'] = max(('punch-in', 'slow-push', 'punch-out'), key=lambda k: sum(1 for x in z if x.get('kind') == k))
    # which beat types get a sound, and which sound
    by_on = {}
    for e in w.get('sfx') or []:
        by_on.setdefault(e.get('on') or 'other', []).append(e.get('kind') or 'other')
    s['ref_duration'] = dur
    s['sfx_map'] = {on: max(set(k), key=k.count) for on, k in by_on.items()}
    s['sfx_count'] = len(w.get('sfx') or []) or len(log.get('earshot') or [])
    p = w.get('pacing') or {}
    s['pacing'] = {'cuts_per_min': p.get('cuts_per_min'), 'keeps_breaths': p.get('keeps_breaths'), 'notes': p.get('notes')}
    return s


if __name__ == '__main__':
    import sys
    job = json.load(open(sys.argv[1]))
    print(json.dumps(analyse(job, sys.argv[2] if len(sys.argv) > 2 else 'out/ref')['suggest'], indent=1))
