#!/usr/bin/env python3
"""Ask Gemini what is said in short audio clips (to check takes by ear).
asks/<name>.json: {"audio": "asks/<name>.ogg", "clips": [[k, start_s, end_s], ...]}
-> out branch asks/<name>.result.json {"clips": [{"k", "text"}]}
"""
import base64, json, os, subprocess, sys, time, requests
from course import gemini_models

PROMPT = """You are checking the raw recording of a talking-head video, clip by clip, so an editor can pick takes.
Each clip below is a short stretch of the recording, labelled "Clip <k>".
For every clip, write EXACTLY what is said, word for word, as heard: keep repeated words, restarts, false starts,
stumbles, cut-off words (end them with "-"), fillers (um, uh), and anything said to someone off camera.
Do not correct, complete or tidy the speech. If a clip has no clear words, write "(noise)", "(breath)" or "(mumble)".
Judge each clip only by its own audio: clips are separate, so never carry words over from another clip.
Return JSON only: {"clips": [{"k": <k>, "text": "..."}]} with one entry per clip, in order."""

def main(cfg_path):
    cfg = json.load(open(cfg_path)); name = os.path.basename(cfg_path)[:-5]
    out = os.path.join(os.environ.get('OUT', '_out'), 'asks'); os.makedirs(out, exist_ok=True)
    work = '/tmp/ask'; os.makedirs(work, exist_ok=True)
    key = os.environ['GEMINI_API_KEY']; models = gemini_models()[:3]
    res, log = [], []
    clips = cfg['clips']; step = 1 if cfg.get('single') else cfg.get('batch', 40)
    for c0 in range(0, len(clips), step):
        parts = [{'text': PROMPT}]
        for k, a, b in clips[c0:c0 + step]:
            p = os.path.join(work, f'{k}.ogg')
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', f'{max(0, a - 0.25):.2f}', '-to', f'{b + 0.25:.2f}', '-i', cfg['audio'],
                            '-ac', '1', '-c:a', 'libopus', '-b:a', '32k', p], check=True)
            parts += [{'text': f'Clip {k}:'}, {'inline_data': {'mime_type': 'audio/ogg', 'data': base64.b64encode(open(p, 'rb').read()).decode()}}]
        got = None
        for model in models:
            for attempt in range(3):
                try:
                    r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': key}, timeout=900,
                                      json={'contents': [{'parts': parts}], 'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.0}})
                    if r.status_code == 429:
                        time.sleep(30); continue
                    r.raise_for_status()
                    got = json.loads(r.json()['candidates'][0]['content']['parts'][0]['text'])['clips']; break
                except Exception as e:
                    log.append(f'{model}: {e}'); time.sleep(5)
            if got is not None:
                log.append(f'batch {c0}: {model}'); break
        res += got or [{'k': k, 'text': 'FAILED'} for k, _, _ in clips[c0:c0 + step]]
    json.dump({'clips': res, 'log': log}, open(os.path.join(out, f'{name}.result.json'), 'w'), indent=0)
    print('\n'.join(log))

if __name__ == '__main__':
    main(sys.argv[1])
