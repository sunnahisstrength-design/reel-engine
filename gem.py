#!/usr/bin/env python3
"""Gemini helpers: upload a media file, ask about it, retry on 429 / 503 (free tier limits)."""
import json, os, re, time

API = 'https://generativelanguage.googleapis.com'


def _key():
    k = os.environ.get('GEMINI_API_KEY')
    if not k:
        raise RuntimeError('GEMINI_API_KEY secret is not set')
    return k


def models(prefer=('pro', 'flash')):
    """Newest gemini-X-pro / gemini-X-flash first (falls back to 2.5)."""
    try:
        from course import gemini_models
        names = gemini_models()
    except Exception:
        names = ['gemini-2.5-pro', 'gemini-2.5-flash']
    order = []
    for kind in prefer:
        order += [n for n in names if n.endswith('-' + kind)]
    return order or names


def upload(path, mime=None):
    """Files API resumable upload; waits until the file is ACTIVE. Returns (uri, mime)."""
    import requests
    mime = mime or ('video/mp4' if path.endswith('.mp4') else 'audio/mpeg' if path.endswith('.mp3') else 'application/octet-stream')
    size = os.path.getsize(path)
    r = requests.post(f'{API}/upload/v1beta/files', params={'key': _key()},
                      headers={'X-Goog-Upload-Protocol': 'resumable', 'X-Goog-Upload-Command': 'start',
                               'X-Goog-Upload-Header-Content-Length': str(size), 'X-Goog-Upload-Header-Content-Type': mime,
                               'Content-Type': 'application/json'},
                      json={'file': {'display_name': os.path.basename(path)}}, timeout=120)
    r.raise_for_status()
    url = r.headers['X-Goog-Upload-URL']
    with open(path, 'rb') as fh:
        r = requests.post(url, headers={'X-Goog-Upload-Offset': '0', 'X-Goog-Upload-Command': 'upload, finalize'}, data=fh, timeout=900)
    r.raise_for_status()
    f = r.json()['file']
    for _ in range(120):
        if f.get('state') == 'ACTIVE':
            return f['uri'], mime
        if f.get('state') == 'FAILED':
            raise RuntimeError('Gemini could not process ' + os.path.basename(path))
        time.sleep(5)
        f = requests.get(f"{API}/v1beta/{f['name']}", params={'key': _key()}, timeout=60).json()
    raise RuntimeError('Gemini file never became ACTIVE')


def ask_json(prompt, file_uri=None, mime=None, prefer=('pro', 'flash'), tries=6):
    """generateContent with a file part, JSON answer. Retries 429/503 with backoff and falls through models."""
    import requests
    parts = ([{'file_data': {'mime_type': mime, 'file_uri': file_uri}}] if file_uri else []) + [{'text': prompt}]
    body = {'contents': [{'parts': parts}], 'generationConfig': {'temperature': 0.2, 'responseMimeType': 'application/json'}}
    last = None
    for model in models(prefer)[:3]:
        for k in range(tries):
            try:
                r = requests.post(f'{API}/v1beta/models/{model}:generateContent', params={'key': _key()}, json=body, timeout=600)
            except requests.RequestException as e:
                last = str(e); time.sleep(10 * (k + 1)); continue
            if r.status_code in (429, 500, 503):
                last = f'{model} {r.status_code}'
                time.sleep(min(90, 15 * (k + 1))); continue
            if r.status_code != 200:
                last = f'{model} {r.status_code}: {r.text[:300]}'; break
            try:
                txt = ''.join(p.get('text', '') for p in r.json()['candidates'][0]['content']['parts'])
                txt = re.sub(r'^```(json)?|```$', '', txt.strip()).strip()
                out = json.loads(txt)
                if isinstance(out, dict):
                    out.setdefault('_model', model)
                return out
            except Exception as e:
                last = f'{model} bad answer: {e}'; break
    raise RuntimeError('Gemini failed: ' + str(last))
