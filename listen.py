#!/usr/bin/env python3
"""Listening check: Gemini listens to a finished edit and flags repeats, stumbles, cut-off endings and cuts that land
on the voice, before anything is delivered."""
import os, subprocess

PROMPT = """You are the final quality check on an edited talking-head reel. Listen to the whole audio carefully.
Flag ONLY real problems a viewer would hear:
- "repeat": the same line or phrase said twice (a retake left in)
- "stumble": a false start, a broken-off word, a slip that was not cut
- "cut_off": a word or sentence ending clipped by a cut, or a cut that lands on the voice (mid-word, mid-breath of a word)
- "jump": an audible jump or click at a cut
- "missing": a sentence that obviously lost its start or its end
Natural short pauses and breaths are fine: do NOT flag them.
Return JSON only: {"ok": bool, "issues": [{"t": seconds, "kind": "repeat|stumble|cut_off|jump|missing", "heard": "the words", "note": "short"}]}
Times must be accurate to about half a second. If there is nothing to fix, return {"ok": true, "issues": []}."""


def check(final, work='/tmp/reel'):
    import gem
    os.makedirs(work, exist_ok=True)
    mp3 = os.path.join(work, 'listen.mp3')
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vn', '-ac', '1', '-ar', '24000', '-b:a', '64k', mp3], check=True)
    uri, mime = gem.upload(mp3, 'audio/mpeg')
    r = gem.ask_json(PROMPT, uri, mime, prefer=('pro', 'flash'))
    issues = [i for i in (r.get('issues') or []) if isinstance(i, dict)]
    return {'ok': bool(r.get('ok', not issues)) and not issues, 'issues': issues, 'model': r.get('_model')}
