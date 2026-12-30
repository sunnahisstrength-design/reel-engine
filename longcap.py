#!/usr/bin/env python3
"""Captions on an already edited long-form video: no cuts, source resolution, frame rate and sound kept.

longcap/<name>.json:
  {"stage": "analyze", "drive_id": "..."}
      -> probe.json, words.json, proxy.mp4 (480p) for planning
  {"stage": "render", "drive_id": "...", "ass": "longcap/<name>.ass", "folder": "...", "drive_name": "....mp4", "crf": 17, "preset": "medium",
   "sfx": [{"t": seconds, "file": "sfx/pop/....wav", "gain": 0.2}],
   "gain_points": [[seconds, dB], ...]}   (optional: slow level ride on the original sound, straight lines between points)
      "back_ass": "longcap/<name>-back.ass", "behind": [[start, end], ...]   (optional: text that sits behind the speaker
      during these seconds; the speaker is cut out with Robust Video Matting)
      -> captioned video in Drive, check.json, proxy.mp4 (480p of the result)
  {"stage": "frames", "drive_id": "...", "at": [seconds, ...], "spans": [[start, end], ...], "pub": "longcap/<key>.pub.pem"}
      -> stills for thumbnails (pub: optional, another public key to encrypt to)
  {"stage": "cut", "drive_id": "...", "segs": [[a, b], ...], "folder": "...", "drive_name": "....mp4", "crf": 17, "preset": "medium"}
      -> only these source seconds, joined; source size and frame rate kept; to Drive, check.json, proxy.mp4, audio.ogg
  {"stage": "full", "drive_id": cut 4K file, "dir": "longcap/<name>" (plan.json, mix.py, graphics), "size": [3840, 2160], "clips": [...], "tracks": [...],
   "outputs": [{"drive_name", "mix": [args for mix.py]}], "folder", "stills": [seconds]}
      -> the whole creative edit (compose.py) in Drive, check.json, proxy.mp4, audio, stills

  {"stage": "takes", "source_name": "...", "spans": [[a, b], ...], "dx": 0, "crf": 18}
      -> take00.mov ... (1440x1920, lossless sound) to cut portrait reels from

Any stage: "source_name": "<exact Drive file name>" instead of "drive_id" keeps a link-shared raw file's id out of this repo.

This repo is public, so everything but status.json leaves the runner encrypted to longcap/results.pub.pem.
"""
import json, os, subprocess, sys, time, traceback
import render as R


def video_stream(info):
    return next(s for s in info['streams'] if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic'))


def proxy(src, out):
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-map', '0:v:0', '-map', '0:a:0?', '-vf', 'scale=-2:480', '-c:v', 'libx264',
          '-preset', 'veryfast', '-crf', '28', '-maxrate', '700k', '-bufsize', '1400k', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '96k', out])


def packets(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries', 'stream=nb_read_packets',
                        '-of', 'csv=p=0', path], capture_output=True, text=True, check=True)
    return int(r.stdout.strip().strip(','))


def audio_md5(path):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:a:0', '-c', 'copy', '-f', 'md5', '-'], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def ride(points):
    """ffmpeg volume expression in dB for the gain points."""
    expr = f'{points[-1][1]}'
    for (t0, g0), (t1, g1) in reversed(list(zip(points, points[1:]))):
        expr = f'if(lt(t,{t1}),{g0}+({g1 - g0})*(t-{t0})/{t1 - t0},{expr})'
    return f"volume='pow(10,({expr})/20)':eval=frame,"


def mix_sfx(src, events, out, points=None):
    """Lay effects under the original sound. Its level only changes by gain_points, plus a peak limiter."""
    a = next(s for s in R.probe(src)['streams'] if s['codec_type'] == 'audio')
    rate = a['sample_rate']
    cmd, fc = ['ffmpeg', '-y', '-v', 'error', '-i', src], [f"[0:a:0]aresample={rate},{ride(points) if points else ''}aformat=channel_layouts=stereo[v]"]
    for k, e in enumerate(events):
        cmd += ['-i', os.path.join(R.ROOT, e['file'])]
        fc.append(f"[{k + 1}:a]aresample={rate},aformat=channel_layouts=stereo,volume={float(e.get('gain', 0.2)):.3f},adelay={round(e['t'] * 1000)}:all=1[s{k}]")
    fc.append('[v]' + ''.join(f'[s{k}]' for k in range(len(events))) +
              f'amix=inputs={len(events) + 1}:duration=first:normalize=0:dropout_transition=0,alimiter=limit=0.97:level=0:latency=1[m]')
    R.sh(cmd + ['-filter_complex', ';'.join(fc), '-map', '[m]', '-c:a', 'aac', '-b:a', '320k', out])


def words_whole(cfg, audio):
    """Second listen: one pass over the whole file with a stronger model and a vocabulary prompt.
    Catches speech the chunked pass drops. Returns words aligned to the audio, and the raw segments."""
    from faster_whisper import WhisperModel
    from whisperx.alignment import load_align_model, align
    m = WhisperModel(cfg.get('whisper', 'large-v3-turbo'), device='cpu', compute_type='int8')
    segs = [{'start': s.start, 'end': s.end, 'text': s.text.strip()}
            for s in m.transcribe(audio, language='en', vad_filter=True, condition_on_previous_text=False, beam_size=5,
                                  initial_prompt=cfg.get('prompt'), hotwords=cfg.get('prompt'))[0]]
    model, meta = load_align_model('en', 'cpu')
    res = align([dict(s) for s in segs], model, meta, audio, 'cpu', return_char_alignments=False)
    return {'segments': segs, 'words': [{'t': w['word'], 's': w.get('start'), 'e': w.get('end'), 'p': w.get('score')}
                                        for sg in res['segments'] for w in sg['words']]}


def relisten(cfg, src, priv):
    """Short pieces heard one by one, so repeated takes are not merged into one sentence."""
    from faster_whisper import WhisperModel
    m, audio, out = WhisperModel(cfg.get('whisper', 'medium.en'), device='cpu', compute_type='int8'), R.load_wav16(src, 'long16.wav'), []
    for a, b in cfg['spans']:
        segs = m.transcribe(audio[int(a * 16000):int(b * 16000)], language='en', word_timestamps=True, condition_on_previous_text=False, beam_size=5)[0]
        out.append({'span': [a, b], 'words': [[w.word, round(a + w.start, 2), round(a + w.end, 2)] for s in segs for w in s.words]})
    json.dump(out, open(os.path.join(priv, 'relisten.json'), 'w'))
    return {}


def analyze(cfg, src, priv):
    if cfg.get('spans'):
        return relisten(cfg, src, priv)
    if cfg.get('second_listen'):
        json.dump(words_whole(cfg, R.load_wav16(src, 'long16.wav')), open(os.path.join(priv, 'words2.json'), 'w'))
        return {}
    json.dump(R.probe(src), open(os.path.join(priv, 'probe.json'), 'w'))
    proxy(src, os.path.join(priv, 'proxy.mp4'))
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-map', '0:a:0', '-c:a', 'libopus', '-b:a', '160k', '-ar', '48000', os.path.join(priv, 'audio.ogg')])
    os.environ['WHISPER'] = cfg.get('whisper', 'medium.en')
    json.dump(R.words_from_audio(R.load_wav16(src, 'long16.wav')), open(os.path.join(priv, 'words.json'), 'w'))
    return {}


RVM_URL = 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx'


def speaker_matte(src, spans, out, w=1920, h=1080):
    """Grey video, one frame per source frame: the speaker's cut-out inside `spans`, solid white everywhere else."""
    import urllib.request
    import numpy as np, onnxruntime as ort
    model = os.path.join(R.WORK, 'rvm.onnx')
    if not os.path.exists(model):
        urllib.request.urlretrieve(RVM_URL, model)
    net = ort.InferenceSession(model, providers=['CPUExecutionProvider'])
    v = video_stream(R.probe(src))
    num, den = map(int, v['r_frame_rate'].split('/'))
    total, white = packets(src), b'\xff' * (w * h)
    todo = sorted((max(0, round(a * num / den)), round(b * num / den)) for a, b in spans)
    enc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{w}x{h}', '-r', f'{num}/{den}', '-i', '-',
                            '-c:v', 'ffv1', '-pix_fmt', 'gray', out], stdin=subprocess.PIPE)
    pos = 0
    for a, b in todo:
        b = min(b, total)
        for _ in range(pos, a):
            enc.stdin.write(white)
        dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{max(0, (a - 0.5) * den / num):.5f}', '-i', src, '-map', '0:v:0', '-frames:v', str(b - a),
                                '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
        rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4
        for _ in range(a, b):
            buf = dec.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                enc.stdin.write(white); continue
            x = np.frombuffer(buf, np.uint8).reshape(1, h, w, 3).transpose(0, 3, 1, 2).astype(np.float32) / 255
            res = net.run(None, {'src': x, 'r1i': rec[0], 'r2i': rec[1], 'r3i': rec[2], 'r4i': rec[3],
                                 'downsample_ratio': np.array([576 / w], np.float32)})
            rec = res[2:]
            enc.stdin.write((res[1][0, 0] * 255).round().astype(np.uint8).tobytes())
        dec.stdout.close(); dec.wait()
        pos = b
    for _ in range(pos, total):
        enc.stdin.write(white)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('matte encoding failed')


def caption_filter(cfg, src, v, matte_index):
    """Filter graph that puts the captions on: behind the speaker first (if any), then in front."""
    fonts = f'fontsdir={R.FONT_DIR}'
    front = f"ass={os.path.join(R.ROOT, cfg['ass'])}:{fonts}"
    if not cfg.get('behind'):
        return f'[0:v:0]{front}[vout]'
    on = '+'.join(f'between(t,{a},{b})' for a, b in cfg['behind'])
    return (f"[0:v:0]split[v0][v1];[v0]ass={os.path.join(R.ROOT, cfg['back_ass'])}:{fonts}[bg];"
            f"[{matte_index}:v]scale={v['width']}:{v['height']}:flags=bicubic,format=gray[m];[v1][m]alphamerge[fg];"
            f"[bg][fg]overlay=0:0:format=auto:enable='{on}',{front}[vout]")


def render(cfg, src, priv):
    v = video_stream(R.probe(src))
    ten = '10' in v.get('pix_fmt', '')
    out = os.path.join(R.WORK, 'captioned.mp4')
    cmd, amap = ['ffmpeg', '-y', '-v', 'error', '-stats', '-i', src], '0:a:0'
    if cfg.get('sfx') or cfg.get('gain_points'):
        mixed = os.path.join(R.WORK, 'mixed.m4a')
        mix_sfx(src, cfg.get('sfx') or [], mixed, cfg.get('gain_points'))
        cmd, amap = cmd + ['-i', mixed], '1:a:0'
    if cfg.get('behind'):
        matte = os.path.join(R.WORK, 'matte.mkv')
        speaker_matte(src, cfg['behind'], matte)
        cmd += ['-i', matte]
    cmd += ['-filter_complex', caption_filter(cfg, src, v, 2 if amap.startswith('1') else 1), '-map', '[vout]', '-map', amap, '-fps_mode', 'passthrough']
    if ten:
        cmd += ['-c:v', 'libx265', '-tag:v', 'hvc1', '-pix_fmt', 'yuv420p10le']
    else:
        cmd += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p']
    cmd += ['-preset', cfg.get('preset', 'medium'), '-crf', str(cfg.get('crf', 17)), '-maxrate', '45M', '-bufsize', '90M']
    for flag, key in (('-color_primaries', 'color_primaries'), ('-color_trc', 'color_transfer'), ('-colorspace', 'color_space'), ('-color_range', 'color_range')):
        if v.get(key) and v[key] != 'unknown':
            cmd += [flag, v[key]]
    R.sh(cmd + ['-c:a', 'copy', '-movflags', '+faststart', out])
    v2 = video_stream(R.probe(out))
    chk = {'size': [[v['width'], v['height']], [v2['width'], v2['height']]], 'fps': [v['r_frame_rate'], v2['r_frame_rate']],
           'frames': [packets(src), packets(out)], 'sfx': len(cfg.get('sfx') or []), 'audio_same': audio_md5(src) == audio_md5(out), 'mb': round(os.path.getsize(out) / 1048576)}
    json.dump(chk, open(os.path.join(priv, 'check.json'), 'w'))
    proxy(out, os.path.join(priv, 'proxy.mp4'))
    from course import drive_put
    chk['drive_file'] = drive_put(out, cfg['drive_name'], cfg['folder'])
    return chk


def frames(cfg, src, priv):
    """Stills for thumbnails: full-size JPEGs at `at` seconds, and small ones (1280 wide, 5 a second) across `spans`."""
    json.dump(R.probe(src), open(os.path.join(priv, 'probe.json'), 'w'))
    for t in cfg.get('at', []):
        R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(t), '-i', src, '-map', '0:v:0', '-frames:v', '1', '-q:v', '1', '-qmin', '1',
              os.path.join(priv, f'full_{t:07.2f}.jpg')])
    for a, b in cfg.get('spans', []):
        for k in range(int((b - a) * 5) + 1):
            t = a + k / 5
            R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', f'{t:.2f}', '-i', src, '-map', '0:v:0', '-frames:v', '1', '-vf', 'scale=1280:-2', '-q:v', '3',
                  os.path.join(priv, f'small_{t:07.2f}.jpg')])
    if cfg.get('stock'):  # full-size stills from stock clips, for thumbnail backgrounds
        import requests
        for c in cfg['stock']:
            p = os.path.join(R.WORK, c['id'] + '.mp4')
            r = requests.get(c['url'], headers={'User-Agent': 'Mozilla/5.0'}, timeout=300)
            r.raise_for_status()
            open(p, 'wb').write(r.content)
            for t in c['at']:
                R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(t), '-i', p, '-map', '0:v:0', '-frames:v', '1', '-q:v', '1', '-qmin', '1',
                      os.path.join(priv, f"stock_{c['id']}_{t:05.1f}.jpg")])
    return {}


def cut_file(src, segs, out, crf=17, preset='medium', fade=0.012):
    """Join the source-second ranges in `segs`. Size and nominal frame rate stay; sound is cut to the sample, with tiny fades."""
    import wave
    import numpy as np
    info = R.probe(src)
    v = video_stream(info)
    num, den = map(int, v['r_frame_rate'].split('/'))
    fps, sr = num / den, 48000
    fr = [(round(a * fps), round(b * fps)) for a, b in segs]
    if any(b <= a for a, b in fr) or any(a2 < b1 for (_, b1), (a2, _) in zip(fr, fr[1:])):
        raise ValueError('segs must be in order and must not overlap')
    os.makedirs(R.WORK, exist_ok=True)
    full, cut = os.path.join(R.WORK, 'full.wav'), os.path.join(R.WORK, 'cut.wav')
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-map', '0:a:0', '-af', f'aresample={sr}:async=1:first_pts=0', '-ac', '2', '-ar', str(sr), full])
    f = int(fade * sr)
    ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
    with wave.open(full, 'rb') as wi, wave.open(cut, 'wb') as wo:
        wo.setparams(wi.getparams())
        for a, b in fr:
            i, j = round(a / fps * sr), round(b / fps * sr)
            wi.setpos(min(i, wi.getnframes()))
            x = np.frombuffer(wi.readframes(j - i), np.int16).reshape(-1, 2).astype(np.float32)
            x = np.vstack([x, np.zeros((j - i - len(x), 2), np.float32)])
            x[:f] *= ramp; x[-f:] *= ramp[::-1]
            wo.writeframes(x.round().astype(np.int16).tobytes())
    pick = '+'.join(f'between(n,{a},{b - 1})' for a, b in fr)
    graph = f"[0:v:0]fps={num}/{den}:start_time=0,select='{pick}',setpts=N*{den}/{num}/TB[v]"
    ten = '10' in v.get('pix_fmt', '')
    cmd = ['ffmpeg', '-y', '-v', 'error', '-stats', '-i', src, '-i', cut, '-filter_complex', graph, '-map', '[v]', '-map', '1:a', '-r', f'{num}/{den}']
    cmd += ['-c:v', 'libx265', '-tag:v', 'hvc1', '-pix_fmt', 'yuv420p10le'] if ten else ['-c:v', 'libx264', '-pix_fmt', 'yuv420p']
    cmd += ['-preset', preset, '-crf', str(crf), '-maxrate', '45M', '-bufsize', '90M']
    for flag, key in (('-color_primaries', 'color_primaries'), ('-color_trc', 'color_transfer'), ('-colorspace', 'color_space'), ('-color_range', 'color_range')):
        if v.get(key) and v[key] != 'unknown':
            cmd += [flag, v[key]]
    R.sh(cmd + ['-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', out])
    o = R.probe(out)
    v2 = video_stream(o)
    return {'size': [[v['width'], v['height']], [v2['width'], v2['height']]], 'fps': [v['r_frame_rate'], v2['r_frame_rate']],
            'frames': [sum(b - a for a, b in fr), packets(out)], 'pieces': len(fr), 'seconds': round(sum(b - a for a, b in fr) / fps, 2),
            'streams': [[x['codec_type'], x.get('duration')] for x in o['streams']], 'mb': round(os.path.getsize(out) / 1048576)}


WATCH = """You are a senior video editor. Study this YouTube video closely, WITH sound, so another talking-head video can be edited in the same style.
Return JSON only:
{"duration": seconds, "summary": "what makes the edit feel the way it does",
 "look": {"setting": "", "colour_grade": "", "fonts": ["describe each typeface used and where"], "colours": ["#hex and role"], "text_positions": "", "overlays": "grain, light leaks, borders, vignettes, frames..."},
 "talking_head": {"share_pct": number, "framing": "", "zooms": "how often, how big, how fast, on what kind of words", "background_treatment": ""},
 "captions": {"always_on": bool, "description": "size, case, words per group, animation, highlight, placement"},
 "broll": {"share_pct": number, "average_shot_s": number, "kinds": ["stock, archive, screen, animation, paper cut-out, ..."], "treatment": "colour, speed, borders, scale moves", "how_matched": "literal or metaphor, with examples"},
 "graphics": ["each kind of motion graphic, exactly how it looks and moves"],
 "transitions": ["kinds and when"],
 "sound": {"music": "", "sfx": ["kind and when"]},
 "timeline": [{"t": seconds, "end": seconds, "said": "few words", "on_screen": "exactly what is seen: shot, graphic, text, colours, movement", "sfx": ""}],
 "copy_these": ["the 10 techniques most worth copying, concrete enough to rebuild"]}
Log EVERY shot and graphic change in the timeline for the first 150 seconds, then the most distinctive moments of the rest."""


def watch(cfg, src, priv):
    """Gemini watches public YouTube links and describes the editing."""
    import gem
    for k, url in enumerate(cfg['urls']):
        json.dump(gem.ask_json(cfg.get('prompt', WATCH), url, 'video/mp4'), open(os.path.join(priv, f'watch{k}.json'), 'w'), indent=1)
    return {}


def broll(cfg, src, priv):
    """Fetch stock clips by direct link and make a contact sheet of each, plus small copies, for choosing."""
    import requests
    got = {}
    for c in cfg['clips']:
        p = os.path.join(R.WORK, c['id'] + '.mp4')
        try:
            if c.get('drive'):
                os.replace(R.get_video(c['drive']), p)
            else:
                r = requests.get(c['url'], headers={'User-Agent': 'Mozilla/5.0'}, timeout=300)
                r.raise_for_status()
                open(p, 'wb').write(r.content)
            v = video_stream(R.probe(p))
            d = float(R.probe(p)['format']['duration'])
            got[c['id']] = {'w': v['width'], 'h': v['height'], 'fps': v['r_frame_rate'], 'd': d}
            R.sh(['ffmpeg', '-y', '-v', 'error', '-i', p, *(['-c:a', 'aac', '-b:a', '192k'] if cfg.get('sound') else ['-an']), '-vf', 'scale=960:960:force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30', '-t', str(cfg.get('max_s', 60)),
                  '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26', os.path.join(priv, c['id'] + '.mp4')])
        except Exception as e:
            got[c['id']] = {'error': str(e)[:200]}
    json.dump(got, open(os.path.join(priv, 'broll.json'), 'w'), indent=1)
    return {'clips': len(got), 'failed': sum('error' in g for g in got.values())}


def browse(cfg, src, priv):
    """Contact sheet (6 frames) of every video in Drive folders, read straight from Drive without downloading whole files."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    from course import drive_token
    H = {'Authorization': 'Bearer ' + drive_token('Unsorted')[0]}
    files = []
    for folder in cfg['folders']:
        todo = [(folder, '')]
        while todo:
            fid, path = todo.pop()
            page = None
            while True:
                r = requests.get('https://www.googleapis.com/drive/v3/files', headers=H, timeout=60, params={
                    'q': f"'{fid}' in parents and trashed=false", 'pageSize': 1000, 'pageToken': page, 'supportsAllDrives': 'true', 'includeItemsFromAllDrives': 'true',
                    'fields': 'nextPageToken,files(id,name,mimeType,size,videoMediaMetadata,imageMediaMetadata)'})
                r.raise_for_status()
                j = r.json()
                for f in j['files']:
                    if f['mimeType'].endswith('folder'):
                        todo.append((f['id'], path + f['name'] + '/'))
                    else:
                        files.append(dict(f, path=path, folder=folder))
                page = j.get('nextPageToken')
                if not page:
                    break
    files.sort(key=lambda f: (f['folder'], f['path'], f['name']))
    for k, f in enumerate(files):
        f['k'] = f'{cfg.get("tag", "b")}{k:03d}'

    def sheet(f):
        if not f['mimeType'].startswith('video'):
            return
        try:
            u = f"https://www.googleapis.com/drive/v3/files/{f['id']}?alt=media"
            hd = 'Authorization: ' + H['Authorization'] + '\r\n'
            d = float(subprocess.run(['ffprobe', '-v', 'error', '-headers', hd, '-show_entries', 'format=duration', '-of', 'csv=p=0', u],
                                     capture_output=True, text=True, timeout=120).stdout.strip())
            f['d'] = d
            for i in range(6):
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-headers', hd, '-ss', f'{d * (i + .5) / 6:.2f}', '-i', u, '-frames:v', '1',
                                '-vf', 'scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:0', os.path.join(R.WORK, f"{f['k']}_{i}.jpg")], timeout=180, check=True)
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', os.path.join(R.WORK, f['k'] + '_%d.jpg'), '-vf', 'tile=6x1', '-frames:v', '1',
                            os.path.join(priv, f['k'] + '.jpg')], check=True)
        except Exception as e:
            f['error'] = type(e).__name__
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(sheet, files))
    json.dump(files, open(os.path.join(priv, 'files.json'), 'w'), indent=1)
    return {'files': len(files), 'failed': sum('error' in f for f in files)}


HEAR = """Listen to the whole track. It may go quietly under a Muslim creator's talking video. That creator only accepts human voices, no musical instruments at all.
Return JSON only: {"instruments": ["every instrument, drum, synth pad, daf, string or bass you hear, with times; empty list if truly voices only"],
"voices_only": bool, "confidence": 0-1, "singers": "male/female/children/mixed", "words": "language and what is sung, or wordless humming/vocalising",
"names_or_religious_content": "", "mood": "", "energy_curve": "how it develops, with times", "tempo_feel": "", "fits": "how well it suits a serious, motivational New Year message, 0-10 and why",
"sounds_like_known_song": "title/artist if you recognise a published nasheed, else empty"}"""


def hear(cfg, src, priv):
    """Fetch audio tracks by link and have Gemini check what is in them."""
    import gem, requests
    out = {}
    for t in cfg['tracks']:
        p = os.path.join(priv, t['id'] + '.mp3')
        try:
            r = requests.get(t['url'], headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://pixabay.com/'}, timeout=120)
            r.raise_for_status()
            open(p, 'wb').write(r.content)
            out[t['id']] = gem.ask_json(cfg.get('prompt', HEAR), *gem.upload(p, 'audio/mpeg'), prefer=tuple(cfg.get('prefer', ('pro', 'flash'))), tries=cfg.get('tries', 6)) if cfg.get('ask', True) else {}
            q = p[:-4] + '.ogg'   # results over 100 MB can't be pushed
            R.sh(['ffmpeg', '-y', '-v', 'error', '-i', p, '-vn', '-c:a', 'libopus', '-b:a', '128k', q]); os.remove(p)
        except Exception as e:
            out[t['id']] = {'error': str(e)[:300]}
    json.dump(out, open(os.path.join(priv, 'hear.json'), 'w'), indent=1, ensure_ascii=False)
    return {'failed': sum('error' in v for v in out.values())}


def tags(cfg, src, priv):
    """Fetch audio tracks by link and score them with an AudioSet classifier (instruments, kind of singing, mood). No outside service."""
    import requests
    import numpy as np
    R.sh([sys.executable, '-m', 'pip', 'install', '-q', 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu'])
    R.sh([sys.executable, '-m', 'pip', 'install', '-q', 'transformers', 'torchaudio', '--extra-index-url', 'https://download.pytorch.org/whl/cpu'])
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    m = 'MIT/ast-finetuned-audioset-10-10-0.4593'
    fe = ASTFeatureExtractor.from_pretrained(m); net = ASTForAudioClassification.from_pretrained(m).eval()
    out = {}
    for t in cfg['tracks']:
        p = os.path.join(R.WORK, t['id'] + '.mp3')
        r = requests.get(t['url'], headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://pixabay.com/'}, timeout=120)
        r.raise_for_status(); open(p, 'wb').write(r.content)
        x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True).stdout, np.float32)
        w = [x[i:i + 160000] for i in range(0, max(1, len(x) - 80000), 80000)]
        with torch.no_grad():
            s = torch.cat([torch.sigmoid(net(**fe(q, sampling_rate=16000, return_tensors='pt')).logits) for q in w]).numpy()
        mean, top = s.mean(0), s.max(0)
        out[t['id']] = {net.config.id2label[i]: [round(float(mean[i]), 3), round(float(top[i]), 3)] for i in np.argsort(-top)[:60]}
    json.dump(out, open(os.path.join(priv, 'tags.json'), 'w'), indent=1)
    return {'tracks': len(out)}


def cut(cfg, src, priv):
    out = os.path.join(R.WORK, 'cut.mp4')
    chk = cut_file(src, cfg['segs'], out, cfg.get('crf', 17), cfg.get('preset', 'medium'))
    json.dump(chk, open(os.path.join(priv, 'check.json'), 'w'))
    if chk['frames'][0] != chk['frames'][1]:
        raise RuntimeError(f"frame count is off: {chk['frames']}")
    proxy(out, os.path.join(priv, 'proxy.mp4'))
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-map', '0:a:0', '-c:a', 'libopus', '-b:a', '160k', '-ar', '48000', os.path.join(priv, 'audio.ogg')])
    from course import drive_put
    chk['drive_file'] = drive_put(out, cfg['drive_name'], cfg['folder'])
    return chk


def _shot(a):
    os.environ['OMP_NUM_THREADS'] = '1'
    import cv2
    import compose
    cv2.setNumThreads(1)
    plan, files, i, span, size, model, crf, preset = a
    o = os.path.join(R.WORK, f'shot{i:03d}.mp4')
    compose.render(plan, files, o, *size, model=model, crf=crf, preset=preset, span=span, maxrate='45M')
    return o


def full(cfg, src, priv):
    """Full creative edit at any size: fetch the clips, compose every shot, mix the sound, save to Drive."""
    import requests
    from multiprocessing import Pool
    from course import drive_put
    d = os.path.join(R.ROOT, cfg['dir'])
    plan = json.load(open(os.path.join(d, 'plan.json')))
    if cfg.get('only'):                      # quick look: some shots only
        plan['shots'] = [plan['shots'][i] for i in cfg['only']]
    need = {s['src'] for s in plan['shots']}
    files = {'base': src}
    for c in cfg['clips']:
        if c['id'] not in need:
            continue
        p = os.path.join(R.WORK, c['id'] + '.mp4')
        if c.get('drive'):
            os.replace(R.get_video(c['drive']), p)
        else:
            for k in range(4):
                r = requests.get(c['url'], headers={'User-Agent': 'Mozilla/5.0'}, timeout=300)
                if r.ok:
                    break
                time.sleep(5 * (k + 1))
            r.raise_for_status()
            open(p, 'wb').write(r.content)
        files[c['id']] = p
    for n in need:
        if n.startswith('g_'):
            files[n] = os.path.join(d, n[2:] + '.mp4')
    missing = [n for n in need if not os.path.exists(files.get(n, ''))]
    if missing:
        raise RuntimeError(f'missing clips: {missing}')
    model = os.path.join(R.WORK, 'rvm.onnx')
    r = requests.get('https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx', timeout=300)
    r.raise_for_status(); open(model, 'wb').write(r.content)
    W, H = cfg['size']
    jobs = [(plan, files, i, (s['s'], s['e']), (W, H), model, cfg.get('crf', 18), cfg.get('preset', 'fast')) for i, s in enumerate(plan['shots'])]
    outs = [None] * len(jobs)
    order = sorted(jobs, key=lambda j: j[3][0] - j[3][1])
    with Pool(cfg.get('workers', 4)) as pool:
        for k, o in enumerate(pool.imap_unordered(_shot, order, chunksize=1)):
            outs[int(o[-7:-4])] = o
            print('shot', k + 1, 'of', len(jobs), flush=True)
    lst = os.path.join(R.WORK, 'shots.txt')
    open(lst, 'w').write(''.join(f"file '{o}'\n" for o in outs))
    pic = os.path.join(R.WORK, 'pic.mp4')
    R.sh(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', pic])
    want = sum(s['e'] - s['s'] for s in plan['shots'])
    chk = {'frames': [want, packets(pic)], 'files': []}
    if chk['frames'][0] != chk['frames'][1]:
        raise RuntimeError(f"frame count is off: {chk['frames']}")
    env = {**os.environ, 'VOICE': src, 'ENG': R.ROOT + '/', 'NAS1': os.path.join(R.WORK, cfg.get('nasheed1', '') + '.mp3')}
    for t in cfg.get('tracks', []):
        r = requests.get(t['url'], headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://pixabay.com/'}, timeout=120)
        r.raise_for_status(); open(os.path.join(R.WORK, t['id'] + '.mp3'), 'wb').write(r.content)
    for i, o in enumerate(cfg.get('outputs', [])):
        wav, out = os.path.join(R.WORK, f'mix{i}.wav'), os.path.join(R.WORK, f'out{i}.mp4')
        subprocess.run([sys.executable, 'mix.py', wav, *[str(x).replace('$WORK', R.WORK) for x in o['mix']]], cwd=d, env=env, check=True)
        R.sh(['ffmpeg', '-y', '-v', 'error', '-i', pic, '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', out])
        info = R.probe(out)
        rec = {'name': o['drive_name'], 'mb': round(os.path.getsize(out) / 1048576), 'packets': packets(out), 'streams': [[x['codec_type'], x.get('width'), x.get('duration')] for x in info['streams']]}
        R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-vn', '-c:a', 'libopus', '-b:a', '128k', os.path.join(priv, f'audio{i}.ogg')])
        rec['drive_file'] = drive_put(out, o['drive_name'], cfg['folder'])
        chk['files'].append(rec)
    proxy(pic, os.path.join(priv, 'proxy.mp4')) if cfg.get('outputs') else None
    for t in cfg.get('stills', []):
        R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(t), '-i', pic, '-frames:v', '1', '-q:v', '3', os.path.join(priv, f'still{t}.jpg')])
    json.dump(chk, open(os.path.join(priv, 'check.json'), 'w'), indent=1)
    return chk


def get_named(name, size=None):
    """Fetch a source by its exact file name, so its Drive id never appears in this public repo or its logs."""
    import requests
    from course import drive_token
    p = os.path.join(R.WORK, 'src-named')
    try:
        h = {'Authorization': 'Bearer ' + drive_token('Unsorted')[0]}
        q = name.replace('\\', '\\\\').replace("'", "\\'")
        r = requests.get('https://www.googleapis.com/drive/v3/files', headers=h, timeout=60, params={
            'q': f"name='{q}' and trashed=false", 'fields': 'files(id,size)', 'supportsAllDrives': 'true', 'includeItemsFromAllDrives': 'true'})
        found = r.json().get('files', []) if r.ok else None
        if size:   # two different files can share a name
            found = [f for f in found or [] if f.get('size') == str(size)]
        if not found or len({f.get('size') for f in found}) != 1:
            raise RuntimeError(f'lookup by name: status {r.status_code}, {len(found or [])} files')
        with requests.get(f"https://www.googleapis.com/drive/v3/files/{found[0]['id']}?alt=media", headers=h, stream=True, timeout=600) as r:
            if not r.ok:
                raise RuntimeError(f'download: status {r.status_code}')
            with open(p, 'wb') as f:
                for b in r.iter_content(8 * 1024 * 1024):
                    f.write(b)
        if os.path.getsize(p) != int(found[0]['size']):
            raise RuntimeError('download is incomplete')
    except RuntimeError as e:
        raise RuntimeError(str(e)) from None
    except Exception as e:   # requests errors carry the full address: keep only the kind
        raise RuntimeError(f'source fetch failed: {type(e).__name__}') from None
    return p


def images(cfg, src, priv):
    """{"stage":"images","files":[{"id","name","size"}]}: pictures by exact name (and size in bytes), returned encrypted."""
    for f in cfg['files']:
        os.replace(get_named(f['name'], f.get('size')), os.path.join(priv, f['id'] + os.path.splitext(f['name'])[1].lower()))
    return {'files': len(cfg['files'])}


def takes(cfg, src, priv):
    """Raw ranges of a landscape recording, uncut, as tall 1440x1920 pictures (room to re-centre a 1080 wide crop) plus lossless sound."""
    json.dump(R.probe(src), open(os.path.join(priv, 'probe.json'), 'w'))
    for k, (a, b) in enumerate(cfg['spans']):
        if k not in cfg.get('only', [k]):
            continue
        n = os.path.join(priv, f'take{k:02d}')
        R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(a), '-i', src, '-t', str(b - a), '-map', '0:v:0', '-map', '0:a:0', '-vf',
              f"scale=-2:1920:flags=lanczos,crop=min(iw\\,{cfg.get('cw', 1440)}):1920:(iw-ow)/2+{cfg.get('dx', 0)}:0,fps={cfg.get('fps', 30)}", '-c:v', 'libx264', '-preset', 'fast',
              '-crf', str(cfg.get('crf', 18)), '-pix_fmt', 'yuv420p', '-c:a', 'pcm_s16le', '-ar', '48000', n + '.mov'])
    return {'takes': len(cfg['spans'])}


def reel(cfg, src, priv):
    """One reel, every version, from the raw recording to Drive. cfg: dir (kit's sibling), spans per take, clips, sounds."""
    import requests, shutil
    from course import drive_put
    w = os.path.join(R.WORK, 'w'); d = os.path.join(w, 'reel'); root = os.path.join(R.ROOT, cfg['dir'])
    for x in ('takes', 'clips', 'snd'):
        os.makedirs(os.path.join(w, x), exist_ok=True)
    shutil.copytree(os.path.join(os.path.dirname(root), 'kit'), d); shutil.copytree(root, d, dirs_exist_ok=True)
    t = os.path.join(w, 'takes')
    if cfg.get('sources'):   # lines from more than one recording: one big file on disk at a time
        for r, name in cfg['sources'].items():
            only = [k for k, x in enumerate(cfg['recs']) if x == r]
            if only:
                f = get_named(name); takes({**cfg, 'crf': 14, 'only': only}, f, t); os.remove(f)
    else:
        takes({**cfg, 'crf': 14}, src, t)
    def get(url, p):
        for k in range(4):
            r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://pixabay.com/'}, timeout=300)
            if r.ok:
                break
            time.sleep(5 * (k + 1))
        r.raise_for_status(); open(p, 'wb').write(r.content)
    get('https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx', os.path.join(w, 'rvm.onnx'))
    lib = json.load(open(os.path.join(os.path.dirname(root), 'clips.json')))
    cards = json.load(open(os.path.join(d, 'cards.json')))
    for c in cfg['clips']:
        if c not in cards:
            get(lib[c], os.path.join(w, 'clips', c + '.mp4'))
    mine = [c for c in cfg['clips'] if c in cards]
    if mine:
        pics = os.path.join(w, 'pics'); os.makedirs(pics); need = {i['img'] for c in mine for i in cards[c]['items'] if 'img' in i}
        for f in json.load(open(os.path.join(d, 'pictures.json'))):
            if f['id'] in need:
                os.replace(get_named(f['name'], f['size']), os.path.join(pics, f['id'] + os.path.splitext(f['name'])[1].lower()))
        subprocess.run([sys.executable, 'cards.py', pics, os.path.join(w, 'clips'), *mine], cwd=d, env={**os.environ, 'ENG': R.ROOT}, check=True)
    for c in cfg.get('sounds', []):
        get(lib[c], os.path.join(w, 'snd', c))
    subprocess.run([sys.executable, 'run.py'], cwd=d, env={**os.environ, 'ENG': R.ROOT, 'BR': os.path.join(w, 'clips')}, check=True)
    chk = {'files': []}
    for v in json.load(open(os.path.join(d, 'reel.json')))['versions']:
        out = os.path.join(d, f"out_{v['id']}.mp4"); plan = json.load(open(os.path.join(d, f"plan_{v['id']}.json")))
        rec = {'id': v['id'], 'mb': round(os.path.getsize(out) / 1048576), 'packets': packets(out), 'want': plan['frames']}
        if rec['packets'] != rec['want']:
            raise RuntimeError(f'frame count is off: {rec}')
        if not cfg.get('dry'):
            rec['drive_file'] = drive_put(out, v['name'], v['folder'])
            rec['replaced'] = trash_older(v['name'], v['folder'], rec['drive_file'])
        R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-vf', 'scale=720:-2', '-c:v', 'libx264', '-crf', '24', '-preset', 'fast', '-c:a', 'aac', '-b:a', '128k', os.path.join(priv, v['id'] + '.mp4')])
        chk['files'].append(rec)
    json.dump(chk, open(os.path.join(priv, 'check.json'), 'w'), indent=1)
    return {'files': len(chk['files'])}


def finished(name, folder, out):
    """Download a finished file from its Drive folder."""
    import requests
    from course import drive_token
    tok, fid = drive_token(folder); h = {'Authorization': 'Bearer ' + tok}; q = name.replace("'", "\\'")
    r = requests.get('https://www.googleapis.com/drive/v3/files', headers=h, params={'q': f"name='{q}' and '{fid}' in parents and trashed=false", 'fields': 'files(id,size)'}, timeout=60)
    r.raise_for_status(); f = r.json()['files']
    if len(f) != 1:
        raise RuntimeError(f'{len(f)} files called {name} in {folder}')
    with requests.get(f"https://www.googleapis.com/drive/v3/files/{f[0]['id']}?alt=media", headers=h, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(out, 'wb') as o:
            for b in r.iter_content(8 * 1024 * 1024):
                o.write(b)
    if os.path.getsize(out) != int(f[0]['size']):
        raise RuntimeError('download is incomplete')


def sound(cfg, src, priv):
    """{"stage":"sound","of":"reel","reels":["r07",...],"under":24,"dry":true}: new soundtrack on finished reels. The picture is copied bit for bit."""
    import requests, shutil
    import numpy as np
    from course import drive_put
    w = os.path.join(R.WORK, 'w'); base = os.path.join(R.ROOT, cfg['base']); T = {}; t0 = time.time(); chk = {'files': []}
    jobs = {r: json.load(open(f"{base}-{r}.json")) for r in cfg['reels']}
    need = {}
    for r, j in jobs.items():
        for k, sp in enumerate(j['spans']):
            need.setdefault(j['sources'][j['recs'][k]] if j.get('sources') else j['source_name'], []).append((r, k, sp))
    for name, L in need.items():
        f = get_named(name)
        for r, k, (a, b) in L:
            t = os.path.join(w, r, 'takes'); os.makedirs(t, exist_ok=True)
            R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(a), '-i', f, '-t', str(b - a), '-map', '0:a:0', '-vn', '-c:a', 'pcm_s16le', '-ar', '48000', os.path.join(t, f'take{k:02d}.mov')])
        os.remove(f)
    T['raw'] = round(time.time() - t0); lib = json.load(open(os.path.join(base, 'clips.json')))
    pcm = lambda p: np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True).stdout, np.float32)
    vmd5 = lambda p: subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-map', '0:v:0', '-c', 'copy', '-f', 'md5', '-'], capture_output=True, text=True).stdout
    for r, j in jobs.items():
        t1 = time.time(); d = os.path.join(w, r, 'reel'); shutil.copytree(os.path.join(base, 'kit'), d); shutil.copytree(os.path.join(base, r), d, dirs_exist_ok=True)
        os.makedirs(os.path.join(w, r, 'snd'))
        for c in {json.load(open(os.path.join(d, f'plan_{v}.json')))['bed']['id'] for v in ('reels', 'shorts')}:
            for k in range(4):
                q = requests.get(lib[c], headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://pixabay.com/'}, timeout=300)
                if q.ok:
                    break
                time.sleep(5 * (k + 1))
            q.raise_for_status(); open(os.path.join(w, r, 'snd', c), 'wb').write(q.content)
        run = lambda *a: subprocess.run([sys.executable, *a], cwd=d, env={**os.environ, 'ENG': R.ROOT, 'UNDER': str(cfg['under'])}, check=True, capture_output=True, text=True).stdout
        run('base.py', 'voice'); run('breaths.py'); done = []
        for v in json.load(open(os.path.join(d, 'reel.json')))['versions']:
            shutil.copy(os.path.join(d, f"plan_{v['id']}.json"), os.path.join(d, 'plan.json')); log = run('mix.py'); n = json.load(open(os.path.join(d, 'plan.json')))['frames']
            if 'cuts on voice: 0' not in run('check.py'):
                raise RuntimeError(f'{r}: a cut lands on the voice')
            old, out = os.path.join(d, 'old.mp4'), os.path.join(d, f"new_{v['id']}.mp4"); finished(v['name'], v['folder'], old)
            R.sh(['ffmpeg', '-y', '-v', 'error', '-i', old, '-i', os.path.join(d, 'mix.wav'), '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', out])
            a, b = pcm(old), pcm(out); m = min(len(a), len(b)); F = np.fft.rfft(a[:m], 2 * m); G = np.fft.rfft(b[:m], 2 * m); c = np.fft.irfft(G * np.conj(F)); lag = int(c.argmax()); lag -= 2 * m if lag > m else 0
            rec = {'reel': r, 'id': v['id'], 'mb': round(os.path.getsize(out) / 1048576), 'packets': packets(out), 'want': n, 'same_picture': vmd5(old) == vmd5(out), 'lag_ms': lag / 16, 'match': round(float(c.max() / np.sqrt((a[:m] ** 2).sum() * (b[:m] ** 2).sum())), 3), 'log': log}
            if rec['packets'] != n or not rec['same_picture'] or abs(rec['lag_ms']) > 5 or rec['match'] < .9:
                raise RuntimeError(f'new sound does not line up: { {k: x for k, x in rec.items() if k != "log"} }')
            done.append((v, out, rec)); os.remove(old)
        for v, out, rec in done:   # both versions passed: only now touch Drive
            if not cfg.get('dry'):
                rec['drive_file'] = drive_put(out, v['name'], v['folder']); rec['replaced'] = trash_older(v['name'], v['folder'], rec['drive_file'])
            if cfg.get('dry') and v['id'] == 'reels':
                R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-vf', 'scale=720:-2', '-c:v', 'libx264', '-crf', '24', '-preset', 'fast', '-c:a', 'copy', '-movflags', '+faststart', os.path.join(priv, r + '.mp4')])
            else:
                R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-vn', '-c:a', 'copy', os.path.join(priv, f"{r}_{v['id']}.m4a")])
            os.remove(out); chk['files'].append(rec)
        T[r] = round(time.time() - t1); json.dump({**chk, 'seconds': T}, open(os.path.join(priv, 'check.json'), 'w'), indent=1)
    return {'files': len(chk['files']), 'seconds': T}


def react(cfg, src, priv):
    """A reaction reel from a kit folder: raw files by name, sounds by link, the kit's clean/mix/go scripts, then Drive.
    {"stage":"react","kind":"reel","dir","files":{"talk.mp4":"<Drive name>"},"sounds":[{"id","url"}],"drive_name","folder","crf"}"""
    import requests, shutil
    from course import drive_put
    w = os.path.join(R.WORK, 'w'); d = os.path.join(w, 'kit'); shutil.copytree(os.path.join(R.ROOT, cfg['dir']), d)
    for k, name in cfg['files'].items():
        os.replace(get_named(name), os.path.join(w, k))
    for t in cfg['sounds']:
        r = requests.get(t['url'], headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://pixabay.com/'}, timeout=120)
        r.raise_for_status(); open(os.path.join(w, t['id'] + '.snd'), 'wb').write(r.content)
    if cfg.get('matte'):
        r = requests.get(RVM_URL, timeout=300); r.raise_for_status(); open(os.path.join(w, 'rvm.onnx'), 'wb').write(r.content)
    env = {**os.environ, 'ENG': R.ROOT, 'W': w}
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=d, env=env, check=True, capture_output=True, text=True).stdout
    run('clean.py', os.path.join(w, 'talk.mp4'), 'clean.wav'); rep = run('edl.py')
    if 'cuts on the voice: []' not in rep:
        raise RuntimeError('a cut lands on the voice')
    run('mix.py'); out = os.path.join(d, 'out.mp4'); run('go.py', str(cfg.get('scale', 1)), out)
    frames = round(float(run('-c', 'import edl;print(edl.DUR)')) * 30)
    chk = {'packets': packets(out), 'want': frames, 'mb': round(os.path.getsize(out) / 1048576)}
    if abs(chk['packets'] - frames) > 1:
        raise RuntimeError(f'frame count is off: {chk}')
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-vf', 'scale=540:-2', '-c:v', 'libx264', '-crf', '25', '-preset', 'fast', '-c:a', 'aac', '-b:a', '160k', os.path.join(priv, 'reel.mp4')])
    for t in cfg.get('stills', []):
        R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(t), '-i', out, '-frames:v', '1', '-q:v', '2', os.path.join(priv, f'still{t}.jpg')])
    if not cfg.get('dry'):
        chk['drive_file'] = drive_put(out, cfg['drive_name'], cfg['folder']); chk['replaced'] = trash_older(cfg['drive_name'], cfg['folder'], chk['drive_file'])
    json.dump(chk, open(os.path.join(priv, 'check.json'), 'w'), indent=1)
    return {'mb': chk['mb']}


def trash_older(name, folder, keep):
    """Move earlier versions of a finished file (same name, same folder) to the bin, once the new one is safely there."""
    import requests
    from course import drive_token
    tok, fid = drive_token(folder); h = {'Authorization': 'Bearer ' + tok}; q = name.replace("'", "\\'")
    r = requests.get('https://www.googleapis.com/drive/v3/files', headers=h, params={'q': f"name='{q}' and '{fid}' in parents and trashed=false", 'fields': 'files(id)'}, timeout=60)
    r.raise_for_status(); ids = [x['id'] for x in r.json()['files']]
    if keep not in ids:
        return 0
    for i in ids:
        if i != keep:
            requests.patch(f'https://www.googleapis.com/drive/v3/files/{i}', headers=h, json={'trashed': True}, timeout=60).raise_for_status()
    return len(ids) - 1


def subfolder(cfg, src, priv):
    """{"stage":"subfolder","sub":"Spares","files":[{"folder":"...","name":"..."}]}: move finished files into a folder inside their own folder. Nothing is copied or deleted."""
    import requests
    from course import drive_token
    api = 'https://www.googleapis.com/drive/v3/files'; esc = lambda x: x.replace("'", "\\'"); plan = []; subs = {}
    for f in cfg['files']:   # find every file before moving any
        tok, fid = drive_token(f['folder']); h = {'Authorization': 'Bearer ' + tok}
        def ls(q):
            r = requests.get(api, headers=h, params={'q': q + ' and trashed=false', 'fields': 'files(id,name)', 'pageSize': 200}, timeout=60); r.raise_for_status(); return r.json()['files']
        got = ls(f"name='{esc(f['name'])}' and '{fid}' in parents")
        if len(got) != 1:
            raise RuntimeError(f"{len(got)} files called {f['name']} in {f['folder']}")
        plan.append((f, h, fid, got[0]['id']))
    for f, h, fid, x in plan:
        if fid not in subs:
            r = requests.get(api, headers=h, params={'q': f"name='{esc(cfg['sub'])}' and '{fid}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false", 'fields': 'files(id)'}, timeout=60); r.raise_for_status(); have = r.json()['files']
            if not have:
                r = requests.post(api, headers=h, json={'name': cfg['sub'], 'parents': [fid], 'mimeType': 'application/vnd.google-apps.folder'}, timeout=60); r.raise_for_status(); have = [r.json()]
            subs[fid] = have[0]['id']
        requests.patch(f'{api}/{x}', headers=h, params={'addParents': subs[fid], 'removeParents': fid, 'fields': 'id,parents'}, timeout=60).raise_for_status()
    out = {}
    for f, h, fid, x in plan:
        for k, i in ((f['folder'], fid), (f['folder'] + '/' + cfg['sub'], subs[fid])):
            if k not in out:
                r = requests.get(api, headers=h, params={'q': f"'{i}' in parents and trashed=false", 'fields': 'files(id,name)', 'pageSize': 200}, timeout=60); r.raise_for_status(); out[k] = sorted((y['name'], y['id']) for y in r.json()['files'])
    json.dump({'subs': subs, 'now': out}, open(os.path.join(priv, 'folders.json'), 'w'), indent=1)
    return {'moved': len(plan)}


def rename(cfg, src, priv):
    """{"stage":"rename","files":[{"folder":"...","from":"...","to":"..."}]}: new names for finished files, same links."""
    import requests
    from course import drive_token
    out = []
    for f in cfg['files']:
        tok, fid = drive_token(f['folder']); h = {'Authorization': 'Bearer ' + tok}; q = f['from'].replace("'", "\\'")
        r = requests.get('https://www.googleapis.com/drive/v3/files', headers=h, params={'q': f"name='{q}' and '{fid}' in parents and trashed=false", 'fields': 'files(id)'}, timeout=60)
        r.raise_for_status(); ids = [x['id'] for x in r.json()['files']]
        if len(ids) != 1:
            raise RuntimeError(f"{len(ids)} files called {f['from']} in {f['folder']}")
        p = requests.patch(f'https://www.googleapis.com/drive/v3/files/{ids[0]}', headers=h, json={'name': f['to']}, timeout=60); p.raise_for_status()
        out.append(p.json()['name'])
    json.dump(out, open(os.path.join(priv, 'renamed.json'), 'w'))
    return {'renamed': len(out)}


def seal(priv, outdir, pub='longcap/results.pub.pem'):
    """tar the results, encrypt with a one-off AES key, and wrap that key with the public key."""
    key = os.path.join(R.WORK, 'aes.key')
    open(key, 'w').write(os.urandom(32).hex())
    tar = os.path.join(R.WORK, 'results.tar')
    R.sh(['tar', '-cf', tar, '-C', priv, '.'])
    R.sh(['openssl', 'enc', '-aes-256-cbc', '-pbkdf2', '-in', tar, '-out', os.path.join(outdir, 'results.enc'), '-pass', f'file:{key}'])
    R.sh(['openssl', 'pkeyutl', '-encrypt', '-pubin', '-inkey', os.path.join(R.ROOT, pub), '-in', key,
          '-out', os.path.join(outdir, 'results.key')])
    enc = os.path.join(outdir, 'results.enc')
    if os.path.getsize(enc) > 90 * 1024 * 1024:   # GitHub refuses files over 100 MB: join with cat results.enc.*
        R.sh(['split', '-b', '90M', enc, enc + '.'])
        os.remove(enc)


def main(path):
    cfg = json.load(open(path))
    outdir = os.path.join(R.OUT, 'longcap-' + os.path.basename(path)[:-5])
    priv = os.path.join(R.WORK, 'priv')
    os.makedirs(outdir, exist_ok=True); os.makedirs(priv, exist_ok=True)
    st = {'stage': cfg['stage'], 'ok': False}
    try:
        os.makedirs(R.WORK, exist_ok=True)
        src = get_named(cfg['source_name']) if cfg.get('source_name') else R.get_video(cfg['drive_id']) if cfg.get('drive_id') else None
        st.update({'analyze': analyze, 'render': render, 'frames': frames, 'cut': cut, 'watch': watch, 'broll': broll, 'browse': browse, 'hear': hear, 'tags': tags, 'takes': takes, 'full': full, 'reel': reel, 'react': react, 'sound': sound, 'rename': rename, 'subfolder': subfolder, 'images': images}[cfg['stage']](cfg, src, priv))
        seal(priv, outdir, cfg.get('pub', 'longcap/results.pub.pem'))
        st['ok'] = True
    except Exception as e:
        traceback.print_exc()
        st['error'] = f'{type(e).__name__}: {e}'[:400]
    json.dump(st, open(os.path.join(outdir, 'status.json'), 'w'), indent=1)
    sys.exit(0 if st['ok'] else 1)


if __name__ == '__main__':
    main(sys.argv[1])
