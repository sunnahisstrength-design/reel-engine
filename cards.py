#!/usr/bin/env python3
"""Text cards drawn as HTML and screenshotted with headless Chrome into a transparent 1080x1920 PNG."""
import html as _html, os, shutil, subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.environ.get('FONT_DIR', os.path.join(ROOT, 'fonts'))

BASE = """<!doctype html><html><head><meta charset="utf-8"><style>
@font-face{{font-family:Inter;font-weight:700;src:url('file://{fd}/inter-latin-700-normal.woff')}}
@font-face{{font-family:Inter;font-weight:800;src:url('file://{fd}/inter-latin-800-normal.woff')}}
@font-face{{font-family:Inter;font-weight:800;font-style:italic;src:url('file://{fd}/inter-latin-800-italic.woff')}}
html,body{{margin:0;width:{w}px;height:{h}px;background:transparent;overflow:hidden;font-family:Inter,sans-serif}}
.card{{position:absolute;left:50%;top:{y}%;transform:translate(-50%,-50%);max-width:{maxw}px;padding:36px 44px;border-radius:28px;
  background:{bg};color:{fg};font-weight:800;font-size:{size}px;line-height:1.18;text-align:center;box-shadow:0 14px 40px rgba(0,0,0,.25)}}
{css}
</style></head><body>{body}</body></html>"""


def chrome():
    for n in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'):
        if shutil.which(n):
            return n
    raise RuntimeError('headless Chrome not found on this runner')


def card_png(it, path, W=1080, H=1920, work='/tmp/reel'):
    """it: {"html": "<div class=card>..</div>", "css": ".."} or {"text": "..", "bg": "#fff", "fg": "#111", "size": 64, "y": 45}."""
    body = it.get('html') or ('<div class="card">' + _html.escape(it.get('text', '')).replace('\n', '<br>') + '</div>')
    doc = BASE.format(fd=FONT_DIR, w=W, h=H, y=float(it.get('y', 45)), maxw=int(W * float(it.get('w', 82)) / 100),
                      bg=it.get('bg', '#ffffff'), fg=it.get('fg', '#111111'), size=int(it.get('size', 64)), css=it.get('css', ''), body=body)
    os.makedirs(work, exist_ok=True)
    src = os.path.join(work, os.path.basename(path) + '.html')
    open(src, 'w').write(doc)
    subprocess.run([chrome(), '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars', '--force-device-scale-factor=1',
                    '--default-background-color=00000000', f'--window-size={W},{H}', '--virtual-time-budget=1500',
                    f'--screenshot={os.path.abspath(path)}', 'file://' + src], check=True, capture_output=True, timeout=120)
    return path
