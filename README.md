# reel-engine

Cloud video editing engine (GitHub Actions). Claude writes job files; the workflows cut, caption, render and deliver to Google Drive.

- Short-form: commit `jobs/<id>.json` (see render.py) — workflow `reel.yml`.
- Long-form: commit `course/<name>.json` (see course.py, cutter.py) — workflow `course.yml`.
- Results: branch `out`, folder `<id>/` (status.json, words.json, final.mp4).
- Repo secrets: `GEMINI_API_KEY`, `DRIVE_UPLOAD_URL` (Google Apps Script web app that saves into Drive).
