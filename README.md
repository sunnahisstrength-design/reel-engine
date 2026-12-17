# reel-engine

Cloud video editing engine (GitHub Actions). Claude writes job files; the workflows cut, caption, render and deliver to Google Drive.

- Short-form: commit `jobs/<id>.json` (see render.py) — workflow `reel.yml`.
- Long-form: commit `course/<name>.json` (see course.py, cutter.py) — workflow `course.yml`.
- Results: branch `out`, folder `<id>/` (status.json, words.json, final.mp4).
- Repo secrets: `GEMINI_API_KEY`, `DRIVE_UPLOAD_URL` (Google Apps Script web app that saves into Drive).

## Matching a reference (added Dec 2026)
Add `ref_url` (Instagram / TikTok / YouTube) or `ref_drive_id` to a job.
- `step: "ref"` (no `drive_id` needed) or `step: "transcribe"`: downloads the reference (yt-dlp / gdown), Gemini watches it with sound,
  earshot lists its sound events. Writes `out/<id>/ref.json` (style log + `suggest`: captions, hook look, zoom rhythm, SFX per beat).
- `step: "render"` extra fields:
  - `ref_style`: the `suggest` block from ref.json (if missing and `ref_url` is set, the reference is analysed again).
  - `zooms: [{s, e, scale, kind}]` (source seconds; kind `punch-in` or `slow-push`) and/or `zoom_auto: {every_s, scale, kind}`.
  - `sfx: "auto"` (placed on the same beats as the reference: hook, item pop, zoom, transition, text-in) or a list
    `[{t: output seconds, tag: "whoosh"}]`. `beats: [{t: source seconds, on: "emphasis"}]` adds beats by hand.
  - `items` can hold `{type: "card", text | html, css, s, e, y}`: text cards drawn as HTML by headless Chrome.
  - `lufs` (default -14; final mix is normalised there), `listen` (default true), `deliver_anyway` (default false).
- Listening check: Gemini listens to every finished edit; if it flags repeats, stumbles or cut-off endings the Drive delivery is held
  and `status.json` lists the issues.
- Music: only tracks Numaan supplies. Nothing is ripped from a reference.

## SFX library
`sfx/<tag>/*.wav` + `sfx/index.json` (CLAP tags from `laion/clap-htsat-unfused`, licence, creator, source for attribution).
Fill it with the `sfx` workflow (Actions → sfx → Run workflow) or by committing `sfx/fetch.json` `{"tags": [...], "per_tag": 5}`.
Needs repo secrets `OPENVERSE_CLIENT_ID` and `OPENVERSE_CLIENT_SECRET`. Only CC0 / public-domain / CC BY files are taken.

Public repo note: secrets stay private, but `jobs/*.json` and the `out` branch (transcripts, Drive links) are public.
