# CLAUDE.md

## Project

FinScribe is a single Google Colab notebook ([fin-scribe.ipynb](fin-scribe.ipynb)) that transcribes Thai
speech from `.mp3` files into `.txt` files using the Typhoon Whisper model
(`typhoon-ai/typhoon-whisper-large-v3`) via the Hugging Face `transformers` ASR pipeline.

User flow: upload mp3 with a button → transcription starts automatically → download button(s) appear for
the resulting `.txt` (plus a `.zip` when there are 2+ results).

There is no other source code — the notebook *is* the product.

## Runtime environment

- Runs on a **Google Colab GPU runtime** (L4 preferred, T4 works). Notebook metadata sets
  `accelerator: GPU`, `gpuType: L4`.
- Colab provides `ffmpeg`/`ffprobe` (used by the pipeline to decode mp3 and by `audio_duration`),
  `google.colab.files`, and ipywidgets (Colab ships ipywidgets 7; code must also work on 8).
- The dev container / codespace has **no GPU and no Colab** — do not try to run the model here.
  Validate changes statically (see below) and leave real runs to the user in Colab.

## Notebook structure

1. Colab badge (links to `blob/main/fin-scribe.ipynb` — keep in sync if the file is renamed)
2. Intro + usage instructions (Thai)
3. `!nvidia-smi` — GPU check
4. `!pip -q install -U transformers accelerate`
5. Model load — creates global `asr` once (`if "asr" not in globals()`), fp16 on GPU, `chunk_length_s=30`
6. UI cell — widgets + transcription logic:
   - `FileUpload` (`.mp3`, multiple) → saved to `/content/inputs/` → `process()` → `/content/outputs/<name>.txt`
   - "ถอดเสียงไฟล์ใน inputs/" button: transcribes mp3s placed in `/content/inputs` that have no `.txt`
     yet (workaround for large files that choke the upload widget)
   - "ใส่ timestamp" checkbox: lines become `[HH:MM:SS - HH:MM:SS] text`; otherwise one chunk per line
   - Download: Colab-native `google.colab.files.download()` button (run inside the `dl_out` Output
     widget) plus a base64 data-URI "ลิงก์สำรอง" fallback; outside Colab only the data-URI link is shown
   - `generate_kwargs={"language": "th", "task": "transcribe"}`, `BATCH_SIZE = 8` (lower on OOM)

## Conventions

- User-facing text (markdown cells, widget labels, status messages) is **Thai**; code comments are English.
- Keep the model-load cell separate from the UI cell so re-running the UI doesn't reload the model.
- Support both ipywidgets 7 (`FileUpload.value` is a dict) and 8 (tuple of dicts) — see
  `uploaded_items()` / `reset_upload()`.
- Commit the notebook with **outputs cleared** and `execution_count: null`.
- When editing the `.ipynb`, edit the JSON carefully (or regenerate cells with a script) and preserve the
  top-level `metadata` (Colab GPU settings).

## Validating changes

```bash
# schema check
python3 -c "import nbformat; nbformat.validate(nbformat.read('fin-scribe.ipynb', as_version=4)); print('valid')"
# syntax check of code cells (skips ! shell cells)
python3 -c "
import json, ast
for c in json.load(open('fin-scribe.ipynb'))['cells']:
    s = ''.join(c['source'])
    if c['cell_type'] == 'code' and not s.startswith('!'): ast.parse(s)
print('ok')"
```

For logic changes in the UI cell, smoke-test it in a venv with `ipywidgets` installed by `exec`-ing the
cell source with a fake `asr` callable that returns `{"text": ..., "chunks": [{"text": ..., "timestamp": (start, end)}]}`.
