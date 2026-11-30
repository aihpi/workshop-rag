"""The Chainlit chatbot of RAG I (w1 notebooks): paths, the app editor and the server.

Each w1 notebook ends with a Chainlit app. Participants edit it in a code editor
inside the notebook; "Save and start" writes it to `work/w1/app.py` and starts
Chainlit on port 8000 unless it already runs. Chainlit watches the file, so a
second save reloads the chat in the browser by itself.

    editor, ui_save = w1_app.app_editor(mo, '01_chat.py', t)   # one cell, displays both
    mo.stop(not ui_save.value); w1_app.save_app(editor.value)  # next cell

The templates in `w1_apps/` are the starting code of each step; the notebook
files the participants write (`chunks.json`, `index.json`, the voted answer)
also live in `work/w1/`, which is gitignored.
"""

import base64
import socket
import subprocess
import sys
import threading
from functools import cache
from pathlib import Path

from .config import WORKSHOP_DIR

WORK_DIR = WORKSHOP_DIR / 'work' / 'w1'
APPS_DIR = WORKSHOP_DIR / 'w1_apps'
PAPERS_DIR = WORKSHOP_DIR / 'raw_data' / 'papers'

APP_PATH = WORK_DIR / 'app.py'
LOG_PATH = WORK_DIR / 'chainlit.log'
CHUNKS_PATH = WORK_DIR / 'chunks.json'      # written by w1_02, read by w1_03
INDEX_PATH = WORK_DIR / 'index.json'        # chunks with vectors, written by w1_03
ANSWER_PATH = WORK_DIR / 'notebook1_answer.md'  # the answer voted on in w1_01, judged in w1_04
VOTE_PATH = WORK_DIR / 'notebook1_vote.txt'     # what the participant decided about that answer

PORT = 8000
URL = f'http://localhost:{PORT}'


def work_dir() -> Path:
    """`work/w1/`, created on first use."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    return WORK_DIR


@cache
def svg_uri(name: str, lang: str) -> str:
    """A RAG I diagram (public/img/w1_<name>_<lang>.svg) as a data URI.

    marimo serves /public/ only through a service worker, which is not active on the first
    page load (and not at all in some browsers), so a linked diagram can stay empty.
    """
    data = (WORKSHOP_DIR / 'public' / 'img' / f'w1_{name}_{lang}.svg').read_bytes()
    return 'data:image/svg+xml;base64,' + base64.b64encode(data).decode('ascii')


_IMPORT_LOCK = threading.Lock()


def preload_docling() -> None:
    """Import PyTorch, transformers and Docling once per process, one session at a time.

    `marimo run` serves every browser tab of a notebook as a thread in the same process. Two tabs
    that import PyTorch at the same moment break it ("partially initialized module", then
    "RpcBackendOptions already defined" until the server restarts). Under this lock the first
    session imports and the others wait, then find the modules ready in sys.modules.
    """
    with _IMPORT_LOCK:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from docling.chunking import HybridChunker  # noqa: F401
        from docling.document_converter import DocumentConverter  # noqa: F401


def pdf_region_png(pdf_path: Path, page_no: int, bbox, page_height: float, scale: float = 2.0, margin: int = 6) -> bytes:
    """A region of a PDF page as PNG bytes, for showing what Docling found next to the original.

    `bbox` is a Docling bounding box (l, t, r, b in points, origin bottom left), `page_no` counts
    from 1 like Docling's pages. pypdfium2 comes with Docling.
    """
    import io

    import pypdfium2 as pdfium

    image = pdfium.PdfDocument(pdf_path)[page_no - 1].render(scale=scale).to_pil()
    left, right = bbox.l * scale, bbox.r * scale
    top, bottom = (page_height - bbox.t) * scale, (page_height - bbox.b) * scale  # flip to top-left origin
    box = (max(0, left - margin), max(0, top - margin), min(image.width, right + margin), min(image.height, bottom + margin))
    buffer = io.BytesIO()
    image.crop(tuple(int(v) for v in box)).save(buffer, format='PNG')
    return buffer.getvalue()


def template(name: str) -> str:
    """The starting code of one app step, e.g. '01_chat.py'."""
    return (APPS_DIR / name).read_text(encoding='utf-8')


def running() -> bool:
    """True if something already answers on port 8000 (connect_ex returns 0)."""
    with socket.socket() as probe:
        return probe.connect_ex(('127.0.0.1', PORT)) == 0


def start() -> bool:
    """Start Chainlit on `work/w1/app.py` unless it runs; True if it was started now.

    The server runs in its own session, so it outlives the notebook that started it
    and serves every later notebook. `--watch` reloads it whenever app.py changes.
    """
    if running():
        return False
    work_dir()
    if not APP_PATH.exists():  # Chainlit needs a file to run; the echo bot is the first step
        APP_PATH.write_text(template('01_echo.py'), encoding='utf-8')
    with LOG_PATH.open('w') as log:
        subprocess.Popen(
            [sys.executable, '-m', 'chainlit', 'run', 'app.py', '--watch', '--headless', '--port', str(PORT)],
            cwd=WORK_DIR, env=app_env(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    return True


def app_env() -> dict:
    """The environment for the app process: the notebook's, plus the resolved gateway and models.

    An older .env may lack OPENAI_API_BASE, CHAT_MODEL or EMBED_MODEL; the app reads them from
    os.environ, so the defaults from ragkit.config are passed on explicitly.
    """
    import os

    from .config import API_BASE_URL, W1_CHAT_MODEL, W1_EMBED_MODEL

    return {**os.environ, 'OPENAI_API_BASE': API_BASE_URL,
            'CHAT_MODEL': W1_CHAT_MODEL, 'EMBED_MODEL': W1_EMBED_MODEL}


def save_app(code: str) -> bool:
    """Write the app to `work/w1/app.py` and make sure Chainlit runs; True if it was started now."""
    work_dir()
    APP_PATH.write_text(code, encoding='utf-8')
    return start()


def app_editor(mo, name: str, t, min_height: int = 260):
    """A code editor holding the template `name` and its save button, ready to display.

    Returns (editor, button). Display them together, e.g. `mo.vstack([editor, button])`.
    """
    editor = mo.ui.code_editor(value=template(name), language='python', min_height=min_height,
                               label=t(f'Ihre App (Vorlage: w1_apps/{name})', f'Your app (template: w1_apps/{name})'))
    from .theme import cta_label

    button = mo.ui.run_button(label=cta_label(t('In app.py speichern und starten', 'Save to app.py and start')))
    return editor, button


def saved_md(t, saved: dict | None, name: str) -> str:
    """What to do after a save of template `name`; '' before the first save of that editor.

    `saved` is the notebook's state {'name': template, 'started': bool} after `save_app`.
    """
    if not saved or saved['name'] != name:
        return ''
    first = t('Chainlit startet, das dauert beim ersten Mal etwa zehn Sekunden. ',
              'Chainlit is starting; the first time takes about ten seconds. ') if saved['started'] else ''
    return t(f'**Gespeichert.** {first}Öffnen Sie [{URL}]({URL}). Ist der Tab schon offen, lädt er sich von selbst neu; sonst laden Sie ihn neu.',
             f'**Saved.** {first}Open [{URL}]({URL}). If the tab is already open, it reloads by itself; otherwise reload it.')


def status_md(t) -> str:
    """Markdown table: is the key set, which gateway and models the w1 notebooks use."""
    import os

    from .config import API_BASE_URL, ENV_PATH, W1_CHAT_MODEL, W1_EMBED_MODEL

    key = bool(os.getenv('OPENAI_API_KEY'))
    rows = [
        (t('API-Schlüssel', 'API key'), t('gesetzt', 'set') if key else t('fehlt', 'missing'), '✓' if key else '✗'),
        ('Gateway', API_BASE_URL, ''),
        (t('Chatmodell', 'Chat model'), W1_CHAT_MODEL, ''),
        (t('Embedding-Modell', 'Embedding model'), W1_EMBED_MODEL, ''),
    ]
    table = '| | | |\n|:---|:---|:---|\n' + '\n'.join(f'| {a} | `{b}` | {c} |' for a, b, c in rows)
    if not key:
        table += t(f'\n\n> Der Schlüssel fehlt: Kopieren Sie `.env.example` nach `{ENV_PATH}` und tragen Sie ihn bei `OPENAI_API_KEY=` ein. Starten Sie danach das Notebook neu.',
                   f'\n\n> The key is missing: copy `.env.example` to `{ENV_PATH}` and paste it after `OPENAI_API_KEY=`. Then restart the notebook.')
    return table


def quote(text: str) -> str:
    """A model answer as a Markdown quote, so it does not blend into the notebook text.

    marimo's Markdown starts a list only after a blank line, while models often put one
    straight under a sentence; the blank line is added here.
    """
    import re

    item = re.compile(r'\s*([*+-]|\d+[.)])\s')
    out, previous = [], ''
    for line in text.splitlines():
        if item.match(line) and previous.strip() and not item.match(previous):
            out.append('>')
        out.append('> ' + line)
        previous = line
    return '\n'.join(out)


def log_tail(lines: int = 20) -> str:
    """The last lines of the Chainlit log, for when the bot misbehaves."""
    if not LOG_PATH.exists():
        return ''
    return '\n'.join(LOG_PATH.read_text(encoding='utf-8', errors='replace').splitlines()[-lines:])
