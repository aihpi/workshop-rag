"""Tests for RAG I: the app helper offline, the gateway calls of the notebooks with a key.

`marimo export` never presses a run button, so it cannot show that the model calls
behind the buttons work. The gateway tests here make those calls directly. They are
skipped when no OPENAI_API_KEY is set. From the notebooks/ directory:

    uv run pytest tests/test_w1.py
"""

import ast
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragkit import w1_app
from ragkit.config import API_BASE_URL, W1_CHAT_MODEL

TEMPLATES = ['01_echo.py', '01_chat.py', '02_inspector.py', '03_search.py', '04_rag.py', '05_together.py']
needs_key = pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='no OPENAI_API_KEY')


def _t(de, en):
    return en


_t.lang = 'en'


@pytest.mark.parametrize('name', TEMPLATES)
def test_templates_parse(name):
    ast.parse(w1_app.template(name))


@pytest.mark.parametrize('name', TEMPLATES)
def test_templates_read_models_with_defaults(name):
    code = w1_app.template(name)
    assert 'os.environ["CHAT_MODEL"]' not in code and 'os.environ["EMBED_MODEL"]' not in code
    assert 'LLM_API_KEY' not in code and 'LLM_BASE_URL' not in code


def test_app_env_has_gateway_and_models():
    env = w1_app.app_env()
    assert env['OPENAI_API_BASE'] == API_BASE_URL
    assert env['CHAT_MODEL'] and env['EMBED_MODEL']


def test_saved_md_only_for_its_editor():
    assert w1_app.saved_md(_t, None, '01_echo.py') == ''
    assert w1_app.saved_md(_t, {'name': '01_chat.py', 'status': 'running'}, '01_echo.py') == ''
    note = w1_app.saved_md(_t, {'name': '01_echo.py', 'status': 'started'}, '01_echo.py')
    assert w1_app.URL in note and 'starting' in note
    assert 'restarting' in w1_app.saved_md(_t, {'name': '01_echo.py', 'status': 'restarted'}, '01_echo.py')


def test_saved_md_reports_a_port_conflict():
    note = w1_app.saved_md(_t, {'name': '01_echo.py', 'status': 'conflict'}, '01_echo.py')
    assert 'port 8000 is taken' in note and w1_app.URL not in note
    assert 'TRY' not in w1_app.saved_md(_t, {'name': '01_echo.py', 'status': 'conflict'}, '01_echo.py', then='TRY')
    assert w1_app.saved_md(_t, {'name': '01_echo.py', 'status': 'running'}, '01_echo.py', then='TRY').endswith('TRY')


def test_port_owner_tells_a_foreign_server_from_chainlit(monkeypatch):
    """A web server on the port that is not Chainlit counts as 'other', so start() does not claim it."""
    import http.server
    import threading

    class Page(http.server.BaseHTTPRequestHandler):
        body = b'<html><title>Something else</title></html>'

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(self.body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(('127.0.0.1', 0), Page)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(w1_app, 'PORT', port)
    monkeypatch.setattr(w1_app, 'URL', f'http://localhost:{port}')
    try:
        assert w1_app.port_owner() == 'other'
        assert w1_app.start() == 'conflict'
        Page.body = b'<html><meta property="og:url" content="https://github.com/Chainlit/chainlit"></html>'
        assert w1_app.port_owner() == 'chainlit'
    finally:
        server.shutdown()


def test_quote_marks_every_line():
    assert w1_app.quote('a\nb') == '> a\n> b'


@needs_key
def test_gateway_chat():
    from openai import OpenAI

    llm = OpenAI(base_url=API_BASE_URL, api_key=os.environ['OPENAI_API_KEY'])
    reply = llm.chat.completions.create(model=W1_CHAT_MODEL, messages=[{'role': 'user', 'content': 'Say hello in one word.'}])
    assert reply.choices[0].message.content.strip()
