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
    assert w1_app.saved_md(_t, {'name': '01_chat.py', 'started': False}, '01_echo.py') == ''
    note = w1_app.saved_md(_t, {'name': '01_echo.py', 'started': True}, '01_echo.py')
    assert w1_app.URL in note and 'starting' in note


def test_quote_marks_every_line():
    assert w1_app.quote('a\nb') == '> a\n> b'


@needs_key
def test_gateway_chat():
    from openai import OpenAI

    llm = OpenAI(base_url=API_BASE_URL, api_key=os.environ['OPENAI_API_KEY'])
    reply = llm.chat.completions.create(model=W1_CHAT_MODEL, messages=[{'role': 'user', 'content': 'Say hello in one word.'}])
    assert reply.choices[0].message.content.strip()
