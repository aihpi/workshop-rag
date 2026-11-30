"""Tests for RAG I notebook 4 (answers with citations) and the app paths of notebooks 4 and 5.

The lesson functions are taken from the notebook itself with `app.run()`, so the tests check
the code participants read. Offline, the cell that loads the index and builds the client is
replaced by fakes; the gateway tests run the real cells and need OPENAI_API_KEY and the index
that notebook 3 writes. From the notebooks/ directory:

    uv run pytest tests/test_w1_rag.py
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NOTEBOOKS))

from ragkit import w1_app

needs_key = pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='no OPENAI_API_KEY')
needs_index = pytest.mark.skipif(not w1_app.INDEX_PATH.exists(), reason='no index.json: run notebook 3 first')


def _hit(source, page):
    return SimpleNamespace(payload={'source': source, 'page': page, 'text': f'text of {source} p. {page}'}, score=0.5)


class _FakeLLM:
    """Answers every chat call with a fixed reply and remembers the last request."""

    def __init__(self, content):
        self.content, self.request = content, None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.request = request
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def _offline_defs(llm):
    """Run notebook 4 with the index cell replaced, so nothing reads index.json or calls the gateway."""
    from w1_04_rag import app

    _, defs = app.run(defs={'CHAT_MODEL': 'judge-model', 'EMBED_MODEL': 'embed-model', 'llm': llm,
                            'chunks': [], 'db': None, 'search': lambda question, limit=5: []})
    return defs


@pytest.fixture(scope='module')
def citations():
    return _offline_defs(_FakeLLM('{}'))['citations']


def test_citations_map_numbers_to_hits(citations):
    hits = [_hit('Kage_2018_SciReports.pdf', 2), _hit('Lin_2024_SciReports.pdf', 7), _hit('Kage_2018_SciReports.pdf', 4)]
    answer = 'Quantum dots [3]. Organic dyes [1]. Again [1]. Out of range [9], and [0].'
    assert citations(answer, hits) == [(1, 'Kage_2018_SciReports.pdf', 2), (3, 'Kage_2018_SciReports.pdf', 4)]


def test_citations_empty_without_brackets(citations):
    assert citations("I don't know.", [_hit('a.pdf', 1)]) == []


def test_judge_json_is_parsed():
    reply = {'claims': [{'claim': 'The beads held quantum dots.', 'supported': True},
                        {'claim': 'One lifetime was 25 ns.', 'supported': False}]}
    llm = _FakeLLM(json.dumps(reply))
    claims, score = _offline_defs(llm)['faithfulness']('an answer', '[1] a chunk')
    assert claims == reply['claims'] and score == 0.5
    assert llm.request['model'] == 'judge-model'
    assert llm.request['response_format'] == {'type': 'json_object'}


def test_judge_without_claims_gives_no_score():
    claims, score = _offline_defs(_FakeLLM('{"claims": []}'))['faithfulness']("I don't know.", '[1] a chunk')
    assert claims == [] and score is None


def test_verdict_md_lists_claims_and_score():
    from ragkit.i18n import T

    verdict_md = _offline_defs(_FakeLLM('{}'))['verdict_md']
    result = {'limit': 5, 'score': 0.5, 'claims': [{'claim': 'A', 'supported': True}, {'claim': 'B', 'supported': False}]}
    text = verdict_md(T('de', 'normal'), result)
    assert '✓ A' in text and '✗ B' in text and '0,50' in text and '1 von 2' in text
    assert verdict_md(T('en', 'normal'), None) == ''
    assert 'Ask with context' in verdict_md(T('en', 'normal'), {'missing': True})


@pytest.mark.parametrize('name', ['04_rag.py', '05_together.py'])
def test_app_paths_resolve_from_the_work_dir(name):
    # The apps run in notebooks/work/w1 and read the key and the papers relative to it.
    code = w1_app.template(name)
    assert 'load_dotenv("../../.env")' in code and 'PAPERS = "../../raw_data/papers"' in code
    assert (w1_app.WORK_DIR / '../../.env').resolve() == (NOTEBOOKS / '.env').resolve()
    assert (w1_app.WORK_DIR / '../../raw_data/papers').resolve() == w1_app.PAPERS_DIR.resolve()


@pytest.fixture(scope='module')
def notebook():
    from w1_04_rag import app

    _, defs = app.run()
    return defs


@pytest.fixture(scope='module')
def rag_answer(notebook):
    return notebook['ask_with_context'](notebook['QUESTION'], limit=5)


@needs_key
@needs_index
def test_rag_answer_cites_a_source(notebook, rag_answer):
    answer, hits, _ = rag_answer
    found = notebook['citations'](answer, hits)
    assert len(hits) == 5
    assert found, f'no [n] in the answer: {answer}'
    assert all(source.endswith('.pdf') and page >= 1 for _, source, page in found)


@needs_key
@needs_index
def test_faithfulness_scores_between_0_and_1(notebook, rag_answer):
    answer, _, context = rag_answer
    claims, score = notebook['faithfulness'](answer, context)
    assert claims and all('claim' in claim and 'supported' in claim for claim in claims)
    assert 0 <= score <= 1
