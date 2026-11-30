"""Tests for RAG I notebooks 2 and 3: the chunker and the saved files offline, embeddings and search with a key.

`marimo export` never presses a run button, so the conversion, the embedding and the
search behind the buttons never run there. The tests below run the notebook's own
lesson code instead: `chunk()` from w1_02, and `embed()` and `search()` from w1_03
(which loads work/w1/index.json at start). The gateway tests are skipped when no
OPENAI_API_KEY is set. From the notebooks/ directory:

    uv run pytest tests/test_w1_documents_search.py
"""

import ast
import json
import os
import sys
from itertools import pairwise
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NOTEBOOKS))

from ragkit import w1_app

needs_key = pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='no OPENAI_API_KEY')
needs_chunks = pytest.mark.skipif(not w1_app.CHUNKS_PATH.exists(), reason='run notebook 2 first (work/w1/chunks.json)')
needs_index = pytest.mark.skipif(not w1_app.INDEX_PATH.exists(), reason='run notebook 3 first (work/w1/index.json)')
PAPERS = {'Kage_2018_SciReports.pdf', 'Lin_2024_SciReports.pdf', 'Schmidt_2022_SciReports.pdf'}
KAGE_QUESTION = 'What were the lifetime-encoded beads loaded with?'


def _function(notebook: str, name: str):
    """A function defined inside a cell of `notebook`, without running the notebook."""
    tree = ast.parse((NOTEBOOKS / notebook).read_text(encoding='utf-8'))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {}
    exec(compile(ast.Module([node], type_ignores=[]), notebook, 'exec'), scope)  # noqa: S102 - our own notebook
    return scope[name]


@pytest.mark.parametrize('notebook', ['w1_02_documents.py', 'w1_03_search.py'])
def test_every_cell_hides_its_code(notebook):
    tree = ast.parse((NOTEBOOKS / notebook).read_text(encoding='utf-8'))
    cells = [f for f in tree.body if isinstance(f, ast.FunctionDef)]
    assert cells and all(any(isinstance(d, ast.Call) and any(k.arg == 'hide_code' for k in d.keywords)
                             for d in cell.decorator_list) for cell in cells)


@pytest.mark.parametrize(('size', 'pieces'), [(300, 67), (1000, 9), (3000, 3)])
def test_chunk_counts(size, pieces):
    chunk = _function('w1_02_documents.py', 'chunk')
    text = ''.join(chr(ord('a') + i % 26) for i in range(6850))  # as long as Schmidt page 2
    result = chunk(text, size=size)
    assert len(result) == pieces
    assert all(len(piece) == size for piece in result[:-1])
    assert all(a[-200:] == b[:200] for a, b in pairwise(result))  # neighbors share the overlap
    assert result[-1].endswith(text[-1])  # nothing is lost at the end


def test_chunk_short_text_gives_one_piece():
    chunk = _function('w1_02_documents.py', 'chunk')
    assert chunk('short page') == ['short page']


@needs_chunks
def test_chunks_json_fields():
    chunks = json.loads(w1_app.CHUNKS_PATH.read_text(encoding='utf-8'))
    assert 150 <= len(chunks) <= 300  # 206 with Docling's HybridChunker
    assert all(set(item) == {'source', 'page', 'text'} for item in chunks)
    assert {item['source'] for item in chunks} == PAPERS
    assert all(isinstance(item['page'], int) and item['page'] >= 1 and item['text'].strip() for item in chunks)
    table = next(item for item in chunks if item['source'].startswith('Schmidt') and 'Table 1.' in item['text'])
    assert table['page'] == 2  # notebook 2 shows this page as SCHMIDT_TABLE_PAGE


@needs_chunks
@needs_index
def test_index_json_matches_chunks():
    chunks = json.loads(w1_app.CHUNKS_PATH.read_text(encoding='utf-8'))
    index = json.loads(w1_app.INDEX_PATH.read_text(encoding='utf-8'))
    assert [{k: item[k] for k in ('source', 'page', 'text')} for item in index] == chunks
    sizes = {len(item['vector']) for item in index}
    assert len(sizes) == 1 and sizes.pop() >= 256


@pytest.fixture(scope='module')
def search_notebook():
    """The definitions of w1_03 after a plain run: embed(), similarity(), search() and the db from index.json."""
    from w1_03_search import app

    _, defs = app.run()
    return defs


@needs_key
@needs_chunks
def test_embedding_batch_has_4096_dimensions(search_notebook):
    chunks = json.loads(w1_app.CHUNKS_PATH.read_text(encoding='utf-8'))[:64]
    vectors = search_notebook['embed']([item['text'] for item in chunks])
    assert len(vectors) == 64
    assert {len(vector) for vector in vectors} == {4096}


@needs_key
def test_similar_sentences_score_higher(search_notebook):
    cat, kitten, revenue = search_notebook['embed'](['The cat sits on the mat.', 'A kitten is resting on a rug.',
                                                     'Quarterly revenue grew by four percent.'])
    similarity = search_notebook['similarity']
    assert similarity(cat, kitten) > similarity(cat, revenue) + 0.2


@needs_key
@needs_index
def test_search_ranks_kage_first(search_notebook):
    hits = search_notebook['search'](search_notebook['db'], KAGE_QUESTION)
    assert len(hits) == 5
    assert hits[0].payload['source'].startswith('Kage')
    assert hits[0].score > 0.5
