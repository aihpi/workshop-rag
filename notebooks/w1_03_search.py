# ruff: noqa: PLR1711, B018  marimo cells end with an explicit return and render a bare expression

import marimo

__generated_with = "0.24.0"
app = marimo.App(
    width="medium",
    app_title="Suchen",
    css_file="ragkit/theme.css",
    html_head_file="ragkit/head.html",
)


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Header; SECTIONS_MARKER makes every H2 section collapsible (script in ragkit/head.html)
    mo.Html(theme.header_html(
        t('Suchen', 'Search'),
        t('RAG I, Notebook 3 von 5, etwa 8 Minuten. Sie verwandeln Texte in Vektoren, finden die Chunks, die zu einer Frage passen, und bauen eine Suchmaschine.',
          'RAG I, notebook 3 of 5, about 8 minutes. You turn texts into vectors, find the chunks that match a question and build a search engine.'),
    ) + theme.SECTIONS_MARKER)
    return


@app.cell(hide_code=True)
def _():
    import json
    import os  # the key comes from the environment, which ragkit.config filled from notebooks/.env

    import marimo as mo
    from openai import OpenAI

    from ragkit import i18n, theme, w1_app
    from ragkit.config import API_BASE_URL, W1_EMBED_MODEL
    return API_BASE_URL, OpenAI, W1_EMBED_MODEL, i18n, json, mo, os, theme, w1_app


@app.cell(hide_code=True)
def _(i18n, mo):
    # Language and scope, preset from `-- --lang en --short` or `?lang=en&short=1`
    ui_lang, ui_scope = i18n.switches(mo)
    mo.hstack([ui_lang, ui_scope], justify='start', gap=3)
    return ui_lang, ui_scope


@app.cell(hide_code=True)
def _(i18n, ui_lang, ui_scope):
    t = i18n.T(ui_lang.value, ui_scope.value)
    return (t,)


@app.cell(hide_code=True)
def _(json, mo, w1_app):
    # What this notebook remembers between cells; an index from an earlier run is loaded right away
    get_sims, set_sims = mo.state(None)  # the sentence comparison, or {'error'}
    get_index, set_index = mo.state(
        {'chunks': json.loads(w1_app.INDEX_PATH.read_text(encoding='utf-8')), 'loaded': True}
        if w1_app.index_ready() else None)  # vectors of another embedding model would not fit
    get_hits, set_hits = mo.state(None)  # the last search, or {'error'}
    get_saved, set_saved = mo.state(None)  # {'name': template, 'status': w1_app.start() status} after a save
    return get_hits, get_index, get_saved, get_sims, set_hits, set_index, set_saved, set_sims


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t(
            'Ein **Embedding** verwandelt einen Text in eine lange Liste von Zahlen, einen Vektor, sodass Texte mit ähnlicher *Bedeutung* ähnliche Vektoren bekommen, auch wenn sie kein Wort gemeinsam haben. `similarity()` unten misst den Winkel zwischen zwei Vektoren: 1 heißt dieselbe Richtung, 0 heißt ohne Bezug. Verschiedene Sätze kommen selten nahe an 1. Vergleichen Sie die Werte deshalb miteinander, nicht mit 1.',
            'An **embedding** turns a text into a long list of numbers, a vector, so that texts with similar *meaning* get similar vectors, even when they share no words. `similarity()` below measures the angle between two vectors: 1 means the same direction, 0 means unrelated. Different sentences rarely come near 1, so compare scores with each other, not with 1.',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("embeddings", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Zwei Sätze über Katzen zeigen in dieselbe Richtung, ein Satz über Umsatz zeigt woandershin',
                    'Two sentences about cats point the same way, a sentence about revenue points elsewhere') + '">'),
    ])
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Legend of the three box types, above the first section and outside every section
    mo.Html(theme.box_legend(t))
    return


@app.cell(hide_code=True)
def _(mo, t):
    mo.vstack([
        mo.md(t('## Sätze vergleichen', '## Compare sentences')),
        mo.md(t(
            'Das Embedding-Modell läuft auf dem Gateway, wie das Chatmodell in Notebook 1. `embed()` schickt eine Liste von Texten und bekommt einen Vektor pro Text zurück, `similarity()` vergleicht zwei davon.',
            'The embedding model runs on the gateway, like the chat model in notebook 1. `embed()` sends a list of texts and gets one vector per text back; `similarity()` compares two of them.',
        )),
    ])
    return


@app.cell(hide_code=True)
def _(API_BASE_URL, OpenAI, W1_EMBED_MODEL, mo, os):
    import numpy as np

    EMBED_MODEL = W1_EMBED_MODEL  # octen-embedding-8b, unless notebooks/.env names another model
    llm = OpenAI(base_url=API_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", ""))


    def embed(texts):
        """One vector per text, in the same order."""
        response = llm.embeddings.create(model=EMBED_MODEL, input=texts)
        return [item.embedding for item in response.data]


    def similarity(vector_a, vector_b):
        """Cosine similarity: the cosine of the angle between two vectors, 1 for the same direction."""
        vector_a, vector_b = np.array(vector_a), np.array(vector_b)
        # The dot product (@) divided by both lengths, so only the direction counts, not the length.
        return vector_a @ vector_b / (np.linalg.norm(vector_a) * np.linalg.norm(vector_b))


    mo.show_code()
    return embed, similarity


@app.cell(hide_code=True)
def _(mo, t, theme):
    ui_sentences = [
        mo.ui.text(value=text, label=label, full_width=True)
        for label, text in (('A', 'The cat sits on the mat.'),
                            ('B', 'A kitten is resting on a rug.'),
                            ('C', 'Quarterly revenue grew by four percent.'))
    ]
    ui_compare = mo.ui.run_button(label=theme.cta_label(t('Vergleichen', 'Compare')))
    mo.vstack([
        mo.md(t('Probieren Sie eigene Sätze aus: Ändern Sie einen Satz und klicken Sie auf **Vergleichen**.',
                'Try your own sentences: change one and click **Compare**.')),
        *ui_sentences,
        ui_compare,
    ])
    return ui_compare, ui_sentences


@app.cell(hide_code=True)
def _(embed, mo, set_sims, similarity, t, ui_compare, ui_sentences):
    mo.stop(not ui_compare.value)
    with mo.status.spinner(title=t('Das Modell bettet die Sätze ein ...', 'The model is embedding the sentences ...')):
        try:
            _texts = [box.value for box in ui_sentences]
            _vectors = embed(_texts)
            set_sims({
                'size': len(_vectors[0]),
                'pairs': [(a, b, float(similarity(_vectors[a], _vectors[b]))) for a, b in ((0, 1), (0, 2), (1, 2))],
                'texts': _texts,
            })
        except Exception as error:  # noqa: BLE001 - show any gateway problem instead of a traceback
            set_sims({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(get_sims, mo, t, theme):
    _r = get_sims()
    if _r is None:
        _out = mo.md('')
    elif 'error' in _r:
        _out = mo.md(t(f'**Das hat nicht geklappt:** {_r["error"]}', f'**That did not work:** {_r["error"]}'))
    else:
        _names = 'ABC'
        _rows = '\n'.join(f'| {_names[a]} und {_names[b]} | {t.num(score, 3)} |' if t.lang == 'de'
                          else f'| {_names[a]} and {_names[b]} | {t.num(score, 3)} |'
                          for a, b, score in _r['pairs'])
        _out = mo.vstack([
            mo.md(t(f'Zahlen pro Vektor: **{_r["size"]}**', f'Numbers per vector: **{_r["size"]}**')),
            mo.md(theme.left(t('| Sätze | Ähnlichkeit |\n|---|---|\n', '| Sentences | Similarity |\n|---|---|\n') + _rows)),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t('## Alle Chunks einbetten', '## Embed all chunks')),
        mo.md(t(
            f'Jetzt betten Sie alle Chunks aus Notebook 2 ein (`work/w1/{w1_app.CHUNKS_PATH.name}`). Alle 206 auf einmal zu schicken ergäbe eine sehr große Anfrage, deshalb schickt der Code 64 auf einmal. Der Knopf speichert die Chunks mit ihren Vektoren in `work/w1/{w1_app.INDEX_PATH.name}`.',
            f'Now embed all chunks from notebook 2 (`work/w1/{w1_app.CHUNKS_PATH.name}`). Sending all 206 at once makes one very large request, so the code sends 64 at a time. The button saves the chunks with their vectors to `work/w1/{w1_app.INDEX_PATH.name}`.',
        )),
    ])
    return


@app.cell(hide_code=True)
def _(embed, mo):
    BATCH_SIZE = 64


    def embed_chunks(chunks, progress=iter):
        """Give every chunk its "vector", 64 chunks per request; `progress` can draw a progress bar."""
        for start in progress(range(0, len(chunks), BATCH_SIZE)):
            batch = chunks[start : start + BATCH_SIZE]
            vectors = embed([item["text"] for item in batch])
            # The reply has one vector per text, in the same order, so zip() pairs every chunk with its own vector.
            for item, vector in zip(batch, vectors):
                item["vector"] = vector
        return chunks


    mo.show_code()
    return (embed_chunks,)


@app.cell(hide_code=True)
def _(get_index, mo, t, theme):
    _done = get_index() is not None and 'chunks' in get_index()
    ui_embed = mo.ui.run_button(label=theme.cta_label(
        t('Noch einmal einbetten', 'Embed again') if _done else t('Alle Chunks einbetten', 'Embed all chunks')))
    ui_embed
    return (ui_embed,)


@app.cell(hide_code=True)
def _(embed_chunks, json, mo, set_index, t, ui_embed, w1_app):
    mo.stop(not ui_embed.value)
    if not w1_app.CHUNKS_PATH.exists():
        set_index(lambda old: {**(old or {}), 'error': t(
            f'`work/w1/{w1_app.CHUNKS_PATH.name}` fehlt. Wandeln Sie zuerst in Notebook 2 die Paper um.',
            f'`work/w1/{w1_app.CHUNKS_PATH.name}` is missing. Convert the papers in notebook 2 first.')})
    else:
        try:
            _chunks = json.loads(w1_app.CHUNKS_PATH.read_text(encoding='utf-8'))
            embed_chunks(_chunks, progress=lambda starts: mo.status.progress_bar(
                starts, title=t('Die Chunks werden eingebettet ...', 'Embedding the chunks ...'), remove_on_exit=True))
            w1_app.write_index(_chunks)  # the chatbot loads this file
            set_index({'chunks': _chunks, 'loaded': False})
        except Exception as error:  # noqa: BLE001 - show any gateway problem instead of a traceback
            _message = str(error)
            set_index(lambda old: {**(old or {}), 'error': _message})  # keep an index loaded before
    return


@app.cell(hide_code=True)
def _(get_index, mo, t, w1_app):
    _r = get_index()
    _file = f'`work/w1/{w1_app.INDEX_PATH.name}`'
    if _r is None and w1_app.INDEX_PATH.exists():
        _out = mo.md(t(f'*{_file} stammt von einem anderen Embedding-Modell: Klicken Sie auf den Knopf, um neu einzubetten.*',
                       f'*{_file} comes from another embedding model: click the button to embed again.*'))
    elif _r is None:
        _out = mo.md(t('*Noch kein Index: Klicken Sie auf den Knopf.*', '*No index yet: click the button.*'))
    elif 'error' in _r:
        _out = mo.md(t(f'**Das hat nicht geklappt:** {_r["error"]}', f'**That did not work:** {_r["error"]}'))
    elif _r['loaded']:
        _out = mo.md(t(f'**{len(_r["chunks"])} Chunks** mit Vektoren aus einem früheren Lauf geladen ({_file}). Sie können direkt weitermachen oder neu einbetten.',
                       f'Loaded **{len(_r["chunks"])} chunks** with vectors from an earlier run ({_file}). You can go on right away or embed again.'))
    else:
        _out = mo.md(t(f'**{len(_r["chunks"])} Chunks** eingebettet und in {_file} gespeichert.',
                       f'**{len(_r["chunks"])} chunks** embedded and saved to {_file}.'))
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t('## Qdrant', '## Qdrant')),
        mo.md(t(
            'Eine Frage mit jedem Chunk einzeln zu vergleichen, funktioniert für 200 Chunks, nicht für Millionen. Eine **Vektordatenbank** speichert Vektoren und findet die nächsten schnell. Wir nutzen [Qdrant](https://qdrant.tech). `":memory:"` lässt Qdrant innerhalb von Python laufen, ohne Installation. In der Praxis läuft es als Server.',
            'Comparing a question with every chunk one by one works for 200 chunks, not for millions. A **vector database** stores vectors and finds the closest ones fast. We use [Qdrant](https://qdrant.tech). `":memory:"` runs it inside Python with nothing to install; in production it runs as a server.',
        )),
        mo.md(t(
            'Eine **Collection** ist wie eine Tabelle. Jeder **Point** ist ein Chunk: sein Vektor plus ein **Payload** mit allem, was wir zurückbekommen wollen (Text, Datei, Seite). `upsert` fügt die Points hinzu, und `query_points` liefert die nächsten. `COSINE` vergleicht nach dem Winkel, wie oben.',
            'A **collection** is like a table. Each **point** is one chunk: its vector, plus a **payload** with everything we want back (text, file, page). `upsert` adds the points, and `query_points` returns the closest ones; `COSINE` compares by angle, as above.',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("qdrant", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Eine Qdrant-Collection: ein Point pro Chunk, jeder mit ID, Vektor und Payload',
                    'A Qdrant collection: one point per chunk, each with id, vector and payload') + '">'),
    ])
    return


@app.cell(hide_code=True)
def _(embed, mo):
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams


    def build_collection(chunks):
        """An in-memory Qdrant with one point per chunk, in a collection called "papers"."""
        db = QdrantClient(":memory:")
        db.create_collection(
            "papers",
            vectors_config=VectorParams(size=len(chunks[0]["vector"]), distance=Distance.COSINE),
        )
        db.upsert(
            "papers",
            # One point per chunk: an id, the vector to search by, and a payload that comes back with every hit.
            points=[
                PointStruct(id=number, vector=item["vector"], payload={field: item[field] for field in ("source", "page", "text")})
                for number, item in enumerate(chunks)
            ],
        )
        return db


    def search(db, question, limit=5):
        """The `limit` chunks closest to the question, best first."""
        return db.query_points("papers", query=embed([question])[0], limit=limit).points


    mo.show_code()
    return build_collection, search


@app.cell(hide_code=True)
def _(build_collection, get_index):
    # The collection follows the index: built again whenever new vectors arrive (a fraction of a second)
    _r = get_index()
    db = build_collection(_r['chunks']) if _r is not None and 'chunks' in _r else None
    return (db,)


@app.cell(hide_code=True)
def _(mo, t, theme):
    ui_question = mo.ui.text(value='What were the lifetime-encoded beads loaded with?',
                             label=t('Frage', 'Question'), full_width=True)
    ui_search = mo.ui.run_button(label=theme.cta_label(t('Suchen', 'Search')))
    mo.vstack([
        mo.md(t('Stellen Sie eine Frage an die drei Paper. Die Frage ist englisch, weil die Paper englisch sind.',
                'Ask the three papers a question.')),
        ui_question,
        ui_search,
    ])
    return ui_question, ui_search


@app.cell(hide_code=True)
def _(db, mo, search, set_hits, t, ui_question, ui_search):
    mo.stop(not ui_search.value)
    if db is None:
        set_hits({'error': t('Betten Sie zuerst oben alle Chunks ein.', 'Embed all chunks above first.')})
    else:
        with mo.status.spinner(title=t('Qdrant sucht ...', 'Qdrant is searching ...')):
            try:
                _hits = search(db, ui_question.value)
                set_hits({'question': ui_question.value, 'hits': [
                    {'score': hit.score, 'source': hit.payload['source'], 'page': hit.payload['page'], 'text': hit.payload['text']}
                    for hit in _hits]})
            except Exception as error:  # noqa: BLE001 - show any gateway problem instead of a traceback
                set_hits({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(get_hits, mo, t, theme):
    _r = get_hits()
    if _r is None:
        _out = mo.md('')
    elif 'error' in _r:
        _out = mo.md(t(f'**Das hat nicht geklappt:** {_r["error"]}', f'**That did not work:** {_r["error"]}'))
    else:
        def _start(text):
            # the first 150 characters on one line, safe inside a Markdown table
            return text[:150].replace('\n', ' ').replace('|', '\\|') + ' ...'

        def _nowrap(text):
            # keeps the short columns on one line next to the long text column
            return f'<span style="white-space:nowrap">{text}</span>'

        _rows = '\n'.join(
            f'| {_nowrap(t.num(hit["score"], 3))} | {_nowrap(hit["source"].removesuffix(".pdf"))} | {hit["page"]} | {_start(hit["text"])} |'
            for hit in _r['hits'])
        _out = mo.vstack([
            mo.md(t(f'Die {len(_r["hits"])} nächsten Chunks zu *{_r["question"]}*:',
                    f'The {len(_r["hits"])} closest chunks to *{_r["question"]}*:')),
            mo.md(theme.left(t('| Score | Datei | S. | Textanfang |\n|---|---|---|---|\n',
                               '| Score | File | p. | Start of text |\n|---|---|---|---|\n') + _rows)),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    editor, ui_save = w1_app.app_editor(mo, '03_search.py', t, min_height=480)
    mo.vstack([
        mo.md(t('## Eine Suchmaschine in Chainlit', '## A search engine in Chainlit')),
        mo.md(t(
            f'Noch kein LLM: Der Bot zeigt die fünf nächsten Chunks und ihre Scores. Er läuft als eigenes Programm und sieht die Variablen dieses Notebooks nicht. Deshalb lädt er die Chunks mit ihren Vektoren aus `{w1_app.INDEX_PATH.name}` in sein eigenes Qdrant.',
            f'No LLM yet: the bot shows the five closest chunks and their scores. It runs as a separate program, so it can\'t see this notebook\'s variables; it loads the chunks with their vectors from `{w1_app.INDEX_PATH.name}` into its own Qdrant.',
        )),
        editor,
        ui_save,
    ])
    return editor, ui_save


@app.cell(hide_code=True)
def _(editor, mo, set_saved, ui_save, w1_app):
    mo.stop(not ui_save.value)
    set_saved({'name': '03_search.py', 'status': w1_app.save_app(editor.value)})
    return


@app.cell(hide_code=True)
def _(get_saved, mo, t, w1_app):
    mo.md(w1_app.saved_md(t, get_saved(), '03_search.py', then=(
        t(' Stellen Sie ein paar Fragen, auch eine, die die Paper nicht beantworten können, etwa *What is the capital of France?* Die Suche liefert immer etwas: die nächsten Chunks, egal wie weit sie entfernt sind.',
                    ' Ask a few questions, including one the papers can\'t answer, like *What is the capital of France?* Search always returns something: the closest chunks, however far away they are.'))))
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    TASK_ORDER = ['fewer']
    _solutions = mo.accordion({t('Lösungen (erst selbst probieren)', 'Solutions (try first)'): mo.md(t(
        '**Weniger, bessere Treffer.**\n\n'
        '```python\nasync def search(question, limit=3):\n    response = await llm.embeddings.create(model=EMBED_MODEL, input=[question])\n    return db.query_points(\n        "papers", query=response.data[0].embedding, limit=limit,\n        score_threshold=0.3,  # real questions scored 0.45 to 0.76 here, France 0.17\n    ).points\n```\n\n'
        '**Auf Deutsch fragen.** Im Test kam Kage Seite 2 weiterhin zuerst, mit einem Score von 0,52 statt 0,76 für die englische Frage. Das Embedding-Modell bildet beide Sprachen nahe beieinander ab, nur nicht ganz so nahe.',
        '**Fewer, better results.**\n\n'
        '```python\nasync def search(question, limit=3):\n    response = await llm.embeddings.create(model=EMBED_MODEL, input=[question])\n    return db.query_points(\n        "papers", query=response.data[0].embedding, limit=limit,\n        score_threshold=0.3,  # real questions scored 0.45 to 0.76 here, France 0.17\n    ).points\n```\n\n'
        '**Ask in German.** In testing, Kage page 2 still came first, with a score of 0.52 instead of 0.76 for the English question. The embedding model maps both languages close together, just not as close.',
    ))})
    mo.vstack([
        mo.md(t('## Sie sind dran', '## Your turn')),
        theme.numbered_task(t, TASK_ORDER, 'fewer', t('Weniger, bessere Treffer', 'Fewer, better results'), [
            t('Zeigen Sie im Editor oben 3 Treffer statt 5 und lassen Sie die weg, die nicht passen.',
              'In the editor above, show 3 results instead of 5, and leave out the ones that don\'t match.'),
            t('Vergleichen Sie die Scores einer guten Frage mit denen der Frankreich-Frage, wählen Sie einen Schwellenwert dazwischen und übergeben Sie ihn an query_points als score_threshold=.',
              'Compare the scores of a good question and of the France question, pick a cutoff in between, and pass it to query_points as score_threshold=.'),
            t('Klicken Sie auf "In app.py speichern und starten" und fragen Sie noch einmal nach Frankreich.',
              'Click "Save to app.py and start" and ask about France again.'),
        ], t('etwa 3 Minuten', 'about 3 minutes')),
        *t.full([theme.numbered_task(t, TASK_ORDER, 'extra', t('Auf Deutsch fragen', 'Ask in German'), [
            t('Fragen Sie den Bot: Womit waren die Beads bei Kage et al. beladen?',
              'Ask the bot: Womit waren die Beads bei Kage et al. beladen?'),
            t('Die Paper sind englisch. Kommen trotzdem die richtigen Chunks zurück, und mit welchen Scores?',
              'The papers are in English. Do the right chunks still come back, and with what scores?'),
        ], '')], []),
        mo.md(t('Wenn die Zeit um ist, machen wir gemeinsam weiter, auch wenn die Zusatzaufgabe offen ist.',
                'When the time is up, we move on together, even if the extra task is still open.')),
        _solutions,
    ])
    return


if __name__ == "__main__":
    app.run()
