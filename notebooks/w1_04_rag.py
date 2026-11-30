# ruff: noqa: PLR1711, B018  marimo cells end with an explicit return and render a bare expression

import marimo

__generated_with = "0.24.0"
app = marimo.App(
    width="medium",
    app_title="Antworten mit Quellenangabe",
    css_file="ragkit/theme.css",
    html_head_file="ragkit/head.html",
)


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Header; SECTIONS_MARKER makes every H2 section collapsible (script in ragkit/head.html)
    mo.Html(theme.header_html(
        t('Antworten mit Quellenangabe', 'Answers with citations'),
        t('RAG I, Notebook 4 von 5, etwa 11 Minuten. Das Modell antwortet aus den gefundenen Chunks, nennt Datei und Seite, und ein zweiter Modellaufruf prüft jede Aussage.',
          'RAG I, notebook 4 of 5, about 11 minutes. The model answers from the chunks the search found, names file and page, and a second model call checks every claim.'),
    ) + theme.SECTIONS_MARKER)
    return


@app.cell(hide_code=True)
def _():
    import json
    import os  # the key comes from the environment, which ragkit.config filled from notebooks/.env
    import re

    import marimo as mo
    from openai import OpenAI
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from ragkit import i18n, theme, w1_app
    from ragkit.config import API_BASE_URL, W1_CHAT_MODEL, W1_EMBED_MODEL
    from ragkit.w1_app import INDEX_PATH
    return (API_BASE_URL, Distance, INDEX_PATH, OpenAI, PointStruct, QdrantClient, VectorParams,
            W1_CHAT_MODEL, W1_EMBED_MODEL, i18n, json, mo, os, re, theme, w1_app)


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
def _(mo):
    # What this notebook remembers between cells; a new answer clears both verdicts
    get_rag, set_rag = mo.state(None)  # {'limit', 'answer', 'hits', 'context'} after "Ask with context"
    get_judge, set_judge = mo.state(None)  # the judge's verdict on that answer
    get_voted_judge, set_voted_judge = mo.state(None)  # the judge's verdict on notebook 1's answer
    get_saved, set_saved = mo.state(None)  # {'name': template, 'started': bool} after a save
    return get_judge, get_rag, get_saved, get_voted_judge, set_judge, set_rag, set_saved, set_voted_judge


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t(
            'Jetzt treffen sich die beiden Hälften: Die Suche holt die besten Chunks (**Retrieval**), sie kommen mit in den Prompt (**Augmentation**), und das Modell schreibt aus diesem Text eine Antwort (**Generation**).',
            'Now the two halves meet: **retrieve** the best chunks, **augment** the prompt with them, and let the model **generate** an answer from that text.',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("rag-prompt", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Der Prompt: Regeln, die fünf nummerierten Chunks und die Frage gehen an das LLM',
                    'The prompt: rules, the five numbered chunks and the question go to the LLM') + '">'),
    ])
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Legend of the three box types, above the first section and outside every section
    mo.Html(theme.box_legend(t))
    return


@app.cell(hide_code=True)
def _(INDEX_PATH, mo, t, theme, w1_app):
    mo.vstack([
        mo.md(t('## Die Paper laden', '## Load the papers')),
        mo.md(t('Zuerst dasselbe wie in Notebook 3: Das Notebook lädt den Index in Qdrant und definiert `search()`.',
                'First the same setup as in notebook 3: load the index into Qdrant and define `search()`.')),
        mo.md(w1_app.status_md(t)),
        mo.md('') if INDEX_PATH.exists() else theme.frame(t('Der Index fehlt', 'The index is missing'), t(
            f'Notebook 3 schreibt ihn nach `{INDEX_PATH}`. Führen Sie zuerst Notebook 3 aus und laden Sie dann diese Seite neu.',
            f'Notebook 3 writes it to `{INDEX_PATH}`. Run notebook 3 first, then reload this page.')),
    ])
    return


@app.cell(hide_code=True)
def _(API_BASE_URL, Distance, INDEX_PATH, OpenAI, PointStruct, QdrantClient, VectorParams, W1_CHAT_MODEL,
      W1_EMBED_MODEL, json, mo, os):
    CHAT_MODEL, EMBED_MODEL = W1_CHAT_MODEL, W1_EMBED_MODEL  # gemma-4-31b and octen-embedding-8b, unless notebooks/.env names others
    llm = OpenAI(base_url=API_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", ""))

    mo.stop(not INDEX_PATH.exists())  # notebook 3 writes the index; without it there is nothing to search
    chunks = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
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


    def search(question, limit=5):
        """Return the `limit` chunks closest to the question, each with its score and payload."""
        vector = llm.embeddings.create(model=EMBED_MODEL, input=[question]).data[0].embedding
        return db.query_points("papers", query=vector, limit=limit).points


    mo.show_code()
    return CHAT_MODEL, llm, search


@app.cell(hide_code=True)
def _(mo, t):
    QUESTION = "In Kage et al. (2018), what were the lifetime-encoded beads loaded with, and which lifetimes did they have?"
    mo.vstack([
        mo.md(t('## Die Frage mit Kontext', '## The question with context')),
        mo.md(t('Die Frage aus Notebook 1, diesmal mit Kontext. Vergleichen Sie die Antwort mit der von dort.',
                'The question from notebook 1, this time with context. Compare the answer with what you got there.')),
        mo.md(f'> *{QUESTION}*'),
        mo.md(t('Die Funktion sucht die passenden Chunks, nummeriert sie und schickt sie mit Regeln und Frage an das Modell:',
                'The function searches for the matching chunks, numbers them, and sends them to the model with the rules and the question:')),
    ])
    return (QUESTION,)


@app.cell(hide_code=True)
def _(CHAT_MODEL, llm, mo, search):
    SYSTEM_PROMPT = (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say that you don't know. "
        "After each statement, cite the context it comes from as [1], [2], …"
    )


    def ask_with_context(question, limit=5):
        """Search, number the hits as context, and let the model answer from them."""
        hits = search(question, limit=limit)
        # Number the chunks [1] to [5], so the model can cite them.
        context = "\n\n".join(f"[{number}] {hit.payload['text']}" for number, hit in enumerate(hits, start=1))
        reply = llm.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        return reply.choices[0].message.content, hits, context


    mo.show_code()
    return (ask_with_context,)


@app.cell(hide_code=True)
def _(mo, t, theme):
    ui_limit = mo.ui.dropdown({'2': 2, '5': 5, '10': 10}, value='5', label=t('Chunks im Kontext', 'Chunks in the context'))
    ui_ask = mo.ui.run_button(label=theme.cta_label(t('Mit Kontext fragen', 'Ask with context')))
    mo.hstack([ui_limit, ui_ask], justify='start', align='center', gap=2)
    return ui_ask, ui_limit


@app.cell(hide_code=True)
def _(QUESTION, ask_with_context, mo, set_judge, set_rag, set_voted_judge, t, ui_ask, ui_limit):
    mo.stop(not ui_ask.value)
    set_judge(None)  # both verdicts belong to the previous answer and its chunks
    set_voted_judge(None)
    with mo.status.spinner(title=t('Suchen und antworten ...', 'Searching and answering ...')):
        try:
            _answer, _hits, _context = ask_with_context(QUESTION, limit=ui_limit.value)
            set_rag({'limit': ui_limit.value, 'answer': _answer, 'hits': _hits, 'context': _context})
        except Exception as error:  # noqa: BLE001 - show any gateway problem instead of a traceback
            set_rag({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(get_rag, mo, t, w1_app):
    _r = get_rag()
    if _r is None:
        _out = mo.md('')
    elif 'error' in _r:
        _out = mo.md(t(f'**Das hat nicht geklappt:** {_r["error"]}\n\nPrüfen Sie die Tabelle oben.',
                       f'**That did not work:** {_r["error"]}\n\nCheck the table above.'))
    else:
        _out = mo.vstack([
            mo.md(t(f'Die Antwort aus {_r["limit"]} Chunks:', f'The answer from {_r["limit"]} chunks:')),
            mo.md(w1_app.quote(_r['answer'])),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t('## Quellenangaben', '## Citations')),
        mo.md(t(
            'Die Chunks im Kontext sind nummeriert, bei fünf Chunks von `[1]` bis `[5]`, und der Prompt verlangt, dass das Modell diese Nummern zitiert. Ein regulärer Ausdruck findet sie in der Antwort, und jede Nummer führt zurück zu einem Suchtreffer, der seine Datei und Seite kennt.',
            'The chunks in the context are numbered, `[1]` to `[5]` for five chunks, and the prompt asks the model to cite those numbers. A regular expression finds them in the answer, and each number leads back to a search hit, which knows its file and page.',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("citations", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Das [1] in der Antwort führt zum ersten Suchtreffer, dessen Payload Datei und Seite nennt',
                    'The [1] in the answer leads to the first search hit, whose payload names the file and page') + '">'),
    ])
    return


@app.cell(hide_code=True)
def _(mo, re):
    def citations(answer, hits):
        """The file and page behind every [n] in the answer, as (n, source, page)."""
        found = []
        # Find every [n] in the answer (each number once, in order); [n] is the n-th search hit.
        for number in sorted({int(match) for match in re.findall(r"\[(\d+)\]", answer)}):
            if 1 <= number <= len(hits):
                found.append((number, hits[number - 1].payload["source"], hits[number - 1].payload["page"]))
        return found


    mo.show_code()
    return (citations,)


@app.cell(hide_code=True)
def _(citations, get_rag, mo, t):
    _r = get_rag()
    if _r is None or 'error' in _r:
        _out = mo.md(t('Fragen Sie oben zuerst mit Kontext, dann stehen hier die Quellen der Antwort.',
                       'Ask with context above first; the sources of the answer then appear here.'))
    else:
        _found = citations(_r['answer'], _r['hits'])
        if _found:
            _out = mo.md(f'| | {t("Datei", "File")} | {t("Seite", "Page")} |\n|:---|:---|:---|\n'
                         + '\n'.join(f'| [{_n}] | `{_source}` | {_page} |' for _n, _source, _page in _found))
        else:
            _out = mo.md(t('Die Antwort zitiert keinen der Chunks.', 'The answer cites none of the chunks.'))
    _out
    return


@app.cell(hide_code=True)
def _(mo, t):
    mo.vstack([
        mo.md(t('## Ist die Antwort gut?', '## Is the answer any good?')),
        mo.md(t(
            'Bisher haben Sie Antworten nach Augenmaß beurteilt. **Faithfulness** (Treue zur Quelle) macht daraus eine Zahl: Ein zweiter Modellaufruf, der *Richter*, zerlegt die Antwort in einzelne Aussagen und prüft jede an den Chunks.',
            'So far you judged answers by eye. **Faithfulness** turns that into a number: a second model call, the *judge*, splits the answer into claims and checks each one against the chunks.',
        )),
        mo.md(t('`faithfulness = belegte Aussagen ÷ alle Aussagen`', '`faithfulness = supported claims ÷ all claims`')),
        mo.md(t('Sie braucht keine von Hand geschriebene richtige Antwort, nur die Antwort und die Chunks, aus denen sie entstand.',
                'It needs no hand-written correct answer, only the answer and the chunks it was built from.')),
    ])
    return


@app.cell(hide_code=True)
def _(CHAT_MODEL, json, llm, mo):
    JUDGE = (
        "Split the answer into its individual factual claims. For each claim, decide whether the context supports it. "
        'Reply with JSON only, in this form: {"claims": [{"claim": "...", "supported": true}]}'
    )


    def faithfulness(answer, context):
        """The judged claims of the answer, and the share of them the context supports."""
        reply = llm.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": JUDGE},
                {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
            ],
            response_format={"type": "json_object"},
        )
        claims = json.loads(reply.choices[0].message.content)["claims"]
        if not claims:  # "I don't know" makes no claims, so there is nothing to check
            return claims, None
        return claims, round(sum(claim["supported"] for claim in claims) / len(claims), 2)  # True counts as 1


    mo.show_code()
    return (faithfulness,)


@app.cell(hide_code=True)
def _():
    def verdict_md(t, result):
        """Markdown of a judge result: one line per claim with ✓ or ✗, then the score."""
        if result is None:
            return ''
        if 'missing' in result:
            return t('Fragen Sie oben zuerst mit Kontext. Der Richter braucht die Chunks, an denen er prüft.',
                     'Ask with context above first. The judge needs the chunks to check against.')
        if 'error' in result:
            return t(f'**Das hat nicht geklappt:** {result["error"]}', f'**That did not work:** {result["error"]}')
        lines = '\n'.join(f'- {"✓" if claim["supported"] else "✗"} {claim["claim"]}' for claim in result['claims'])
        if result['score'] is None:
            return t('Die Antwort macht keine Aussagen, also gibt es nichts zu prüfen.',
                     'The answer makes no claims, so there is nothing to check.')
        supported = sum(claim['supported'] for claim in result['claims'])
        return lines + t(
            f'\n\n**Faithfulness: {t.num(result["score"])}** ({supported} von {len(result["claims"])} Aussagen belegt, geprüft an {result["limit"]} Chunks)',
            f'\n\n**Faithfulness: {t.num(result["score"])}** ({supported} of {len(result["claims"])} claims supported, checked against {result["limit"]} chunks)')
    return (verdict_md,)


@app.cell(hide_code=True)
def _(mo, t, theme):
    ui_judge = mo.ui.run_button(label=theme.cta_label(t('Diese Antwort bewerten', 'Judge this answer')))
    ui_judge
    return (ui_judge,)


@app.cell(hide_code=True)
def _(faithfulness, get_rag, mo, set_judge, t, ui_judge):
    mo.stop(not ui_judge.value)
    _r = get_rag()
    if _r is None or 'error' in _r:
        set_judge({'missing': True})
    else:
        with mo.status.spinner(title=t('Der Richter prüft jede Aussage ...', 'The judge checks every claim ...')):
            try:
                _claims, _score = faithfulness(_r['answer'], _r['context'])
                set_judge({'limit': _r['limit'], 'claims': _claims, 'score': _score})
            except Exception as error:  # noqa: BLE001 - show any gateway or JSON problem instead of a traceback
                set_judge({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(get_judge, mo, t, verdict_md):
    mo.md(verdict_md(t, get_judge()))
    return


@app.cell(hide_code=True)
def _(mo, t, theme, w1_app):
    # The answer notebook 1 saved, and what the participant decided about it there
    VOTED = w1_app.ANSWER_PATH.read_text(encoding='utf-8') if w1_app.ANSWER_PATH.exists() else None
    _vote = w1_app.VOTE_PATH.read_text(encoding='utf-8').strip() if w1_app.VOTE_PATH.exists() else None
    _choices = {'yes': t('Ja, so wie sie ist', 'Yes, as it is'),
                'check': t('Ja, nach kurzer Prüfung', 'Yes, after a quick check'),
                'no': t('Nein', 'No')}
    ui_judge_voted = mo.ui.run_button(label=theme.cta_label(t('Ihre Antwort aus Notebook 1 bewerten', 'Judge your answer from notebook 1')))
    if VOTED is None:
        _body = [mo.md(t(
            'Notebook 1 hat noch keine Antwort gespeichert. Öffnen Sie Notebook 1, klicken Sie dort auf **Frage stellen** und laden Sie danach diese Seite neu.',
            'Notebook 1 has not saved an answer yet. Open notebook 1, click **Ask the question** there, then reload this page.'))]
    else:
        _body = [
            mo.md(w1_app.quote(VOTED)),
            mo.md(t(f'Sie haben gewählt: **{_choices[_vote]}** (auf die Frage "Würden Sie sich auf diese Antwort verlassen?").',
                    f'You chose: **{_choices[_vote]}** (asked "Would you rely on this answer?").') if _vote in _choices
                  else t('In Notebook 1 haben Sie nicht abgestimmt.', 'You did not vote in notebook 1.')),
            ui_judge_voted,
        ]
    mo.vstack([
        mo.md(t('## Ihre Antwort aus Notebook 1', '## Your answer from notebook 1')),
        mo.md(t('Jetzt die Antwort, über die Sie in Notebook 1 abgestimmt haben. Notebook 1 hat sie gespeichert. Der Richter prüft sie an denselben Chunks wie oben.',
                'Now the answer you voted on in notebook 1, which it saved, judged against the same chunks as above.')),
        *_body,
    ])
    return VOTED, ui_judge_voted


@app.cell(hide_code=True)
def _(VOTED, faithfulness, get_rag, mo, set_voted_judge, t, ui_judge_voted):
    mo.stop(not ui_judge_voted.value or VOTED is None)
    _r = get_rag()
    if _r is None or 'error' in _r:
        set_voted_judge({'missing': True})
    else:
        with mo.status.spinner(title=t('Der Richter prüft jede Aussage ...', 'The judge checks every claim ...')):
            try:
                _claims, _score = faithfulness(VOTED, _r['context'])
                set_voted_judge({'limit': _r['limit'], 'claims': _claims, 'score': _score})
            except Exception as error:  # noqa: BLE001 - show any gateway or JSON problem instead of a traceback
                set_voted_judge({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(get_voted_judge, mo, t, verdict_md):
    mo.md(verdict_md(t, get_voted_judge()))
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    mo.vstack([
        mo.md(t('### Würden Sie sich noch darauf verlassen?', '### Would you still rely on it?')),
        mo.md(t('Sehen Sie sich die ✗-Zeilen an. Das konnten Sie in Notebook 1 beim Abstimmen nicht sehen.',
                "Look at the ✗ lines. That is what you couldn't see in notebook 1, when you voted.")),
        mo.md(t(
            '✗ heißt *von diesen Chunks nicht belegt*. Meist ist das ein erfundenes Detail. Aber auch eine wahre Aussage, die die Suche nicht gefunden hat, bekommt ✗. Klicken Sie die Quelle an, bevor Sie eine Aussage für falsch erklären.',
            "✗ means *not backed by these chunks*. Usually that is an invented detail, but a true claim the search didn't find gets ✗ too. Click the source before you call a claim wrong.",
        )),
        theme.frame(t('Hinweis', 'Note'), t(
            'Der Richter ist auch ein Sprachmodell. Nehmen Sie die Bewertung als starken Hinweis, nicht als Urteil. Das vollständige Template berechnet für jede Antwort die Faithfulness und eine zweite Bewertung, die *Relevanz* (geht die Antwort auf die Frage ein?), und lässt Sie Konfigurationen vergleichen.',
            'The judge is a language model too, so treat the score as a strong hint, not a verdict. The full template computes faithfulness and a second score, *relevance* (does the answer address the question?), for every answer, and lets you compare configurations.',
        )),
    ])
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    editor, ui_save = w1_app.app_editor(mo, '04_rag.py', t, min_height=620)
    mo.vstack([
        mo.md(t('## Der antwortende Bot in Chainlit', '## The answering bot in Chainlit')),
        mo.md(t(
            'Alles aus diesem Notebook in einer App:\n\n'
            '- Die Suche läuft in einem `cl.Step`, den Sie im Chat aufklappen, um zu sehen, was gefunden wurde.\n'
            '- Nur Frage und Antwort kommen in den Verlauf. Der Kontext wird jedes Mal neu geholt.\n'
            '- Jedes zitierte `[n]` wird zu einem `cl.Pdf`-Link, der das Paper auf der richtigen Seite öffnet.',
            'Everything from this notebook in one app:\n\n'
            '- The search runs inside a `cl.Step`, which you can unfold in the chat to see what was found.\n'
            '- Only the question and the answer go into the history. The context is fetched fresh every time.\n'
            '- Every cited `[n]` becomes a `cl.Pdf` link that opens the paper at the right page.',
        )),
        editor,
        ui_save,
    ])
    return editor, ui_save


@app.cell(hide_code=True)
def _(editor, mo, set_saved, ui_save, w1_app):
    mo.stop(not ui_save.value)
    set_saved({'name': '04_rag.py', 'started': w1_app.save_app(editor.value)})
    return


@app.cell(hide_code=True)
def _(QUESTION, get_saved, mo, t, w1_app):
    _note = w1_app.saved_md(t, get_saved(), '04_rag.py')
    mo.md(_note + t('\n\nStellen Sie dem Bot die Frage von oben:', '\n\nAsk the bot the question from above:')
          + f'\n\n> *{QUESTION}*\n\n'
          + t('Klicken Sie dann eine Quelle an und klappen Sie den Suchschritt auf.',
              'Then click a source and unfold the search step.') if _note else '')
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    TASK_ORDER = ['context']
    _solutions = mo.accordion({t('Lösungen (erst selbst probieren)', 'Solutions (try first)'): mo.md(t(
        '**Wie viel Kontext?** Mit weniger Chunks fehlen der Antwort oft Details, etwa die Lebensdauern, und trotzdem kann die Bewertung 1,0 sein: Alles Gesagte ist belegt, es fehlt nur etwas. Die Bewertung prüft, was gesagt wurde, nicht was fehlt.\n\n'
        '**Streng oder nicht?** Löschen Sie den Satz aus `SYSTEM_PROMPT`, speichern Sie und beginnen Sie einen neuen Chat.\n\n'
        '**Die Belege zeigen.** Im Suchschritt von `on_message`:\n\n'
        '```python\n        step.output = "\\n\\n".join(\n'
        '            f"**[{number}] {hit.payload[\'source\']}, p. {hit.payload[\'page\']}** ({hit.score:.2f})\\n\\n{hit.payload[\'text\']}"\n'
        '            for number, hit in enumerate(hits, start=1)\n        )\n```\n\n'
        '**Folgefragen.** Eine neue Funktion, die `on_message` als Erstes aufruft:\n\n',
        '**How much context?** With fewer chunks the answer often lacks details, such as the lifetimes, and can still score 1.0: everything it said is backed, something is only missing. The score checks what was said, not what is missing.\n\n'
        '**Strict or not?** Delete the sentence from `SYSTEM_PROMPT`, save, and start a new chat.\n\n'
        '**Show the evidence.** In the search step of `on_message`:\n\n'
        '```python\n        step.output = "\\n\\n".join(\n'
        '            f"**[{number}] {hit.payload[\'source\']}, p. {hit.payload[\'page\']}** ({hit.score:.2f})\\n\\n{hit.payload[\'text\']}"\n'
        '            for number, hit in enumerate(hits, start=1)\n        )\n```\n\n'
        '**Follow-up questions.** A new function, called first thing in `on_message`:\n\n',
    ) + (
        '```python\nasync def standalone(question, history):\n'
        '    if len(history) < 2:  # only the system prompt: nothing to refer back to\n'
        '        return question\n'
        '    conversation = "\\n".join(f"{turn[\'role\']}: {turn[\'content\']}" for turn in history[1:])  # skip the system prompt\n'
        '    response = await llm.chat.completions.create(\n'
        '        model=CHAT_MODEL,\n'
        '        messages=[{"role": "user", "content": (\n'
        '            f"Conversation so far:\\n{conversation}\\n\\n"\n'
        '            "Rewrite this follow-up question so it can be understood without the conversation. "\n'
        '            f"Reply with the question only.\\n\\nFollow-up: {question}"\n'
        '        )}],\n    )\n'
        '    return response.choices[0].message.content\n\n\n'
        '@cl.on_message\nasync def on_message(message: cl.Message):\n'
        '    query = await standalone(message.content, cl.user_session.get("history"))\n'
        '    async with cl.Step(name=f"Search: {query}", type="retrieval") as step:\n'
        '        hits = await search(query)\n'
        '        ...\n```'
    ))})
    mo.vstack([
        mo.md(t('## Sie sind dran', '## Your turn')),
        theme.numbered_task(t, TASK_ORDER, 'context', t('Wie viel Kontext?', 'How much context?'), [
            t('Wählen Sie oben bei "Chunks im Kontext" die 2 und klicken Sie auf "Mit Kontext fragen".',
              'Pick 2 under "Chunks in the context" above and click "Ask with context".'),
            t('Klicken Sie auf "Diese Antwort bewerten".', 'Click "Judge this answer".'),
            t('Vergleichen Sie mit Antwort und Bewertung bei 5 Chunks: Ist die Antwort so vollständig? Ist die Bewertung niedriger? Probieren Sie auch 10.',
              'Compare with the answer and score you got with 5 chunks: is it as complete? Is the score lower? Try 10 as well.'),
        ], ''),
        *t.full([
            mo.md(t('Die Zusatzaufgaben ändern die App im Editor oben. Klicken Sie danach auf "In app.py speichern und starten" und probieren Sie Ihre Änderung unter http://localhost:8000 aus.',
                    'The extra tasks change the app in the editor above. Click "Save to app.py and start" afterwards, then try your change at http://localhost:8000.')),
            theme.numbered_task(t, TASK_ORDER, 'extra', t('Streng oder nicht?', 'Strict or not?'), [
                t('Entfernen Sie aus SYSTEM_PROMPT den Satz "If the context does not contain the answer, say that you don\'t know." und fragen Sie den Bot: What is the capital of France?',
                  'Remove "If the context does not contain the answer, say that you don\'t know." from SYSTEM_PROMPT and ask the bot: What is the capital of France?'),
                t('Setzen Sie den Satz danach wieder ein. Welches Verhalten wollen Sie für Ihre eigenen Dokumente, und warum?',
                  'Then put it back. Which behavior do you want for your own documents, and why?'),
            ], ''),
            theme.numbered_task(t, TASK_ORDER, 'extra', t('Die Belege zeigen', 'Show the evidence'), [
                t('Lassen Sie den Suchschritt den Text jedes Chunks zeigen, nicht nur Datei und Seite, damit Sie die Antwort selbst daran prüfen können.',
                  'Make the search step show the text of every chunk, not only file and page, so you can check the answer against it yourself.'),
            ], ''),
            theme.numbered_task(t, TASK_ORDER, 'extra', t('Folgefragen', 'Follow-up questions'), [
                t('Fragen Sie den Bot: What were the lifetime-encoded beads in Kage et al. loaded with? Danach: And which lifetimes did they have?',
                  'Ask the bot: What were the lifetime-encoded beads in Kage et al. loaded with? Then: And which lifetimes did they have?'),
                t('Die zweite Suche sieht nur die zweite Frage, und die sagt nicht, wer "they" ist.',
                  'The second search only sees the second question, which doesn\'t say what "they" are.'),
                t('Reparieren Sie das: Lassen Sie das LLM die Frage vor der Suche so umschreiben, dass sie ohne das Gespräch verständlich ist, und suchen Sie damit.',
                  'Fix it: before searching, let the LLM rewrite the question so it makes sense without the conversation, and search with that.'),
            ], ''),
        ], []),
        mo.md(t('Wenn die Zeit um ist, machen wir gemeinsam weiter, auch wenn Zusatzaufgaben offen sind.',
                'When the time is up, we move on together, even if extra tasks are still open.')),
        _solutions,
    ])
    return


@app.cell(hide_code=True)
def _(mo, t):
    mo.vstack([
        mo.md(t('## Häufige Fragen', '## Questions people ask')),
        mo.accordion({
            t('Warum bekam die Antwort ohne das Paper nicht 0?', 'Why did the answer without the paper not score 0?'): mo.md(t(
                'Ein Teil kann stimmen: Die Beads enthielten tatsächlich Quantenpunkte. Der Richter zeigt Ihnen, welcher Teil, Aussage für Aussage.',
                'Part of it can be right: the beads did contain quantum dots. The judge tells you which part, claim by claim.')),
            t('Streng oder nicht: Was soll ich nehmen?', 'Strict or not: which should I use?'): mo.md(t(
                'Wenn eine falsche Antwort teuer ist (ein Laborbericht, eine Entscheidung), behalten Sie "say that you don\'t know". Eine ehrliche Lücke kostet Sie eine Suche, ein erfundener Wert kostet Sie viel mehr.',
                'When a wrong answer is costly (a lab report, a decision), keep "say that you don\'t know". An honest gap costs you a search; an invented value costs you much more.')),
            t('Wie viele Chunks soll ich holen?', 'How many chunks should I retrieve?'): mo.md(t(
                'Weniger Chunks halten die Antworten fokussiert, können aber Fakten verpassen. Mehr Chunks kosten Zeit und können das Modell ablenken. Fünf sind ein üblicher Start. Messen Sie an Ihren eigenen Fragen.',
                'Fewer chunks keep answers focused but can miss facts; more chunks cost time and can distract the model. Five is a common start. Measure on your own questions.')),
            t('Der Richter ist dasselbe Modell wie das antwortende. Ist das ein Problem?', 'The judge is the same model as the one answering. Is that a problem?'): mo.md(t(
                'Das kann es sein. Nehmen Sie die Bewertung als starken Hinweis, nicht als Urteil, und nehmen Sie ein anderes Modell als Richter, wenn es darauf ankommt.',
                'It can be. Treat the score as a strong hint, not a verdict, and use a different judge model when it matters.')),
            t('Warum nicht alle PDFs in den Prompt?', 'Why not put all the PDFs into the prompt?'): mo.md(t(
                'Modelle mit langem Kontextfenster nehmen viel Text auf, aber dann bezahlt jede Frage für jede Seite, in Zeit und Kosten. Seitenangaben funktionieren nur, wenn Sie jede Seite selbst markieren. Und eine Sammlung von 200 Papern ist größer als jedes Kontextfenster. Retrieval schickt nur die fünf Chunks, auf die es ankommt, und jeder kennt seine Datei und Seite.',
                'Models with long context windows can take a lot of text, but every question would then pay for every page, in time and cost. Page citations only work if you mark every page yourself. And a collection of 200 papers is larger than any context window. Retrieval sends only the five chunks that matter, and each one knows its file and page.')),
        }),
    ])
    return


if __name__ == "__main__":
    app.run()
