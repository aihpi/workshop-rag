# ruff: noqa: PLR1711  marimo cells end with an explicit return

import marimo

__generated_with = "0.24.0"
app = marimo.App(
    width="medium",
    app_title="Alles zusammen",
    css_file="ragkit/theme.css",
    html_head_file="ragkit/head.html",
)


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Header; SECTIONS_MARKER makes every H2 section collapsible (script in ragkit/head.html)
    mo.Html(theme.header_html(
        t('Alles zusammen', 'Putting it together'),
        t('RAG I, Notebook 5 von 5, etwa 6 Minuten. Alle Bausteine in einem Chatbot, der auch Ihre eigenen PDFs aufnimmt und jede Antwort bewertet.',
          'RAG I, notebook 5 of 5, about 6 minutes. Every piece in one chatbot, which also takes your own PDFs and scores every answer.'),
    ) + theme.SECTIONS_MARKER)
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo

    from ragkit import i18n, theme, w1_app
    return i18n, mo, theme, w1_app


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
    # What this notebook remembers between cells
    get_saved, set_saved = mo.state(None)  # {'name': template, 'started': bool} after a save
    return get_saved, set_saved


@app.cell(hide_code=True)
def _(mo, t, theme, w1_app):
    mo.vstack([
        mo.md(t('Sie haben jeden Baustein einzeln gebaut. Hier sind alle in einem Chatbot.',
                'You built every piece on its own. Here they are in one chatbot.')),
        mo.Html(f'<img src="{w1_app.svg_uri("overview", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Die zwei Hälften von RAG: die Dokumente einmal vorbereiten und jede Frage beantworten',
                    'The two halves of RAG: preparing the documents once, and answering every question') + '">'),
        mo.md(theme.left(t(
            '| Baustein | Notebook | In der App unten |\n|---|---|---|\n'
            '| Ein PDF mit Docling lesen | 2 | `converter.convert()` in `add_pdf()` |\n'
            '| In Chunks schneiden | 2 | `chunker.chunk()` in `add_pdf()` |\n'
            '| Text in Vektoren verwandeln | 3 | `embed()` |\n'
            '| In Qdrant speichern und suchen | 3 | `store()`, `search()` |\n'
            '| Aus den Chunks antworten | 4 | `SYSTEM_PROMPT`, `on_message()` |\n'
            '| Die Seite zitieren | 4 | das Ende von `on_message()` |\n'
            '| Die Antwort bewerten | 4 | `faithfulness()`, unter jeder Antwort |',
            '| Piece | Notebook | In the app below |\n|---|---|---|\n'
            '| Read a PDF with Docling | 2 | `converter.convert()` in `add_pdf()` |\n'
            '| Cut into chunks | 2 | `chunker.chunk()` in `add_pdf()` |\n'
            '| Turn text into vectors | 3 | `embed()` |\n'
            '| Store and search in Qdrant | 3 | `store()`, `search()` |\n'
            '| Answer from the chunks | 4 | `SYSTEM_PROMPT`, `on_message()` |\n'
            '| Cite the page | 4 | the end of `on_message()` |\n'
            '| Score the answer | 4 | `faithfulness()`, under every answer |',
        ))),
    ])
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Legend of the three box types, above the first section and outside every section
    mo.Html(theme.box_legend(t))
    return


@app.cell(hide_code=True)
def _(mo, t, theme, w1_app):
    editor, ui_save = w1_app.app_editor(mo, '05_together.py', t, min_height=900)
    mo.vstack([
        mo.md(t('## Der ganze Chatbot', '## The whole chatbot')),
        mo.md(t(
            'Die App startet mit den drei Papern aus Notebook 3. Neu ist `add_pdf()`: Hängen Sie ein PDF an eine Nachricht, und die App durchläuft die ganze obere Reihe des Bildes live im Chat: lesen, schneiden, einbetten, speichern. Jeder davon ist ein eigener Schritt, Sie können also zusehen. Unter jeder Antwort steht jetzt ihre Faithfulness-Bewertung: Das ist der Richter aus Notebook 4, eingebaut.',
            "The app starts with the three papers from notebook 3. New is `add_pdf()`: attach a PDF to a message and it runs the whole top row of the picture live, in the chat: read, chunk, embed, store. One step for each, so you can watch it. Under every answer you now see its faithfulness score: that is notebook 4's judge, built in.",
        )),
        mo.md('') if w1_app.INDEX_PATH.exists() else theme.frame(t('Der Index fehlt', 'The index is missing'), t(
            f'Die App lädt die Paper aus `{w1_app.INDEX_PATH}`, und Notebook 3 schreibt diese Datei. Führen Sie zuerst Notebook 3 aus.',
            f'The app loads the papers from `{w1_app.INDEX_PATH}`, which notebook 3 writes. Run notebook 3 first.')),
        editor,
        ui_save,
    ])
    return editor, ui_save


@app.cell(hide_code=True)
def _(editor, mo, set_saved, ui_save, w1_app):
    mo.stop(not ui_save.value)
    set_saved({'name': '05_together.py', 'started': w1_app.save_app(editor.value)})
    return


@app.cell(hide_code=True)
def _(get_saved, mo, t, w1_app):
    _note = w1_app.saved_md(t, get_saved(), '05_together.py')
    mo.md(_note + t(' Fragen Sie nach den Papern: Unter jeder Antwort erscheint die Faithfulness-Bewertung. Hängen Sie dann ein PDF an.',
                    ' Ask about the papers: the faithfulness score appears under every answer. Then attach a PDF.') if _note else '')
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    TASK_ORDER = ['own_document']
    _solutions = mo.accordion({t('Lösungen (erst selbst probieren)', 'Solutions (try first)'): mo.md(t(
        '**Nur mit diesem Dokument chatten.** `from qdrant_client.models import FieldCondition, Filter, MatchValue` oben in der App, dann:\n\n',
        '**Chat with this document only.** `from qdrant_client.models import FieldCondition, Filter, MatchValue` at the top of the app, then:\n\n',
    ) + (
        '```python\n'
        '            await cl.Message(content=f"Added **{file.name}**: {count} chunks. Ask me about it.").send()\n'
        '            cl.user_session.set("document", file.name)\n```\n\n'
        '```python\nasync def search(question, limit=5):\n'
        '    document = cl.user_session.get("document")\n'
        '    # Only points whose payload "source" is this file; no filter until a PDF was attached.\n'
        '    only_this_file = Filter(must=[FieldCondition(key="source", match=MatchValue(value=document))]) if document else None\n'
        '    return db.query_points("papers", query=(await embed([question]))[0], limit=limit, query_filter=only_this_file).points\n```'
    ))})
    mo.vstack([
        mo.md(t('## Sie sind dran', '## Your turn')),
        theme.numbered_task(t, TASK_ORDER, 'own_document', t('Ihr eigenes Dokument', 'Your own document'), [
            t('Hängen Sie im Chat ein eigenes PDF an (ein Handbuch, ein Paper, eine Richtlinie) und fragen Sie danach. Nehmen Sie nur Test- oder öffentliche Dokumente: Ihr PDF geht an das AISC-Gateway in Potsdam.',
              'Attach a PDF of your own in the chat (a manual, a paper, a policy) and ask about it. Use test or public documents only: your PDF goes to the AISC gateway in Potsdam.'),
            t('Klappen Sie die Schritte auf, während es hinzugefügt wird.', "Unfold the steps while it's being added."),
            t('Öffnet die Quelle die richtige Seite? Welche Bewertung bekommen Sie?', 'Does the source open the right page? What score do you get?'),
        ], ''),
        mo.md(t(
            'Ein gescanntes PDF hat keine Textebene. Mit ausgeschalteter OCR liest Docling dann nur Platzhalter für Bilder, und der Bot hat nichts, woraus er antworten kann. Das ist gut zu wissen für Ihre eigene Sammlung.',
            'A scanned PDF has no text layer, and with OCR switched off Docling reads nothing but image placeholders, so the bot has nothing to answer from. Worth knowing about your own collection.',
        )),
        *t.full([
            mo.md(t('Die Zusatzaufgabe ändert die App im Editor oben. Klicken Sie danach auf "In app.py speichern und starten" und probieren Sie Ihre Änderung unter http://localhost:8000 aus.',
                    'The extra task changes the app in the editor above. Click "Save to app.py and start" afterwards, then try your change at http://localhost:8000.')),
            theme.numbered_task(t, TASK_ORDER, 'extra', t('Nur mit diesem Dokument chatten', 'Chat with this document only'), [
                t('Sobald Sie ein PDF anhängen, soll der Bot nur aus diesem PDF antworten, nicht aus den drei Papern.',
                  'Once you attach a PDF, the bot should answer from that PDF only, not from the three papers.'),
                t('Merken Sie sich den Dateinamen mit cl.user_session.set(...), wenn das PDF hinzugefügt wird.',
                  "Remember the file name with cl.user_session.set(...) when it's added."),
                t('Geben Sie search() einen Qdrant-Filter auf source: query_filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=...))]), alle drei aus qdrant_client.models.',
                  'Give search() a Qdrant filter on source: query_filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=...))]), all three from qdrant_client.models.'),
            ], ''),
        ], []),
        mo.md(t('Wenn die Zeit um ist, machen wir gemeinsam weiter, auch wenn die Zusatzaufgabe offen ist.',
                'When the time is up, we move on together, even if the extra task is still open.')),
        _solutions,
    ])
    return


@app.cell(hide_code=True)
def _(mo, t):
    ui_use = mo.ui.text_area(placeholder='...', rows=2, full_width=True,
                             label=t('*Ich würde das nutzen für ...*', "*I'd use this for ...*"))
    ui_risk = mo.ui.text_area(placeholder='...', rows=2, full_width=True,
                              label=t('*Ich erwarte, dass zuerst ... schiefgeht, weil ...*', '*I expect ... to go wrong first, because ...*'))
    mo.vstack([
        mo.md(t('## Bevor Sie einer Antwort vertrauen', '## Before you trust an answer')),
        mo.md(t(
            'Was der Tag gezeigt hat, als Liste zum Mitnehmen:\n\n'
            '1. **Klicken Sie die Quelle an.** Steht auf der Seite, was die Antwort sagt?\n'
            '2. **Eine niedrige Bewertung heißt prüfen.** Sehen Sie sich die Aussagen an, die der Richter mit ✗ markiert hat.\n'
            '3. **Eine hohe Bewertung ist keine vollständige Antwort.** Die Bewertung prüft, was gesagt wurde, nicht was fehlt.\n'
            '4. **Prüfen Sie, was hineinging.** Ein gescanntes PDF liefert keinen Text, und eine Tabelle, die zwischen zwei Chunks geteilt wird, verliert ihre Zeilen.\n'
            '5. **Eine Frage, mehrere Dokumente?** Die Suche findet die ähnlichsten Chunks, nicht alle.\n'
            '6. **Behalten Sie "say that you don\'t know"**, wenn eine falsche Antwort teuer ist.',
            'What today showed, as a list to take home:\n\n'
            '1. **Click the source.** Does the page say what the answer says?\n'
            '2. **A low score means check.** Look at the claims the judge marked ✗.\n'
            '3. **A high score is not a complete answer.** The score checks what was said, not what is missing.\n'
            '4. **Check what went in.** A scanned PDF gives no text, and a table cut between two chunks loses its rows.\n'
            '5. **One question, several documents?** Search finds the closest chunks, not all of them.\n'
            '6. **Keep "say that you don\'t know"** when a wrong answer is costly.',
        )),
        mo.md(t('### Vor der Runde', '### Before the round')),
        mo.md(t('Vervollständigen Sie zwei Sätze für sich. Nichts davon wird gespeichert.',
                'Finish two sentences for yourself. Nothing you type here is stored.')),
        ui_use,
        ui_risk,
    ])
    return


@app.cell(hide_code=True)
def _(mo, t):
    mo.vstack([
        mo.md(t('## Häufige Fragen', '## Questions people ask')),
        mo.accordion({
            t('Wie funktioniert die Bewertung?', 'How does the score work?'): mo.md(t(
                'Das ist `faithfulness()` oben in der App, derselbe Richter wie in Notebook 4, geschrieben mit `await`, damit der Chat nicht einfriert, während er läuft. Ein "Ich weiß es nicht" bekommt keine Bewertung: Es macht keine Aussagen, die der Richter prüfen könnte.',
                'It is `faithfulness()` near the top of the app, the same judge as in notebook 4, written with `await` so the chat doesn\'t freeze while it runs. An "I don\'t know" gets no score: it makes no claims the judge could check.')),
            t('Kann ich mein PDF nach einem Neustart behalten?', 'Can I keep my PDF after a restart?'): mo.md(t(
                'Nicht in dieser App: Qdrant läuft im Arbeitsspeicher und wird bei jedem Start aus `index.json` neu gebaut, auch nach jedem Speichern von `app.py`. Der einfachste Weg: Legen Sie Ihr PDF in den Ordner `notebooks/raw_data/papers/` und führen Sie Notebook 2 und 3 noch einmal aus. Die Sammlung auf der Festplatte zu speichern (`QdrantClient(path=...)`) braucht mehr Änderungen: Die App legt die Sammlung bei jedem Start an und fügt die Paper hinzu.',
                'Not in this app: Qdrant runs in memory and is rebuilt from `index.json` on every start, also after every save of `app.py`. The simplest way: put your PDF into the folder `notebooks/raw_data/papers/` and run notebooks 2 and 3 again. Storing the collection on disk (`QdrantClient(path=...)`) needs more changes: the app creates the collection and adds the papers on every start.')),
            t('Kann ich Modelle wechseln und ihre Bewertungen vergleichen?', 'Can I switch models and compare their scores?'): mo.md(t(
                'Ergänzen Sie ein Auswahlfeld in den Chat-Einstellungen:', 'Add a dropdown to the chat settings:')
                + '\n\n```python\nfrom chainlit.input_widget import Select\n\n\n'
                '@cl.on_chat_start\nasync def on_chat_start():\n'
                '    cl.user_session.set("history", [{"role": "system", "content": SYSTEM_PROMPT}])\n'
                '    await cl.ChatSettings([Select(id="model", label="Model", values=["gemma-4-31b", "gpt-oss-120b"], initial_index=0)]).send()\n\n\n'
                '@cl.on_settings_update\nasync def on_settings_update(settings):\n'
                '    cl.user_session.set("model", settings["model"])\n```\n\n'
                + t('In `on_message` dann: `model=cl.user_session.get("model") or CHAT_MODEL`. Modelle richtig zu vergleichen, über viele Fragen, ist die Aufgabe der Evaluations-App des Templates.',
                    'Then in `on_message`: `model=cl.user_session.get("model") or CHAT_MODEL`. Comparing models properly, over many questions, is what the template\'s evaluation app is for.')),
        }),
    ])
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    _repo = 'https://github.com/aihpi/pilotproject-rag-template'
    mo.vstack([
        mo.md(t('## Wie es weitergeht', '## Where to go from here')),
        mo.md(t(
            f'Das vollständige Template, von dem dieser Workshop abgeleitet ist, [aihpi/pilotproject-rag-template]({_repo}) (`apps/chainlit/`), durchläuft dieselben Schritte, mit Antworten auf die Probleme, die Ihnen heute begegnet sind:',
            f'The full template this workshop is forked from, [aihpi/pilotproject-rag-template]({_repo}) (`apps/chainlit/`), runs the same steps, with answers to the problems you met today:',
        )),
        mo.md(theme.left(t(
            '| Heute | Das Template |\n|---|---|\n'
            '| Nur PDFs | Auch txt, md, csv und json |\n'
            '| Ein Chunker für jede Datei | Ein Chunker pro Datenquelle, festgelegt in einer Konfigurationsdatei |\n'
            '| Qdrant im Arbeitsspeicher, bei jedem Start neu gebaut | Qdrant-Server, einmal befüllt, aktualisiert, wenn sich Dateien ändern |\n'
            f'| Nur Vektorsuche | Hybride Suche: Vektoren plus Stichwortsuche ([Retrieval]({_repo}/blob/main/docs/retrieval.md)) |\n'
            '| `[1]` und ein Dateiname | Zitierformat in der Konfiguration: Titel, Datei, Seite |\n'
            f'| Faithfulness, eine Antwort nach der anderen | Faithfulness und Relevanz für jede Antwort und eine App, die Konfigurationen vergleicht ([Evaluation]({_repo}/blob/main/docs/evaluation.md)) |',
            '| Today | The template |\n|---|---|\n'
            '| PDFs only | Also txt, md, csv and json |\n'
            '| One chunker for every file | A chunker per data source, set in a config file |\n'
            '| Qdrant in memory, rebuilt on every start | Qdrant server, ingested once, updated when files change |\n'
            f'| Vector search only | Hybrid search: vectors plus keyword matching ([retrieval]({_repo}/blob/main/docs/retrieval.md)) |\n'
            '| `[1]` and a file name | Citation format set in the config: title, file, page |\n'
            f'| Faithfulness, one answer at a time | Faithfulness and relevance for every answer, and an app to compare configurations ([evaluation]({_repo}/blob/main/docs/evaluation.md)) |',
        ))),
    ])
    return


if __name__ == "__main__":
    app.run()
