# ruff: noqa: PLR1711, B018  marimo cells end with an explicit return and render a bare expression

import marimo

__generated_with = "0.24.0"
app = marimo.App(
    width="medium",
    app_title="Mit einem LLM sprechen",
    css_file="ragkit/theme.css",
    html_head_file="ragkit/head.html",
)


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Header; SECTIONS_MARKER makes every H2 section collapsible (script in ragkit/head.html)
    mo.Html(theme.header_html(
        t('Mit einem LLM sprechen', 'Talking to an LLM'),
        t('RAG I, Notebook 1 von 5, etwa 6 Minuten. Sie fragen ein Sprachmodell nach einem Paper und bauen Ihren ersten Chatbot.',
          'RAG I, notebook 1 of 5, about 6 minutes. You ask a language model about a paper and build your first chatbot.'),
    ) + theme.SECTIONS_MARKER)
    return


@app.cell(hide_code=True)
def _():
    import os  # the key comes from the environment, which ragkit.config filled from notebooks/.env

    import marimo as mo
    from openai import OpenAI

    from ragkit import i18n, theme, w1_app
    from ragkit.config import API_BASE_URL, W1_CHAT_MODEL
    return API_BASE_URL, OpenAI, W1_CHAT_MODEL, i18n, mo, os, theme, w1_app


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
def _(mo, w1_app):
    # What this notebook remembers between cells; the voted answer also lives on disk for notebook 4
    get_hello, set_hello = mo.state(None)
    get_answer, set_answer = mo.state(
        {'text': w1_app.ANSWER_PATH.read_text(encoding='utf-8')} if w1_app.ANSWER_PATH.exists() else None)
    get_saved, set_saved = mo.state(None)  # {'name': template, 'status': w1_app.start() status} after a save
    return get_answer, get_hello, get_saved, set_answer, set_hello, set_saved


@app.cell(hide_code=True)
def _(mo, t, theme, w1_app):
    mo.vstack([
        mo.md(t(
            'In diesem Workshop bauen Sie einen Chatbot, der Fragen zu drei wissenschaftlichen Papern beantwortet und zu jeder Antwort die Seite zeigt, von der sie stammt. Fünf kurze Notebooks bauen ihn Stück für Stück:\n\n'
            '1. mit einem Sprachmodell chatten *(dieses Notebook)*\n'
            '2. PDFs lesen und in Chunks schneiden\n'
            '3. die Chunks finden, die zu einer Frage passen\n'
            '4. aus diesen Chunks antworten, mit Quellenangaben\n'
            '5. alles zusammen in einem Chatbot',
            'In this workshop you build a chatbot that answers questions about three scientific papers and shows you the page each answer comes from. Five short notebooks build it piece by piece:\n\n'
            '1. chat with a language model *(this notebook)*\n'
            '2. read PDFs and cut them into chunks\n'
            '3. find the chunks that match a question\n'
            '4. answer from those chunks, with citations\n'
            '5. all pieces together in one chatbot',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("overview", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Die zwei Hälften von RAG: die Dokumente einmal vorbereiten und jede Frage beantworten',
                    'The two halves of RAG: preparing the documents once, and answering every question') + '">'),
        mo.md(t(
            '### So steuern die Notebooks den Chatbot\n\n'
            'Bei jedem Chatbot-Schritt steht ein Editor mit dem Code des Bots. Der Knopf **In app.py speichern und starten** schreibt diesen Code in die Datei `app.py`. Ein Chainlit-Server beobachtet die Datei und lädt den Chat neu, sobald sie sich ändert.',
            '### How the notebooks drive the chatbot\n\n'
            'Each chatbot step has an editor with the bot\'s code. The button **Save to app.py and start** writes that code to the file `app.py`. A Chainlit server watches the file and reloads the chat whenever it changes.',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("live-reload", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Der Editor schreibt app.py, Chainlit bemerkt es und lädt den Chat im Browser neu',
                    'The editor writes app.py, Chainlit notices and reloads the chat in the browser') + '">'),
        mo.md(t('Jedes Notebook endet mit einer Aufgabe: kleine Änderungen am Chatbot, die Sie selbst ausprobieren.',
                'Each notebook ends with a task: small changes to the chatbot that you try on your own.')),
    ])
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Legend of the three box types, above the first section and outside every section
    mo.Html(theme.box_legend(t))
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t('## Mit dem Modell verbinden', '## Connect to the model')),
        mo.md(t(
            'Das Notebook liest Ihren Schlüssel aus `notebooks/.env`. Das **Gateway** ist unser Server in Potsdam, auf dem die offenen Modelle laufen. Es spricht dasselbe Format wie die API von OpenAI, deshalb dient das Python-Paket `openai` als Client. Nichts geht an OpenAI.',
            'The notebook reads your key from `notebooks/.env`. The **gateway** is our server in Potsdam that runs the open models. It speaks the same format as OpenAI\'s API, so the `openai` Python package works as the client; nothing goes to OpenAI.',
        )),
        mo.md(w1_app.status_md(t)),
        mo.md(t('Ein Aufruf eines LLM ist eine Liste von Nachrichten hinein und eine Nachricht heraus. Das ist der ganze Code dafür:',
                'An LLM call is a list of messages in, one message out. This is all the code it takes:')),
    ])
    return


@app.cell(hide_code=True)
def _(API_BASE_URL, OpenAI, W1_CHAT_MODEL, mo, os):
    CHAT_MODEL = W1_CHAT_MODEL  # gemma-4-31b, unless notebooks/.env names another model
    llm = OpenAI(base_url=API_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", ""))


    def ask(question):
        """Send one message to the model and return its reply."""
        reply = llm.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": question}],
        )
        return reply.choices[0].message.content


    mo.show_code()
    return (ask,)


@app.cell(hide_code=True)
def _(mo, t, theme):
    ui_hello = mo.ui.run_button(label=theme.cta_label(t('Hallo sagen lassen', 'Ask it to say hello')))
    mo.hstack([ui_hello, mo.md(t('schickt *Say hello in one word.*', 'sends *Say hello in one word.*'))], justify='start', align='center')
    return (ui_hello,)


@app.cell(hide_code=True)
def _(ask, mo, set_hello, t, ui_hello):
    mo.stop(not ui_hello.value)
    with mo.status.spinner(title=t('Das Modell antwortet ...', 'The model is answering ...')):
        try:
            set_hello({'text': ask('Say hello in one word.')})
        except Exception as error:  # noqa: BLE001 - show any gateway problem instead of a traceback
            set_hello({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(get_hello, mo, t, w1_app):
    _r = get_hello()
    if _r is None:
        _out = mo.md('')
    elif 'error' in _r:
        _out = mo.md(t(f'**Das hat nicht geklappt:** {_r["error"]}\n\nPrüfen Sie die Tabelle oben.',
                       f'**That did not work:** {_r["error"]}\n\nCheck the table above.'))
    else:
        _out = mo.md(w1_app.quote(_r['text']))
    _out
    return


@app.cell(hide_code=True)
def _(mo, t):
    QUESTION = "In Kage et al. (2018), what were the lifetime-encoded beads loaded with, and which lifetimes did they have?"
    mo.vstack([
        mo.md(t('## Eine Frage zu einem Paper', '## A question about a paper')),
        mo.md(t(
            'Jetzt eine Frage zu einem Detail aus einem unserer Paper. *Kage et al. (2018)* kommt aus der Bioanalytik, genauer aus der Durchflusszytometrie: Sie zählt winzige Teilchen wie Zellen, während sie an einem Laser vorbeiströmen. Das Paper markiert winzige Kügelchen (Beads) danach, wie lange sie nach einem Lichtblitz leuchten, damit das Gerät sie auseinanderhalten kann. Sie müssen das nicht verstehen, Sie beurteilen nur eine Antwort darüber.',
            '*Kage et al. (2018)* comes from bioanalytics: flow cytometry, which counts tiny particles such as cells as they stream past a laser. The paper tags tiny beads by how long they glow after a flash of light, so the instrument can tell them apart. You don\'t need to understand it: you only judge an answer about it.',
        )),
        mo.md(f'> *{QUESTION}*'),
        mo.md(t('Die Frage ist englisch, weil die Paper englisch sind.', 'The papers are in English, and so is the question.')),
    ])
    return (QUESTION,)


@app.cell(hide_code=True)
def _(get_answer, mo, t, theme):
    ui_ask = mo.ui.run_button(label=theme.cta_label(
        t('Noch einmal fragen', 'Ask again') if get_answer() else t('Frage stellen', 'Ask the question')))
    ui_ask
    return (ui_ask,)


@app.cell(hide_code=True)
def _(QUESTION, ask, mo, set_answer, t, ui_ask, w1_app):
    mo.stop(not ui_ask.value)
    with mo.status.spinner(title=t('Das Modell antwortet ...', 'The model is answering ...')):
        try:
            _answer = ask(QUESTION)
            w1_app.work_dir()
            w1_app.ANSWER_PATH.write_text(_answer, encoding='utf-8')  # notebook 4 checks this answer
            w1_app.VOTE_PATH.unlink(missing_ok=True)  # a vote on the previous answer does not count for this one
            set_answer({'text': _answer})
        except Exception as error:  # noqa: BLE001 - show any gateway problem instead of a traceback
            set_answer({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(get_answer, mo, t):
    get_answer()  # every new answer gets a fresh, empty vote
    ui_vote = mo.ui.radio(
        {t('Ja, so wie sie ist', 'Yes, as it is'): 'yes',
         t('Ja, nach kurzer Prüfung', 'Yes, after a quick check'): 'check',
         t('Nein', 'No'): 'no'},
        label=t('**Würden Sie sich auf diese Antwort verlassen?**', '**Would you rely on this answer?**'),
    )
    return (ui_vote,)


@app.cell(hide_code=True)
def _(get_answer, mo, t, ui_vote, w1_app):
    _r = get_answer()
    if _r is None:
        _out = mo.md(t('Stellen Sie zuerst die Frage.', 'Ask the question first.'))
    elif 'error' in _r:
        _out = mo.md(t(f'**Das hat nicht geklappt:** {_r["error"]}', f'**That did not work:** {_r["error"]}'))
    else:
        _out = mo.vstack([
            mo.md(w1_app.quote(_r['text'])),
            mo.md(t('Sie klingt sicher. Entscheiden Sie jetzt:', 'It sounds confident. Decide now:')),
            ui_vote,
        ])
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, theme, ui_vote, w1_app):
    if ui_vote.value is None:
        _out = mo.md('')
    else:
        w1_app.work_dir()
        w1_app.VOTE_PATH.write_text(ui_vote.value, encoding='utf-8')  # notebook 4 reminds you of it
        # Neither right nor wrong is revealed here: notebook 4 judges this exact answer against the paper.
        _out = mo.Html(theme.info_box(t('Ihre Wahl ist gespeichert', 'Your choice is saved'), mo.md(t(
            'Ob Sie sich auf diese Antwort verlassen konnten, zeigt Notebook 4: Es prüft genau diese Antwort am Paper.',
            'Notebook 4 shows whether you could rely on this answer: it checks this exact answer against the paper.')).text))
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    editor_echo, ui_save_echo = w1_app.app_editor(mo, '01_echo.py', t, min_height=140)
    mo.vstack([
        mo.md(t('## Ihre erste Chainlit-App', '## Your first Chainlit app')),
        mo.md(t(
            '[Chainlit](https://docs.chainlit.io) macht aus Python-Funktionen ein Chatfenster. Die Zeile `@cl.on_message` über einer Funktion sagt Chainlit, dass es diese Funktion mit jeder Nachricht aufrufen soll, die Sie tippen.',
            '[Chainlit](https://docs.chainlit.io) turns Python functions into a chat window. The line `@cl.on_message` above a function tells Chainlit to call it with every message you type.',
        )),
        editor_echo,
        ui_save_echo,
        mo.md(t('Der Knopf startet auch den Server. Er läuft im Hintergrund weiter, auch während Sie die anderen Notebooks bearbeiten, und lädt neu, sobald sich `app.py` ändert.',
                'The button also starts the server. It keeps running in the background, also while you work through the other notebooks, and reloads whenever `app.py` changes.')),
    ])
    return editor_echo, ui_save_echo


@app.cell(hide_code=True)
def _(editor_echo, mo, set_saved, ui_save_echo, w1_app):
    mo.stop(not ui_save_echo.value)
    set_saved({'name': '01_echo.py', 'status': w1_app.save_app(editor_echo.value)})
    return


@app.cell(hide_code=True)
def _(get_saved, mo, t, w1_app):
    mo.md(w1_app.saved_md(t, get_saved(), '01_echo.py', then=(
        t(' Sagen Sie etwas, der Bot wiederholt es.', ' Say something; the bot repeats it.'))))
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    editor_chat, ui_save_chat = w1_app.app_editor(mo, '01_chat.py', t, min_height=420)
    mo.vstack([
        mo.md(t('## Ein echter Chatbot', '## A real chatbot')),
        mo.md(t(
            'Das Modell hat kein Gedächtnis, deshalb schickt die App jedes Mal das ganze Gespräch mit. `cl.user_session` hebt es für jeden Browser-Tab getrennt auf.',
            'The model has no memory, so the app sends the whole conversation every time. `cl.user_session` keeps it separately for every browser tab.',
        )),
        mo.md(t(
            'Mit `stream=True` kommt die Antwort Token für Token an (ein Token ist ein Wort oder ein Stück davon), Sie sehen ihr also beim Schreiben zu. Während ein Chat auf das Modell wartet, bedient Chainlit die anderen. Deshalb nutzt die App `AsyncOpenAI`: `async def` kennzeichnet eine Funktion, die wartet, und `await` die Stelle, an der sie wartet. Mehr brauchen Sie nicht. Lassen Sie `async def` stehen und behalten Sie `await` vor den Aufrufen des Modells und vor `.send()`.',
            'With `stream=True` the answer arrives token by token (a token is a word or a piece of one), so you watch it being typed. While one chat waits for the model, Chainlit serves the others, so the app uses `AsyncOpenAI`: `async def` marks a function that waits, and `await` marks where it waits. That is all you need: keep `async def`, and keep `await` in front of calls to the model and to `.send()`.',
        )),
        editor_chat,
        ui_save_chat,
    ])
    return editor_chat, ui_save_chat


@app.cell(hide_code=True)
def _(editor_chat, mo, set_saved, ui_save_chat, w1_app):
    mo.stop(not ui_save_chat.value)
    set_saved({'name': '01_chat.py', 'status': w1_app.save_app(editor_chat.value)})
    return


@app.cell(hide_code=True)
def _(get_saved, mo, t, w1_app):
    mo.md(w1_app.saved_md(t, get_saved(), '01_chat.py', then=(
        t(' Chatten Sie mit dem Bot: Erinnert er sich an das, was Sie vor zwei Nachrichten gesagt haben?',
                    ' Chat with the bot: does it remember what you said two messages ago?'))))
    return


@app.cell(hide_code=True)
def _(mo, t, theme):
    TASK_ORDER = ['personality']
    _solutions = mo.accordion({t('Lösungen (erst selbst probieren)', 'Solutions (try first)'): mo.md(t(
        '**Persönlichkeit.** Jede Anweisung funktioniert:\n\n```python\nSYSTEM_PROMPT = "You are a pirate. Answer every question like a pirate, in two sentences at most."\n```\n\n'
        '**Stoppuhr.** `import time` oben in der App, dann in `on_message`:\n\n```python\n    start = time.perf_counter()\n    ...\n    answer.content += f"\\n\\n*{time.perf_counter() - start:.1f} seconds*"\n    await answer.send()\n```',
        '**Personality.** Any instruction works:\n\n```python\nSYSTEM_PROMPT = "You are a pirate. Answer every question like a pirate, in two sentences at most."\n```\n\n'
        '**Stopwatch.** `import time` at the top of the app, then in `on_message`:\n\n```python\n    start = time.perf_counter()\n    ...\n    answer.content += f"\\n\\n*{time.perf_counter() - start:.1f} seconds*"\n    await answer.send()\n```',
    ))})
    mo.vstack([
        mo.md(t('## Sie sind dran', '## Your turn')),
        theme.numbered_task(t, TASK_ORDER, 'personality', t('Persönlichkeit', 'Personality'), [
            t('Ändern Sie SYSTEM_PROMPT im Editor oben, sodass der Bot wie ein Pirat antwortet, nur auf Deutsch oder nur in Haikus.',
              'Change SYSTEM_PROMPT in the editor above so the bot answers like a pirate, only in German, or only in haiku.'),
            t('Klicken Sie auf "In app.py speichern und starten".', 'Click "Save to app.py and start".'),
            t('Beginnen Sie im Chat einen neuen Chat (Stiftsymbol oben links), damit der neue Prompt gilt.',
              'Start a new chat (the pencil icon, top left) to pick up the new prompt.'),
        ], t('etwa 2 Minuten', 'about 2 minutes')),
        *t.full([theme.numbered_task(t, TASK_ORDER, 'extra', t('Stoppuhr', 'Stopwatch'), [
            t('Zeigen Sie unter jeder Antwort, wie lange sie gedauert hat.', 'Show under every answer how long it took.'),
            t('time.perf_counter() liefert die aktuelle Zeit in Sekunden. Vor answer.send() können Sie Text an answer.content anhängen.',
              'time.perf_counter() returns the current time in seconds; you can add text to answer.content before answer.send().'),
        ], '')], []),
        mo.md(t('Wenn die Zeit um ist, machen wir gemeinsam weiter, auch wenn die Zusatzaufgabe offen ist.',
                'When the time is up, we move on together, even if the extra task is still open.')),
        _solutions,
    ])
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    ui_log = mo.ui.run_button(label=t('Log anzeigen', 'Show the log'))
    mo.vstack([
        mo.md(t('## Häufige Fragen', '## Questions people ask')),
        mo.accordion({
            t('Kann der leere Chat Beispielfragen zeigen?', 'Can the empty chat show example questions?'): mo.md(t(
                'Ja, Chainlit nennt sie Starters. Ergänzen Sie in der App:', 'Yes, Chainlit calls them starters. Add to the app:')
                + '\n\n```python\n@cl.set_starters\nasync def set_starters():\n    return [\n'
                '        cl.Starter(label="What is RAG?", message="Explain retrieval-augmented generation in two sentences."),\n'
                '        cl.Starter(label="Tell a joke", message="Tell me a joke about scientists."),\n    ]\n```'),
            t('Der Bot reagiert nicht. Was nun?', 'The bot does not respond. What now?'): mo.vstack([
                mo.md(t(f'Laden Sie den Tab neu. Hilft das nicht, steht der Grund meist am Ende des Logs von Chainlit (`{w1_app.LOG_PATH.name}` in `notebooks/work/w1/`).',
                        f'Reload the tab. If that does not help, the reason is usually at the end of Chainlit\'s log (`{w1_app.LOG_PATH.name}` in `notebooks/work/w1/`).')),
                ui_log,
            ]),
        }),
    ])
    return (ui_log,)


@app.cell(hide_code=True)
def _(mo, t, ui_log, w1_app):
    mo.stop(not ui_log.value)
    _tail = w1_app.log_tail(20)
    mo.md(f'```\n{_tail}\n```' if _tail else t('Noch kein Log: Chainlit wurde noch nicht gestartet.', 'No log yet: Chainlit has not been started.'))
    return


if __name__ == "__main__":
    app.run()
