# ruff: noqa: PLR1711, B018  marimo cells end with an explicit return and render a bare expression

import marimo

__generated_with = "0.24.0"
app = marimo.App(
    width="medium",
    app_title="Dokumente lesen",
    css_file="ragkit/theme.css",
    html_head_file="ragkit/head.html",
)


@app.cell(hide_code=True)
def _(mo, t, theme):
    # Header; SECTIONS_MARKER makes every H2 section collapsible (script in ragkit/head.html)
    mo.Html(theme.header_html(
        t('Dokumente lesen', 'Reading documents'),
        t('RAG I, Notebook 2 von 5, etwa 7 Minuten. Docling liest drei Paper, Sie schneiden sie in Chunks und bauen einen Bot, der PDFs liest.',
          'RAG I, notebook 2 of 5, about 7 minutes. Docling reads three papers, you cut them into chunks and build a bot that reads PDFs.'),
    ) + theme.SECTIONS_MARKER)
    return


@app.cell(hide_code=True)
def _():
    import json

    import marimo as mo

    from ragkit import i18n, theme, w1_app
    return i18n, json, mo, theme, w1_app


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
    get_docs, set_docs = mo.state(None)  # {'pages', 'documents', 'hybrid'} after the conversion, or {'error'}
    get_saved, set_saved = mo.state(None)  # {'name': template, 'started': bool} after a save
    SCHMIDT_TABLE_PAGE = 2  # the page of the Schmidt paper with Table 1, as Docling numbers it
    return SCHMIDT_TABLE_PAGE, get_docs, get_saved, set_docs, set_saved


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t(
            'Um aus den Papern zu antworten, muss der Bot sie zuerst lesen. Ein PDF speichert nur, wo jeder Buchstabe gezeichnet wird, nicht was eine Überschrift, ein Absatz oder eine Tabelle ist. [Docling](https://github.com/docling-project/docling) betrachtet jede Seite mit einem Layout-Modell, erkennt ihre Struktur und schreibt sie als Markdown aus.',
            'To answer from the papers, the bot first has to read them. A PDF only stores where to draw each letter, not what is a heading, a paragraph or a table. [Docling](https://github.com/docling-project/docling) looks at every page with a layout model, works out its structure and writes it out as Markdown.',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("docling", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Docling findet Überschriften, Tabellen und Abbildungen auf einer PDF-Seite und schreibt Markdown',
                    'Docling finds headings, tables and figures on a PDF page and writes Markdown') + '">'),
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
        mo.md(t('## Die Paper umwandeln', '## Convert the papers')),
        mo.md(t(
            'Wir wandeln Seite für Seite um und behalten zu jeder Seite den Dateinamen und die Seitenzahl. Notebook 4 braucht beides für die Quellenangaben. Die drei Paper liegen in `raw_data/papers/`.',
            'We convert page by page and keep the file name and page number with every page; notebook 4 needs them for the citations. The three papers are in `raw_data/papers/`.',
        )),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # These PDFs contain real text, so we skip OCR (reading text out of images).
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False))}
    )


    def convert_papers(folder):
        """Read every PDF in `folder`: its pages as Markdown, and the full Docling documents."""
        pages = []
        documents = []  # the full Docling documents, for Docling's own chunker further down
        for pdf in sorted(folder.glob("*.pdf")):
            document = converter.convert(pdf).document
            documents.append((pdf.name, document))
            for number in document.pages:
                pages.append({"source": pdf.name, "page": number, "text": document.export_to_markdown(page_no=number)})
        return pages, documents


    mo.show_code()
    return (convert_papers,)


@app.cell(hide_code=True)
def _(get_docs, mo, t, theme):
    _done = get_docs() is not None and 'pages' in get_docs()
    ui_convert = mo.ui.run_button(label=theme.cta_label(
        t('Noch einmal umwandeln', 'Convert again') if _done else t('Paper umwandeln', 'Convert the papers')))
    mo.vstack([ui_convert, mo.md(t(
        'Das Umwandeln dauert bis zu einer Minute. Danach schneidet der Knopf die Paper auch mit dem HybridChunker weiter unten und speichert die Chunks für Notebook 3.',
        'Converting takes up to a minute. The button then also cuts the papers with the HybridChunker further down and saves the chunks for notebook 3.'))],
        align='start')
    return (ui_convert,)


@app.cell(hide_code=True)
def _(convert_papers, hybrid_chunks, json, mo, set_docs, t, ui_convert, w1_app):
    mo.stop(not ui_convert.value)
    with mo.status.spinner(title=t('Docling liest die drei Paper ...', 'Docling is reading the three papers ...')) as _spinner:
        try:
            _pages, _documents = convert_papers(w1_app.PAPERS_DIR)
            _spinner.update(title=t('Der HybridChunker schneidet die Paper ...', 'The HybridChunker is cutting the papers ...'))
            _hybrid = hybrid_chunks(_documents)
            w1_app.work_dir()
            w1_app.CHUNKS_PATH.write_text(json.dumps(_hybrid), encoding='utf-8')  # notebook 3 embeds these chunks
            set_docs({'pages': _pages, 'documents': _documents, 'hybrid': _hybrid})
        except Exception as error:  # noqa: BLE001 - show any conversion problem instead of a traceback
            set_docs({'error': str(error)})
    return


@app.cell(hide_code=True)
def _(SCHMIDT_TABLE_PAGE, get_docs, mo, t, theme, w1_app):
    _r = get_docs()
    if _r is None:
        _out = mo.md('')
    elif 'error' in _r:
        _out = mo.md(t(f'**Das hat nicht geklappt:** {_r["error"]}', f'**That did not work:** {_r["error"]}'))
    else:
        _name, _doc = next((name, doc) for name, doc in _r['documents'] if name.startswith('Schmidt'))
        _table = _doc.tables[0]
        _prov = _table.prov[0]  # where Docling found the table: page and bounding box
        _crop = w1_app.pdf_region_png(w1_app.PAPERS_DIR / _name, _prov.page_no, _prov.bbox,
                                      _doc.pages[_prov.page_no].size.height)
        _page = next(page for page in _r['pages']
                     if page['source'] == _name and page['page'] == SCHMIDT_TABLE_PAGE)
        _frame = {'border': f'1px solid {theme.RULE}', 'border-radius': '2px', 'padding': '.75rem 1rem'}

        def _left(table_md):
            # Docling's separator row is |-----|-----|; ':---' per cell aligns every column left
            return '\n'.join('|' + '|'.join(':---' for _ in line.strip('|').split('|')) + '|'
                             if line.startswith('|') and set(line) <= set('|-: ') else line
                             for line in table_md.splitlines())

        _out = mo.vstack([
            mo.md(t(f'Docling hat **{len(_r["pages"])} Seiten** gelesen. Auf Seite {SCHMIDT_TABLE_PAGE} des Schmidt-Papers steht eine Tabelle. Im PDF ist sie nur eine Menge Zeichen an bestimmten Stellen:',
                    f'Docling read **{len(_r["pages"])} pages**. Page {SCHMIDT_TABLE_PAGE} of the Schmidt paper has a table. In the PDF it is only a set of characters at certain positions:')),
            mo.image(_crop, width=700).style(_frame),
            mo.md(t('Docling hat daraus eine echte Tabelle mit Zeilen und Spalten gemacht, samt Beschriftung:',
                    'Docling turned it into a real table with rows and columns, caption included:')),
            mo.md(_left(_table.export_to_markdown(doc=_doc))).style(_frame),
            mo.accordion({t(f'Die ganze Seite {SCHMIDT_TABLE_PAGE} als Markdown', f'All of page {SCHMIDT_TABLE_PAGE} as Markdown'):
                          mo.md(_page['text']).style(_frame)}),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    mo.vstack([
        mo.md(t('## Chunks', '## Chunks')),
        mo.md(t(
            'Eine ganze Seite ist zu viel Text, um ihn dem Modell bei jeder Frage mitzugeben, und zu grob, um den einen Absatz zu finden, auf den es ankommt. Deshalb schneiden wir jede Seite in **Chunks** von etwa 1000 Zeichen. Benachbarte Chunks überlappen um 200 Zeichen, sodass ein Satz, der an einer Grenze zerschnitten wird, in einem der beiden Chunks noch ganz steht.',
            'A whole page is too much text to hand the model for every question, and too coarse to find the one paragraph that matters. So we cut every page into **chunks** of about 1000 characters. Neighboring chunks overlap by 200 characters, so a sentence cut at a border still appears whole in one of them.',
        )),
        mo.Html(f'<img src="{w1_app.svg_uri("chunking", t.lang)}" style="max-width:100%; width:860px" alt="'
                + t('Eine Seite, in drei überlappende Chunks geschnitten', 'A page cut into three overlapping chunks') + '">'),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    def chunk(text, size=1000, overlap=200):
        """Cut text into pieces of `size` characters; neighboring pieces share `overlap` characters."""
        step = size - overlap  # each piece starts this many characters after the one before
        # Stop where a piece would only repeat the overlap; max(..., 1) still gives a short page one piece.
        starts = range(0, max(len(text) - overlap, 1), step)
        return [text[start : start + size] for start in starts]


    def chunk_pages(pages, size=1000, overlap=200):
        """Every chunk keeps its file and page, for the citations later. Empty pieces are skipped."""
        return [
            {"source": page["source"], "page": page["page"], "text": piece}
            for page in pages
            for piece in chunk(page["text"], size, overlap)
            if piece.strip()
        ]


    mo.show_code()
    return chunk, chunk_pages


@app.cell(hide_code=True)
def _(chunk_pages, get_docs, mo, t):
    _r = get_docs()
    if _r is None or 'pages' not in _r:
        _shown = [mo.md(t('*Wandeln Sie zuerst oben die Paper um, dann steht hier ein Chunk.*',
                          '*Convert the papers above first; then a chunk appears here.*'))]
    else:
        _chunks = chunk_pages(_r['pages'])
        _c = _chunks[10]
        _shown = [
            mo.md(t(f'Die drei Paper ergeben **{len(_chunks)} Chunks**. Das ist Chunk Nummer 10 (gezählt ab 0), aus {_c["source"]}, Seite {_c["page"]}:',
                    f'The three papers give **{len(_chunks)} chunks**. This is chunk number 10 (counting from 0), from {_c["source"]}, page {_c["page"]}:')),
            mo.md(f'```text\n{_c["text"]}\n```'),
        ]
    mo.vstack([
        *_shown,
        mo.md(t(
            '### Genau hinsehen: Wo beginnt und wo endet dieser Chunk?\n\n'
            'Jeder Chunk ist 1000 Zeichen lang, und alle 800 Zeichen beginnt ein neuer, also teilen sich Nachbarn 200 Zeichen. Docling weiß, wo jede Überschrift und jede Tabelle steht, aber unser Chunker ignoriert das und schneidet auch mitten durch eine Tabelle, wenn sie im Weg ist. Bessere Chunker schneiden entlang der Struktur des Dokuments.',
            '### Look closely: where does this chunk start and end?\n\n'
            'Each chunk is 1000 characters long and a new one starts every 800, so neighbors share 200. Docling knows where every heading and table is, but our chunker ignores that, and cuts through a table if one is in the way. Better chunkers cut along the document\'s structure.',
        )),
    ])
    return


@app.cell(hide_code=True)
def _(mo, t):
    mo.vstack([
        mo.md(t('## Entlang der Struktur schneiden', '## Chunking along the structure')),
        mo.md(t(
            'Docling kann das besser, weil es die Struktur kennt. Sein **HybridChunker** arbeitet auf dem Docling-Dokument, nicht auf reinem Text:\n\n'
            '- Er schneidet an Überschriften, Absätzen und Tabellenzeilen, nie mitten im Satz.\n'
            '- Er setzt die Überschrift des Abschnitts vor jeden Chunk, sodass ein Chunk noch sagt, worum es geht.\n'
            '- Er schreibt jede Tabellenzeile mit ihren Spaltennamen aus, sodass eine Zeile für sich verständlich ist.\n'
            '- Er hält jeden Chunk unter 256 *Tokens* (Wortstücken), das ist etwa so groß wie unsere 1000 Zeichen.\n\n'
            'Das würden Sie in der Praxis einsetzen, und damit arbeitet der Rest des Workshops.',
            'Docling can do better, because it knows the structure. Its **HybridChunker** works on the Docling document, not on plain text:\n\n'
            '- It cuts at headings, paragraphs and table rows, never in the middle of a sentence.\n'
            '- It puts the section heading in front of every chunk, so a chunk still says what it is about.\n'
            '- It writes every table row out with its column names, so a row makes sense on its own.\n'
            '- It keeps every chunk below 256 *tokens* (word pieces), about the size of our 1000 characters.\n\n'
            'This is what you would use in production, and what the rest of the workshop uses.',
        )),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    import transformers
    from docling.chunking import HybridChunker

    transformers.logging.set_verbosity_error()  # hides a harmless warning about long texts


    def hybrid_chunks(documents):
        """Cut every Docling document along its structure; every chunk keeps its file and page."""
        chunker = HybridChunker()
        chunks = []
        for source, document in documents:
            for piece in chunker.chunk(dl_doc=document):
                chunks.append({
                    "source": source,
                    "page": piece.meta.doc_items[0].prov[0].page_no,  # the page where the chunk starts
                    "text": chunker.contextualize(piece),  # the chunk's text, with its heading in front
                })
        return chunks


    mo.show_code()
    return (hybrid_chunks,)


@app.cell(hide_code=True)
def _(get_docs, mo, t, theme, w1_app):
    import re as _re
    from html import escape as _escape

    def _rows(text, keys):
        """The chunk's table text, cut into one string per table row (the words stay as they are).

        The chunker writes every cell as "row, column = value."; a row starts where one of the
        row names from Docling's table follows the start of the text or the end of a sentence.
        """
        if not keys:
            return [text]
        starts = [m.start() for m in _re.finditer(r'(?:^|(?<=\. ))(?:' + '|'.join(map(_re.escape, keys)) + r'), ', text)]
        if not starts or starts[0] != 0:
            starts = [0, *starts]
        pieces = [text[a:b].strip() for a, b in zip(starts, starts[1:] + [len(text)])]
        rows = []
        for piece in pieces:  # the three cells of one row arrive one after the other
            if rows and piece.split(', ', 1)[0] == rows[-1].split(', ', 1)[0]:
                rows[-1] += ' ' + piece
            else:
                rows.append(piece)
        return rows

    _r = get_docs()
    if _r is None or 'hybrid' not in _r:
        _out = mo.md(t('*Wandeln Sie zuerst oben die Paper um, dann steht hier der Chunk mit der Tabelle des Schmidt-Papers.*',
                       '*Convert the papers above first; then the chunk with the Schmidt paper\'s table appears here.*'))
    else:
        _table = next(item for item in _r['hybrid'] if item['source'].startswith('Schmidt') and 'Table 1.' in item['text'])
        _doc = next(doc for name, doc in _r['documents'] if name.startswith('Schmidt'))
        _keys = [str(k) for k in _doc.tables[0].export_to_dataframe(doc=_doc).iloc[:, 0]]
        _lines = _table['text'].splitlines()
        _heading = ' '.join(line for line in _lines if not line.startswith('|')).strip()
        _cells = [line.strip().strip('|').strip() for line in _lines if line.startswith('|')]
        _cells = [cell for cell in _cells if cell != '-']  # the chunker's empty header row
        _caption = next((cell for cell in _cells if cell.startswith('Table')), '')
        _body = ' '.join(cell for cell in _cells if cell != _caption)

        def _label(text):
            return f'<div style="color:{theme.GREY};font-size:.85rem;margin-top:.6rem">{_escape(text)}</div>'

        _card = mo.Html(
            '<div style="border:1px solid ' + theme.RULE + ';border-radius:2px;padding:.25rem 1rem .75rem">'
            + _label(t('Überschrift, vom Chunker vor den Chunk gesetzt', 'Heading, put in front of the chunk by the chunker'))
            + f'<div><b>{_escape(_heading)}</b></div>'
            + _label(t('Tabellenbeschriftung', 'Table caption'))
            + f'<div><i>{_escape(_caption)}</i></div>'
            + _label(t('Tabelle: jede Zeile als Sätze "Zeile, Spalte = Wert". Die letzte Zeile bricht ab, weil dort der Chunk endet.',
                       'Table: each row as sentences "row, column = value". The last row breaks off because the chunk ends there.'))
            + '<ul style="margin:.25rem 0 0 1.1rem">' + ''.join(f'<li style="margin-bottom:.35rem">{_escape(row)}</li>' for row in _rows(_body, _keys)) + '</ul>'
            + '</div>')
        _out = mo.vstack([
            mo.md(t(f'Der HybridChunker ergibt **{len(_r["hybrid"])} Chunks**. Das ist der erste Chunk mit der Tabelle des Schmidt-Papers. Der Chunker hat die Tabelle in Sätze umgeschrieben, damit jede Zeile auch allein verständlich ist:',
                    f'The HybridChunker gives **{len(_r["hybrid"])} chunks**. This is the first chunk with the Schmidt paper\'s table. The chunker rewrote the table as sentences, so each row makes sense on its own:')),
            _card,
            mo.accordion({t('Der Text genau so, wie er eingebettet wird', 'The text exactly as it is embedded'):
                          mo.Html(f'<pre style="white-space:pre-wrap;font-size:.8rem">{_escape(_table["text"])}</pre>')}),
            mo.md(t(f'Vergleichen Sie ihn mit der Tabelle in den Chunks fester Größe. Notebook 3 arbeitet mit diesen Chunks weiter, deshalb hat der Knopf sie in `work/w1/{w1_app.CHUNKS_PATH.name}` gespeichert.',
                    f'Compare it with the table in the fixed chunks. Notebook 3 continues with these chunks, so the button saved them to `work/w1/{w1_app.CHUNKS_PATH.name}`.')),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(mo, t, w1_app):
    editor, ui_save = w1_app.app_editor(mo, '02_inspector.py', t, min_height=420)
    mo.vstack([
        mo.md(t('## Ein Dokument-Inspektor in Chainlit', '## A document inspector in Chainlit')),
        mo.md(t(
            'Dieser Bot liest jedes PDF, das Sie an eine Nachricht hängen. Angehängte Dateien kommen in `message.elements` an. Docling braucht ein paar Sekunden pro Dokument. `cl.make_async` lässt es im Hintergrund laufen, damit der Chat ansprechbar bleibt, und `cl.Step` zeigt es als Schritt, den Sie aufklappen können.',
            'This bot reads any PDF you attach to a message. Attached files arrive in `message.elements`. Docling needs a few seconds per document; `cl.make_async` runs it in the background so the chat stays responsive, and `cl.Step` shows it as a step you can unfold.',
        )),
        editor,
        ui_save,
    ])
    return editor, ui_save


@app.cell(hide_code=True)
def _(editor, mo, set_saved, ui_save, w1_app):
    mo.stop(not ui_save.value)
    set_saved({'name': '02_inspector.py', 'started': w1_app.save_app(editor.value)})
    return


@app.cell(hide_code=True)
def _(get_saved, mo, t, w1_app):
    _note = w1_app.saved_md(t, get_saved(), '02_inspector.py')
    mo.md(_note + t(' Hängen Sie ein PDF an (Büroklammer-Symbol oder hineinziehen): eines aus `raw_data/papers/` oder ein eigenes.',
                    ' Attach a PDF (paperclip icon, or drag it in): one from `raw_data/papers/`, or one of your own.') if _note else '')
    return


@app.cell(hide_code=True)
def _(SCHMIDT_TABLE_PAGE, mo, t, theme):
    TASK_ORDER = ['cuts']
    ui_size = mo.ui.dropdown({'300': 300, '1000': 1000, '3000': 3000}, value='300',
                             label=t('Chunk-Größe in Zeichen', 'Chunk size in characters'))
    mo.vstack([
        mo.md(t('## Sie sind dran', '## Your turn')),
        theme.numbered_task(t, TASK_ORDER, 'cuts', t('Wo liegen die Schnitte?', 'Where are the cuts?'), [
            t('Die Tabelle unten zählt die Chunks aller drei Paper für 300, 1000 und 3000 Zeichen. Die Überlappung bleibt 200 Zeichen.',
              'The table below counts the chunks of all three papers for 300, 1000 and 3000 characters. The overlap stays at 200 characters.'),
            t(f'Wählen Sie 300 und sehen Sie sich die Tabelle auf Seite {SCHMIDT_TABLE_PAGE} des Schmidt-Papers an, in Stücke geschnitten: Wo werden die Tabellenzeilen zerteilt?',
              f'Choose 300 and look at the table on page {SCHMIDT_TABLE_PAGE} of the Schmidt paper, cut into pieces: where do the table rows break?'),
            t('Welche Größe würden Sie zum Beantworten von Fragen wählen?', 'Which size would you want for answering questions?'),
        ], t('etwa 2 Minuten', 'about 2 minutes')),
        ui_size,
    ])
    return TASK_ORDER, ui_size


@app.cell(hide_code=True)
def _(SCHMIDT_TABLE_PAGE, chunk, chunk_pages, get_docs, mo, t, theme, ui_size):
    _r = get_docs()
    if _r is None or 'pages' not in _r:
        _out = mo.md(t('*Wandeln Sie zuerst oben die Paper um.*', '*Convert the papers above first.*'))
    else:
        _rows = '\n'.join(
            f'| {"**" + str(size) + "**" if size == ui_size.value else size} | {len(chunk_pages(_r["pages"], size=size))} |'
            for size in (300, 1000, 3000))
        _page = next(page for page in _r['pages']
                     if page['source'].startswith('Schmidt') and page['page'] == SCHMIDT_TABLE_PAGE)
        _pieces = chunk(_page['text'], size=ui_size.value)
        _first = 8  # enough to see where table rows break; the rest is one click away

        def _block(pieces):
            return mo.md('```text\n' + '\n-----\n'.join(pieces) + '\n```')

        _out = mo.vstack([
            mo.md(theme.left(t('| Chunk-Größe | Chunks |\n|---|---|\n', '| Chunk size | Chunks |\n|---|---|\n') + _rows)),
            mo.md(t(f'Seite {SCHMIDT_TABLE_PAGE} des Schmidt-Papers in **{len(_pieces)} Stücken** von {ui_size.value} Zeichen, getrennt durch `-----`'
                    + (f'. Hier die ersten {_first}:' if len(_pieces) > _first else ':'),
                    f'Page {SCHMIDT_TABLE_PAGE} of the Schmidt paper in **{len(_pieces)} pieces** of {ui_size.value} characters, separated by `-----`'
                    + (f'. Here are the first {_first}:' if len(_pieces) > _first else ':'))),
            _block(_pieces[:_first]),
            *([mo.accordion({t(f'Die übrigen {len(_pieces) - _first} Stücke', f'The other {len(_pieces) - _first} pieces'):
                             _block(_pieces[_first:])})] if len(_pieces) > _first else []),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(SCHMIDT_TABLE_PAGE, TASK_ORDER, mo, t, theme):
    _solutions = mo.accordion({t('Lösungen (erst selbst probieren)', 'Solutions (try first)'): mo.md(t(
        '**Wo liegen die Schnitte?** Kleinere Chunks bedeuten mehr Chunks und mehr Grenzen, die in eine Tabelle fallen. Eine Zeile landet zerteilt in zwei Chunks, und keine Hälfte ergibt für sich einen Sinn. So rechnet das Notebook die Tabelle und die Stücke oben aus:\n\n'
        f'```python\nfor size in (300, 1000, 3000):\n    pieces = [piece for page in pages for piece in chunk(page["text"], size=size) if piece.strip()]\n    print(size, "characters:", len(pieces), "chunks")\n\ntable_page = next(page for page in pages if page["source"].startswith("Schmidt") and page["page"] == {SCHMIDT_TABLE_PAGE})\nfor piece in chunk(table_page["text"], size=300):\n    print(piece, "\\n-----")\n```\n\n'
        '**Nur die Tabellen.** In `on_message`, nach der Nachricht mit Seite 1:\n\n'
        '```python\n        for table in document.tables:\n            await cl.Message(content=table.export_to_markdown(doc=document)).send()\n```',
        '**Where are the cuts?** Smaller chunks mean more of them, and more borders that fall inside a table. A row ends up split over two chunks, and neither half makes sense on its own. This is how the notebook computes the table and the pieces above:\n\n'
        f'```python\nfor size in (300, 1000, 3000):\n    pieces = [piece for page in pages for piece in chunk(page["text"], size=size) if piece.strip()]\n    print(size, "characters:", len(pieces), "chunks")\n\ntable_page = next(page for page in pages if page["source"].startswith("Schmidt") and page["page"] == {SCHMIDT_TABLE_PAGE})\nfor piece in chunk(table_page["text"], size=300):\n    print(piece, "\\n-----")\n```\n\n'
        '**Only the tables.** In `on_message`, after the message with page 1:\n\n'
        '```python\n        for table in document.tables:\n            await cl.Message(content=table.export_to_markdown(doc=document)).send()\n```',
    ))})
    mo.vstack([
        *t.full([theme.numbered_task(t, TASK_ORDER, 'extra', t('Nur die Tabellen', 'Only the tables'), [
            t('Ändern Sie die App im Editor oben so, dass sie jede Tabelle als eigene Nachricht schickt. Das Schmidt-Paper hat eine, das Lin-Paper drei.',
              'Change the app in the editor above so it sends each table as its own message. The Schmidt paper has one, the Lin paper three.'),
            t('document.tables ist die Liste der Tabellen, die Docling gefunden hat, und table.export_to_markdown(doc=document) macht aus einer davon Markdown.',
              'document.tables is the list of tables Docling found, and table.export_to_markdown(doc=document) turns one into Markdown.'),
            t('Klicken Sie auf "In app.py speichern und starten" und hängen Sie im Chat ein Paper an.',
              'Click "Save to app.py and start" and attach a paper in the chat.'),
        ], '')], []),
        mo.md(t('Wenn die Zeit um ist, machen wir gemeinsam weiter, auch wenn die Zusatzaufgabe offen ist.',
                'When the time is up, we move on together, even if the extra task is still open.')),
        _solutions,
    ])
    return


if __name__ == "__main__":
    app.run()
