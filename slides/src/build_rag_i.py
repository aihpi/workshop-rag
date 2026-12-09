"""Builds the RAG I slides (the 1:45 hands-on workshop) in German and English.

Run from this folder:  uv run --with python-pptx --with "qrcode[pil]" python build_rag_i.py [--lang de|en]
Without --lang it builds both. Writes ../rag_i_slides_german.pptx and ../rag_i_slides_english.pptx, and a PDF next
to each when LibreOffice (soffice) is installed; otherwise export the PDF from PowerPoint: File > Export > PDF.
Needs rsvg-convert (macOS: brew install librsvg; Debian and Ubuntu: apt install librsvg2-bin) to turn the notebook diagrams (notebooks/public/img/w1_*_de|en.svg) into pictures.
Every text on a slide and every speaker note is a pair L(german, english).
Layout and images follow the KISZ deck from the Brandenburger Digitaltag 2026.
"""
import argparse
import itertools
import shutil
import subprocess
import tempfile
from pathlib import Path

import qrcode
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).parent
ASSETS = HERE / "assets_rag_i"
DIAGRAMS = HERE.parent.parent / "notebooks" / "public" / "img"
TMP = Path(tempfile.mkdtemp())
REPO = "github.com/aihpi/workshop-rag"
TEMPLATE = "github.com/aihpi/pilotproject-rag-template"
OUT = {"de": "rag_i_slides_german", "en": "rag_i_slides_english"}

RED, ORANGE, YELLOW, BLUE = "B1063A", "DD6108", "F6A800", "007A9E"
GREY, MUTED, INK, DARK, SAND = "5A6065", "8B9094", "17161C", "30343A", "EDEBE7"
WHITE = "FFFFFF"
FONT = "Verdana"  # HPI corporate design: Verdana in Office documents

W, H = 20.0, 10477500 / 914400  # 20 × 11.46 in, as the original
LANG = "en"
prs = BLANK = None


def L(de, en):
    """The German or the English version of a text, for the deck being built."""
    return de if LANG == "de" else en


# --------------------------------------------------------------------------- helpers
def rgb(hex_):
    return RGBColor.from_string(hex_)


def text(slide, x, y, w, h, runs, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=FONT, spacing=0, line=1.15, rotation=0):
    """runs: a string, or a list of paragraphs; a paragraph is a string or a list of (text, {overrides})."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.rotation = rotation
    frame = box.text_frame
    frame.word_wrap, frame.vertical_anchor = True, anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, para in enumerate([runs] if isinstance(runs, str) else runs):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment, p.line_spacing = align, line
        for run_text, opts in ([(para, {})] if isinstance(para, str) else para):
            # A raw "\n" inside a run makes PowerPoint ask for a repair; a line break is <a:br/> between runs.
            for j, piece in enumerate(run_text.split("\n")):
                if j:
                    p.add_line_break()
                r = p.add_run()
                r.text = piece
                f = r.font
                f.name, f.size = opts.get("font", font), Pt(opts.get("size", size))
                f.bold, f.color.rgb = opts.get("bold", bold), rgb(opts.get("color", color))
                if opts.get("link"):
                    r.hyperlink.address = opts["link"]
                if opts.get("spacing", spacing):
                    r._r.get_or_add_rPr().set("spc", str(int(opts.get("spacing", spacing) * 100)))
        if isinstance(para, list) and para and para[0][1].get("space_after"):
            p.space_after = Pt(para[0][1]["space_after"])
    return box


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb, s.line.width = rgb(line), Pt(1.5)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def poly(slide, points, fill):
    # Points are in inches; scale turns them into EMU. Start point and origin are in those same inch units.
    builder = slide.shapes.build_freeform(points[0][0], points[0][1], scale=Inches(1))
    builder.add_line_segments(points[1:])
    s = builder.convert_to_shape()
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def line(slide, points, color, width=2.0, arrow=False):
    for (x1, y1), (x2, y2) in itertools.pairwise(points):
        c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb, c.line.width = rgb(color), Pt(width)
    if arrow:
        c.line._get_or_add_ln().append(c.line._ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def image(slide, name, x, y, w=None, h=None):
    path = name if isinstance(name, Path) else ASSETS / name
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                    Inches(w) if w else None, Inches(h) if h else None)


def diagram(name, x, y, w, slide):
    """A notebook diagram in the deck's language, from notebooks/public/img/w1_<name>_<lang>.svg."""
    png = TMP / f"{name}_{LANG}.png"
    if not png.exists():
        subprocess.run(["rsvg-convert", "-z", "3", "-b", "white", str(DIAGRAMS / f"w1_{name}_{LANG}.svg"), "-o", str(png)],
                       check=True)
    return image(slide, png, x, y, w=w)


def qr(url, name):
    path = TMP / f"{name}.png"
    qrcode.make(url, border=1).save(path)
    return path


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body


def logos(slide):
    image(slide, "logo-bmftr.png", 13.94, 0.35, w=2.62)
    image(slide, "logo-kisz.png", 16.77, 0.43, w=2.8)


def footer_logos(slide):
    """Both logos bottom right, on a white card, for slides whose header has no room for them."""
    rect(slide, 14.0, 10.05, 5.15, 1.3, WHITE)
    # Cut the white margin off the BMFTR image (851 × 568 px, logo at 96 to 747 × 98 to 477), so the logo itself is larger.
    bmftr = image(slide, "logo-bmftr.png", 14.15, 10.15, w=1.89, h=1.1)
    bmftr.crop_left, bmftr.crop_right, bmftr.crop_top, bmftr.crop_bottom = 96 / 851, 104 / 851, 98 / 568, 91 / 568
    image(slide, "logo-kisz.png", 16.4, 10.24, w=2.6)


def content(title, band, label, logo=True, background=None):
    """White slide with the colored band on the left, a vertical section label and the title in sentence case."""
    slide = prs.slides.add_slide(BLANK)
    if background:
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = rgb(background)
    poly(slide, [(0, 0), (0.94, 0), (0.94, 8.85), (0, H)], band)
    if label:
        width = 0.36 * len(label) + 0.6
        text(slide, 0.47 - width / 2, 6.0 - 0.18, width, 0.36, label, size=15, bold=True, color=WHITE if band != YELLOW else INK,
             spacing=4, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, rotation=270)
    text(slide, 1.16, 0.43, 12.5, 1.4, title, size=36, bold=True, color=WHITE if background else GREY,
         anchor=MSO_ANCHOR.MIDDLE, line=1.0)
    if logo:
        logos(slide)
    else:
        footer_logos(slide)
    return slide


def divider(number, title, subtitle, fill, ink=WHITE):
    slide = prs.slides.add_slide(BLANK)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(fill)
    text(slide, 1.16, 2.85, 12, 0.5, number, size=22, bold=True, color=ink, spacing=3)
    text(slide, 1.16, 3.45, 17, 2.3, title, size=60, bold=True, color=ink, line=0.95, anchor=MSO_ANCHOR.BOTTOM)
    rect(slide, 1.16, 6.0, 1.75, 0.08, ink)
    text(slide, 1.16, 6.45, 16, 0.6, subtitle, size=24, color=ink)
    rect(slide, 13.75, 0.2, 6.0, 2.0, WHITE)  # the logos need a white background on the colored slide
    logos(slide)
    return slide


def numbered(slide, x, y, w, items, colour=YELLOW, size=18, gap=0.72):
    """Numbered squares; an extra task (starting with "Bonus" or "Zusatz") gets a + and a paler square."""
    number = 0
    for i, item in enumerate(items, start=1):
        bonus = item.startswith(("Bonus", "Zusatz"))
        number += not bonus
        rect(slide, x, y + (i - 1) * gap, 0.42, 0.42, SAND if bonus else colour)
        text(slide, x, y + (i - 1) * gap, 0.42, 0.42, "+" if bonus else str(number), size=16, bold=True,
             color=WHITE if colour != YELLOW and not bonus else INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(slide, x + 0.65, y + (i - 1) * gap + 0.03, w - 0.65, gap, item, size=size)


def kicker(slide, x, y, w, words, color=MUTED, upper=True):
    text(slide, x, y, w, 0.4, words.upper() if upper else words, size=15, bold=True, color=color, spacing=3)


def chat(slide, x, y, w, h, exchange):
    """A chat window drawn from shapes: [(who, text, extras)], who is 'you', 'bot' or 'step'."""
    rect(slide, x, y, w, h, "F4F3F1", shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.04
    text(slide, x + 0.35, y + 0.25, w - 0.7, 0.35, "localhost:8000", size=13, color=MUTED, font="Courier New")
    cy = y + 0.85
    for who, body, height in exchange:
        if who == "you":
            bw = min(w - 1.6, 0.13 * len(body) + 0.6)
            rect(slide, x + w - 0.35 - bw, cy, bw, height, "E2E0DC", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
            text(slide, x + w - 0.2 - bw, cy + 0.12, bw - 0.3, height - 0.2, body, size=15)
        elif who == "step":
            text(slide, x + 0.35, cy, w - 0.7, height, [[("✓ ", {"color": ORANGE, "bold": True}), (body, {"color": GREY})]], size=15)
        else:
            rect(slide, x + 0.35, cy, w - 0.7, height, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
            text(slide, x + 0.6, cy + 0.15, w - 1.2, height - 0.25, body, size=15)
        cy += height + 0.25


def notebook(number, file, title, minutes, learn, turn, exchange):
    slide = content(title, YELLOW, L("PRAXIS", "HANDS-ON"))
    kicker(slide, 1.16, 1.85, 9.5, f"NOTEBOOK {number} · {file} · {minutes} MIN", ORANGE, upper=False)
    kicker(slide, 1.16, 2.65, 9, L("In diesem Notebook", "In this notebook"))
    text(slide, 1.16, 3.15, 9.4, 2.4, [[(f"•  {item}", {"space_after": 8})] for item in learn], size=19)
    kicker(slide, 1.16, 5.55, 9, L("Sie sind dran · im Chatbot · + nur bei Zeit", "Your turn · in the chatbot · + only if time"))
    numbered(slide, 1.16, 6.05, 9.4, turn, gap=0.75)
    text(slide, 1.16, 6.05 + 0.75 * len(turn) + 0.15, 9.4, 0.8,
         [[(L("Code im Editor ändern, dann ", "Change the code in the editor, then "), {}),
           (L("In app.py speichern und starten", "Save to app.py and start"), {"bold": True}),
           (L(". Lösungen eingeklappt unter jeder Aufgabe.", ". Solutions are folded away under each task."), {})]],
         size=15, color=MUTED, line=1.2)
    chat(slide, 11.2, 2.3, 8.3, 1.1 + sum(h + 0.25 for _, _, h in exchange), exchange)
    return slide


def vote(title, intro, questions, reveal=None):
    """A checkpoint on grey. questions: [(kicker, question, options)]; reveal: [(letter, why)] or None."""
    s = content(title, YELLOW, "CHECKPOINT", logo=False, background=GREY)
    if reveal is None:
        rect(s, 13.0, 0.85, 4.9, 1.1, YELLOW)
        text(s, 13.25, 0.85, 4.5, 1.1, intro, size=17, anchor=MSO_ANCHOR.MIDDLE)
    width = 17.7 / len(questions)
    for i, (where, question, options) in enumerate(questions):
        x = 1.16 + i * width
        rect(s, x, 2.5, width - 0.6, 0.08, YELLOW)
        text(s, x, 2.85, width - 0.6, 0.4, where.upper(), size=15, bold=True, color="D0D3D6", spacing=3)
        text(s, x, 3.35, width - 0.7, 1.4, question, size=26, bold=True, color=WHITE, line=1.05)
        if reveal is None:
            text(s, x, 5.0, width - 0.7, 4, [[(f"{'ABCD'[j]}   {o}", {"space_after": 12})] for j, o in enumerate(options)],
                 size=21, color=WHITE, line=1.2)
            continue
        letter, why = reveal[i]
        rect(s, x, 4.95, width - 0.6, 3.6, WHITE)
        text(s, x + 0.3, 5.15, width - 1.2, 0.9, [[(letter, {"color": RED, "size": 26, "bold": True}),
                                                    (f"   {options['ABCD'.index(letter)]}", {"bold": True})]], size=19)
        text(s, x + 0.3, 6.3, width - 1.2, 2.2, why, size=19, line=1.25)
    return s


# ============================================================================ the deck
def build(lang):
    global LANG, prs, BLANK
    LANG = lang
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(18288000), Emu(10477500)
    BLANK = prs.slide_layouts[6]
    hands_on, basics = L("PRAXIS", "HANDS-ON"), L("GRUNDLAGEN", "BASICS")
    your_turn = L("Sie sind dran · + nur bei Zeit", "Your turn · + only if time")

    # Main path, slides 1 to 26.
    # Sessions: S0 welcome and setup · S1 chat · S2 documents · S3 search · S4 RAG and faithfulness · S5 your PDF.

    # ------------------------------------------------------------------------ 1 title
    s = prs.slides.add_slide(BLANK)
    text(s, 1.67, 2.24, 15, 0.4, L("Frag deine Daten I", "Ask Your Data I"), size=19.5, bold=True, color="DC640D", spacing=1)
    text(s, 1.67, 2.82, 15, 1.1, "Hands-on RAG", size=66, bold=True, color=GREY)
    text(s, 1.67, 4.11, 15, 0.7, L("Ein eigenes Frage-Antwort-System für Dokumente bauen", "Build your own document Q&A system"),
         size=L(30, 32), color=RED)
    rect(s, 1.67, 5.2, 1.25, 0.08, RED)
    text(s, 1.67, 5.76, 14, 1.1, [[("Felix Boelter  |  Mario Tormo Romero", {"size": 22.5})],
                                  [(L("KISENO.HPI – KI-Servicezentrum Nordostdeutschland", "KISENO.HPI – AI Service Center Northeast Germany"),
                                    {"size": 22.5, "color": GREY})]])
    image(s, "logo-kisz.png", 16.45, 0.74, w=2.8)
    image(s, "logo-bmftr.png", 16.41, 1.98, w=2.8)
    image(s, "hpi-tagline.png", 0.76, 10.23, w=2.92)
    image(s, "hpi-building.png", 9.72, 6.72, w=11.72)
    notes(s, L("S0: 22 Minuten für das KI-Servicezentrum und die Installation, davon 5 Minuten Puffer für Probleme beim "
               "Setup. Insgesamt dauert der Workshop 1:45, die meiste Zeit in den Notebooks, mit 5 Minuten Pause nach "
               "Notebook 3 und 5 Minuten für Fragen am Ende. Die Teilnehmerliste geht herum.",
               "S0: 22 minutes for the AI Service Center and the install, 5 of them buffer for setup problems. The workshop "
               "takes 1:45 in total, mostly in the notebooks, with a 5-minute break after notebook 3 and 5 minutes for "
               "questions at the end. The participant list is going round."))

    # ------------------------------------------------------------------------ 2 participant list, start the install
    s = content(L("Teilnehmerliste", "Participant list"), MUTED, None)
    text(s, 1.16, 2.6, 10, 1.2, L("Die Liste geht jetzt herum. Bitte tragen Sie sich ein, solange alle sitzen.",
                                  "The list is going round now. Please sign in while everyone is still seated."), size=24)
    for i, head in enumerate(["Name", "Institution", L("E-Mail", "Email")]):
        rect(s, 1.16 + i * 3.13, 4.3, 3.1, 0.75, ORANGE)
        text(s, 1.36 + i * 3.13, 4.3, 2.8, 0.75, head, size=19, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
        for row in range(3):
            rect(s, 1.16 + i * 3.13, 5.08 + row * 0.6, 3.1, 0.57, SAND)
    text(s, 1.16, 7.3, 9.4, 1.0, L("Der Ausdruck bleibt bei der Workshopleitung. Bitte geben Sie ihn am Ende zurück.",
                                   "The printout stays with the workshop lead. Please hand it back at the end."), size=17, color=GREY)
    rect(s, 11.4, 2.6, 8.1, 6.2, YELLOW)
    text(s, 11.8, 2.9, 7.4, 0.5, L("JETZT INSTALLATION STARTEN", "START THE INSTALL NOW"), size=17, bold=True, spacing=3)
    text(s, 11.8, 3.5, 7.4, 1.2, L("Lädt mehrere GB herunter, also nebenher laufen lassen.",
                                   "It downloads several GB, so let it run while we talk."), size=20, line=1.2)
    text(s, 11.8, 4.75, 7.4, 2.6, f"git clone https://{REPO}.git\ncd workshop-rag/notebooks\nuv sync",
         size=14, font="Courier New", line=1.3)
    image(s, qr("https://" + REPO, "qr-repo"), 11.8, 7.0, w=1.5)
    text(s, 13.5, 7.35, 5.8, 0.9, L("Braucht uv und Git, siehe die Anleitung\nworkshop-getting-started.",
                                    "Needs uv and Git, from the\nworkshop-getting-started guide."), size=15, line=1.2)
    notes(s, L("Geben Sie die Liste jetzt herum, nicht erst am Ende. Alle starten jetzt git clone und uv sync: Der Download "
               "hat mehrere GB über das Workshop-WLAN und läuft, während wir über das KI-Servicezentrum sprechen. Die "
               "Umgebung enthält schon alles für RAG II und III. Sammeln Sie die Liste am Ende ein.",
               "Pass the list round now, not at the end. Get everyone to start git clone and uv sync now: the download is "
               "several GB on the workshop Wi-Fi, and it runs while we talk about the AI Service Center. The environment "
               "already holds what RAG II and III need. Collect the list at the end."))

    # ------------------------------------------------------------------------ 3 to 7 the AI Service Center, in full
    s = divider("01", L("KI-Servicezentrum\nNordostdeutschland", "AI Service Center\nNortheast Germany"),
                L("Wer wir sind und was Sie nutzen können.", "Who we are and what you can use."), RED)
    notes(s, L("S0. Etwa 6 Minuten für die Folien 3 bis 7, der Hauptgrund, warum wir hier sind. Die Installation von "
               "Folie 2 läuft währenddessen.",
               "S0. About 6 minutes for slides 3 to 7, the main reason we are here. The install from slide 2 runs meanwhile."))

    s = content(L("Vier KI-Servicezentren", "Four AI service centers"), BLUE, L("KI-SERVICEZENTREN", "AI SERVICE CENTERS"))
    image(s, "qr-kisz.png", 1.25, 2.75, w=2.85)
    text(s, 1.25, 5.65, 2.85, 0.35, "hpi.de/ki-servicezentrum", size=12, color=GREY, align=PP_ALIGN.CENTER)
    image(s, "map-germany.png", 5.46, 1.85, w=5.21)
    image(s, "map-states.png", 5.46, 1.98, w=5.19)
    centres = [  # color, dots on the map, path to the label, logo, place, focus
        ("1BABE3", [(7.75, 4.08), (7.8, 4.88), (7.5, 5.2)], [(7.99, 4.88), (8.47, 4.88), (10.82, 2.8), (13.39, 2.8)],
         "logo-kisski.png", "Göttingen | Kassel | Hannover",
         L("Sensible und kritische Infrastruktur, Medizin und Energie", "Sensitive and critical infrastructure, medicine and energy")),
        (ORANGE, [(9.55, 4.29)], [(9.55, 4.29), (13.39, 4.29)],
         "logo-kisz-small.png", "Potsdam | Berlin",
         L("Bildung und Beratung, KI in Wirtschaft und Gesellschaft", "Education and consulting, AI in business and society")),
        ("E9358D", [(6.37, 4.99), (6.42, 5.25), (5.92, 5.59), (5.74, 5.7), (6.52, 5.97)], [(6.45, 5.05), (7.17, 5.52), (13.39, 5.52)],
         "logo-westai.png", "Bonn | St. Augustin | Aachen | Jülich | Dortmund",
         L("KI-Hardware, Beratung und Training; multimodale und übertragbare Modelle",
           "AI hardware, consulting and training; multimodal and transferable models")),
        ("8A6AF4", [(6.97, 6.24)], [(7.17, 6.24), (9.6, 6.24), (10.8, 6.8), (13.39, 6.8)],
         "logo-hessian.png", "Darmstadt",
         L("Erklärbarkeit, Generalisierbarkeit und Anpassung an den Kontext",
           "Explainability, generalizability and contextual adaptation")),
    ]
    for i, (colour, dots, path, logo, place, focus) in enumerate(centres):
        for dx, dy in dots:
            rect(s, dx - 0.06, dy - 0.06, 0.12, 0.12, colour, shape=MSO_SHAPE.OVAL)
        line(s, path, colour, 2.25)
        rect(s, path[-1][0] - 0.1, path[-1][1] - 0.1, 0.2, 0.2, colour, shape=MSO_SHAPE.OVAL)
        top = [2.35, 3.8, 5.05, 6.4][i]
        image(s, logo, 11.85, top, w=1.35)
        text(s, 13.7, top - 0.05, 6.2, 0.4, place, size=15 if len(place) > 30 else 19, bold=True, color=colour)
        text(s, 13.7, top + 0.4, 6.0, 0.8, focus, size=15)
    image(s, "logo-centres.png", 6.01, 9.47, w=4.48)
    text(s, 14.4, 8.9, 5.4, 1.8, L("Wir senken die Hürden für den Einsatz von KI in Gesellschaft und Wirtschaft.",
                                   "We lower the barriers to putting AI to work in society and business."), size=17, bold=True)
    notes(s, L("Es gibt vier Zentren in Deutschland. Unser Standort in Potsdam und Berlin deckt Bildung, Beratung und den "
               "Einsatz von KI in Wirtschaft und Gesellschaft ab.",
               "There are four centers across Germany. Our site in Potsdam and Berlin covers education, consulting and the "
               "use of AI in business and society."))

    s = content(L("Bildung", "Education"), YELLOW, None, logo=False)
    image(s, "qr-newsletter.png", 1.16, 2.4, w=2.85)
    text(s, 1.16, 5.3, 2.85, 0.35, "Newsletter", size=15, bold=True, color=GREY, align=PP_ALIGN.CENTER)
    rows = [  # color, label, qr, link, bullets, tiles
        (YELLOW, L("Vor-\nträge", "Talks"), "qr-talks.png", "tele-task.de/series/1463",
         [L("Gastvorträge zu Forschung und Innovation", "Guest talks on research and innovation")],
         ["tile-talk-1.png", "tile-talk-2.png", "tile-talk-3.jpeg"]),
        (ORANGE, "Work-\nshops", "qr-workshops.png", "aimaker.community",
         [L("Praktische Themen", "Hands-on topics"),
          L("Zum Beispiel speech2summary, Docker für ML, semantische Suche",
            "For example speech2summary, Docker for ML, semantic search")],
         ["tile-workshop-1.jpeg", "tile-workshop-2.jpeg", "tile-workshop-3.jpeg"]),
        (RED, "MOOCs", "qr-moocs.png", "open.hpi.de/channels/ai-service-center",
         [L("ChatGPT: Was bedeutet generative KI für die Gesellschaft?", "ChatGPT: what does generative AI mean for society?"),
          L("Profitable KI", "Profitable AI"), L("KI-Bias verstehen und vermeiden", "Understanding and avoiding AI bias")],
         ["tile-mooc-1.jpeg", "tile-mooc-2.png", "tile-mooc-3.jpeg"]),
    ]
    for i, (colour, label, code, link, bullets, tiles) in enumerate(rows):
        top = 0.55 + i * 3.6
        rect(s, 5.32, top, 1.75, 1.7, colour)
        text(s, 5.32, top, 1.75, 1.7, label, size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, line=1.0)
        image(s, code, 9.0, top, w=1.5)
        text(s, 7.2, top + 1.55, 3.5, 0.35, link, size=12 if len(link) < 30 else 9.5, bold=True, color="DC640D", align=PP_ALIGN.RIGHT)
        text(s, 5.32, top + 1.95, 5.6, 1.5, [[(f"•  {b}", {"space_after": 2})] for b in bullets], size=15)
        for j, tile in enumerate(tiles):
            image(s, tile, 11.0 + j * 3.0, top, w=2.82)
    notes(s, L("Alle Angebote sind kostenlos und offen. Den Newsletter gibt es über den QR-Code links.",
               "Everything is free and open. The newsletter is behind the QR code on the left."))

    s = content(L("Infrastruktur", "Infrastructure"), DARK, None, logo=False)
    image(s, "qr-aisc.png", 1.6, 2.75, w=2.85)
    text(s, 1.3, 5.65, 3.45, 0.35, L("aisc.hpi.de · Zugang beantragen", "aisc.hpi.de · request access"), size=12, color=GREY,
         align=PP_ALIGN.CENTER)
    image(s, "compute-banner.jpeg", 5.09, 2.0, w=7.0)
    image(s, "compute-racks.jpeg", 5.09, 5.95, w=7.0, h=5.2)
    O = {"color": ORANGE}
    terms = L([[("•  Zugang ", {}), ("kostenfrei", O)], [("•  Kein Produktivbetrieb", {})],
               [("      ◦  Daten ", {}), ("anonymisiert oder synthetisch", O)], [("      ◦  Kein ", {}), ("Hosting von Produkten", O)],
               [("•  ", {}), ("Berichte und Publikation", O), (" durch Nutzende", {})],
               [("•  ", {}), ("Bestehende Rechte", O), (" bleiben bei Nutzenden", {})],
               [("•  ", {}), ("Neue Rechte", O), (" bleiben bei Nutzenden", {})],
               [("      ◦  Nutzungsrechte für Forschung und Lehre", {})]],
              [[("•  Access ", {}), ("free of charge", O)], [("•  No production use", {})],
               [("      ◦  Data should be ", {}), ("anonymized or synthetic", O)], [("      ◦  No ", {}), ("hosting of products", O)],
               [("•  ", {}), ("Reporting and publication", O), (" by users", {})],
               [("•  ", {}), ("Existing rights", O), (" stay with users", {})],
               [("•  ", {}), ("New rights", O), (" stay with users", {})],
               [("      ◦  Usage rights for research and teaching", {})]])
    text(s, 12.6, 1.95, 7.2, 4.2, terms, size=16, line=1.25)
    specs = [("Training", ["64 NVIDIA H100 GPUs"]), (L("Inferenz", "Inference"), ["40 NVIDIA A30 GPUs"]),
             (L("ARM-Server", "ARM server"), ["Ampere Altra Max M128-30 CPU", "2× NVIDIA L40 GPUs"]),
             (L("GPU-Server", "GPU server"), ["AMD Epyc CPU", "8× NVIDIA L40S GPUs"]),
             ("Edge", ["ARMv8 CPU", L("NVIDIA-Jetson-AGX-Module", "NVIDIA Jetson AGX modules")]),
             (L("Neuromorph", "Neuromorphic"), [L("288 SpiNNaker2-Chips", "288 SpiNNaker2 chips")]),
             (L("Speicher", "Storage"), [L("1,5 PB NVRAM", "1.5 PB NVRAM")]),
             (L("Netzwerk", "Network"), ["400 Gb/s InfiniBand", "200 Gb/s Ethernet"])]
    for col, chunk in enumerate([specs[:4], specs[4:]]):
        paras = []
        for head, items in chunk:
            paras.append([(head, {"bold": True, "color": ORANGE})])
            paras += [[(f"•  {item}", {})] for item in items]
            paras.append([(" ", {"size": 6})])
        text(s, 12.6 + col * 3.7, 6.0, 3.6, 4.9, paras, size=14, line=1.1)
    notes(s, L("Die Nutzung ist kostenlos, Produktivbetrieb ist nicht erlaubt. Den Zugang beantragen Sie unter aisc.hpi.de.",
               "Use is free of charge, production use is not allowed. Request access at aisc.hpi.de."))

    s = content(L("Beratung", "Consulting"), ORANGE, None, logo=False)
    image(s, "qr-office-hours.png", 1.16, 2.55, w=2.95)
    text(s, 1.16, 5.55, 2.95, 0.35, L("Sprechstunde buchen", "Book office hours"), size=13, bold=True, color=GREY,
         align=PP_ALIGN.CENTER)
    blocks = [(RED, L("KI-Sprechstunde", "AI office hours"),
               [L("KI-Infrastruktur", "AI infrastructure"), L("KI-Modelle und Frameworks", "AI models and frameworks"),
                L("KI-Anwendungsfälle", "AI use cases")]),
              (ORANGE, L("KI-Pilotprojekte", "AI pilot projects"),
               [L("Gemeinsam einen Prototyp entwickeln", "Co-developing a prototype"),
                L("Bewerbung alle drei Monate", "Applications every three months"),
                L("Auswahl etwa nach KI-Reife und Gemeinwohl", "Selection criteria such as AI maturity and public benefit"),
                L("Ergebnisse werden veröffentlicht", "Results are published")]),
              (YELLOW, L("Kooperationen", "Collaborations"),
               [L("Gemeinsam organisierte Netzwerktreffen", "Jointly organized network meetings")]),
              (INK, L("Bisherige KI-Pilotprojekte", "Past AI pilot projects"),
               [L("Matheaufgaben generieren", "Generating math problems"),
                L("Leichte Sprache generieren", "Generating plain language"),
                L("Upcycling-Ideen generieren", "Generating upcycling ideas"),
                L("Lebensmittelverschwendung reduzieren", "Reducing food waste"),
                L("Dokumente nach Handschrift datieren", "Dating documents by handwriting")])]
    paras = []
    for colour, head, items in blocks:
        paras.append([(head, {"bold": True, "color": colour, "size": 20})])
        paras += [[(f"•  {item}", {})] for item in items]
        paras.append([(" ", {"size": 8})])
    text(s, 4.9, 2.2, 7.8, 8.8, paras, size=16, line=1.1)
    image(s, "consulting.jpeg", 12.95, 0.3, w=6.6)
    image(s, "qr-apply.png", 16.15, 6.55, w=2.95)
    text(s, 16.15, 9.55, 2.95, 0.35, L("Jetzt bewerben", "Apply now"), size=13, bold=True, color="DC640D", align=PP_ALIGN.CENTER)
    notes(s, L("Zwei konkrete Angebote: eine Sprechstunde über den QR-Code links buchen oder sich über den QR-Code rechts "
               "für ein Pilotprojekt bewerben; die Bewerbung öffnet alle drei Monate. Dann die Überleitung zum Workshop: "
               "Die Modelle von heute laufen auf genau dieser Infrastruktur, und darauf bauen Sie jetzt etwas.",
               "Two concrete offers: book office hours with the QR code on the left, or apply for a pilot project with the "
               "QR code on the right; applications open every three months. Then the bridge to the workshop: today's "
               "models run on exactly this infrastructure, and here is what you will build on it."))

    # ------------------------------------------------------------------------ 8 destination and agenda
    s = content(L("Nach 1:45 haben Sie", "By 1:45 you have"), MUTED, None)
    for i, line_ in enumerate([L("Einen Chatbot auf Ihrem Laptop, der aus Ihrem eigenen PDF antwortet.",
                                 "A chatbot on your laptop that answers from your own PDF."),
                               L("Zu jeder Aussage die Seite, mit einem Score, wie gut sie belegt ist.",
                                 "Every claim links to its page, with a score for how well it is backed."),
                               L("Eine Liste, was Sie prüfen, bevor Sie einer Antwort trauen.",
                                 "A list of what to check before you trust it.")]):
        rect(s, 1.16, 2.3 + i * 1.25, 0.55, 0.55, YELLOW)
        text(s, 1.16, 2.3 + i * 1.25, 0.55, 0.55, str(i + 1), size=20, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 2.0, 2.3 + i * 1.25, 17.2, 0.55, line_, size=24, anchor=MSO_ANCHOR.MIDDLE)
    kicker(s, 1.16, 6.5, 9, L("Ablauf", "Agenda"))
    agenda = [(0, 22, RED, L("Begrüßung · KISZ · Setup", "Welcome · AISC · setup")), (22, 13, YELLOW, "1 · Chat"),
              (35, 13, YELLOW, L("2 · Dokumente", "2 · Documents")), (48, 13, YELLOW, L("3 · Suche", "3 · Search")),
              (61, 5, SAND, L("Pause", "Break")), (66, 16, YELLOW, L("4 · RAG + Score", "4 · RAG + score")),
              (82, 18, YELLOW, L("5 · Ihr PDF · Transfer", "5 · Your PDF · transfer")), (100, 5, SAND, L("Fragen", "Q&A"))]
    per_minute = 17.7 / 105
    for start, minutes, colour, label in agenda:
        x, w = 1.16 + start * per_minute, minutes * per_minute - 0.05
        rect(s, x, 7.55, w, 1.0, colour)
        text(s, x + 0.1, 7.55, w - 0.15, 1.0, label, size=14 if w > 1.5 else 11, bold=True, color=WHITE if colour == RED else INK,
             anchor=MSO_ANCHOR.MIDDLE, line=1.0)
        text(s, x, 7.05, w, 0.4, f"{start // 60}:{start % 60:02d}", size=14, bold=True, color=GREY)
    text(s, 1.16, 8.85, 17.7, 0.5, L("Jeder Notebook-Block: eine Minute Folien, dann das Notebook mit fester Zeit, dann ein kurzer Check.",
                                     "Every notebook block: a minute of slides, then the notebook (time-boxed), then a quick check."),
         size=16, color=GREY)
    notes(s, L("Lesen Sie die drei Zeilen vor. Fragen Sie: Ist es das, wofür Sie gekommen sind? Was nicht passt, schreiben "
               "Sie ans Whiteboard; wir kommen am Ende darauf zurück (Folie 24).",
               "Read the three lines aloud. Ask: is this what you came for? Write anything that doesn't fit on the "
               "whiteboard; we come back to it at the end (slide 24)."))

    # ------------------------------------------------------------------------ 9 architecture
    s = content(L("Architektur", "Architecture"), BLUE, basics)
    rect(s, 1.32, 2.2, 4.05, 6.1, "EAF4F8", line="9CCBDD")
    rect(s, 5.52, 2.2, 9.63, 6.1, "FDF1E9", line="F2B994")
    for x, n, colour, head, sub in [(1.55, "1", BLUE, L("AUFBEREITUNG", "INGESTION"), L("einmal · Notebooks 2 + 3", "once · notebooks 2 + 3")),
                                    (5.75, "2", ORANGE, L("ANFRAGE", "INFERENCE"),
                                     L("bei jeder Frage · Notebooks 3 + 4", "every question · notebooks 3 + 4"))]:
        rect(s, x, 2.42, 0.42, 0.42, colour)
        text(s, x, 2.42, 0.42, 0.42, n, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 0.6, 2.38, 6, 0.45, head, size=17, bold=True, color=GREY, spacing=3)
        text(s, x + 0.6, 2.82, 7, 0.4, sub, size=14, color=MUTED)
    boxes = {  # x, y, w, fill, ink, title, subtitle
        "docs": (2.0, 3.36, 3.15, "E7E5E1", INK, L("Dokumente", "Documents"), "PDFs"),
        "embed": (2.0, 5.05, 5.4, "E7E5E1", INK, L("Embedding-Modell", "Embedding model"), L("Text rein, Vektor raus", "Text in, vector out")),
        "db": (2.0, 6.72, 5.4, BLUE, WHITE, L("Vektordatenbank", "Vector database"),
               L("Index für die Ähnlichkeitssuche", "Index for similarity search")),
        "ask": (8.23, 3.36, 3.17, ORANGE, WHITE, L("Frage", "Question"), L("im Chat gestellt", "asked by the user")),
        "hits": (8.23, 6.72, 3.17, "E7E5E1", INK, L("Nächste Chunks", "Closest chunks"), L("gehen in den Prompt", "go into the prompt")),
        "llm": (11.98, 5.05, 3.13, "E7E5E1", INK, "LLM", L("Sprachmodell", "language model")),
        "answer": (15.69, 5.05, 3.17, ORANGE, WHITE, L("Antwort", "Answer"), L("mit Quellen", "with sources")),
    }
    for x, y, w, fill, ink, head, sub in boxes.values():
        rect(s, x, y, w, 1.29, fill)
        text(s, x + 0.27, y + 0.22, w - 0.4, 0.45, head, size=18, bold=True, color=ink)
        text(s, x + 0.27, y + 0.7, w - 0.4, 0.4, sub, size=14, color=ink)
    line(s, [(3.57, 4.65), (3.57, 5.0)], BLUE, 3, arrow=True)
    line(s, [(3.57, 6.34), (3.57, 6.67)], BLUE, 3, arrow=True)
    line(s, [(8.35, 4.77), (7.5, 5.62)], ORANGE, 3, arrow=True)
    line(s, [(6.04, 6.34), (6.04, 6.67)], ORANGE, 3, arrow=True)
    line(s, [(7.4, 7.36), (8.18, 7.36)], ORANGE, 3, arrow=True)
    line(s, [(11.25, 4.77), (11.92, 5.47)], ORANGE, 3, arrow=True)
    line(s, [(11.25, 6.67), (11.92, 5.97)], ORANGE, 3, arrow=True)
    line(s, [(15.14, 5.7), (15.64, 5.7)], ORANGE, 3, arrow=True)
    text(s, 1.16, 8.65, 8.6, 2.2, [[(L("Einmal im Voraus ", "Once, ahead of time, "), {"bold": True, "color": BLUE}),
                                    (L("werden die Dokumente gelesen und in Chunks geschnitten. Das Embedding-Modell macht aus "
                                       "jedem Chunk einen Vektor, eine Liste von Zahlen, die seine Bedeutung erfasst. Die "
                                       "Vektoren kommen in die Vektordatenbank.",
                                       "the documents are read and cut into chunks. The embedding model turns every chunk into a "
                                       "vector, a list of numbers that captures its meaning. The vectors go into the vector "
                                       "database."), {})]], size=15, line=1.2)
    text(s, 10.3, 8.65, 8.8, 2.2, [[(L("Bei jeder Frage ", "For every question, "), {"bold": True, "color": ORANGE}),
                                    (L("macht dasselbe Modell aus der Frage einen Vektor und durchsucht dieselbe Datenbank. Die "
                                       "nächsten Chunks gehen mit der Frage an das Sprachmodell, und es antwortet mit Quellen.",
                                       "the same model turns the question into a vector and searches the same database. The "
                                       "closest chunks go to the language model with the question, and it answers with "
                                       "sources."), {})]], size=15, line=1.2)
    notes(s, L("Jeder Kasten auf diesem Bild kommt in einem Notebook vor. Die Aufbereitung passiert einmal, die Anfrage bei "
               "jeder Frage; in beiden steckt dasselbe Embedding-Modell. Fragen Sie: Sind wir uns über den Weg einig?",
               "Every box on this picture shows up in a notebook. Ingestion happens once, inference with every question; the "
               "same embedding model works in both. Ask: do we agree on the route?"))

    # ------------------------------------------------------------------------ 10 setup
    s = content("Setup", YELLOW, hands_on)
    steps = [(L("Installieren (seit Folie 2)", "Install (started on slide 2)"),
              f"git clone https://{REPO}.git\ncd workshop-rag/notebooks\nuv sync"),
             (L("Schlüssel eintragen", "Add the key"),
              "cp .env.example .env\nopen -e .env    # Windows: notepad .env\n"
              + L("# Schlüssel vom Whiteboard hinter OPENAI_API_KEY= einfügen",
                  "# paste the key from the whiteboard after OPENAI_API_KEY=")),
             (L("Prüfen und Docling-Modelle laden", "Check, and fetch Docling's models"), "uv run python tools/check_setup_w1.py"),
             (L("Starten", "Start"), "uv run marimo run w1_01_chat.py")]
    y = 2.15
    for i, (head, code) in enumerate(steps):
        rect(s, 1.16, y, 0.42, 0.42, YELLOW)
        text(s, 1.16, y, 0.42, 0.42, str(i + 1), size=16, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 1.85, y - 0.02, 9, 0.45, head, size=18, bold=True)
        text(s, 1.85, y + 0.45, 9.8, 1.2, code, size=15, font="Courier New", color=GREY, line=1.2)
        y += 1.3 + 0.27 * code.count("\n")
    text(s, 1.16, y + 0.2, 10.4, 0.8, [[(L("Fertig, wenn check_setup_w1.py ", "Done when check_setup_w1.py prints "), {}),
                                        ("You're ready for the workshop.", {"bold": True}), (L(" ausgibt.", ""), {})]],
         size=16)
    diagram("live-reload", 12.0, 2.2, 7.6, s)
    text(s, 12.0, 4.0, 7.5, 2.2, [[(L("Der Editor im Notebook enthält den Code des Chatbots. ",
                                      "The editor in the notebook holds the chatbot's code. "), {}),
                                   (L("In app.py speichern und starten", "Save to app.py and start"), {"bold": True}),
                                   (L(" schreibt ihn in app.py. Chainlit bemerkt das und lädt den Chat auf localhost:8000 neu.",
                                      " writes it to app.py. Chainlit notices and reloads the chat at localhost:8000."), {})]],
         size=16, line=1.25)
    for i, (head, value) in enumerate([(L("Chat-Modell", "Chat model"), "gemma-4-31b"),
                                       (L("Embedding-Modell", "Embedding model"), "octen-embedding-8b"),
                                       (L("Läuft auf", "Runs on"), L("unserer eigenen Infrastruktur in Potsdam",
                                                                     "our own infrastructure in Potsdam"))]):
        kicker(s, 12.0, 6.55 + i * 1.15, 7, head)
        text(s, 12.0, 6.95 + i * 1.15, 7.4, 0.45, value, size=17, font="Courier New" if i < 2 else FONT)
    notes(s, L("Schreiben Sie den Schlüssel jetzt ans Whiteboard. tools/check_setup_w1.py lädt beim ersten Mal etwa 500 MB "
               "Docling-Modelle; Notebook 1 funktioniert schon, bevor das fertig ist. Wessen uv sync noch läuft, hebt bitte "
               "die Hand. marimo öffnet das Notebook im Browser, die Sprache stellen Sie oben im Notebook um. Fragen Sie: "
               "Sehen alle 'You're ready'?",
               "Write the key on the whiteboard now. tools/check_setup_w1.py downloads about 500 MB of Docling models the "
               "first time; notebook 1 works before that finishes. Anyone whose uv sync is still running raises a hand. "
               "marimo opens the notebook in the browser; the language switch is at the top of the notebook. Ask: does "
               "everyone see 'You're ready'?"))

    # ------------------------------------------------------------------------ 11 notebook 1
    s = notebook(1, "w1_01_chat", L("Mit einem LLM sprechen", "Talking to an LLM"), 6,
                 [L("Über das Gateway mit dem Modell verbinden", "Connect to the model through the gateway"),
                  L("Nach einem Detail aus einem unserer Paper fragen", "Ask about a detail from one of our papers"),
                  L("Einen Chatbot bauen, der sich erinnert und streamt", "Build a chatbot that remembers and streams")],
                 [L("Persönlichkeit: System-Prompt ändern", "Personality: change the system prompt"),
                  L("Zusatz: Dauer jeder Antwort anzeigen", "Bonus: show how long each answer took")],
                 [("you", "In Kage et al. (2018), what were the lifetime-encoded beads loaded with, and which lifetimes did they have?", 1.3),
                  ("step", L("Das Modell antwortet. Würden Sie sich darauf verlassen?", "The model answers. Would you rely on it?"), 0.5)])
    notes(s, L("S1, 6 Minuten. Erklären Sie das Fachgebiet in einem Satz, bevor jemand fragt: Kage et al. ist Bioanalytik, "
               "genauer Durchflusszytometrie; winzige Beads werden daran unterschieden, wie lange sie nach einem Lichtblitz "
               "leuchten. Niemand muss das Paper verstehen, alle beurteilen nur eine Antwort dazu. Die Teilnehmenden ändern "
               "den Code im Editor und klicken auf In app.py speichern und starten. Halten Sie die Zeit ein und machen Sie "
               "dann weiter; niemand wartet auf die Zusatzaufgaben. Sagen Sie nicht, ob die Antwort stimmt, und geben Sie "
               "keinen Hinweis. Die Teilnehmenden entscheiden in fünf Minuten.",
               "S1, 6 minutes. Explain the domain in one sentence before anyone asks: Kage et al. is bioanalytics, flow "
               "cytometry; tiny beads are told apart by how long they glow after a flash of light. Nobody needs to "
               "understand the paper, they only judge an answer about it. Participants change the code in the editor and "
               "press Save to app.py and start. Keep the time box, then continue; nobody waits for the bonus tasks. Don't "
               "say whether the answer is right, and don't hint. They decide in five minutes."))

    # ------------------------------------------------------------------------ 12 the vote
    s = vote(L("Würden Sie sich darauf verlassen?", "Would you rely on it?"),
             L("Hände hoch.\nBuchstaben merken.", "Hands up.\nRemember your letter."),
             [("Notebook 1", L("Das Modell hat die Kage-Frage beantwortet. Würden Sie sich auf diese Antwort verlassen?",
                               "The model answered the Kage question. Would you rely on this answer?"),
               [L("ja, so wie sie ist", "yes, as it is"), L("ja, nach kurzer Prüfung", "yes, after a quick check"),
                L("nein", "no")])])
    notes(s, L("Verlassen heißt zum Beispiel, die Antwort im eigenen Bericht zu zitieren oder als Tatsache weiterzugeben. "
               "Zählen Sie die Hände pro Buchstabe und schreiben Sie die Zahlen ans Whiteboard. Keine Auflösung, kein "
               "Hinweis: Notebook 4 kommt darauf zurück.\n\n"
               "Wenn die meisten A sagen: 'Klingt überzeugend, oder? Behalten Sie das im Kopf.' Mehr nicht; die Auflösung "
               "erledigt den Rest.\n"
               "Wenn die meisten B sagen, fragen Sie: 'Wie sähe Ihre kurze Prüfung aus?' Sammeln Sie zwei oder drei "
               "Antworten am Whiteboard. Meist sind es diese: googeln (dann müssen Sie das Paper trotzdem lesen), noch "
               "einmal fragen (eine andere Antwort, wieder ohne Quelle), im Paper nachsehen (auf welcher Seite?). Eine "
               "kurze Prüfung ohne Quelle ist nicht kurz.\n"
               "Wenn die meisten C sagen, fragen Sie: 'Wofür ist es dann gut?' Ohne Quelle können Sie die Antwort gar nicht "
               "nutzen. Erst RAG macht sie nutzbar.",
               "Rely on it means, for example, cite it in your report or pass it on as a fact. Count hands per letter and "
               "write the numbers on the whiteboard. No reveal, no hint: notebook 4 comes back to it.\n\n"
               "If most say A: 'It sounds convincing, doesn't it? Keep that in mind.' Nothing more; the reveal does the "
               "rest.\n"
               "If most say B, ask: 'What would your quick check be?' Collect two or three answers on the whiteboard. They "
               "usually are these: google it (then you still have to read the paper), ask again (another answer, still no "
               "source), look it up in the paper (which page?). A quick check without a source is not quick.\n"
               "If most say C, ask: 'Then what is it good for?' Without a source you can't use the answer at all. RAG is "
               "what makes it usable."))

    # ------------------------------------------------------------------------ 13 why
    s = content(L("Halb richtig, und Sie wissen\nnicht, welche Hälfte", "Half right, and you can't\ntell which half"), RED, "MOTIVATION")
    cols = [(ORANGE, L("Kein Zugriff auf\nIhre Dokumente", "No access to\nyour documents"),
             L("Sprachmodelle lernen vor allem aus öffentlichen Daten. Ihre Laborberichte und Paper hinter Paywalls kennen sie nicht.",
               "Language models are trained mostly on public data. Your lab reports and paywalled papers are unknown to them.")),
            (RED, L("Ähnlich statt\nrichtig", "Similar instead\nof right"),
             L("Fehlt die richtige Information, greift das Modell auf Verwandtes zurück: Werte aus ähnlichen Papern landen "
               "in der Antwort zu Ihrem.",
               "When the right information is missing, the model falls back on related material: values from similar "
               "papers end up in the answer about yours.")),
            (YELLOW, L("RAG bestimmt, worauf\ndie Antwort beruht", "RAG decides what the\nanswer is built on"),
             L("Retrieval-Augmented Generation legt fest, welche Dokumente eine Antwort nutzen darf, und nennt die Seite.",
               "Retrieval-augmented generation sets which documents an answer may use, and cites the page."))]
    for i, (colour, head, body) in enumerate(cols):
        x = 1.16 + i * 6.12
        rect(s, x, 2.5, 5.46, 0.08, colour)
        text(s, x, 2.85, 5.5, 0.4, f"0{i + 1}", size=19, bold=True, color=MUTED, spacing=3)
        text(s, x, 3.35, 5.6, 1.2, head, size=25, bold=True, line=1.05)
        text(s, x, 4.75, 5.3, 4.5, body, size=20, line=1.3)
    notes(s, L("Egal, wie Sie abgestimmt haben: Sie konnten es nicht wissen. Es klang richtig, und um es zu prüfen, hätten "
               "Sie das Paper lesen müssen. Das ist das Problem. Notebook 4 prüft Ihre eigene Antwort an den Passagen, die "
               "es im Paper findet. Dafür braucht das Modell zuerst unsere Dokumente in einer Form, die es durchsuchen "
               "kann, und darum geht es in Notebook 2.",
               "Whatever you voted, you had no way to know. It sounded right, and to check it you would have had to read "
               "the paper. That is the problem. Notebook 4 checks your own answer against the passages it finds in the "
               "paper. So first the model needs our documents in a form it can search, and that is notebook 2."))

    # ------------------------------------------------------------------------ 14 notebook 2
    s = content(L("Dokumente lesen", "Reading documents"), YELLOW, hands_on)
    kicker(s, 1.16, 1.85, 9.5, "NOTEBOOK 2 · w1_02_documents · 7 MIN", ORANGE, upper=False)
    diagram("docling", 1.16, 2.45, 8.6, s)
    text(s, 1.16, 6.2, 8.6, 1.6, L("Ein PDF speichert, wo jeder Buchstabe steht. Docling findet Überschriften, Absätze und "
                                   "Tabellen und schreibt Markdown.",
                                   "A PDF stores where to draw each letter. Docling finds headings, paragraphs and tables, "
                                   "and writes Markdown."), size=17, line=1.25)
    diagram("chunking", 10.6, 2.45, 8.6, s)
    text(s, 10.6, 6.2, 8.6, 1.6, L("Erst alle 1000 Zeichen, Nachbarn teilen sich 200. Dann schneidet Docling an "
                                   "Überschriften, Absätzen und Tabellenzeilen.",
                                   "First every 1000 characters, neighbors sharing 200. Then Docling cuts at headings, "
                                   "paragraphs and table rows."), size=17, line=1.25)
    kicker(s, 1.16, 8.05, 9, your_turn)
    numbered(s, 1.16, 8.55, 17, [L("Wo liegen die Schnitte? 300 und 3000, im Notebook", "Where are the cuts? 300 and 3000, in the notebook"),
                                 L("Zusatz: nur die Tabellen, im Chatbot", "Bonus: only the tables, in the chatbot")], gap=0.7)
    notes(s, L("S2, 7 Minuten. Halten Sie die Zeit ein und machen Sie dann weiter; niemand wartet auf die Zusatzaufgaben. "
               "Bevor Sie weitergehen: Sehen alle die Zeile, dass die Chunks gespeichert sind (chunks.json)? Docling braucht "
               "für die drei Paper etwa eine Minute; sprechen Sie währenddessen über das Markdown. GrundschutzKI schneidet "
               "stattdessen an Überschriften; das steht im Anhang.",
               "S2, 7 minutes. Keep the time box, then continue; nobody waits for the bonus tasks. Before you move on, check "
               "that everyone sees the line saying the chunks were saved (chunks.json). Docling needs about a minute for the "
               "three papers; talk through the Markdown while it runs. GrundschutzKI cuts at headings instead; that is in "
               "the appendix."))

    # ------------------------------------------------------------------------ 15 to 16 notebook 2 checkpoint
    nb2 = [("Notebook 2", L("Was wurde aus den Tabellen, als Docling die Paper las?",
                            "What happened to the tables when Docling read the papers?"),
            [L("Sie fielen weg", "They were dropped"), L("Sie wurden zu losen Zahlenzeilen", "They became loose lines of numbers"),
             L("Sie blieben Tabellen, in Markdown", "They stayed tables, in Markdown")]),
           (L("Notebook 2 · Sie sind dran", "Notebook 2 · your turn"),
            L("Was passiert mit Chunks von 300 statt 1000 Zeichen?", "What happens with chunks of 300 characters instead of 1000?"),
            [L("Weniger Chunks, Tabellen bleiben ganz", "Fewer chunks, and tables stay whole"),
             L("Mehr Chunks, mehr davon schneiden durch eine Tabelle", "More chunks, and more of them cut through a table"),
             L("Nichts ändert sich", "Nothing changes")])]
    s = vote(L("Was haben Sie gefunden?", "What did you find?"),
             L("Abstimmen per Hand.\nAuflösung folgt.", "Vote by show of hands.\nAnswers on the next slide."), nb2)
    notes(s, L("Lesen Sie die Fragen vor, dann Hände hoch.", "Read the questions out, then hands up."))
    s = vote(L("Was wir gefunden haben", "What we found"), None, nb2, reveal=[
        ("C", L("Alle 5 Tabellen der drei Paper kamen mit Zeilen und Spalten an, durchsuchbar wie jeder andere Text.",
                "All 5 tables in the three papers came through with their rows and columns, searchable like any other text.")),
        ("B", L("1434 Chunks statt 197, also liegen mehr Grenzen in einer Tabelle. Der Chunker von Docling schneidet "
                "stattdessen zwischen Zeilen.",
                "1434 chunks instead of 197, so more borders fall inside a table. Docling's chunker cuts between rows instead."))])
    rect(s, 1.16, 9.0, 12.6, 1.1, WHITE)
    text(s, 1.5, 9.0, 3, 1.1, L("WEITER", "NEXT"), size=15, bold=True, color=MUTED, spacing=3, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 3.4, 9.0, 10.2, 1.1, L("Die Chunks sind gut. Wie finden wir die passenden zu einer Frage?",
                                   "We have good chunks. How do we find the right ones for a question?"),
         size=18, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, L("Lösen Sie auf und fragen Sie, ob jemand etwas anderes gesehen hat. Das sind die Zahlen aus Aufgabe 1, für "
               "alle drei Paper. Fragen Sie, wer auf Seite 3 von Schmidt eine Tabellenzeile gesehen hat, die über zwei "
               "Chunks verteilt ist.",
               "Reveal the answers and ask whether anyone saw something different. These are the numbers from exercise 1, "
               "for all three papers. Ask who saw a table row split over two chunks on Schmidt page 3."))

    # ------------------------------------------------------------------------ 17 notebook 3
    s = notebook(3, "w1_03_search", L("Suche", "Search"), 8,
                 [L("Sätze einbetten und ihre Ähnlichkeit vergleichen", "Embed sentences and compare how similar they are"),
                  L("Alle Chunks in Qdrant speichern, im Arbeitsspeicher", "Store all chunks in Qdrant, in memory"),
                  L("Den Bot zur Suchmaschine machen, noch ohne LLM", "Turn the bot into a search engine, no LLM yet")],
                 [L("Weniger, bessere Treffer: Score-Schwelle wählen", "Fewer, better results: pick a score cutoff"),
                  L("Zusatz: auf Deutsch fragen", "Bonus: ask in German")],
                 [("you", "What were the lifetime-encoded beads loaded with?", 0.62),
                  ("bot", ("Kage_2018_SciReports.pdf, p. 2  (score 0.76)\n› … loaded with different organic fluorophores …\n\n"
                          "Kage_2018_SciReports.pdf, p. 3  (score 0.62)\n› Table 1. Lifetime codes and respective luminophores …"), 2.55),
                  ("you", "What is the capital of France?", 0.62),
                  ("bot", "Schmidt_2022_SciReports.pdf, p. 8  (score 0.17) …", 0.75)])
    notes(s, L("S3, 8 Minuten. Halten Sie die Zeit ein und machen Sie dann weiter; niemand wartet auf die Zusatzaufgaben. "
               "Bevor Sie weitergehen: Sehen alle die Zeile, dass die Chunks gespeichert sind (index.json)? Lassen Sie die "
               "Frage nach Frankreich stellen, bevor Sie irgendetwas erklären.",
               "S3, 8 minutes. Keep the time box, then continue; nobody waits for the bonus tasks. Before you move on, check "
               "that everyone sees the line saying the chunks were saved (index.json). Have them ask the France question "
               "before you explain anything."))

    # ------------------------------------------------------------------------ 18 why France
    s = content(L("Warum ein Treffer zu Frankreich?", "Why did France get a hit?"), BLUE, basics)
    diagram("embeddings", 1.16, 2.1, 7.4, s)
    diagram("qdrant", 8.95, 2.1, 10.6, s)
    for i, line_ in enumerate([L("Ein Embedding-Modell macht aus Text eine Liste von Zahlen, bei unserem 4096. Ähnliche "
                                 "Bedeutung, ähnliche Richtung.",
                                 "An embedding model turns text into a list of numbers, 4096 with ours. Similar meaning, "
                                 "similar direction."),
                               L("Die Suche liefert die nächsten Chunks, egal wie weit sie entfernt sind.",
                                 "Search returns the closest chunks, however far away they are."),
                               L("Qdrant speichert einen Punkt pro Chunk: den Vektor und eine Payload mit Text, Datei und Seite.",
                                 "Qdrant stores one point per chunk: the vector, and a payload with text, file and page.")]):
        text(s, 1.16, 6.85 + i * 1.0, 17.7, 0.9, [[(f"{i + 1}   ", {"bold": True, "color": BLUE}), (line_, {})]], size=18)
    notes(s, L("Die Zahlen für Katze und Kätzchen sind die, die alle gerade gesehen haben. Fragen Sie dann in die Runde: "
               "Welcher Teil des Systems kennt die Seitenzahl eines Chunks? Die Payload in Qdrant, bei der Aufbereitung aus "
               "den Seitenzahlen von Docling geschrieben; nicht das LLM und nicht das Embedding-Modell. Fragen Sie: Wissen "
               "wir, was wir bisher gebaut haben?",
               "The cat and kitten numbers are the ones they just saw. Then ask the room: which part of the system knows the "
               "page number of a chunk? The payload in Qdrant, written at ingestion from Docling's page numbers; not the LLM, "
               "not the embedding model. Ask: do we know what we've built so far?"))

    # ------------------------------------------------------------------------ 19 break
    s = divider("", L("Pause", "Break"), L("5 Minuten. Im Rückstand? Jetzt Notebook 3 beenden, Notebook 4 braucht index.json.",
                                           "5 minutes. Behind? Finish notebook 3 now: notebook 4 needs its index.json."), GREY)
    notes(s, L("Starten Sie einen sichtbaren Timer über fünf Minuten. Gehen Sie herum: Wer noch keine index.json hat, lässt "
               "Notebook 3 jetzt bis zum Ende laufen.",
               "Start a visible five-minute timer. Walk round: anyone without index.json runs notebook 3 to the end now."))

    # ------------------------------------------------------------------------ 20 notebook 4
    s = content(L("Retrieval-Augmented Generation", "Retrieval-augmented generation"), YELLOW, hands_on)
    kicker(s, 1.16, 1.85, 9.5, "NOTEBOOK 4 · w1_04_rag · 11 MIN", ORANGE, upper=False)
    rag_steps = [("Retrieve", L("die 5 nächsten Chunks", "the 5 closest chunks")),
                 ("Augment", L("den Prompt damit, nummeriert [1] bis [5]", "the prompt with them, numbered [1] to [5]")),
                 ("Generate", L("die Antwort, mit diesen Nummern als Quellen", "the answer, citing those numbers"))]
    for i, (word, rest) in enumerate(rag_steps):
        text(s, 1.16, 2.55 + i * 1.05, 8.8, 1.0, [[(word.upper(), {"bold": True, "color": BLUE, "spacing": 3, "size": 16})],
                                                  [(rest, {"size": 18})]])
    text(s, 1.16, 5.75, 8.8, 1.0, L("Jedes [n] führt zu einem Chunk, und jeder Chunk kennt seine Datei und Seite.",
                                    "Every [n] leads to a chunk, and every chunk remembers its file and page."), size=18, line=1.25)
    kicker(s, 1.16, 7.15, 9, your_turn)
    numbered(s, 1.16, 7.65, 8.8, [L("Wie viel Kontext? 2 Chunks statt 5", "How much context? 2 chunks instead of 5"),
                                  L("Zusatz: streng oder nicht", "Bonus: strict or not"),
                                  L("Zusatz: Belege zeigen; Nachfragen", "Bonus: show the evidence; follow-up questions")], gap=0.72)
    diagram("rag-prompt", 10.5, 2.0, 9.0, s)
    chat(s, 10.5, 5.7, 9.0, 1.1 + 0.62 + 0.25 + 0.5 + 0.25,
         [("you", "What were the beads in Kage et al. loaded with?", 0.62),
          ("step", L("Die Antwort zitiert [1], [2]. Vergleichen Sie mit Notebook 1.",
                     "The answer cites [1], [2]. Compare it with notebook 1."), 0.5)])
    notes(s, L("S4, 11 Minuten. Halten Sie die Zeit ein und machen Sie dann weiter; niemand wartet auf die Zusatzaufgaben. "
               "Es ist dieselbe Frage wie in Notebook 1. Lassen Sie die Teilnehmenden eine Quelle anklicken. Streng oder "
               "nicht ist heute eine Zusatzaufgabe; sie kommt auf der Checkliste auf Folie 24 wieder.",
               "S4, 11 minutes. Keep the time box, then continue; nobody waits for the bonus tasks. It is the same question as "
               "in notebook 1. Let them click a source. Strict or not is a bonus task today; it comes back on the checklist "
               "on slide 24."))

    # ------------------------------------------------------------------------ 21 the reveal
    s = content(L("Würden Sie sich noch darauf verlassen?", "Would you still rely on it?"), YELLOW, "CHECKPOINT",
                logo=False, background=GREY)
    rect(s, 1.16, 2.3, 10.4, 5.3, WHITE)
    text(s, 1.5, 2.5, 9.8, 0.4, L("DIE ANTWORT AUS NOTEBOOK 1, GEPRÜFT IN NOTEBOOK 4 (EIN LAUF)",
                                  "THE NOTEBOOK 1 ANSWER, JUDGED IN NOTEBOOK 4 (ONE RUN)"), size=13, bold=True, color=MUTED, spacing=1)
    judged = [(True, L("Die Beads waren mit Quantenpunkten (QDs) beladen.", "The beads were loaded with quantum dots (QDs).")),
              (False, L("Drei Arten von Quantenpunkten, für unterscheidbare Lebensdauern.",
                        "Three types of quantum dots, for distinct lifetime signatures.")),
              (False, L("Eine Art mit kurzer Lebensdauer von etwa 10 ns.", "One type had a short lifetime of about 10 ns.")),
              (False, L("Eine Art mit mittlerer Lebensdauer von etwa 25 ns.", "One type had a medium lifetime of about 25 ns.")),
              (False, L("Eine Art mit langer Lebensdauer von etwa 50 ns.", "One type had a long lifetime of about 50 ns.")),
              (False, L("Die Beads dienten als Marker, um Drift beim Imaging zu korrigieren.",
                        "The beads were fiducial markers to correct for drift during imaging."))]
    text(s, 1.5, 3.05, 9.8, 3.6, [[("✓  " if ok else "✗  ", {"bold": True, "color": "2F9E62" if ok else RED}), (claim, {})]
                                  for ok, claim in judged], size=16, line=1.4)
    text(s, 1.5, 6.75, 9.8, 0.7, [[("faithfulness  ", {"color": GREY}), (L("0,17", "0.17"), {"bold": True, "size": 26})]],
         size=20, font="Courier New")
    rect(s, 12.0, 2.3, 7.5, 5.3, WHITE)
    text(s, 12.35, 2.5, 7.0, 0.4, L("WAS IM PAPER STEHT · TABELLE 1, SEITE 3", "WHAT THE PAPER SAYS · TABLE 1, PAGE 3"),
         size=13, bold=True, color=MUTED, spacing=1)
    text(s, 12.35, 3.2, 6.9, 4.2, [[(L("Organische Farbstoffe in PMMA-Beads", "Organic dyes in PMMA beads"), {})],
                                   [(L("1,7 bis 7,9 ns", "1.7 to 7.9 ns"), {"bold": True, "size": 30})],
                                   [(" ", {"size": 10})],
                                   [(L("Quantenpunkte in Melamin-Beads", "Quantum dots in melamine beads"), {})],
                                   [(L("22,6 ns", "22.6 ns"), {"bold": True, "size": 30})]],
         size=18, line=1.2)
    rect(s, 1.16, 8.0, 18.34, 1.25, YELLOW)
    text(s, 1.5, 8.0, 17.8, 1.25, [[(L("Mit RAG lesen Sie das Paper auch nicht: ", "With RAG you don't read the paper either: "),
                                     {"bold": True}),
                                    (L("Klick auf [1], und Seite 3 öffnet sich.", "click [1], and page 3 opens."), {})]],
         size=20, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, L("Gehen Sie zurück zur Abstimmung am Whiteboard. Die ✗-Zeilen sind das, was niemand sehen konnte; eine Aussage "
               "(Quantenpunkte) stimmte, und der Kasten zum Paper zeigt die echten Werte. Sie wissen es erst, wenn Sie die "
               "Quelle prüfen, und RAG macht daraus einen Klick. Das ist ein Lauf; alle sehen ihre eigene Antwort aus "
               "Notebook 1 geprüft, mit eigenen Aussagen und eigenem Score. ✗ heißt: nicht durch die fünf Chunks belegt, "
               "nicht automatisch falsch. Auch eine wahre Aussage, die die Suche verpasst hat, bekommt ✗. Deshalb zählt der "
               "Klick.\n\n"
               "Wenn die meisten A gesagt haben: Fünf von sechs Aussagen waren in den Chunks nicht belegt, und der Kasten "
               "zum Paper zeigt, dass sie falsch sind. Sie hätten sie verwendet.\n"
               "Wenn die meisten B gesagt haben: Zeigen Sie auf die kurzen Prüfungen am Whiteboard. Dieser Klick ist die "
               "kurze Prüfung.\n"
               "Wenn die meisten C gesagt haben: Der Instinkt war richtig, und jetzt gibt es einen Weg zu prüfen.\n\n"
               "Fragen Sie: Sehen wir, wie weit wir gekommen sind? Dann: Das galt für unsere Paper; gilt es auch für Ihre?",
               "Go back to the vote on the whiteboard. The ✗ lines are what nobody could see; one claim (quantum dots) was "
               "right, and the paper box shows the real values. You only know once you check the source, and RAG makes that "
               "one click. This is one run; everyone sees their own notebook 1 answer judged, with its own claims and score. "
               "✗ means not backed by the five chunks, not automatically false: a true claim the search missed gets ✗ too. "
               "That is why the click matters.\n\n"
               "If most said A: five of six claims had no backing in the chunks, and the paper box shows they are wrong. "
               "You would have used them.\n"
               "If most said B: point at the quick checks on the whiteboard. This click is the quick check.\n"
               "If most said C: right instinct, and now there is a way to check.\n\n"
               "Ask: do we see how far we've come? Then: that held on our papers; does it hold on yours?"))

    # ------------------------------------------------------------------------ 22 notebook 5
    s = content(L("Alles zusammen", "Putting it together"), YELLOW, hands_on)
    kicker(s, 1.16, 1.85, 9.5, "NOTEBOOK 5 · w1_05_together · 6 MIN", ORANGE, upper=False)
    diagram("overview", 1.16, 2.45, 10.3, s)
    kicker(s, 12.3, 2.45, 7.4, L("Sie sind dran · im Chatbot · + nur bei Zeit", "Your turn · in the chatbot · + only if time"))
    numbered(s, 12.3, 2.95, 7.2, [L("Ihr eigenes Dokument: PDF anhängen, fragen, Seite und Score prüfen",
                                    "Your own document: attach a PDF, ask, check the page and the score"),
                                  L("Zusatz: nur mit diesem Dokument chatten", "Bonus: chat with this document only")], gap=1.25)
    pieces = [(L("PDF mit Docling lesen", "Read a PDF with Docling"), "2"), (L("In Chunks schneiden", "Cut into chunks"), "2"),
              (L("Text in Vektoren umwandeln", "Turn text into vectors"), "3"),
              (L("In Qdrant speichern und suchen", "Store and search in Qdrant"), "3"),
              (L("Aus den Chunks antworten", "Answer from the chunks"), "4"), (L("Seite zitieren", "Cite the page"), "4"),
              (L("Antwort bewerten", "Score the answer"), "4"), (L("Ihr eigenes PDF", "Your own PDF"), "5")]
    kicker(s, 1.16, 6.6, 9, L("Baustein · Notebook", "Piece · notebook"))
    for i, (piece, nb) in enumerate(pieces):
        x, y = 1.16 + (i % 4) * 4.45, 7.1 + (i // 4) * 0.95
        rect(s, x, y, 4.25, 0.75, SAND)
        text(s, x + 0.2, y, 3.4, 0.75, piece, size=15, anchor=MSO_ANCHOR.MIDDLE, line=1.0)
        text(s, x + 3.55, y, 0.5, 0.75, nb, size=20, bold=True, color=ORANGE, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.16, 9.25, 12.6, 0.9, [[(L("Ihr PDF geht an das AISC-Gateway in Potsdam. ", "Your PDF goes to the AISC gateway in Potsdam. "),
                                      {"bold": True}),
                                     (L("Nur Test- oder öffentliche Dokumente.", "Test or public documents only."), {})]],
         size=16, color=RED)
    notes(s, L("S5, 6 Minuten. Halten Sie die Zeit ein und machen Sie dann weiter; niemand wartet auf die Zusatzaufgaben. "
               "Der Score ist schon in der App. Rechnen Sie mit mindestens einer Antwort, die schlechter ist als bei den "
               "Papern; genau darum geht es. Ein gescanntes PDF hat keine Textebene, und ohne OCR bekommt der Bot nichts, "
               "woraus er antworten kann.",
               "S5, 6 minutes. Keep the time box, then continue; nobody waits for the bonus tasks. The score is already in "
               "the app. Expect at least one answer that is worse than on the papers; that's the point. A scanned PDF has "
               "no text layer, and with OCR off the bot gets nothing to answer from."))

    # ------------------------------------------------------------------------ 23 to 24 transfer: question, then what often goes wrong
    for reveal in (False, True):
        s = content(L("Ihre eigenen Dokumente", "Your own documents"), YELLOW, "TRANSFER")
        for i, question in enumerate([L("Für welche Dokumente würden Sie das nutzen?", "Which documents would you use this for?"),
                                      L("Was geht wohl zuerst schief, und warum?", "What do you expect to go wrong first, and why?")]):
            rect(s, 1.16 + i * 9.0, 2.4, 8.6, 3.6, SAND)
            text(s, 1.6 + i * 9.0, 2.75, 7.8, 0.5, L(f"FRAGE {i + 1}", f"QUESTION {i + 1}"), size=15, bold=True, color=MUTED, spacing=3)
            text(s, 1.6 + i * 9.0, 3.35, 7.8, 2.4, question, size=30, bold=True, line=1.1)
        if reveal:
            rect(s, 1.16, 6.35, 17.7, 1.0, WHITE, line="D0D3D6")
            text(s, 1.5, 6.35, 3.6, 1.0, L("WAS OFT SCHIEFGEHT", "WHAT OFTEN GOES WRONG"), size=13, bold=True, color=MUTED,
                 spacing=1, anchor=MSO_ANCHOR.MIDDLE, line=1.0)
            text(s, 5.2, 6.35, 13.4, 1.0, L("Gescannte PDFs  ·  Tabellen  ·  Fragen über mehrere Dokumente",
                                            "Scanned PDFs  ·  tables  ·  questions across several documents"), size=20,
                 anchor=MSO_ANCHOR.MIDDLE)
            kicker(s, 1.16, 7.75, 17, L("Bevor Sie einer Antwort trauen · die Liste steht am Ende von Notebook 5",
                                        "Before you trust an answer · the list is at the end of notebook 5"))
            checks = [L("Quelle anklicken", "Click the source"),
                      L("Niedriger Score: ✗-Aussagen prüfen", "Low score: check the ✗ claims"),
                      L("Hoher Score: trotzdem Lücken prüfen", "High score: still check what's missing"),
                      L("Scan oder Tabellen? Eingabe prüfen", "Scanned PDF or tables? Check what went in"),
                      L("Mehrere Dokumente? Suche kann eins verpassen", "Several documents? Search may miss one"),
                      L("Fehler teuer? Strengen Prompt behalten", "Costly if wrong? Keep \"say you don't know\"")]
            for i, check in enumerate(checks):
                x, y = 1.16 + (i % 3) * 5.95, 8.3 + (i // 3) * 1.05
                rect(s, x, y, 0.5, 0.5, YELLOW)
                text(s, x, y, 0.5, 0.5, str(i + 1), size=17, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
                text(s, x + 0.7, y - 0.15, 5.1, 0.8, check, size=16, anchor=MSO_ANCHOR.MIDDLE, line=1.05)
            notes(s, L("Vergleichen Sie nach der Runde mit dem, was die Leute gesagt haben. Dann die Liste, die auf Folie 8 "
                       "versprochen wurde: Lesen Sie sie vor, eine Zeile nach der anderen; jede Zeile ist etwas, das alle "
                       "heute gesehen haben. Punkt 6 ist die Zusatzaufgabe streng oder nicht aus Notebook 4. Schließen Sie "
                       "den Kreis mit der Whiteboard-Liste von Folie 8. Fragen Sie: Können Sie das allein wiederholen?",
                       "After the round, compare with what people said. Then the list promised on slide 8: read it out, one "
                       "line each; every line is something they saw today. Point 6 is the strict-or-not bonus task from "
                       "notebook 4. Close the loop with the whiteboard list from slide 8. Ask: can you repeat it on your own?"))
        else:
            text(s, 1.16, 6.65, 17.7, 0.6, L("Ein Satz pro Person, reihum.", "One sentence each, round the room."), size=24, color=GREY)
            notes(s, L("Ein Satz pro Person, zum Beispiel 'meine 200 Paper zu X; ich erwarte, dass die Tabellen kaputtgehen, "
                       "weil ...'. Ab 12 Personen Tische zu viert, ein Satz pro Tisch. Dann die nächste Folie. Falls jemand "
                       "fragt, warum man nicht alle PDFs in den Prompt packt: Kosten pro Frage, Seitenangaben und Sammlungen, "
                       "die größer sind als jedes Kontextfenster.",
                       "One sentence each, for example 'my 200 papers on X; I expect the tables to break, because ...'. Above "
                       "12 people, tables of four, one sentence per table. Then the next slide. If someone asks why not put "
                       "all PDFs in the prompt: cost per question, page citations, and collections larger than any context "
                       "window."))

    # ------------------------------------------------------------------------ 25 where to take this
    s = content(L("Wie es weitergeht", "Where to take this"), BLUE, L("NÄCHSTE SCHRITTE", "NEXT STEPS"))
    rows = [(L("Heute", "Today"), L("Das Template", "The template")),
            (L("Ein Chunker für jede Datei", "One chunker for every file"),
             L("Ein Chunker pro Datenquelle, in einer Config-Datei festgelegt", "A chunker per data source, set in a config file")),
            (L("Qdrant im Speicher, bei jedem Start neu", "Qdrant in memory, rebuilt on every start"),
             L("Qdrant-Server, einmal befüllt, aktualisiert bei Dateiänderungen", "Qdrant server, ingested once, updated when files change")),
            (L("Nur Vektorsuche", "Vector search only"),
             L("Hybride Suche: Vektoren plus Stichwortsuche", "Hybrid search: vectors plus keyword matching")),
            (L("Faithfulness, eine Antwort nach der anderen", "Faithfulness, one answer at a time"),
             L("Eine Evaluations-App, die Setups vergleicht", "An evaluation app that compares setups"))]
    for i, (today, template) in enumerate(rows):
        y = 2.15 + i * 0.86
        fill = BLUE if i == 0 else ("F2F1EE" if i % 2 else WHITE)
        rect(s, 1.16, y, 17.7, 0.82, fill)
        ink, b = (WHITE, True) if i == 0 else (INK, False)
        text(s, 1.45, y, 6.9, 0.82, today, size=16, bold=b, color=ink, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 8.6, y, 10.1, 0.82, template, size=16, bold=b, color=ink, anchor=MSO_ANCHOR.MIDDLE)
    for i, (code, label, link) in enumerate([(qr("https://" + TEMPLATE, "qr-template"), L("Das Template", "The template"),
                                              L("aihpi/pilotproject-rag-template auf GitHub",
                                                "aihpi/pilotproject-rag-template on GitHub")),
                                             ("qr-office-hours.png", L("Sprechstunde", "Office hours"),
                                              L("Sie hängen an Ihrer eigenen Sammlung? Termin buchen.",
                                                "Stuck on your own collection? Book a slot.")),
                                             ("qr-apply.png", L("Pilotprojekte", "Pilot projects"),
                                              L("Mit uns bauen; Bewerbung alle drei Monate.",
                                                "Build it with us; applications every three months."))]):
        x = 1.16 + i * 6.0
        image(s, code, x, 6.85, w=1.9)
        text(s, x + 2.15, 7.0, 3.7, 0.5, label, size=18, bold=True)
        text(s, x + 2.15, 7.55, 3.7, 1.6, link, size=14, color=GREY, line=1.2)
    notes(s, L("Mit dem Template beginnt ein echtes Projekt. Die Sprechstunde hilft, wenn Sie bei Ihrer Sammlung nicht "
               "weiterkommen; das sind dieselben Angebote wie auf Folie 7. SENTRA und GrundschutzKI (Anhang) sind zwei "
               "Pilotprojekte, die so gebaut wurden.",
               "The template is where a real project starts. Office hours help if you get stuck on your collection; these are "
               "the same offers as on slide 7. SENTRA and GrundschutzKI (appendix) are two pilot projects built this way."))

    # ------------------------------------------------------------------------ 26 feedback
    s = prs.slides.add_slide(BLANK)
    text(s, 1.67, 1.85, 13.5, 1.2, L("Ihr Feedback zählt", "Your feedback counts"), size=56, bold=True, color=GREY)
    text(s, 1.67, 3.1, 10.5, 1.3, L("Wir richten die nächsten Workshops nach Ihren Antworten aus. Zwei Minuten reichen.",
                                    "We shape our next workshops around your answers. Two minutes is enough."), size=22, line=1.25)
    rect(s, 1.67, 4.55, 1.25, 0.08, RED)
    image(s, "qr-feedback.png", 1.67, 4.97, w=2.92)
    text(s, 5.05, 5.6, 6, 2.2, [[("kisz@hpi.de", {"link": "mailto:kisz@hpi.de"})], [("hpi.de/kisz", {"link": "https://hpi.de/kisz"})],
                                [("Felix Boelter  |  Mario Tormo Romero", {"color": GREY, "size": 16})]], size=22, line=1.4)
    rect(s, 1.67, 8.3, 7.4, 0.02, "D0D3D6")
    text(s, 1.67, 8.5, 8, 0.4, L("WEITERMACHEN", "KEEP GOING"), size=15, bold=True, color=RED, spacing=3)
    text(s, 1.67, 8.95, 9.0, 1.0, [[(REPO, {"link": "https://" + REPO}), (L("  ·  dieser Workshop", "  ·  this workshop"), {"color": GREY})],
                                   [(TEMPLATE, {"link": "https://" + TEMPLATE}), (L("  ·  Template", "  ·  template"), {"color": GREY})]], size=14, line=1.3)
    image(s, "logo-kisz.png", 16.45, 0.74, w=2.8)
    image(s, "logo-bmftr.png", 16.41, 1.98, w=2.8)
    image(s, "hpi-tagline.png", 0.76, 10.23, w=2.92)
    image(s, "hpi-building.png", 9.72, 6.72, w=11.72)
    notes(s, L("Ab 1:40 bleiben fünf Minuten für Fragen. Lassen Sie den QR-Code stehen, solange die Antworten eingehen. "
               "Kontakt: kisz@hpi.de.",
               "At 1:40 there are five minutes left for questions. Leave the QR code up while the answers come in. Contact: "
               "kisz@hpi.de."))

    # ======================================================================== appendix
    s = divider("", L("Anhang", "Appendix"), L("Hintergrund für Fragen, nicht Teil des Hauptwegs.",
                                               "Background for questions, not part of the main path."), GREY)
    notes(s, L("Alles nach dieser Folie ist für Fragen und zum Nachlesen.",
               "Everything after this slide is for questions and for reading afterwards."))

    s = content(L("RAG in der Praxis", "RAG in practice"), ORANGE, L("IN DER PRAXIS", "IN PRACTICE"))
    for i, (shot, name, what, code) in enumerate([
            ("screenshot-sentra.png", "SENTRA",
             L("Wissenschaftliche Dienste des Deutschen Bundestags: semantische Suche in Gutachten, eine KI-Zusammenfassung, "
               "jede Aussage mit ihrem Gutachten belegt.",
               "Research Services of the German Bundestag: semantic search across expert reports, an AI summary, every "
               "statement traced to its report."), "github.com/aihpi/pilotproject-sentra"),
            ("screenshot-grundschutzki.png", "GrundschutzKI",
             L("IT-Grundschutz: Fragen in Alltagssprache, eine kurze Antwort mit Sprunglink, daneben das BSI-Original.",
               "IT baseline protection: questions in plain language, a short answer with a jump link, the BSI original "
               "open next to it."), "github.com/aihpi/pilotprojekt-GrundschutzKI")]):
        x = 1.16 + i * 9.35
        pic = image(s, shot, x, 2.2, w=8.7)
        if pic.height > Inches(4.6):  # keep both screenshots the same height
            pic.height, pic.width = Inches(4.6), int(pic.width * Inches(4.6) / pic.height)
        text(s, x, 7.05, 8.7, 0.5, name, size=22, bold=True)
        text(s, x, 7.6, 8.5, 1.3, what, size=16, line=1.25)
        text(s, x, 8.95, 8.7, 0.4, code, size=14, color="DC640D", font="Courier New")
    text(s, 1.16, 9.8, 17.5, 0.5, [[(L("Semantische Suche  ·  KI-Zusammenfassung  ·  Quellen für Transparenz.  ",
                                       "Semantic search  ·  an AI summary  ·  sources for transparency.  "), {"bold": True}),
                                    (L("Heute bauen Sie dasselbe im Kleinen.", "Today you build the same thing, small."),
                                     {"color": GREY})]], size=17)
    notes(s, L("Heute gibt es keine Live-Demo; diese beiden zeigen RAG im echten Einsatz. SENTRA bearbeitet bei den "
               "Wissenschaftlichen Diensten des Bundestags bis zu 2000 Anfragen im Jahr. Mit GrundschutzKI erledigen "
               "Organisationen den IT-Grundschutz selbst statt mit externer Beratung, auch mit Blick auf NIS2.",
               "There is no live demo today; these two show RAG in real use. SENTRA handles up to 2000 requests a year at the "
               "Bundestag's research services. With GrundschutzKI, organizations handle IT baseline protection themselves "
               "instead of hiring external consultants, also with NIS2 in mind."))

    s = content(L("Vom Dokument zu Chunks", "From document to chunks"), BLUE, basics)
    kicker(s, 1.16, 2.0, 8.6, L("Schritt 1 · Docling liest die Seite", "Step 1 · Docling reads the page"))
    diagram("docling", 1.16, 2.5, 8.6, s)
    text(s, 1.16, 6.3, 8.6, 1.6, L("Ein PDF speichert nur, wo jeder Buchstabe steht. Docling findet Überschriften, Absätze, "
                                   "Tabellen und Abbildungen und schreibt Markdown.",
                                   "A PDF only stores where to draw each letter. Docling finds headings, paragraphs, tables "
                                   "and figures, and writes Markdown."), size=17, line=1.25)
    kicker(s, 10.5, 2.0, 8.6, L("Schritt 2 · in Chunks schneiden", "Step 2 · cut into chunks"))
    diagram("chunking", 10.5, 2.5, 8.6, s)
    B = {"bold": True}
    text(s, 10.5, 5.75, 8.8, 4.5, L(
        [[("Feste Größe", B), ((" schneidet alle 1000 Zeichen, mit 200 Zeichen Überlappung. Einfach und für jedes Dokument "
                               "gleich, trifft aber womöglich eine Tabelle."), {})],
         [(" ", {"size": 6})],
         [("Unser Notebook", B), ((" nutzt den HybridChunker von Docling. Er schneidet an Überschriften, Absätzen und "
                                  "Tabellenzeilen, unter 256 Tokens."), {})],
         [(" ", {"size": 6})],
         [("GrundschutzKI", B), ((" schneidet an jeder Überschrift, weil die BSI-Standards klar gegliedert sind. Ein Chunk "
                                 "behält seinen Titel."), {})]],
        [[("Fixed size", B), ((" cuts every 1000 characters, with 200 overlap. Simple and the same for every document, but "
                              "it may cut through a table."), {})],
         [(" ", {"size": 6})],
         [("Our notebook", B), ((" uses Docling's HybridChunker. It cuts at headings, paragraphs and table rows, below 256 "
                                "tokens."), {})],
         [(" ", {"size": 6})],
         [("GrundschutzKI", B), ((" cuts at every heading, because the BSI standards are clearly structured. A chunk keeps "
                                 "its title."), {})]]), size=16, line=1.25)
    notes(s, L("3 Minuten. Die feste Größe zeigt das Problem; den HybridChunker von Docling nutzen die Notebooks ab Notebook 2. "
               "Strukturierte Dokumente lassen sich entlang der Überschriften besser schneiden.",
               "3 minutes. Fixed size shows the problem; Docling's HybridChunker is what the notebooks use from notebook 2 on. "
               "Structured documents chunk better along headings."))

    s = content(L("Prompt und Quellenangaben", "Prompt and citations"), BLUE, basics)
    diagram("rag-prompt", 1.16, 2.0, 11.4, s)
    diagram("citations", 1.16, 6.5, 9.3, s)
    for i, (word, rest) in enumerate(rag_steps):
        text(s, 13.4, 2.3 + i * 1.25, 6.2, 1.1, [[(word.upper(), {"bold": True, "color": BLUE, "spacing": 3, "size": 16})],
                                                 [(rest, {"size": 17})]])
    text(s, 13.4, 6.9, 6.2, 2.5, L("Jedes [n] führt zurück zu einem Chunk, und jeder Chunk kennt seine Datei und Seite. Mehr "
                                   "ist eine Quellenangabe nicht.",
                                   "Every [n] leads back to a chunk, and every chunk remembers its file and page. That is all "
                                   "a citation is."), size=17, line=1.25)
    notes(s, L("3 Minuten. RAG steht für Retrieve, Augment, Generate. Quellenangaben sind Buchhaltung, keine Magie.",
               "3 minutes. RAG stands for retrieve, augment, generate. Citations are bookkeeping, not magic."))

    s = content(L("Taugt die Antwort etwas?", "Is the answer any good?"), BLUE, "EVALUATION")
    text(s, 1.16, 2.0, 17.6, 1.2, L("Faithfulness haben Sie in Notebook 4 berechnet. Chunk-Größe oder Anzahl der Chunks "
                                    "geändert? Messen Sie, ob es geholfen hat. Keiner der beiden Scores braucht eine von Hand "
                                    "geschriebene richtige Antwort.",
                                    "You scored faithfulness in notebook 4. Changed the chunk size or the number of chunks? "
                                    "Measure whether it helped. Neither score needs a hand-written correct answer."),
         size=18, line=1.25)
    for i, (name, question, formula, how) in enumerate([
            ("Faithfulness", L("Ist jede Aussage durch die gefundenen Chunks belegt?", "Is every claim backed by the retrieved chunks?"),
             L("belegte Aussagen ÷ alle Aussagen", "supported claims ÷ all claims"),
             L("Ein Judge-Modell zerlegt die Antwort in Aussagen und prüft jede an den Chunks. 0,5 heißt, die Hälfte der "
               "Aussagen hat keine Quelle.",
               "A judge model splits the answer into claims and checks each one against the chunks. 0.5 means half the "
               "claims have no source.")),
            (L("Relevanz", "Relevance"), L("Geht die Antwort auf die Frage ein?", "Does the answer address the question?"),
             L("Ähnlichkeit(Fragen aus Antwort, echte Frage)", "similarity(questions from answer, real question)"),
             L("Ein Judge-Modell schreibt die Fragen, zu denen diese Antwort passt; ihre Embeddings werden mit der "
               "gestellten Frage verglichen.",
               "A judge model writes the questions this answer would fit; their embeddings are compared with the question "
               "that was asked."))]):
        x = 1.16 + i * 9.0
        rect(s, x, 3.35, 8.6, 5.0, "F2F1EE")
        text(s, x + 0.4, 3.6, 7.9, 0.6, name, size=26, bold=True, color=BLUE)
        text(s, x + 0.4, 4.3, 7.9, 0.9, question, size=18, bold=True)
        rect(s, x + 0.4, 5.25, 7.8, 0.8, WHITE)
        text(s, x + 0.6, 5.25, 7.5, 0.8, formula, size=16, font="Courier New", anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 0.4, 6.35, 7.8, 1.9, how, size=16, line=1.25, color=GREY)
    text(s, 1.16, 8.75, 17.6, 1.2, [[(L("Das Template", "The template"), {"bold": True}),
                                     (L(" zeigt beide Scores zu jeder Antwort als Badge im Chat, und eine Evaluations-App "
                                        "vergleicht Konfigurationen. Gebaut mit Ragas.",
                                        " shows both scores for every answer as a badge in the chat, and an evaluation app "
                                        "compares configurations. Built on Ragas."), {})]], size=17, line=1.25)
    notes(s, L("1 bis 2 Minuten als Rückblick: Faithfulness haben die Teilnehmenden in Notebook 4 selbst gebaut, Relevanz ist "
               "neu. Verbinden Sie es mit den Aufgaben: 2 statt 15 Chunks und Chunk-Größe 300 statt 3000 sind genau die "
               "Änderungen, die man so messen würde.",
               "1 to 2 minutes as a recap: participants built faithfulness themselves in notebook 4, and relevance is new. "
               "Link it to the exercises: 2 versus 15 chunks and a chunk size of 300 versus 3000 are exactly the changes you "
               "would measure this way."))

    # ------------------------------------------------------------------------ page numbers, once the order is final
    for number, slide in enumerate(prs.slides, start=1):
        if number > 1:
            text(slide, 19.0, 10.9, 0.8, 0.35, str(number), size=14, color=MUTED, align=PP_ALIGN.RIGHT)

    pptx = HERE.parent / f"{OUT[lang]}.pptx"
    prs.save(pptx)
    print(f"wrote {pptx.name}, {len(prs.slides)} slides")
    return pptx


def export_pdf(pptx):
    """Writes a PDF next to the pptx with LibreOffice (soffice); without it, export the pptx from PowerPoint by hand."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        print(f"soffice not found: open {pptx.name} in PowerPoint and use File > Export > PDF")
        return
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pptx.parent), str(pptx)], check=True)
    print(f"wrote {pptx.with_suffix('.pdf').name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", choices=["de", "en"], help="build one language only (default: both)")
    parser.add_argument("--no-pdf", action="store_true", help="write the pptx only")
    args = parser.parse_args()
    for lang in [args.lang] if args.lang else ["de", "en"]:
        deck = build(lang)
        if not args.no_pdf:
            export_pdf(deck)
