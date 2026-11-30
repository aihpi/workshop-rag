import chainlit as cl
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

# These PDFs contain real text, so we skip OCR (reading text out of images).
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False))}
)


chunker = HybridChunker()  # cuts along headings, paragraphs and table rows


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(content="Attach a PDF (paperclip icon, or drag it in) and I'll show you what Docling reads.").send()


@cl.on_message
async def on_message(message: cl.Message):
    pdfs = [file for file in message.elements if file.name.lower().endswith(".pdf")]
    if not pdfs:
        await cl.Message(content="Please attach a PDF.").send()
        return

    for pdf in pdfs:
        async with cl.Step(name=f"Docling reads {pdf.name}"):
            document = (await cl.make_async(converter.convert)(pdf.path)).document
        pages = [document.export_to_markdown(page_no=number) for number in document.pages]
        chunks = list(chunker.chunk(dl_doc=document))

        await cl.Message(
            content=f"**{pdf.name}**: {len(pages)} pages, {len(chunks)} chunks. This is page 1:\n\n---\n\n{pages[0]}"
        ).send()
        # Bonus: send every table Docling found.
