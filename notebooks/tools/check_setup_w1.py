"""Run once you have the key, from notebooks/:  uv run python tools/check_setup_w1.py

Checks your gateway key and the two RAG I models, and downloads Docling's models
(about 500 MB) and its chunker's tokenizer, so notebook w1_02 doesn't have to wait for them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `ragkit` imports from tools/

import transformers
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from ragkit.config import W1_CHAT_MODEL, W1_EMBED_MODEL
from ragkit.embed import client
from ragkit.w1_app import PAPERS_DIR

transformers.logging.set_verbosity_error()  # hides a harmless warning about long texts
llm = client()  # reads OPENAI_API_KEY from notebooks/.env

print(f"Chat model {W1_CHAT_MODEL} ...", end=" ", flush=True)
llm.chat.completions.create(model=W1_CHAT_MODEL, messages=[{"role": "user", "content": "Hi"}], max_tokens=5)
print("ok")

print(f"Embedding model {W1_EMBED_MODEL} ...", end=" ", flush=True)
llm.embeddings.create(model=W1_EMBED_MODEL, input=["Hi"])
print("ok")

print("Docling (the first run downloads its models, a few minutes) ...", flush=True)
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False))}
)
document = converter.convert(PAPERS_DIR / "Schmidt_2022_SciReports.pdf").document
list(HybridChunker().chunk(dl_doc=document))  # also downloads the chunker's tokenizer
print("ok\n\nYou're ready for the workshop.")
