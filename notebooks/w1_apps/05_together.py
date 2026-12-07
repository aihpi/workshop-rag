import json
import os
import re
import shutil
import uuid
from pathlib import Path

import chainlit as cl
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAIError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv("../../.env")  # notebooks/.env; the app runs in notebooks/work/w1
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemma-4-31b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "octen-embedding-8b")
PAPERS = "../../raw_data/papers"  # the three PDFs, seen from notebooks/work/w1
llm = AsyncOpenAI(base_url=os.environ["OPENAI_API_BASE"], api_key=os.environ["OPENAI_API_KEY"])
# These PDFs contain real text, so we skip OCR (reading text out of images).
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False))}
)
SYSTEM_PROMPT = (
    "Answer the question using only the context below. "
    "If the context does not contain the answer, say that you don't know. "
    "After each statement, cite the context it comes from as [1], [2], …"
)


JUDGE = (
    "Split the answer into its individual factual claims. For each claim, decide whether the context supports it. "
    'Reply with JSON only, in this form: {"claims": [{"claim": "...", "supported": true}]}'
)


# Notebook 4: a second model call checks every claim against the chunks.
async def faithfulness(answer, context):
    reply = await llm.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": JUDGE},
            {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
        ],
        response_format={"type": "json_object"},
    )
    claims = json.loads(reply.choices[0].message.content)["claims"]
    if not claims:  # "I don't know" makes no claims, so there is nothing to check
        return None
    return sum(claim["supported"] for claim in claims) / len(claims)  # True counts as 1


# Notebook 2: Docling's chunker cuts along headings, paragraphs and table rows.
chunker = HybridChunker()


# Notebook 3: text in, vectors out; question in, closest chunks out.
async def embed(texts):
    response = await llm.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


async def search(question, limit=5):
    # Bonus: only search the file from cl.user_session, if there is one.
    return db.query_points("papers", query=(await embed([question]))[0], limit=limit).points


def store(chunks):
    # New ids continue after the points already stored, so a new PDF doesn't overwrite the papers.
    first_id = db.count("papers").count
    db.upsert(
        "papers",
        points=[
            PointStruct(
                id=first_id + number,
                vector=item["vector"],
                payload={field: item[field] for field in ("source", "page", "text", "path")},
            )
            for number, item in enumerate(chunks)
        ],
    )


paper_chunks = json.loads(Path("index.json").read_text())
db = QdrantClient(":memory:")
db.create_collection(
    "papers",
    vectors_config=VectorParams(size=len(paper_chunks[0]["vector"]), distance=Distance.COSINE),
)
# Each chunk also gets the path of its PDF, for the source links.
store([{**item, "path": f"{PAPERS}/{item['source']}"} for item in paper_chunks])


async def add_pdf(path, name):
    """The 'ahead of time' half for one new PDF: read, chunk, embed, store."""
    # Chainlit deletes uploads when the chat ends; a copy keeps the source links working in later chats.
    # The random prefix keeps two uploads with the same file name apart.
    kept = Path("uploads") / f"{uuid.uuid4().hex[:8]}_{Path(name).name}"
    kept.parent.mkdir(exist_ok=True)
    shutil.copyfile(path, kept)
    path = str(kept)
    async with cl.Step(name=f"Docling reads {name}"):
        document = (await cl.make_async(converter.convert)(path)).document
    async with cl.Step(name="Cut into chunks"):
        new_chunks = [
            {
                "source": name,
                "page": piece.meta.doc_items[0].prov[0].page_no,  # the page where the chunk starts
                "text": chunker.contextualize(piece),  # the chunk's text, with its heading in front
                "path": path,
            }
            for piece in chunker.chunk(dl_doc=document)
        ]
    async with cl.Step(name="Embed and store in Qdrant"):
        # 64 chunks per request, as in notebook 3.
        for start in range(0, len(new_chunks), 64):
            batch = new_chunks[start : start + 64]
            vectors = await embed([item["text"] for item in batch])
            for item, vector in zip(batch, vectors):
                item["vector"] = vector
        store(new_chunks)
    return len(new_chunks)


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [{"role": "system", "content": SYSTEM_PROMPT}])


# Notebook 4: search, answer, cite.
@cl.on_message
async def on_message(message: cl.Message):
    for file in message.elements:
        if file.name.lower().endswith(".pdf"):
            count = await add_pdf(file.path, file.name)
            await cl.Message(content=f"Added **{file.name}**: {count} chunks. Ask me about it.").send()
            # Bonus: remember the file name in cl.user_session.
    if not message.content.strip():
        return

    async with cl.Step(name="Search", type="retrieval") as step:
        hits = await search(message.content)
        step.output = "\n\n".join(
            f"**{hit.payload['source']}, p. {hit.payload['page']}** ({hit.score:.2f})" for hit in hits
        )

    # Number the chunks [1] to [5], so the model can cite them.
    context = "\n\n".join(f"[{number}] {hit.payload['text']}" for number, hit in enumerate(hits, start=1))
    history = cl.user_session.get("history")
    prompt = {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {message.content}"}

    answer = cl.Message(content="")
    stream = await llm.chat.completions.create(
        model=CHAT_MODEL, messages=history + [prompt], stream=True
    )
    # The answer arrives in small parts; some parts carry no text.
    async for part in stream:
        if part.choices and part.choices[0].delta.content:
            await answer.stream_token(part.choices[0].delta.content)
    # A failed judge call or a reply in the wrong shape costs only the score, never the answer and its sources.
    try:
        score = await faithfulness(answer.content, context)
    except (OpenAIError, ValueError, KeyError, TypeError):
        score = None
    if score is not None:
        answer.content += f"\n\n*Faithfulness: {score:.2f}*"

    pdfs = {}
    # Find every [n] in the answer (each number once, in order); [n] is the n-th search hit.
    for number in sorted({int(found) for found in re.findall(r"\[(\d+)\]", answer.content)}):
        if 1 <= number <= len(hits):
            payload = hits[number - 1].payload
            name = f"[{number}] {payload['source'].removesuffix('.pdf')}, p. {payload['page']}"
            pdfs[name] = cl.Pdf(name=name, path=payload["path"], page=payload["page"], display="side")
    if pdfs:
        answer.content += "\n\n**Sources:** " + " · ".join(pdfs)
        answer.elements = list(pdfs.values())
    await answer.send()

    history.append({"role": "user", "content": message.content})
    history.append({"role": "assistant", "content": answer.content})
