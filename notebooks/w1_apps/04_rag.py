import json
import os
import re
from pathlib import Path

import chainlit as cl
from dotenv import load_dotenv
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv("../../.env")  # notebooks/.env; the app runs in notebooks/work/w1
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemma-4-31b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "octen-embedding-8b")
PAPERS = "../../raw_data/papers"  # the three PDFs, seen from notebooks/work/w1
llm = AsyncOpenAI(base_url=os.environ["OPENAI_API_BASE"], api_key=os.environ["OPENAI_API_KEY"])
# Bonus: what happens without "say that you don't know"?
SYSTEM_PROMPT = (
    "Answer the question using only the context below. "
    "If the context does not contain the answer, say that you don't know. "
    "After each statement, cite the context it comes from as [1], [2], …"
)

chunks = json.loads(Path("index.json").read_text())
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


async def search(question, limit=5):
    response = await llm.embeddings.create(model=EMBED_MODEL, input=[question])
    return db.query_points("papers", query=response.data[0].embedding, limit=limit).points


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [{"role": "system", "content": SYSTEM_PROMPT}])


@cl.on_message
async def on_message(message: cl.Message):
    async with cl.Step(name="Search the papers", type="retrieval") as step:
        hits = await search(message.content)
        # Bonus: show the text of every chunk, not only file and page.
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

    # Turn every cited [n] into a link that opens the PDF at the right page.
    pdfs = {}
    # Find every [n] in the answer (each number once, in order); [n] is the n-th search hit.
    for number in sorted({int(found) for found in re.findall(r"\[(\d+)\]", answer.content)}):
        if 1 <= number <= len(hits):
            source, page = hits[number - 1].payload["source"], hits[number - 1].payload["page"]
            name = f"[{number}] {source.removesuffix('.pdf')}, p. {page}"
            pdfs[name] = cl.Pdf(name=name, path=f"{PAPERS}/{source}", page=page, display="side")
    if pdfs:
        answer.content += "\n\n**Sources:** " + " · ".join(pdfs)
        answer.elements = list(pdfs.values())
    await answer.send()

    history.append({"role": "user", "content": message.content})
    history.append({"role": "assistant", "content": answer.content})
