import json
import os
from pathlib import Path

import chainlit as cl
from dotenv import load_dotenv
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv("../../.env")  # notebooks/.env; the app runs in notebooks/work/w1
EMBED_MODEL = os.getenv("EMBED_MODEL", "octen-embedding-8b")
llm = AsyncOpenAI(base_url=os.environ["OPENAI_API_BASE"], api_key=os.environ["OPENAI_API_KEY"])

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
    # TODO 1: fewer results, and only good ones.
    return db.query_points("papers", query=response.data[0].embedding, limit=limit).points


@cl.on_message
async def on_message(message: cl.Message):
    hits = await search(message.content)
    results = []
    for hit in hits:
        preview = hit.payload["text"][:300].replace("\n", " ")  # the first 300 characters, on one line
        results.append(f"**{hit.payload['source']}, p. {hit.payload['page']}** (score {hit.score:.2f})\n> {preview}…")
    await cl.Message(content="\n\n".join(results) or "Nothing found.").send()
