import os

import chainlit as cl
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv("../../.env")  # notebooks/.env; the app runs in notebooks/work/w1
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemma-4-31b")
llm = AsyncOpenAI(base_url=os.environ["OPENAI_API_BASE"], api_key=os.environ["OPENAI_API_KEY"])

# TODO 1: give the bot a personality.
SYSTEM_PROMPT = "You are a helpful assistant. Keep your answers short."



@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [{"role": "system", "content": SYSTEM_PROMPT}])


@cl.on_message
async def on_message(message: cl.Message):
    # Bonus: start a stopwatch here ...
    history = cl.user_session.get("history")  # history: the whole conversation, every time
    history.append({"role": "user", "content": message.content})

    answer = cl.Message(content="")
    stream = await llm.chat.completions.create(
        model=CHAT_MODEL, messages=history, stream=True  # streaming: token by token
    )
    # The answer arrives in small parts; some parts carry no text.
    async for part in stream:
        if part.choices and part.choices[0].delta.content:
            await answer.stream_token(part.choices[0].delta.content)
    # ... and show the time under the answer here.
    await answer.send()

    history.append({"role": "assistant", "content": answer.content})
