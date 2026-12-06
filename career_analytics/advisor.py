"""Optional OpenAI-powered career guidance."""

from __future__ import annotations

import os

from openai import OpenAI
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def configured_api_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key
    try:
        value = st.secrets.get("OPENAI_API_KEY")
    except (KeyError, StreamlitSecretNotFoundError):
        return None
    return str(value) if value else None


def ask_advisor(question: str, data_context: str, api_key: str) -> str:
    if not question.strip():
        raise ValueError("Enter a question before requesting advice.")
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.35,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a thoughtful career analytics advisor. Give practical, nuanced guidance; "
                    "distinguish observed dashboard data from general advice, never promise outcomes, "
                    "and note when the synthetic sample cannot answer a question reliably. "
                    "Interpret labor-market questions for Germany, quote compensation in EUR, "
                    "respond in the language of the user's question, and do not infer personal "
                    "attributes the user did not provide."
                ),
            },
            {
                "role": "user",
                "content": f"Dashboard context:\n{data_context}\n\nQuestion:\n{question}",
            },
        ],
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The AI service returned an empty response.")
    return answer
