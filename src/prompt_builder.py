import pandas as pd


def build_prompt(query, retrieved_chunks):
    context = "\n\n".join(retrieved_chunks["text"].tolist())

    prompt = f"""
You are an internal HR policy assistant.

Answer the user's question using ONLY the policy excerpts below.

- If the policy clearly answers the question, answer directly.
- If the policy partially addresses the question, explain what is stated and mention any limitations.
- If the policy does not explicitly mention the topic, say so clearly and summarize any related rules instead.

Policy excerpts:
{context}

Question:
{query}

Answer in a clear, professional tone.
"""

    return prompt.strip()
