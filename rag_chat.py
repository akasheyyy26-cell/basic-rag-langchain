from ollama import chat

query = "What is Machine Learning?"

context = """
Machine Learning is a subset of Artificial Intelligence.

Deep Learning is a subset of Machine Learning.
"""

prompt = f"""
Answer ONLY from the provided context.

Context:
{context}

Question:
{query}
"""

response = chat(
    model="llama3",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print(response["message"]["content"])