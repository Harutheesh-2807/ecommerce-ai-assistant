
import os
from groq import Groq
from dotenv import load_dotenv

from embedding_service import generate_embedding
from vector_store import search_embeddings

load_dotenv()

# Connect to Groq
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL_NAME = "openai/gpt-oss-120b"


def search_relevant_products(question, top_k=3):

    query_embedding = generate_embedding(question)

    results = search_embeddings(
    query_embedding,
    top_k=top_k
)

    if not results or not results.get("documents"):
        return []

    return results["documents"][0]


def generate_answer(question, context):

    prompt = f"""
You are an AI shopping assistant for an entrepreneur's product catalog.

Answer the user's question using only the product information
provided in the context.

If the answer is not available in the context, say:

"I couldn't find this information in the available product documents."

Context:
{context}

User Question:
{question}

Give a clear and helpful answer.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


def recommend_products(user_requirement):

    products = search_relevant_products(
        user_requirement,
        top_k=5
    )

    if not products:
        return "No relevant products found in the product catalog."

    context = "\n\n".join(products)

    prompt = f"""
You are an AI shopping assistant.

Recommend the most suitable products based only on the
product information provided below.

User requirement:
{user_requirement}

Available product information:
{context}

For each recommended product, explain:

1. Product name
2. Price
3. Important features
4. Why it matches the user's requirement

If the available information is not enough, clearly say so.

Do not invent product details.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )

        return response.choices[0].message.content

    except Exception as e:
        print("Recommendation error:", e)
        return "Unable to generate recommendations. Please try again."
