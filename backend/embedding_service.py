
from sentence_transformers import SentenceTransformer

# Load a local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embedding(text):
    embedding = model.encode(text)
    return embedding.tolist()
