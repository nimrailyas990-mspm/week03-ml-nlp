"""Section 4 — Embeddings and semantic similarity.

Run:  python src/embeddings_similarity.py
The first run downloads the sentence-transformer model (internet required).
"""

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def embedding_similarity(model, sentences):
    embeddings = model.encode(sentences)
    print(f"Embedding size: {len(embeddings[0])} numbers per sentence")
    password_similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    weather_similarity = cosine_similarity([embeddings[0]], [embeddings[2]])[0][0]
    return password_similarity, weather_similarity


def word_count_similarity(sentences):
    """Same comparison using plain word counts (no meaning, only shared words)."""
    vectors = CountVectorizer().fit_transform(sentences)
    return (
        cosine_similarity(vectors[0], vectors[1])[0][0],
        cosine_similarity(vectors[0], vectors[2])[0][0],
    )


def main():
    sentences = [
        "How do I reset my password?",
        "I forgot my password.",
        "The weather is very hot today.",
    ]
    model = SentenceTransformer(MODEL_NAME)

    password_sim, weather_sim = embedding_similarity(model, sentences)
    print("=== Semantic embeddings ===")
    print(f"Password similarity (related):  {password_sim:.4f}")
    print(f"Weather similarity (unrelated): {weather_sim:.4f}")
    print()

    # Two sentences with the same meaning but no shared words
    a, b = "The exam schedule is published", "When are the tests announced?"
    emb = model.encode([a, b])
    counts = CountVectorizer().fit_transform([a, b])
    print("=== Word counts vs embeddings ===")
    print(f"{a!r} vs {b!r}")
    print(f"Word-count similarity: {cosine_similarity(counts[0], counts[1])[0][0]:.4f}")
    print(f"Embedding similarity:  {cosine_similarity([emb[0]], [emb[1]])[0][0]:.4f}")
    print()

    wc_password, wc_weather = word_count_similarity(sentences)
    print("Word-count similarity for the first example:")
    print(f"  password pair: {wc_password:.4f}   weather pair: {wc_weather:.4f}")


if __name__ == "__main__":
    main()
