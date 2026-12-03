"""Section 5 — Semantic search over a small document collection.

Run:  python src/semantic_search.py
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DOCUMENTS = [
    "Students can register courses through the student portal.",
    "The examination office publishes examination schedules.",
    "The finance office handles tuition fee issues.",
    "The library provides digital research resources.",
    "The IT help desk resets forgotten passwords.",
    "Admission applications are submitted online before the deadline.",
]


class SemanticSearch:
    def __init__(self, documents, model_name=MODEL_NAME):
        self.documents = documents
        self.model = SentenceTransformer(model_name)
        self.document_embeddings = self.model.encode(documents)  # generated once and stored

    def search(self, query, top_k=3):
        query_embedding = self.model.encode([query])
        scores = cosine_similarity(query_embedding, self.document_embeddings)[0]
        ranked = sorted(zip(self.documents, scores), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]


def main():
    engine = SemanticSearch(DOCUMENTS)
    queries = [
        "Where can I register my courses?",
        "I can't remember my login password",
        "Who do I talk to about paying fees?",
        "When are the exams?",
    ]
    for query in queries:
        print(f"Query: {query}")
        for document, score in engine.search(query):
            print(f"  {score:.4f} -> {document}")
        print()


if __name__ == "__main__":
    main()
