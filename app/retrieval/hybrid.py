from rank_bm25 import BM25Okapi

class HybridRetriever:
    def __init__(self, documents):
        tokenized = [doc.split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized)
        self.documents = documents

    def keyword_search(self, query, top_k=5):
        scores = self.bm25.get_scores(query.split())
        ranked = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )
        return ranked[:top_k]
