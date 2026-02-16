def simple_retrieval_score(retrieved_docs, ground_truth):
    overlap = set(retrieved_docs).intersection(set(ground_truth))
    return len(overlap) / len(ground_truth)
