class AdaptiveController:
    def __init__(self):
        self.top_k = 3

    def evaluate_retrieval(self, retrieved_docs, question):
        """
        Basic relevance scoring:
        Measures how many question words appear
        inside retrieved documents.
        """

        if not retrieved_docs:
            return 0.0

        joined_docs = " ".join(retrieved_docs).lower()
        question_words = question.lower().split()

        match_count = sum(1 for word in question_words if word in joined_docs)

        score = match_count / max(len(question_words), 1)
        return score

    def adjust(self, score):
        """
        Adjust top_k based on retrieval quality.
        """

        if score < 0.4:
            self.top_k += 2
        elif score > 0.8 and self.top_k > 2:
            self.top_k -= 1

        return self.top_k
