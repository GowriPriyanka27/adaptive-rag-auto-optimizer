import math

class AdaptiveChunker:
    def __init__(self, base_chunk_size=500):
        self.base_chunk_size = base_chunk_size

    def chunk(self, text, complexity_score=1.0):
        adjusted_size = int(self.base_chunk_size / complexity_score)
        chunks = [
            text[i:i + adjusted_size]
            for i in range(0, len(text), adjusted_size)
        ]
        return chunks
