from transformers import pipeline

class LLMGenerator:
    def __init__(self):
        self.generator = pipeline(
            "text-generation",
            model="distilgpt2"
        )

    def generate(self, context, question):
        prompt = f"""
        Context:
        {context}

        Question:
        {question}

        Answer:
        """
        result = self.generator(prompt, max_length=300)
        return result[0]['generated_text']
