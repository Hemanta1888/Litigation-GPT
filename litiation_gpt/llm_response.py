"""Module to handle interactions with the LLM and generate responses based on the query and context."""
import ollama
from prompt import build_prompt

class LLMResponse:
    """Class to handle interactions with the LLM and generate responses based on the query and context.
    """
    def __init__(self, model_name):
        self.model_name = model_name
        self.client = ollama.Client()

    def generate_response(self, query, context, memory_context=""):
        """Generates a response from the LLM based on the query and context.
        """
        if memory_context:
            prompt = build_prompt(query, context, memory_context)
            # print("Using memory context in prompt.", prompt)
        else:
            prompt = build_prompt(query, context, "")
        response = self.client.chat(
            model=self.model_name, 
            messages=[
                {"role": "user", "content": prompt}
                ]
            )
        return response["message"]["content"]