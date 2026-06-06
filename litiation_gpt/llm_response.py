"""Module to handle interactions with the LLM and generate responses based on the query and context."""

import ollama
import time

from prompt import build_prompt
from observability import langfuse


class LLMResponse:
    """
    Class to handle interactions with the LLM and generate responses.
    """

    def __init__(self, model_name):
        self.model_name = model_name
        self.client = ollama.Client()

    def generate_response(
        self,
        query,
        context,
        memory_context=""
    ):

        if memory_context:
            prompt = build_prompt(
                query,
                context,
                memory_context,
            )
        else:
            prompt = build_prompt(
                query,
                context,
                "",
            )

        start = time.time()

        with langfuse.start_as_current_observation(
            name="ollama-generation",
            as_type="generation",
        ) as generation:

            generation.update(
                input=prompt,
                model=self.model_name,
            )

            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                options={
                    "num_predict": 300,
                    "temperature": 0.0,
                },
            )

            content = response["message"]["content"]

            generation.update(
                output=content,
                metadata={
                    "query": query,
                    "context_chars": len(context),
                    "memory_chars": len(memory_context),
                    "prompt_chars": len(prompt),

                    # Ollama stats
                    "total_duration_ns": response.get(
                        "total_duration"
                    ),
                    "load_duration_ns": response.get(
                        "load_duration"
                    ),
                    "prompt_eval_count": response.get(
                        "prompt_eval_count"
                    ),
                    "prompt_eval_duration_ns": response.get(
                        "prompt_eval_duration"
                    ),
                    "eval_count": response.get(
                        "eval_count"
                    ),
                    "eval_duration_ns": response.get(
                        "eval_duration"
                    ),
                    "done_reason": response.get(
                        "done_reason"
                    ),
                },
            )

        # Cleaner diagnostics
        print(
            "Ollama Stats:"
        )
        print(
            f"Prompt tokens: "
            f"{response.get('prompt_eval_count')}"
        )
        print(
            f"Generated tokens: "
            f"{response.get('eval_count')}"
        )
        print(
            f"Done reason: "
            f"{response.get('done_reason')}"
        )

        return content