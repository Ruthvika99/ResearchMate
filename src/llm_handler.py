"""All communication with the Groq API."""
import os

import config
from src import prompt_templates as prompts

NO_EVIDENCE = "I could not find enough evidence in the uploaded papers."


class LLMError(RuntimeError):
    pass


class LLMHandler:
    def __init__(self, api_key: str | None = None, client=None, model: str = config.GROQ_MODEL):
        if client is None:
            key = api_key or os.getenv("GROQ_API_KEY")
            if not key:
                raise LLMError("GROQ_API_KEY is missing. Add it to your .env file.")
            from groq import Groq
            client = Groq(api_key=key)
        self.client = client
        self.model = model

    def complete(self, user_prompt: str, system: str = prompts.SYSTEM, max_tokens: int = 2000) -> str:
        options = {}
        if "gpt-oss" in self.model:      # reasoning model: keep the hidden reasoning short
            options["reasoning_effort"] = "low"
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user_prompt}],
                temperature=0.1,
                max_completion_tokens=max_tokens,
                **options,
            )
        except Exception as error:
            raise LLMError(f"Groq API request failed: {error}") from error
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise LLMError("The model returned an empty answer. Please try again.")
        return text

    def answer(self, question: str, hits) -> str:
        if not hits:                     # nothing relevant: do not let the model guess
            return NO_EVIDENCE
        context = prompts.format_context(hits)
        return self.complete(prompts.ANSWER.format(context=context, question=question))

    def standalone_question(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up such as 'what about its limitations?' into a full question."""
        if not history:
            return question
        recent = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:])
        return self.complete(prompts.REWRITE.format(history=recent, question=question),
                             system="You rewrite questions.", max_tokens=1000)
