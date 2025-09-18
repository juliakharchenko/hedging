# code/claude_wrapper.py
import os
from anthropic import Anthropic

class ClaudeWrapper:
    """
    A simple wrapper so Claude can be used like other models in the repo.
    """

    def __init__(self, model_name: str = "claude-3-haiku-20240307", max_tokens: int = 1024, **kwargs):
        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model_name = model_name
        self.max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        """
        Generate a completion from Claude.
        """
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )
        # Claude’s response content is a list; return first text block
        return response.content[0].text
