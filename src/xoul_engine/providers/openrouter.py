import os
from openai import OpenAI

class OpenRouterProvider:
    def __init__(self, api_key=None, model="openai/gpt-3.5-turbo", system_prompt=None, max_context_length=None, sampling_parameters=None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

        # OpenRouter recommends sending these headers
        extra_headers = {
            "HTTP-Referer": "https://xoul.ai", # Site URL for rankings on openrouter.ai.
            "X-Title": "Xoul Engine", # Site title for rankings on openrouter.ai.
        }

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
            default_headers=extra_headers
        )
        self.model = model
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self.max_context_length = max_context_length
        self.sampling_parameters = sampling_parameters or {}

    def generate(self, prompt, system_prompt=None):
        """
        Generates a response from OpenRouter.
        """
        # Allow overriding system prompt for a specific call, otherwise use the instance default
        sys_prompt = system_prompt if system_prompt is not None else self.system_prompt

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt}
        ]

        # Construct parameters
        params = {
            "model": self.model,
            "messages": messages,
        }

        # Add sampling parameters
        if self.sampling_parameters:
            params.update(self.sampling_parameters)

        try:
            response = self.client.chat.completions.create(**params)
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating response: {e}")
            return None
