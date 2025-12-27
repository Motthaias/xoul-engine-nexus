from .providers.openrouter import OpenRouterProvider

class Engine:
    def __init__(self, config):
        """
        Initialize the Engine with a configuration dictionary.
        """
        self.config = config
        provider_name = config.get("provider", "Openrouter").lower()

        api_key = config.get("api_key")
        # Handle "Previously saved key" placeholder or actual key
        if api_key == "Previously saved key":
            api_key = None # Let provider look up env var

        if provider_name == "openrouter":
            self.provider = OpenRouterProvider(
                api_key=api_key,
                model=config.get("model_name", "openai/gpt-3.5-turbo"),
                system_prompt=config.get("system_prompt"),
                max_context_length=config.get("max_context_length"),
                sampling_parameters=config.get("sampling_parameters")
            )
        else:
            raise ValueError(f"Unsupported provider: {provider_name}")

    def run(self, prompt):
        """
        Runs the engine with the given prompt.
        """
        return self.provider.generate(prompt)
