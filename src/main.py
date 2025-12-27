import os
import sys
import json
from dotenv import load_dotenv

# Add the src directory to sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from xoul_engine.engine import Engine

def load_config(config_path="profile.json"):
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Config file {config_path} not found. Using defaults.")
        return {}

def main():
    load_dotenv()

    config = load_config()

    # Ensure API key is present in env if not in config
    if config.get("api_key") == "Previously saved key" or not config.get("api_key"):
        if not os.getenv("OPENROUTER_API_KEY"):
             print("Warning: OPENROUTER_API_KEY not found in environment variables. Please set it.")

    try:
        engine = Engine(config)

        print(f"Xoul Engine ({config.get('engine_name', 'Default')})")
        print("---------------------------------")
        print(f"Provider: {config.get('provider')}")
        print(f"Model: {config.get('model_name')}")
        print("---------------------------------")

        while True:
            try:
                user_input = input("\nYou: ")
                if user_input.lower() in ["exit", "quit"]:
                    break

                response = engine.run(user_input)
                print(f"Xoul: {response}")
            except EOFError:
                break

    except ValueError as e:
        print(f"Error initializing engine: {e}")
    except KeyboardInterrupt:
        print("\nExiting...")

if __name__ == "__main__":
    main()
