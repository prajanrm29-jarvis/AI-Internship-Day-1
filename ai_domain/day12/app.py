import json
import time
from pathlib import Path
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parent

def load_config(path=BASE_DIR / "config.json"):
    with open(path, "r", encoding="utf-8") as file:
        config = json.load(file)

    required = {"model_name", "max_new_tokens", "temperature", "top_p"}
    if not required.issubset(config):
        raise ValueError("Configuration is missing required settings")
    if not isinstance(config["model_name"], str) or not config["model_name"].strip():
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(config["max_new_tokens"], int) or config["max_new_tokens"] <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not 0 < config["temperature"] <= 2:
        raise ValueError("temperature must be greater than 0 and at most 2")
    if not 0 < config["top_p"] <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")
    return config

def validate_prompt(prompt):
    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string")
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty")
    if len(prompt) > 1000:
        raise ValueError("Prompt must be 1000 characters or fewer")
    return prompt

def create_generator(model_name):
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name cannot be empty")
    return pipeline("text-generation", model=model_name)

def generate_text(generator, prompt, config):
    prompt = validate_prompt(prompt)
    started = time.perf_counter()
    result = generator(
        prompt,
        max_new_tokens=config["max_new_tokens"],
        do_sample=True,
        temperature=config["temperature"],
        top_p=config["top_p"],
        pad_token_id=generator.tokenizer.eos_token_id
    )
    elapsed = time.perf_counter() - started
    if not isinstance(result, list) or not result or "generated_text" not in result[0]:
        raise RuntimeError("The text-generation pipeline returned an unexpected result")
    return result[0]["generated_text"], elapsed

def main():
    config = load_config()
    print("Loading model:", config["model_name"])
    print("The first run may download model files.")
    generator = create_generator(config["model_name"])
    prompt = (
        "Write a short, polite example message confirming a hospital appointment. "
        "Do not invent a real date, doctor, patient name, or booking reference."
    )
    text, seconds = generate_text(generator, prompt, config)
    print("\nGenerated example:\n")
    print(text)
    print(f"\nGeneration time: {seconds:.2f} seconds")
    print("\nDemo only: verify appointments using the hospital's official booking system.")

if __name__ == "__main__":
    main()
