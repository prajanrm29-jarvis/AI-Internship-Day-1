import sys
from transformers import pipeline

MODEL_NAME = "distilgpt2"

def build_prompt(user_topic):
    if not isinstance(user_topic, str) or not user_topic.strip():
        raise ValueError("Prompt must be a non-empty string.")
    return (
        "Write a short, clear and neutral personal finance tracker note. "
        "Do not invent exact totals or give investment advice. Topic: "
        + user_topic.strip()
        + "\nNote:"
    )

def generate_text(topic, model_name=MODEL_NAME):
    generator = pipeline("text-generation", model=model_name)
    prompt = build_prompt(topic)
    result = generator(
        prompt,
        max_new_tokens=60,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        num_return_sequences=1,
        pad_token_id=generator.tokenizer.eos_token_id
    )
    return result[0]["generated_text"]

def main():
    topic = "A fictional monthly budget review: rent, groceries, transport and savings goals."
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    print(generate_text(topic))

if __name__ == "__main__":
    main()
