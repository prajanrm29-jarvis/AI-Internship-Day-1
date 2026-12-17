from transformers import pipeline

def generate_summary(prompt, model_name="sshleifer/tiny-gpt2", max_new_tokens=60, temperature=0.8):
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(max_new_tokens,int) or not 1 <= max_new_tokens <= 200:
        raise ValueError("max_new_tokens must be between 1 and 200")
    if not 0.1 <= float(temperature) <= 2.0:
        raise ValueError("temperature must be between 0.1 and 2.0")
    generator=pipeline("text-generation", model=model_name, device=-1)
    result=generator(prompt, max_new_tokens=max_new_tokens, do_sample=True,
                     temperature=float(temperature), pad_token_id=50256)
    return result[0]["generated_text"][len(prompt):].strip()

def fallback_summary(prompt):
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    return ("Operational note: review the order-status distribution and average delay, "
            "then prioritize areas with repeated delays. This is a template fallback, "
            "not transformer-generated text.")
