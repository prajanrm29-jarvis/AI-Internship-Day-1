import time
from transformers import pipeline
from config import MODEL_NAME, NUM_PROMPTS, BATCH_SIZE_TEXT, MAX_NEW_TOKENS
TEMPLATES = [
    "Customer asks how to book an event ticket. Support reply:",
    "Customer asks how to cancel a booking. Support reply:",
    "Customer asks how to download a ticket. Support reply:",
    "Customer asks how to find the event venue. Support reply:"
]
def prompt_at(index):
    if index < 0:
        raise ValueError("Prompt index cannot be negative.")
    return TEMPLATES[index % len(TEMPLATES)]
def main():
    start = time.perf_counter()
    generator = pipeline("text-generation", model=MODEL_NAME)
    done, sample = 0, None
    while done < NUM_PROMPTS:
        count = min(BATCH_SIZE_TEXT, NUM_PROMPTS - done)
        prompts = [prompt_at(done + i) for i in range(count)]
        result = generator(prompts, max_new_tokens=MAX_NEW_TOKENS,
                           do_sample=False, batch_size=BATCH_SIZE_TEXT,
                           pad_token_id=generator.tokenizer.eos_token_id)
        if sample is None and result:
            sample = result[0][0]["generated_text"]
        done += len(result)
        if done % 10000 == 0 or done == NUM_PROMPTS:
            print(f"Processed {done:,}/{NUM_PROMPTS:,}")
    elapsed = time.perf_counter() - start
    print("Sample:", sample)
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Throughput: {done / max(elapsed, 1e-9):.2f} prompts/second")
if __name__ == "__main__":
    main()
