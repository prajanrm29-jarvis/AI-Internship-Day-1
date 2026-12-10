# Short Report: Transformer Pipeline Trade-offs, Limits, and Improvements

This project uses a Hugging Face text-generation pipeline to create a sample appointment-related message. A small demonstration model keeps the example relatively lightweight and makes the pipeline workflow easier to understand.

**Trade-offs:** A pretrained transformer can generate fluent text without training a model from scratch. However, even a small model can produce generic or incorrect wording. Model quality, speed, and memory requirements depend on the selected model and hardware.

**Limits:** This demo does not connect to a hospital database, verify appointment availability, or create a booking. It must not be treated as a source of medical advice or as confirmation of a real appointment. The tiny model may generate repetitive or nonsensical output.

**Improvements:** Evaluate a more capable model on approved, non-sensitive examples; add human review and factual checks; connect only through a secure, authorized booking API; and measure output quality, generation latency, and memory use.

Record the actual generation time from your run in README.md. Do not invent measurements.
