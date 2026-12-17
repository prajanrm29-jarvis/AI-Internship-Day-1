# Design notes
- A Hugging Face text-generation pipeline turns aggregate tracker statistics into a short operational note.
- Default model: `sshleifer/tiny-gpt2`, a small demonstration model; first use may need internet access to download weights.
- Only aggregate counts and averages are sent to the prompt, not customer names, phone numbers, addresses, or full order rows.
- A deterministic fallback is used if model download or inference fails; output metrics state whether a transformer ran.
- Generated language can be inaccurate and requires human review.
