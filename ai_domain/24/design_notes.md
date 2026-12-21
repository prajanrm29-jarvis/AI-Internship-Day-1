# Design notes
- Use case: generate brief student-facing attendance portal messages.
- Pipeline: Hugging Face `text-generation`.
- Default model: `sshleifer/tiny-gpt2`.
- Data scale: prepare 60,000 synthetic prompt records.
- Default generated subset: 100 records; set config generation_limit to 60,000 for full generation.
- Batching reduces pipeline-call overhead.
- Metrics: input count, generated count, device and elapsed time.
- Trade-off: small models are lighter but less capable; larger models need more memory and time.
- Human review is required before messages are shown to students.
