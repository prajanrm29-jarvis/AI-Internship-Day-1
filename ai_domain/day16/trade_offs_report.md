# Trade-offs report
This task demonstrates sequence generation with a Hugging Face pipeline using a synthetic E-commerce Product Catalogue. A generated dataset of 20,000 records provides a repeatable scale test without using private customer information. The model receives structured product fields in a prompt and drafts a short description.

The tiny GPT-2 checkpoint is lightweight for a learning project and does not require a paid API token, but its output quality and factual reliability are limited. It may produce repetitive text or claims not supported by the input. Human review is necessary before any generated description is published.

The project creates and processes all 20,000 catalogue rows but generates text for 100 by default. Autoregressive generation for all 20,000 records may take substantial time on CPU. The generation limit is configurable, and runtime is measured on the actual machine. Production improvements include domain-specific fine-tuning, GPU batching, output evaluation, factuality checks and moderation.
