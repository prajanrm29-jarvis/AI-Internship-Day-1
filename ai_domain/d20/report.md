# Day 20 Task 2 — Trade-offs and results
The project processes 40,000 synthetic food-delivery records and summarizes aggregate status counts, average delay, and the most common delivery area with a Hugging Face text-generation pipeline.

The tested assumption is that aggregate statistics are sufficient for a short dashboard summary, avoiding the need to pass every record to the language model. The program measures data-processing and generation time on the machine running it and saves metrics under `outputs/run_metrics.txt`.

Trade-offs: a tiny model is lightweight but may generate generic or inaccurate text. Model download may require internet access. A deterministic fallback is clearly identified and is not described as AI-generated. Synthetic data does not represent real delivery operations.

Next improvements: evaluate outputs against human-written summaries, use a stronger instruction model, add monitoring, and connect only privacy-reviewed aggregate data.
