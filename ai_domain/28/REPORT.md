# Day 28 – Task 2 Report

## Project
Transformers text-generation pipeline for a Personal Finance Tracker.

## Objective
Demonstrate how a pretrained language model can draft a short explanatory note from a text prompt.

## Approach
The project uses the Hugging Face `pipeline` API with the `text-generation` task and the lightweight `distilgpt2` model. A prompt template asks for a neutral, concise note and explicitly discourages invented totals or investment advice.

## Example input
A fictional monthly budget review covering rent, groceries, transport and savings goals.

## Evaluation
The script prints one generated response. Since text generation is probabilistic, outputs may differ between runs. Review the output manually for relevance, clarity and factual correctness.

## Risks and safeguards
- The model may hallucinate or produce irrelevant text.
- Never provide banking credentials, account numbers or private transaction data.
- Generated text is a draft, not financial advice.
- The demo does not connect to financial services or make transactions.

## Success criteria
1. A Transformers text-generation pipeline loads.
2. The prompt includes the supplied topic.
3. The script generates one text response.
4. Empty prompts are rejected by the input check.
