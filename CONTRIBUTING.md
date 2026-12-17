# Contributing

Thanks for taking a look. Issues and pull requests are welcome.

## Setup

```bash
uv venv -p 3.11
uv pip install -e ".[dev]"
```

The tests run offline with a scripted LLM, so no API key is needed for them.

## Before opening a pull request

```bash
uv run ruff check src tests evals
uv run pytest -q
```

CI runs the same two commands and builds the Docker image.

## Changes that affect answers

If a change touches ingestion, retrieval, the agent or the prompts, run the eval set and paste the summary in the pull request:

```bash
uv run copilot eval
```

This one calls the OpenAI API (copy `.env.example` to `.env` and set `OPENAI_API_KEY`) and costs about US$ 0.10 per run. A change should not lower the correct-answer rate or the refusal score.

## Adding eval questions

Questions written by someone who has not read the tariff are the most useful. Include the expected key facts and the page or clause where the answer is.
