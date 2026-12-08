# N3WCASTLE BOT

A Python command-line assistant using Groq's OpenAI-compatible API and GPT-OSS-20B. An LLM engineering portfolio project with response streaming, session memory, conversation summarization, and token usage reporting.

## Features

- Stream responses to the terminal.
- Keep conversation history during the current session.
- Summarize older messages every five successful chat turns, retaining the four most recent individual messages.
- Merge previous summaries into new summaries.
- Count user-input tokens with a Hugging Face tokenizer.
- Track API-reported usage, including summarization calls.
- Display estimated cost and warn when usage data is missing.
- Handle API errors, keyboard interruption, and end of input.
- Prompt the model to respond in the user's language.

## Technology

Python, OpenAI Python SDK, Groq API, Hugging Face Transformers, and python-dotenv. Inference runs remotely; Transformers is used locally for tokenization.

## Getting started

Use Python 3.10 or later and a Groq API key with access to the configured model. Internet access is needed for API calls and the initial tokenizer download. The preparation environment uses Python 3.12; a clean dependency installation has not been verified.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and replace the placeholder with your own key:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

Run from the project directory:

```bash
python main.py
```

The first launch downloads tokenizer files from Hugging Face, not the model weights. A local GPU is not required. Dependency versions are unpinned because no verified dependency lock has been produced.

## Commands

- `q`: exit and print the session report.
- `/stats`: display usage and estimated cost.
- `/clear`: clear messages, summary, and turn count. Usage and cost counters remain cumulative.
- `Ctrl+C`: exit and print the session report after initialization.

## Configuration

The original implementation is preserved in `main.py`. Class constants configure:

- Model: `openai/gpt-oss-20b`.
- User-input limit: 100 tokens per message, excluding system instructions and history.
- Session token threshold: 10,000 API-reported tokens.
- Maximum completion length: 1,024 tokens for chat and summarization requests.
- Summarization interval: every 5 successful chat turns.
- Recent messages retained after summarization: 4 individual messages.
- Estimated cost coefficients: $0.17 per million input tokens and $0.36 per million output tokens. These are values in the supplied code, not verified current provider prices.

## Scope and limitations

- Memory and statistics are held in RAM and disappear when the process exits.
- The session threshold is checked before a new chat request; the final request can exceed it. It is not a strict spending cap.
- Missing usage data makes token totals and cost estimates incomplete.
- Local token counting covers raw user input, not the full serialized request.
- Summaries can lose details. Labeling them as context does not guarantee resistance to prompt injection.
- Conversation history and summaries are sent to Groq for processing. Avoid entering sensitive information.
- Model availability, account limits, and tokenizer access depend on external services.
- Persistent storage, RAG, tool calling, and a web interface are outside the current implementation.

## Project structure

```text
n3wcastle-bot/
  main.py
  README.md
  .gitignore
  .env.example
  requirements.txt
```

## Credentials

Store your key in `.env` or the `GROQ_API_KEY` environment variable. `.gitignore` excludes local environment files while allowing `.env.example`, which contains only a placeholder. Review staged files before publishing. If a key is committed, revoke it and remove it from repository history.

## Engineering demonstrated

API integration, response streaming, system prompt design, conversation state management, LLM-based context compression, tokenization, usage accounting, environment configuration, object-oriented Python, and exception handling.

## Validation

The supplied `main.py` is preserved without code changes. Offline checks are described in the accompanying preparation report. No live Groq request or clean dependency installation has been performed.
