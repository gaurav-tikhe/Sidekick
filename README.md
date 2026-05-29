# Sidekick 🤖

**Sidekick** is an AI-powered personal co-worker that autonomously completes tasks on your behalf. Built on a dual-agent architecture — a *worker* and an *evaluator* — it browses the web, runs code, searches the internet, reads Wikipedia, manages files, and sends push notifications, all while iterating on its own work until your defined success criteria is met.

---

## How It Works

Sidekick uses a [LangGraph](https://github.com/langchain-ai/langgraph) state machine to orchestrate two cooperating LLM agents:

```
User Request
     │
     ▼
 ┌────────┐    tool calls    ┌───────┐
 │ Worker │ ──────────────── │ Tools │
 │ (Gemini│ ◄─── results ─── │ Node  │
 └────────┘                  └───────┘
     │ final response
     ▼
 ┌───────────┐
 │ Evaluator │  ← checks against success criteria
 │  (LLaMA)  │
 └───────────┘
     │
     ├── Criteria met → Return to user
     ├── Needs more work → Loop back to Worker
     └── Needs user input → Pause and ask
```

The **Worker** (Google Gemini) receives the task, uses tools to complete it, and produces a response. The **Evaluator** (Groq / LLaMA 3.3 70B) independently judges whether the worker's response satisfies the success criteria, providing structured feedback. If the criteria are not met, the worker retries with that feedback — looping until the task is done right or user clarification is needed.

Conversations are persisted across turns using LangGraph's `MemorySaver`, so Sidekick remembers the full context within a session.

---

## Features

- **Web browsing** — Navigates and retrieves content from web pages using Playwright (Chromium)
- **Web search** — Finds current information via the Google Serper API
- **Wikipedia lookup** — Queries Wikipedia for factual background
- **Python REPL** — Executes arbitrary Python code (use `print()` to capture output)
- **File management** — Reads and writes files within a sandboxed `sandbox/` directory
- **Push notifications** — Sends real-time alerts to your phone via [Pushover](https://pushover.net/)
- **Self-evaluation loop** — Automatically retries until success criteria is satisfied
- **Gradio UI** — Clean chat interface with success criteria input and reset control

---

## Project Structure

```
Sidekick/
├── app.py              # Gradio UI entry point
├── sidekick.py         # Core agent logic (Worker, Evaluator, LangGraph graph)
├── sidekick_tools.py   # Tool definitions (Playwright, search, file, push, Python REPL)
└── .gitignore
```

---

## Requirements

- Python 3.10+
- A Chromium-compatible browser (managed automatically by Playwright)

**Python dependencies:**

```
langgraph
langchain
langchain-groq
langchain-google-genai
langchain-community
langchain-experimental
playwright
gradio
pydantic
python-dotenv
requests
```

Install dependencies:

```bash
pip install langgraph langchain langchain-groq langchain-google-genai \
            langchain-community langchain-experimental playwright \
            gradio pydantic python-dotenv requests wikipedia
playwright install chromium
```

---

## Configuration

Create a `.env` file in the project root with the following variables:

```env
# LLM API Keys
GEMINI_API_KEY=your_google_gemini_api_key
GROQ_API_KEY=your_groq_api_key

# Web Search (Google Serper)
SERPER_API_KEY=your_serper_api_key

# Push Notifications (Pushover)
PUSHOVER_TOKEN=your_pushover_app_token
PUSHOVER_USER=your_pushover_user_key
PUSHOVER_URL=https://api.pushover.net/1/messages.json
```

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio API key for the Gemini worker model |
| `GROQ_API_KEY` | Groq API key for the LLaMA evaluator model |
| `SERPER_API_KEY` | [Google Serper](https://serper.dev/) API key for web search |
| `PUSHOVER_TOKEN` | Pushover application token |
| `PUSHOVER_USER` | Pushover user/group key |
| `PUSHOVER_URL` | Pushover messages endpoint |

---

## Usage

Launch the Gradio interface:

```bash
python app.py
```

This opens a browser window with the Sidekick chat UI. Enter your task in the message box, optionally define success criteria, and click **Go!**

**Example:**

> **Task:** Research the top 3 open-source LLM frameworks and save a summary to a file.
>
> **Success Criteria:** The file should contain name, GitHub stars, and a one-sentence description for each framework.

Sidekick will search the web, compile the information, write the file, and the evaluator will verify the output matches your criteria before returning the result.

---

## Architecture Details

### State

The LangGraph state tracks:

| Field | Type | Description |
|---|---|---|
| `messages` | `List` | Full conversation history |
| `success_criteria` | `str` | The goal the worker must satisfy |
| `feedback_on_work` | `str \| None` | Evaluator's last feedback, fed back to the worker |
| `success_criteria_met` | `bool` | Whether the evaluator approved the response |
| `user_input_needed` | `bool` | Whether the worker needs clarification from the user |

### Models

| Role | Model | Provider |
|---|---|---|
| Worker | `gemini-2.5-flash-lite` | Google |
| Evaluator | `llama-3.3-70b-versatile` | Groq |

### Tools Available to the Worker

| Tool | Description |
|---|---|
| Playwright browser tools | Navigate URLs, click, fill forms, extract page content |
| `search` | Web search via Google Serper |
| `WikipediaQueryRun` | Query Wikipedia articles |
| `PythonREPLTool` | Execute Python code in a REPL |
| File management tools | Read/write files in the `sandbox/` directory |
| `send_push_notification` | Send a message to your phone via Pushover |

---

## Contributing

Contributions are welcome! Feel free to open issues for bugs or feature requests, or submit a pull request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## License

This project is open source. See the repository for license details.

---

## Acknowledgements

Built with [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain), [Gradio](https://www.gradio.app/), [Playwright](https://playwright.dev/python/), [Google Gemini](https://ai.google.dev/), and [Groq](https://groq.com/).