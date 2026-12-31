# CTB AI Worker

An AI worker for CTB that works on its own. Give it tasks, or leave it alone: when it has nothing to do, it plans its
next tasks from the company's goals. It runs on any language model, and it asks you before it acts outside its folder.

- **It finds its own work.** First come your tasks, then its regular duties, then what it planned from the goals.
- **It runs on any LLM.** Claude, GPT, Gemini, GLM, a model on your own computer or your company's own server.
- **It asks first.** Actions in connected services, such as a comment on GitHub, wait for your approval. When it needs
  to know something, it asks, and does other tasks until you answer.
- **It stays within a budget.** You set how much it may spend per day.
- **It survives restarts.** Every step is saved, so it goes on where it stopped.
- **It reports.** You get a daily report by Slack, Telegram, mail or whatever you use.

## Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/ctbot000/ctb-ai-worker.git
cd ctb-ai-worker
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env    # Put the key of your model in it.
ctb-worker check        # Tries the model, the web search and the settings.
ctb-worker run
```

Then talk to it from a second terminal:

```bash
ctb-worker add "Compare the README of CTB Code with those of three similar projects, and list what ours is missing."
ctb-worker status
```

Its results are files in `workspace/`. When it needs you, it says so and shows what to type:

```text
10:31:14  Task 1: Refund every order that was returned, with its full price.
10:31:18    shop_list_orders {}
10:31:21    shop_refund {"amount": 12.5, "order": "A-1"}
10:31:21  Waiting for you. Request 1, from task 1 (Refund every order that was returned, with its full price.)
shop_refund
  amount: 12.5
  order: A-1
→ ctb-worker approve 1, or ctb-worker deny 1 "why"
```

## Connect any LLM

Set the model in `worker.toml`, or for one run with `--model`. The key goes into `.env`.

| Model | `name` in `worker.toml` | Key in `.env` |
| --- | --- | --- |
| Claude (the default) | `anthropic:claude-opus-5-6` | `ANTHROPIC_API_KEY` |
| GPT | `openai:gpt-5.6-sol` | `OPENAI_API_KEY` |
| Gemini | `google:<model>` | `GOOGLE_API_KEY` |
| Hundreds of models through OpenRouter | `openrouter:z-ai/glm-5.4` | `OPENROUTER_API_KEY` |
| DeepSeek, Groq, Z.AI | `deepseek:<model>`, `groq:<model>`, `zai:<model>` | `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `ZAI_API_KEY` |
| Mistral, xAI, Cohere, Hugging Face, Bedrock (`pip install -e ".[all]"`) | `mistral:<model>`, `xai:<model>`, … | `MISTRAL_API_KEY`, `XAI_API_KEY`, … |
| On your computer with Ollama | `ollama:gemma4:e4b-it-qat` | none |
| Any server that speaks the OpenAI protocol, such as LM Studio or vLLM | the model's plain name, with `base_url` | the one you name in `api_key_env` |

The connection comes from [Pydantic AI](https://pydantic.dev/docs/ai/models/overview/), which lists all providers.
`fallbacks` names models that take over while the first one fails.

- The model has to be able to use tools. `ctb-worker check` tries that.
- Bigger models do much better work. Small local ones manage simple tasks, and make more mistakes.
- A task can be longer than the model's context window. The worker then replaces the older steps with a summary.
- Ollama gives a model little room by default, and silently forgets the beginning of a long conversation. Start it with
  `OLLAMA_CONTEXT_LENGTH=32768 ollama serve`. `ctb-worker check` tells you when there is too little.
- Claude Opus 5.6 isn't available to organizations with zero data retention. Use `anthropic:claude-opus-5-5` there.

## How it works

```mermaid
flowchart LR
    you(["You"]) -->|tasks| backlog[("Backlog")]
    duties["Duties<br/>on a schedule"] --> backlog
    goals["Company goals"] -->|when the backlog is empty| planner["Plan"]
    planner --> backlog
    backlog --> work["Work with the model:<br/>web, files, memory,<br/>connected services"]
    work --> review["Check the result"]
    review --> result["Files and report"]
    result --> you
    work <-->|"questions and approvals"| you
```

The model decides how to do a task. Everything around it is ordinary code: the order of work, the budget, the
approvals and the reports. So a model can't talk its way past a limit, and the reports show what happened, not what the
model says happened.

## Commands

| Command | What it does |
| --- | --- |
| `ctb-worker run` | Works until you press Ctrl+C. With `--once`, it stops when nothing is left to do right now. |
| `ctb-worker add "…"` | Gives it a task. `-` reads the task from standard input. |
| `ctb-worker status` | Shows its backlog, what it spent today, and what it needs from you. |
| `ctb-worker answer 1 "…"` | Answers question 1. |
| `ctb-worker approve 2` | Shows action 2 in full, and lets the worker do it once. |
| `ctb-worker deny 2 "why"` | Refuses action 2. |
| `ctb-worker show 3` | Shows task 3 with everything that the worker did for it. |
| `ctb-worker reply 3 "…"` | Sends finished task 3 back with a remark, such as "make it shorter". |
| `ctb-worker cancel 3` | Cancels task 3. |
| `ctb-worker report` | Shows what it did today, or on another day with `--day 2026-12-31`. |
| `ctb-worker check` | Tries everything it depends on. |

To keep it running, start `ctb-worker run` from your service manager. It stops cleanly and goes on later. Or let cron
wake it every hour:

```text
0 * * * * /path/to/ctb-ai-worker/.venv/bin/ctb-worker --home /path/to/ctb-ai-worker run --once
```

`--home` or `CTB_WORKER_HOME` names the worker's folder when you are somewhere else.

## Make it yours

- **`company/`** is what it knows about the company: the products, the goals and the policies. `goals.md` decides what
  it does on its own, so change that one first. Files in `company/private/` are read too, and Git ignores them.
- **`worker.toml`** holds its role, model, limits and duties. A duty is a task with a schedule:

  ```toml
  [[duties]]
  name = "weekly product check"
  cron = "0 9 * * 1"
  task = "Look at the open issues of each product, and write status/<today's date>.md."
  ```

- **`CTB_NOTIFY`** in `.env` says where its questions and reports go. It takes the addresses of
  [Apprise](https://github.com/caronc/apprise/wiki), which knows more than a hundred services.
- **`mcp.json`** connects services through [MCP](https://modelcontextprotocol.io) servers, in the format that other
  AI tools use. `cp mcp.example.json mcp.json` connects GitHub, with a `GITHUB_TOKEN` in `.env`.

## What it can and can't do

An AI worker that nobody watches has to be limited by its code, because a web page can try to give it orders.

- It reads and writes files only in `workspace/`, apart from its own memory. It has no shell and can't run programs.
- Every tool of a connected service waits for your approval, unless its name is in `approvals.allow`. You see the exact
  content first, and an approval counts for one call. If the worker dies during that call, it doesn't repeat it.
- It opens a web page only if you, the company files or `trusted_hosts` name its host, or if a search or an opened page
  led there. So a page can't make it send private text away inside an address that it made up.
- It checks the budget before every step, so it can go over by one step at most.

What remains is up to you:

- Everything in `company/`, `workspace/` and its memory can go to the provider of the model that you choose. Search
  queries go to DuckDuckGo or Tavily.
- Models make mistakes. Read what it wrote before you use it, and approve only what you understand.
- Give a connected service a key that can do only what the worker needs.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The tests use a scripted model, a real MCP server and no network. The agent loop, the model connections and the file,
web and memory tools come from [Pydantic AI](https://pydantic.dev/docs/ai/) and its harness. This repository adds the
worker around them:

| File | What it holds |
| --- | --- |
| `worker.py` | The loop: pick a task, do it, check it, plan new ones, handle trouble |
| `agent.py` | Instructions and tools of the two agents, one for working and one for planning |
| `store.py` | The database with tasks, requests and spending |
| `web.py` | Which addresses may be opened |
| `llm.py` | Connecting to a model, its price and its size |
| `cli.py`, `check.py`, `report.py`, `notify.py` | What you see of it |

## License

[MIT](LICENSE)
