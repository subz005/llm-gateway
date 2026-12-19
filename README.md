# LLM gateway: no surprise AI bills

Students and small teams who build on paid AI models share one fear: a loop runs overnight, or a key leaks, and the
bill arrives at the end of the month. This gateway sits between your apps and the models so that can't happen. Each app
gets its own key with a hard monthly budget. When the budget runs out, requests can drop to a free model on your own
machine instead of failing.

![Dashboard showing spend, providers, keys and recent requests](docs/dashboard.jpg)

It speaks OpenAI's API, so an existing app only needs a new address:

```python
client = OpenAI(base_url="http://localhost:8000/v1", api_key="gw-...")
client.chat.completions.create(model="smart", messages=[...])
```

## What it does

- **Hard budgets.** The worst-case cost of a request is reserved before it is sent, so parallel requests can't overspend
  together.
- **Failover.** If a provider is down, slow or rate limited, the next one answers. A provider that keeps failing is
  skipped until it recovers.
- **Limits per key.** Requests per minute, tokens per minute, and which models a key may use.
- **Streaming**, with failover until the first word arrives.
- **One ledger.** Every request is recorded with its cost, tokens and the path it took. Prompts and answers are never
  stored.
- **OpenAI, Claude and open models**, including anything served by llama.cpp, Ollama or vLLM.

## Run it

You need Python 3.12 or newer. The example config is free to run: it only uses a model on your own machine.

```
python -m venv .venv
.venv/Scripts/activate        # on macOS or Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp gateway.example.yaml gateway.yaml
cp .env.example .env          # then set GATEWAY_ADMIN_KEY in it
llm-gateway serve
```

Open http://localhost:8000 to create keys and watch requests, or create one from the command line:

```
llm-gateway create-key "my app" --budget 5 --rpm 60
```

## How a request travels

```mermaid
flowchart LR
    A[App] --> B{Key valid?<br>Model allowed?}
    B --> C{Within rate<br>limits?}
    C --> D[Reserve the<br>worst-case cost]
    D --> E[Try deployments<br>in order]
    E --> F[Send the answer]
    F --> G[Replace the reservation<br>with the real cost]
```

## Decisions worth knowing about

**Reserve, then settle.** Checking the budget before a request and adding the cost after it looks right, but ten
requests sent together would all pass the check. Here one conditional `UPDATE` in SQLite checks and reserves in a single
step. A test fires 12 requests at a budget that covers two at a time and checks that the total stays under it.

**Money is whole numbers.** Costs are stored in billionths of a dollar and rounded up, so the ledger never drifts.

**No failover after the first word.** Once part of an answer has been sent, switching provider would splice two
different answers together. The stream ends with an error instead. Before the first word, failover is invisible to the
app.

**A bad request is not retried elsewhere.** If a provider answers 400, the next one would too.

**When a client hangs up**, the provider is told to stop, and the part already written is billed as an estimate and
marked as one.

## Tests

```
pytest -n 4
```

The 80 tests run the gateway against fake providers over real HTTP connections, so timeouts, dropped connections and
clients that hang up are the real thing. It has also been run against a local Qwen model with the official OpenAI client.
The Claude and OpenAI adapters have been tested against fakes of those APIs, not against the paid services.

`python scripts/benchmark.py` measures the delay the gateway adds. On a Ryzen 5 7520U laptop, with an instant fake
provider:

| | Direct | Through the gateway |
|---|---|---|
| One request at a time, median | 1.5 ms | 5.1 ms |
| 16 at a time, requests per second | 797 | 178 |

## Limits

- It runs as one process, because rate limits and provider health are kept in memory. Running several copies would need
  those moved to something shared, such as Redis. Budgets are already safe, as they live in the database.
- Budgets rest on a token estimate that is high on purpose. Text that packs unusually many tokens into few characters
  could still go slightly over on a single request.
- A request that times out may still be charged by the provider. The gateway can't see that, so it isn't in the ledger.
- Prices come from your config file. Check them against your provider's price list.
- Text only: images and audio are refused. Tools work with OpenAI-style providers but are not translated for Claude.
- `/metrics` needs no key, for Prometheus. Don't expose it to the internet, and put HTTPS in front of the gateway.

## License

MIT
