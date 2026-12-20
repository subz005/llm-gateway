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
- **No paying twice.** A route can reuse its answer when the same app sends exactly the same request again. This is off
  until you switch it on.
- **One ledger.** Every request is recorded with its cost, tokens and the path it took. Prompts and answers are never
  written to disk. Answers are held in memory only on routes that reuse them.
- **OpenAI, Claude and open models**, including anything served by llama.cpp, Ollama or vLLM.

## Run it

You need Python 3.12 or newer. The example config is free to run: it only uses a model on your own machine.

```
python -m venv .venv
.venv/Scripts/activate        # on macOS or Linux: source .venv/bin/activate
pip install -c constraints.txt -e ".[dev]"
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
    C --> R{Same request<br>answered already?}
    R -- yes --> S[Send that answer<br>for free]
    R -- no --> D[Reserve the<br>worst-case cost]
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

**Only exact repeats are reused.** Set `reuse_answers_for_s: 3600` on a route to reuse answers for an hour. The key, the
messages and every setting must match. Reusing answers to merely similar questions would save more, but it would
sometimes answer the wrong question. Streams, requests with tools, answers that were cut off and answers from a backup
model are never reused. The dashboard shows what was saved, leaving out requests the budget would have refused.

**When a client hangs up**, the provider is told to stop, and the part already written is billed as an estimate and
marked as one.

## Run it on a server

```
mkdir data && cp gateway.example.yaml data/gateway.yaml
docker build -t llm-gateway:1 .
docker run -d --name gateway --restart unless-stopped -p 127.0.0.1:8000:8000 \
  -v "$PWD/data:/data" --env-file .env llm-gateway:1
```

- **HTTPS.** Put a reverse proxy such as Caddy in front, and block `/metrics` and `/admin` from the internet there.
- **Admin key.** Ten wrong keys in a minute lock that address out of `/admin`. If the proxy runs on another machine or
  container, set `FORWARDED_ALLOW_IPS` to its address, or every visitor will look like the proxy.
- **Health.** `/healthz` answers 503 when the database can't be read. Docker checks it too.
- **Backup.** Safe while the gateway runs:
  `python -c "import sqlite3; sqlite3.connect('data/gateway.db').backup(sqlite3.connect('backup.db'))"`
- **Upgrade.** Back up, build `llm-gateway:2`, stop and remove the old container, start the new one.
- **Roll back.** Stop it, remove `reuse_answers_for_s` from the config if the previous version doesn't know it, and start
  the previous image. If the database is damaged, delete `gateway.db`, `gateway.db-wal`
  and `gateway.db-shm`, and put the backup in place of `gateway.db`.

## Tests

```
pytest -n 4
```

The 146 tests run the gateway against fake providers over real HTTP connections, so timeouts, dropped connections and
clients that hang up are the real thing. It has also been run against a local Qwen model with the official OpenAI client.
The Claude and OpenAI adapters have been tested against fakes of those APIs, not against the paid services.

`python scripts/benchmark.py` measures the delay the gateway adds, and `--against` compares it with another checkout.
On a Ryzen 5 7520U laptop with an instant fake provider, here is the first release (868c315) beside this one:

| | Direct | First release | Now |
|---|---|---|---|
| One at a time, median | 0.7 ms | 6.1 ms | **3.5 ms** |
| 16 at a time, requests per second | 2,017 | 125 (96 to 135) | **340 (214 to 351)** |
| 16 at a time, 95th percentile | 9.5 ms | 236 ms | **61 ms** |

Each figure is the median of five runs that alternate between the versions, with the lowest and highest in brackets.
Raw speeds move with whatever else the laptop is doing, but a second comparison gave the same ratio, 2.7 times the
throughput. The gain came from profiling a request: most of its time went into the HTTP client library that calls the
provider, and some into needless switches to background threads. The database, the obvious suspect, took about a tenth.

This is the gateway's own overhead. A real model takes seconds to answer, so one person won't notice the difference. What
changes is how many requests one small machine can pass on.

**What reusing answers saves** depends on how often people repeat themselves. `python scripts/replay.py` works it out for
a chat log. On 172,403 real requests to ChatGPT from April and May 2023, priced at $0.75 and $4.50 per million tokens:

| Answers kept for | Requests reused | Cost saved |
|---|---|---|
| 1 hour | 2.1% | 1.7% |
| 24 hours | 3.3% | 2.0% |

So in open-ended chat, exact repeats are rare and the saving is small. An app that gets the same questions over and over
may save more, but that hasn't been measured here. The replay treats all requests as coming from one app and assumes the
same settings throughout, since the log doesn't record them. The log is the first of 14 files of
[WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) by the Allen Institute for AI (ODC-BY), and is not
included here.

## Limits

- It runs as one process, because rate limits and provider health are kept in memory. A second copy on the same database
  refuses to start, as it would upset the budgets of the first. Running several would need a shared store such as Redis.
- If the database fails just after an answer arrives, that answer's reservation stays held until a restart. The key can
  then spend less than its budget, never more.
- The ledger keeps every request, refused ones included, unless you set `keep_requests_days`.
- Budgets rest on a token estimate that is high on purpose. Text that packs unusually many tokens into few characters
  could still go slightly over on a single request.
- A request that times out may still be charged by the provider. The gateway can't see that, so it isn't in the ledger.
- Prices come from your config file. Check them against your provider's price list.
- Reused answers live in memory, up to 64 MB, and are gone after a restart. An expired one is cleared within about a
  minute. Identical requests sent at the same moment are each paid for, as there is no finished answer to reuse yet.
- Proxies from `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` are used for OpenAI-style providers. Only `http://`
  proxies work; with any other kind the gateway refuses to start rather than go around it.
- Text only: images and audio are refused. Tools work with OpenAI-style providers but are not translated for Claude.
- `/metrics` needs no key, for Prometheus. Don't expose it to the internet, and put HTTPS in front of the gateway.

## License

MIT
