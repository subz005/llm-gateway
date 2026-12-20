"use strict";

// Everything from the server is added as text, never as HTML, so a key's name cannot run as code.

const $ = (id) => document.getElementById(id);
let adminKey = sessionStorage.getItem("admin-key") || "";
let timer = null;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options = {}) {
  const headers = { authorization: `Bearer ${adminKey}`, "content-type": "application/json" };
  const response = await fetch(`/admin${path}`, { ...options, headers });
  if (response.status === 204) return null;
  const body = await response.json();
  if (!response.ok) {
    const error = new Error(body.error?.message || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return body;
}

function dollars(value) {
  if (value === 0) return "$0";
  return value < 0.01 ? `$${value.toPrecision(2)}` : `$${value.toFixed(value < 1 ? 3 : 2)}`;
}

const STATES = {
  closed: ["Ready", "ok"],
  open: ["Down, being skipped", "bad"],
  half_open: ["Trying again", "muted"],
};

const OUTCOMES = {
  ok: "answered",
  skipped_unhealthy: "skipped, unhealthy",
  rate_limited: "rate limited",
  unreachable: "unreachable",
  broken_stream: "stopped midway",
  rejected_request: "rejected the request",
};

function showProviders({ deployments }) {
  $("providers").replaceChildren(...deployments.map((d) => {
    const item = el("li");
    const [label, className] = d.key_missing ? ["API key not set", "bad"] : STATES[d.state];
    item.append(el("strong", d.name), el("span", d.model, "muted"), el("span", label, className));
    return item;
  }));
}

function showResult(content, className = "") {
  $("new-key-result").className = className;
  $("new-key-result").replaceChildren(...[content].flat());
}

function showKeys(keys) {
  const active = keys.filter((key) => !key.revoked_at);
  $("keys").replaceChildren(...active.map((key) => {
    const row = el("tr");
    const limits = [];
    if (key.requests_per_minute) limits.push(`${key.requests_per_minute} requests/min`);
    if (key.tokens_per_minute) limits.push(`${key.tokens_per_minute.toLocaleString()} tokens/min`);
    const spend = el("td", dollars(key.spent_usd));
    if (key.monthly_budget_usd !== null) {
      spend.append(` of ${dollars(key.monthly_budget_usd)}`);
      const meter = el("meter");
      meter.max = key.monthly_budget_usd || 1;
      meter.value = key.spent_usd;
      meter.setAttribute("aria-label", "Budget used");
      spend.append(meter);
    }
    const revoke = el("button", "Revoke", "quiet");
    revoke.addEventListener("click", async () => {
      if (!confirm(`Revoke "${key.name}"? Anything using it stops working, and this can't be undone.`)) return;
      try {
        await api(`/keys/${key.id}`, { method: "DELETE" });
        await refresh();
      } catch (error) {
        showResult(`"${key.name}" was not revoked: ${error.message}`, "error");
      }
    });
    const action = el("td", undefined, "number");
    action.append(revoke);
    row.append(
      el("td", key.name), el("td", key.routes ? key.routes.join(", ") : "All"),
      el("td", limits.join(", ") || "None"), spend, action,
    );
    return row;
  }));
}

function showRequests(requests) {
  $("no-requests").hidden = requests.length > 0;
  $("requests").replaceChildren(...requests.map((r) => {
    const row = el("tr");
    const path = el("td");
    for (const { deployment, outcome } of r.attempts) {
      path.append(el("div", `${deployment}: ${OUTCOMES[outcome] || outcome.replace("_", " ")}`, outcome === "ok" ? "" : "muted"));
    }
    if (r.outcome === "reused") path.append(el("div", "answered from memory"));
    else if (r.outcome !== "ok") path.append(el("div", r.outcome.replaceAll("_", " "), "bad"));
    const tokens = `${r.usage_estimated ? "about " : ""}${r.input_tokens} / ${r.output_tokens}`;
    row.append(
      el("td", new Date(r.created_at).toLocaleTimeString(), "nowrap"), el("td", r.key_name), el("td", r.route),
      path, el("td", tokens, "number"), el("td", dollars(r.cost_usd), "number"),
      el("td", `${(r.latency_ms / 1000).toFixed(2)} s`, "number"),
    );
    return row;
  }));
}

function showSummary(keys, usage) {
  const active = keys.filter((key) => !key.revoked_at);
  const uncapped = active.some((key) => key.monthly_budget_usd === null);
  const left = active.reduce((sum, key) => sum + Math.max(0, key.monthly_budget_usd - key.spent_usd), 0);
  const answered = usage.reduce((sum, day) => sum + day.requests - day.errors, 0);
  const free = usage.filter((day) => day.cost_usd === 0).reduce((sum, day) => sum + day.requests - day.errors, 0);
  $("spent").textContent = dollars(keys.reduce((sum, key) => sum + key.spent_usd, 0));
  $("saved").textContent = dollars(keys.reduce((sum, key) => sum + key.saved_usd, 0));
  $("at-risk").textContent = uncapped ? "No limit: a key has no budget" : dollars(left);
  $("free").textContent = `${free} of ${answered}`;
}

async function refresh() {
  const [providers, keys, requests, usage] = await Promise.all([
    api("/deployments"), api("/keys"), api("/requests?limit=50"), api("/usage?days=30"),
  ]);
  showSummary(keys, usage);
  showProviders(providers);
  showKeys(keys);
  showRequests(requests);
}

function signOut() {
  clearInterval(timer);
  sessionStorage.removeItem("admin-key");
  adminKey = "";
  $("content").hidden = $("sign-out").hidden = true;
  $("sign-in").hidden = false;
}

async function signIn() {
  await refresh();
  sessionStorage.setItem("admin-key", adminKey);
  $("sign-in").hidden = true;
  $("content").hidden = $("sign-out").hidden = false;
  clearInterval(timer);
  timer = setInterval(() => refresh().catch((error) => error.status === 401 && signOut()), 4000);
}

$("sign-in-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  adminKey = $("admin-key").value;
  $("sign-in-error").textContent = "";
  try {
    await signIn();
    $("admin-key").value = "";
  } catch (error) {
    $("sign-in-error").textContent = error.message;
  }
});

$("sign-out").addEventListener("click", signOut);

$("new-key-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const number = (id) => ($(id).value === "" ? null : Number($(id).value));
  const submit = event.target.querySelector("button");
  if (submit.disabled) return;
  submit.disabled = true;
  try {
    const created = await api("/keys", {
      method: "POST",
      body: JSON.stringify({
        name: $("key-name").value,
        monthly_budget_usd: number("key-budget"),
        requests_per_minute: number("key-rpm"),
        tokens_per_minute: number("key-tpm"),
      }),
    });
    showResult(["Copy this key now. It won't be shown again: ", el("code", created.key)]);
    event.target.reset();
    await refresh();
  } catch (error) {
    showResult(error.message, "error");
  } finally {
    submit.disabled = false;
  }
});

if (adminKey) signIn().catch(signOut);
