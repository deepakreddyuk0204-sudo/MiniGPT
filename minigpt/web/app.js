"use strict";

const $ = id => document.getElementById(id);
const main = document.querySelector("main");
const names = {gemma: "Gemma 4", qwen: "Qwen3 8B", mini: "MiniGPT"};
const keyPrefix = "minigpt.v2.thread.";
const activeKey = "minigpt.v2.active";
const chats = new Map();
let current = null;
let running = null;
let deletingId = null;
let health = null;
let storageAvailable = true;
let preferred = "gemma";

function restore() {
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key?.startsWith(keyPrefix)) continue;
      try {
        const item = JSON.parse(localStorage.getItem(key));
        if (key !== keyPrefix + item.id || !Array.isArray(item.turns) || !item.turns.length) continue;
        if (!item.turns.every(turn => typeof turn.prompt === "string" && typeof turn.answer === "string")) continue;
        if (item.turns.at(-1).pending) {
          item.turns.at(-1).pending = false;
          item.turns.at(-1).error = "The page closed before the answer finished. Retry to continue.";
        }
        chats.set(item.id, item);
      } catch { /* An incomplete local record should not hide other chats. */ }
    }
    current = chats.get(sessionStorage.getItem(activeKey) || localStorage.getItem(activeKey)) || null;
    const saved = localStorage.getItem("minigpt.v2.preferred");
    if (Object.hasOwn(names, saved)) preferred = saved;
  } catch { storageAvailable = false; }
}

function persist() {
  try {
    if (current && current.turns.length) localStorage.setItem(keyPrefix + current.id, JSON.stringify(current));
    const active = current?.id || "new";
    sessionStorage.setItem(activeKey, active);
    localStorage.setItem(activeKey, active);
    localStorage.setItem("minigpt.v2.preferred", preferred);
    storageAvailable = true;
  } catch { storageAvailable = false; }
  document.querySelector(".privacy b").textContent = storageAvailable ? "Saved locally" : "History unavailable";
  document.querySelector(".privacy small").textContent = storageAvailable ? "In this browser on your Mac" : "New messages may not be saved";
}

function el(tag, cls, label) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (label !== undefined) node.textContent = label;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function sidebar(open) {
  document.body.classList.toggle("rail-hidden", !open);
  document.body.classList.toggle("rail-open", open && matchMedia("(max-width:820px)").matches);
  if (open) $("collapse").focus();
}

function historyList() {
  const list = $("history");
  list.replaceChildren();
  const term = $("search").value.toLowerCase().trim();
  const sorted = [...chats.values()].sort((a,b) => b.modified - a.modified);
  for (const chat of sorted) {
    if (term && !chat.turns.some(t => (t.prompt + " " + t.answer).toLowerCase().includes(term))) continue;
    const row = el("div", "thread" + (chat === current ? " active" : ""));
    const open = el("button");
    const title = chat.turns[0].prompt.trim().slice(0,90);
    open.append(icon("message"), el("span", "", title));
    open.title = title;
    open.onclick = () => select(chat);
    const remove = el("button", "icon-only");
    remove.append(icon("trash"));
    remove.setAttribute("aria-label", "Delete " + title);
    remove.onclick = () => {
      deletingId = chat.id;
      $("delete-dialog").showModal();
    };
    row.append(open, remove);
    list.append(row);
  }
  if (!list.childElementCount) list.append(el("p", "", term ? "No matching chats" : "No chats yet"));
}

function select(chat) {
  if (running) stopReply();
  current = chat;
  $("model").value = chat?.model || preferred;
  $("prompt").value = "";
  $("search").value = "";
  $("settings").hidden = true;
  $("tune").setAttribute("aria-expanded", "false");
  document.body.classList.remove("rail-open");
  persist();
  render();
  $("prompt").focus();
}

// Only construct DOM text, bold text and code. Model-produced HTML and remote images stay inert.
function richText(target, text) {
  target.replaceChildren();
  const pieces = text.split("\x60\x60\x60");
  pieces.forEach((piece, index) => {
    if (index % 2) {
      const block = el("pre");
      block.append(el("code", "", piece.replace(/^[a-zA-Z0-9_+-]*\n/, "").trimEnd()));
      target.append(block);
      return;
    }
    for (const part of piece.split(/(\*\*[^*\n]+\*\*|\x60[^\x60\n]+\x60)/g)) {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        target.append(el("strong", "", part.slice(2,-2)));
      } else if (part.startsWith("\x60") && part.endsWith("\x60") && part.length > 2) {
        target.append(el("code", "", part.slice(1,-1)));
      } else {
        target.append(document.createTextNode(part));
      }
    }
  });
}

function renderTurn(turn, isLast) {
  const row = el("div", "turn");
  const reply = el("div", "reply");
  const title = el("div", "byline", names[turn.answeredBy || turn.model]);
  const robot = el("img");
  robot.src = "/icon.svg";
  robot.alt = "";
  title.prepend(robot);
  if (turn.model === "mini") title.append(el("small", "", "Experimental continuation"));
  const answer = el("div", "answer");
  if (turn.answer) richText(answer, turn.answer);
  else if (turn.pending) answer.textContent = "Thinking…";
  reply.append(title);
  if (turn.notice) reply.append(el("small", "", turn.notice));
  reply.append(answer);
  if (turn.error) reply.append(el("div", "error", turn.error));
  const actions = el("div", "actions");
  if (turn.answer && !turn.pending) {
    const copy = el("button", "icon-only");
    copy.append(icon("copy"));
    copy.setAttribute("aria-label", "Copy answer");
    copy.onclick = async () => {
      try { await navigator.clipboard.writeText(turn.answer); copy.textContent = "✓"; }
      catch { copy.title = "Select the answer to copy it manually"; }
      setTimeout(() => copy.replaceChildren(icon("copy")), 1500);
    };
    actions.append(copy);
  }
  if (turn.error && isLast && !turn.pending) {
    const retry = el("button", "", "Retry reply");
    retry.onclick = () => submit(turn);
    actions.append(retry);
  }
  if (actions.childElementCount) reply.append(actions);
  row.append(el("div", "bubble", turn.prompt), reply);
  $("messages").append(row);
  return {answer, title};
}

function scrollDown() {
  $("timeline").scrollTop = $("timeline").scrollHeight;
}

function updateComposer() {
  const prompt = $("prompt");
  prompt.style.height = "auto";
  prompt.style.height = Math.min(prompt.scrollHeight + 2, innerHeight * .24) + "px";
  const mini = $("model").value === "mini";
  $("send").disabled = !running && !prompt.value.trim();
  $("send").setAttribute("aria-label", running ? "Stop generating" : "Send message");
  $("send").replaceChildren(icon(running ? "stop" : "arrow"));
  $("model").disabled = Boolean(running);
  $("model-name").textContent = names[$("model").value];
  $("tune").hidden = !mini;
  if (!mini) $("settings").hidden = true;
  $("settings").querySelectorAll("input").forEach(field => field.disabled = !mini);
  $("suggestions").hidden = Boolean(current) || mini;
  $("hint").hidden = !current;
  $("intro").hidden = !mini;
  $("intro").textContent = "This small model learned from Alice’s Adventures in Wonderland. Each prompt starts a new passage that may be incoherent.";
  $("prompt").placeholder = mini ? "Begin a passage, e.g. Alice opened the door…" : "Ask MiniGPT anything…";
  $("welcome").querySelector("h1").textContent = mini ? "Continue a story" : "How can I help?";
}

function render() {
  main.classList.toggle("chatting", Boolean(current));
  $("welcome").hidden = Boolean(current);
  $("timeline").hidden = !current;
  $("thread-title").textContent = current ? current.turns[0].prompt.slice(0,80) : "";
  $("messages").replaceChildren();
  current?.turns.forEach((turn,i) => renderTurn(turn, i === current.turns.length - 1));
  historyList();
  updateComposer();
  reflectStatus();
  scrollDown();
}

function reflectStatus() {
  const model = $("model").value;
  const ready = health && (model === "gemma" ? health.chat.ready || health.qwen : health[model]);
  $("connection").classList.toggle("online", Boolean(ready));
  $("connection").querySelector("span").textContent = ready ? "On this Mac" : health ? "Model offline" : "Reconnecting…";
  const message = !health ? "Checking the local service. Your chats are saved in this browser." :
    !ready ? (model === "gemma" ? health.chat.detail : "This model is unavailable. Choose another model.") :
    model === "gemma" && !health.chat.ready ? "Gemma is unavailable. Local Qwen3 will answer." : "";
  $("notice").hidden = !message;
  $("notice").textContent = message;
}

let checking = false;
let healthTimer;
async function checkHealth() {
  if (checking) return;
  checking = true;
  clearTimeout(healthTimer);
  try {
    const response = await fetch("/api/health", {signal:AbortSignal.timeout(5000)});
    const info = await response.json();
    health = info.version === 2 && info.name === "MiniGPT" ? info : null;
  } catch { health = null; }
  checking = false;
  reflectStatus();
  healthTimer = setTimeout(checkHealth, health ? 30000 : 2500);
}

async function readAnswer(response, handle) {
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.error || "Request failed.");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.done) return;
        handle(event);
      }
    }
    throw new Error("The service restarted during this reply. Retry to continue.");
  } finally { reader.releaseLock(); }
}

function stopReply() {
  if (!running) return;
  running.controller.abort();
  running.turn.pending = false;
  running.turn.error = "Reply stopped.";
  running = null;
  persist();
  render();
}

async function submit(retry) {
  if (running) return;
  const model = $("model").value;
  const prompt = retry?.prompt || $("prompt").value;
  if (!prompt.trim()) return;
  if (!current) {
    current = {id:crypto.randomUUID(), model, turns:[]};
    chats.set(current.id, current);
  }
  const chat = current;
  const turn = retry || {prompt};
  Object.assign(turn, {answer:"", model, pending:true, notice:"", error:"", answeredBy:null});
  if (!retry) chat.turns.push(turn);
  chat.modified = Date.now();
  chat.model = model;
  const previous = chat.turns.slice(0,-1).filter(t => !t.error && t.model !== "mini" && t.answer.trim()).slice(-12);
  const messages = model === "mini" ? [] : previous.flatMap(t => [
    {role:"user",content:t.prompt}, {role:"assistant",content:t.answer}
  ]);
  messages.push({role:"user",content:prompt});
  const options = Object.fromEntries([...$("settings").querySelectorAll("input")].map(i => [i.id, i.valueAsNumber]));
  const controller = new AbortController();
  running = {controller, turn};
  if (!retry) $("prompt").value = "";
  persist();
  render();
  const answer = $("messages").querySelector(".turn:last-child .answer");
  const timeout = setTimeout(() => controller.abort(), 180000);
  try {
    const response = await fetch("/api/chat", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({model,messages,options}), signal:controller.signal});
    await readAnswer(response, event => {
      if (controller.signal.aborted) return;
      const timeline = $("timeline");
      const atBottom = timeline.scrollHeight - timeline.scrollTop - timeline.clientHeight < 100;
      if (event.notice) {
        turn.notice = event.notice;
        answer.textContent = turn.notice;
      }
      if (event.text) {
        turn.answeredBy = event.model;
        turn.answer += event.text;
        richText(answer, turn.answer);
      }
      if (atBottom) scrollDown();
    });
    if (!turn.answer.trim()) throw new Error("The model returned an empty answer. Try again.");
  } catch (error) {
    if (running?.controller !== controller) return;
    turn.error = error instanceof TypeError || controller.signal.aborted ?
      "The connection was interrupted. Retry when the local service is ready." : error.message;
    checkHealth();
  } finally {
    clearTimeout(timeout);
    if (running?.controller === controller) {
      turn.pending = false;
      running = null;
      persist();
      render();
    }
  }
}

$("prompt").oninput = updateComposer;
$("prompt").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!running) $("composer").requestSubmit();
  }
};
$("composer").onsubmit = e => {
  e.preventDefault();
  if (running) stopReply();
  else submit();
};
$("send").onclick = e => {
  if (running) { e.preventDefault(); stopReply(); }
};
$("model").onchange = () => {
  preferred = $("model").value;
  if (current && (preferred === "mini" || current.model === "mini")) select(null);
  else {
    if (current) current.model = preferred;
    persist();
    updateComposer();
    reflectStatus();
  }
};
$("tune").onclick = () => {
  $("settings").hidden = !$("settings").hidden;
  $("tune").setAttribute("aria-expanded", String(!$("settings").hidden));
};
$("suggestions").querySelectorAll("button").forEach(button => {
  button.onclick = () => {
    $("prompt").value = button.dataset.prompt;
    $("prompt").focus();
    updateComposer();
  };
});
$("new-chat").onclick = $("mobile-new").onclick = () => select(null);
$("search").oninput = historyList;
$("connection").onclick = checkHealth;
$("expand").onclick = () => sidebar(true);
$("collapse").onclick = $("shade").onclick = () => sidebar(false);
$("cancel-delete").onclick = () => $("delete-dialog").close();
$("confirm-delete").onclick = () => {
  $("delete-dialog").close();
  if (deletingId === current?.id) select(null);
  chats.delete(deletingId);
  try { localStorage.removeItem(keyPrefix + deletingId); } catch { storageAvailable = false; }
  historyList();
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape") document.body.classList.remove("rail-open");
  if (!event.metaKey && !event.ctrlKey) return;
  if (event.key.toLowerCase() === "k") {
    event.preventDefault();
    sidebar(true);
    $("search").focus();
  } else if (event.shiftKey && event.key.toLowerCase() === "o") {
    event.preventDefault();
    select(null);
  }
});
window.addEventListener("focus", checkHealth);
window.addEventListener("online", checkHealth);
restore();
$("model").value = current?.model || preferred;
render();
checkHealth();
