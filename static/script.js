// Chat front end: sends questions to FastAPI with fetch() and renders the replies.

const WELCOME = "Hello! I'm your customer-support assistant. Ask me about our products, services, pricing or policies.";
const MAX_HISTORY_MESSAGES = 6; // last 3 question/answer pairs are sent for follow-up questions

const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("question");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-btn");

let history = [];   // [{role: "user" | "assistant", content: "..."}]
let busy = false;   // true while waiting for an answer

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

// Add a message bubble. textContent is used (not innerHTML) so text can never run as HTML.
function addMessage(text, type) {
  const el = document.createElement("div");
  el.className = `message ${type}`;
  el.textContent = text;
  messagesEl.appendChild(el);
  scrollToBottom();
  return el;
}

function addSources(messageEl, sources) {
  if (!sources || sources.length === 0) return;
  const box = document.createElement("div");
  box.className = "sources";
  const title = document.createElement("strong");
  title.textContent = "Sources:";
  const list = document.createElement("ul");
  for (const s of sources) {
    const li = document.createElement("li");
    li.textContent = s.page ? `${s.filename} — Page ${s.page}` : s.filename;
    list.appendChild(li);
  }
  box.append(title, list);
  messageEl.appendChild(box);
}

function showTyping() {
  const el = document.createElement("div");
  el.className = "message bot";
  el.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>'; // fixed markup, no user text
  messagesEl.appendChild(el);
  scrollToBottom();
  return el;
}

function setBusy(value) {
  busy = value;
  inputEl.disabled = value;
  sendBtn.disabled = value;
  if (!value) inputEl.focus();
}

async function sendQuestion(question) {
  addMessage(question, "user");
  const typingEl = showTyping();
  setBusy(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: history.slice(-MAX_HISTORY_MESSAGES) }),
    });
    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      // FastAPI sends {detail: "..."} (a list for validation errors)
      const detail = typeof data.detail === "string" ? data.detail : "Your message could not be processed.";
      throw new Error(detail);
    }

    typingEl.remove();
    const botEl = addMessage(data.answer, "bot");
    addSources(botEl, data.sources);
    history.push({ role: "user", content: question }, { role: "assistant", content: data.answer });
  } catch (err) {
    typingEl.remove();
    const message = err instanceof TypeError
      ? "Cannot reach the server. Please check that the application is running."
      : err.message;
    addMessage(message, "error");
  } finally {
    setBusy(false);
    scrollToBottom();
  }
}

formEl.addEventListener("submit", (event) => {
  event.preventDefault(); // Enter key also triggers submit
  const question = inputEl.value.trim();
  if (!question || busy) return; // ignore empty messages and repeated submissions
  inputEl.value = "";
  sendQuestion(question);
});

clearBtn.addEventListener("click", () => {
  if (busy) return;
  history = [];
  messagesEl.innerHTML = "";
  addMessage(WELCOME, "bot");
});

addMessage(WELCOME, "bot");
inputEl.focus();
