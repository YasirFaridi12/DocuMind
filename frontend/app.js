/* ==========================================================================
   DocuMind frontend logic (plain JavaScript, no build step)
   Sections:  1 Settings and state   2 Small helpers   3 Talking to the server
              4 Documents sidebar    5 Upload           6 Chat   7 Events   8 Start
   ========================================================================== */

/* ---------- 1. Settings and state ---------- */
// If you open index.html with VS Code "Live Server" (port 5500), talk to the API on port 8000.
const API = location.port === "5500" ? "http://localhost:8000" : "";
const MAX_MB = 20; // keep this the same as MAX_UPLOAD_MB in your .env
const ALLOWED = [".pdf", ".docx", ".txt", ".md"];
const EXAMPLE_QUESTIONS = [
  "What is this document about?",
  "What are the key points?",
  "Are any dates or deadlines mentioned?",
];
const LINE_TIP = "Line numbers follow the order of the extracted text, so they can differ slightly from your PDF viewer.";

const state = {
  docs: [],          // documents from the server
  activeId: null,    // the document currently selected
  chats: {},         // saved chat HTML per document, so switching documents keeps your conversation
  asking: false,     // true while waiting for an answer
  uploading: false,  // true while a file is uploading
};

// Small inline icons (no icon library needed)
const ICON = {
  chevron: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>',
  trash: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/></svg>',
  copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 5 5 9-10"/></svg>',
  alert: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.01"/></svg>',
  search: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
};

/* ---------- 1b. Your private session ---------- */
// Every browser tab gets its own secret random ID. The server stores your documents under it and
// only shows them to requests that carry it, so other visitors can never see your documents.
// sessionStorage is wiped when the tab closes, so a new tab starts with a new, empty session.
function makeId() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}
function getSessionId() {
  try {
    let id = sessionStorage.getItem("documind_session");
    if (!id) { id = makeId(); sessionStorage.setItem("documind_session", id); }
    return id;
  } catch {
    return makeId(); // storage blocked (private mode): the session then lasts until the next reload
  }
}
const SESSION_ID = getSessionId();
const HEARTBEAT_MS = 2 * 60 * 1000; // tell the server "still here" every 2 minutes (it waits 15)

/* ---------- 2. Small helpers ---------- */
const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function escapeRegex(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
function extensionOf(name) {
  const dot = name.lastIndexOf(".");
  return dot === -1 ? "" : name.slice(dot).toLowerCase();
}

// Pop-up message in the corner. type is "info", "success" or "error".
function toast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toasts").appendChild(el);
  setTimeout(() => {
    el.classList.add("leaving");
    setTimeout(() => el.remove(), 320);
  }, type === "error" ? 6500 : 3800);
}

/* ---------- 3. Talking to the server ---------- */
// Calls the API and returns the JSON. Errors come back as readable messages.
async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(API + path, {
      ...options,
      headers: { ...(options.headers || {}), "X-Session-Id": SESSION_ID },
    });
  } catch {
    throw new Error("Could not reach the DocuMind server. Check that it is still running.");
  }
  let body = {};
  try { body = await response.json(); } catch { /* the body was not JSON */ }
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "The request was not valid.";
    throw new Error(detail);
  }
  return body;
}

// Show a yellow banner if a key is missing or Qdrant cannot be reached.
async function checkHealth() {
  const banner = $("banner");
  try {
    const health = await api("/api/health");
    const problems = [];
    if (!health.groq_configured) problems.push("GROQ_API_KEY is missing. Add it to your .env file and restart the server.");
    if (!health.qdrant_connected) problems.push("Cannot reach Qdrant Cloud. Check QDRANT_URL and QDRANT_API_KEY in .env, or reactivate your free cluster in the Qdrant dashboard.");
    banner.hidden = problems.length === 0;
    banner.textContent = problems.join(" ");
  } catch (error) {
    banner.hidden = false;
    banner.textContent = error.message;
  }
}

/* ---------- 4. Documents sidebar ---------- */
function showSkeletons() {
  $("docList").innerHTML = '<li class="skeleton"></li><li class="skeleton"></li>';
}

async function loadDocuments(selectId) {
  showSkeletons();
  try {
    state.docs = await api("/api/documents");
  } catch (error) {
    state.docs = [];
    toast(error.message, "error");
  }
  renderDocuments();
  const keep = state.docs.find((d) => d.document_id === (selectId || state.activeId));
  const next = keep || state.docs[0];
  next ? selectDocument(next.document_id) : selectDocument(null);
}

function renderDocuments() {
  const list = $("docList");
  if (!state.docs.length) {
    list.innerHTML = '<li class="doc-empty">No documents yet. Upload one to get started.</li>';
    return;
  }
  list.innerHTML = state.docs.map((doc) => {
    const ext = extensionOf(doc.filename).slice(1) || "txt";
    const active = doc.document_id === state.activeId ? " active" : "";
    const label = doc.unit === "Page" ? "pages" : "sections";
    return `<li class="doc ${escapeHtml(ext)}${active}">
      <button class="doc-pick" data-id="${doc.document_id}" title="${escapeHtml(doc.filename)}">
        <span class="doc-badge">${escapeHtml(ext)}</span>
        <span class="doc-text"><span class="doc-name">${escapeHtml(doc.filename)}</span>
        <span class="doc-meta">${doc.pages} ${label}, ${doc.chunks} chunks</span></span>
      </button>
      <button class="doc-del" data-del="${doc.document_id}" aria-label="Delete ${escapeHtml(doc.filename)}" title="Delete">${ICON.trash}</button>
    </li>`;
  }).join("");
}

function emptyChatHtml(doc) {
  if (!doc) {
    return `<div class="empty"><div class="empty-icon">${ICON.search}</div><strong>Nothing to ask yet</strong>
      <span>Upload a PDF, Word, text or Markdown file above. Then ask a question and see exactly where the answer comes from.</span></div>`;
  }
  return `<div class="empty"><div class="empty-icon">${ICON.search}</div><strong>Ask about ${escapeHtml(doc.filename)}</strong>
    <span>Every answer shows the page and line it came from. If the document doesn't say, you get a clear "I don't know".</span></div>`;
}

function selectDocument(id) {
  // Save the conversation of the document we are leaving
  if (state.activeId) state.chats[state.activeId] = $("messages").innerHTML;
  state.activeId = id;
  const doc = state.docs.find((d) => d.document_id === id);

  $("messages").innerHTML = id && state.chats[id] ? state.chats[id] : emptyChatHtml(doc);
  $("chatTitle").textContent = doc ? doc.filename : "No document selected";
  $("chatMeta").textContent = doc ? `${doc.pages} ${doc.unit === "Page" ? "pages" : "sections"} indexed, ${doc.chunks} chunks` : "Upload a document to start asking.";
  $("dropzone").classList.toggle("compact", Boolean(doc));
  setComposerEnabled(Boolean(doc));
  renderChips(doc && !state.chats[id]);
  renderDocuments();
  scrollToBottom();
}

async function deleteDocument(id) {
  const doc = state.docs.find((d) => d.document_id === id);
  if (!doc || !confirm(`Delete "${doc.filename}"? Its data is removed from Qdrant and this can't be undone.`)) return;
  try {
    await api(`/api/documents/${id}`, { method: "DELETE" });
    delete state.chats[id];
    if (state.activeId === id) state.activeId = null;
    toast(`Deleted ${doc.filename}`, "success");
    await loadDocuments();
  } catch (error) {
    toast(error.message, "error");
  }
}

/* ---------- 5. Upload ---------- */
function showDropzone(which) {
  $("dzIdle").hidden = which !== "idle";
  $("dzBusy").hidden = which !== "busy";
  $("dzDone").hidden = which !== "done";
  $("dropzone").classList.toggle("busy", which === "busy");
}

function setProgress(fraction) {
  const fill = $("barFill");
  fill.classList.remove("indeterminate");
  fill.style.width = `${Math.round(fraction * 100)}%`;
}

// Sends the file with XMLHttpRequest because fetch() cannot report upload progress.
function sendFile(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/api/upload`);
    xhr.setRequestHeader("X-Session-Id", SESSION_ID);
    xhr.upload.onprogress = (event) => { if (event.lengthComputable) setProgress(event.loaded / event.total); };
    xhr.upload.onload = () => {   // file arrived, now the server reads, embeds and stores it
      $("busyStatus").textContent = "Reading the document and building its index";
      $("barFill").classList.add("indeterminate");
    };
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body);
      reject(new Error(typeof body.detail === "string" ? body.detail : `Upload failed (status ${xhr.status}).`));
    };
    xhr.onerror = () => reject(new Error("Could not reach the DocuMind server. Check that it is still running."));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

async function handleFile(file) {
  if (!file || state.uploading) return;
  if (!ALLOWED.includes(extensionOf(file.name))) return toast("That file type isn't supported. Use PDF, DOCX, TXT or MD.", "error");
  if (file.size > MAX_MB * 1024 * 1024) return toast(`That file is larger than ${MAX_MB} MB. Try a smaller one.`, "error");

  state.uploading = true;
  $("busyName").textContent = file.name;
  $("busyStatus").textContent = "Sending file";
  setProgress(0);
  showDropzone("busy");
  try {
    const result = await sendFile(file);
    $("doneName").textContent = `${result.filename} is ready`;
    $("doneMeta").textContent = `${result.pages} ${result.unit === "Page" ? "pages" : "sections"} and ${result.chunks} chunks indexed`;
    showDropzone("done");
    toast("Document uploaded. Ask your first question.", "success");
    await loadDocuments(result.document_id);
    setTimeout(() => { if (!state.uploading) showDropzone("idle"); }, 3500);
  } catch (error) {
    showDropzone("idle");
    toast(error.message, "error");
  } finally {
    state.uploading = false;
    $("fileInput").value = "";
  }
}

/* ---------- 6. Chat ---------- */
function setComposerEnabled(enabled) {
  $("question").disabled = !enabled;
  $("sendBtn").disabled = !enabled || state.asking;
  if (enabled) $("question").focus({ preventScroll: true });
}

function renderChips(show) {
  $("chips").innerHTML = show
    ? EXAMPLE_QUESTIONS.map((q) => `<button class="chip" type="button">${escapeHtml(q)}</button>`).join("")
    : "";
}

function scrollToBottom() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

function addMessage(html, className) {
  const box = $("messages");
  box.querySelector(".empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${className}`;
  el.innerHTML = html;
  box.appendChild(el);
  scrollToBottom();
  return el;
}

// "Page 10, approx. line 11" (a quote that crosses a page break gets both ends)
function citationLabel(c) {
  if (c.page !== c.page_end) return `${c.unit} ${c.page}, line ${c.line_start} to ${c.unit} ${c.page_end}, line ${c.line_end}`;
  const lines = c.line_start === c.line_end ? `line ${c.line_start}` : `lines ${c.line_start} to ${c.line_end}`;
  return `${c.unit} ${c.page}, approx. ${lines}`;
}

// Escape the text, but wrap the quoted part in <mark>. Words are matched with flexible spaces.
function highlightQuote(context, quote) {
  const words = quote.trim().split(/\s+/).filter(Boolean).map(escapeRegex);
  const match = words.length ? context.match(new RegExp(words.join("\\s+"), "i")) : null;
  if (!match) return escapeHtml(context);
  const end = match.index + match[0].length;
  return `${escapeHtml(context.slice(0, match.index))}<mark>${escapeHtml(match[0])}</mark>${escapeHtml(context.slice(end))}`;
}

function answerHtml(data) {
  if (!data.answerable) {
    return `<div class="badge-idk">${ICON.alert}<span>Not found in this document</span></div>
      <div class="answer-text">${escapeHtml(data.answer)}</div>`;
  }
  const chips = data.citations.map((c, i) =>
    `<button class="cite" type="button" data-c="${i % 5}" data-i="${i}" aria-expanded="false" title="${escapeHtml(LINE_TIP)}">
       <span>${escapeHtml(citationLabel(c))}</span>${ICON.chevron}</button>`).join("");
  const panels = data.citations.map((c, i) =>
    `<div class="quote-panel" data-c="${i % 5}" data-i="${i}"><div class="quote-inner">
       <div class="quote-body"><small>Exact text from the document</small>${highlightQuote(c.context, c.quote)}</div></div></div>`).join("");
  return `<div class="answer-text">${escapeHtml(data.answer).replace(/\n/g, "<br>")}</div>
    <div class="cites">${chips}</div>${panels}
    <div class="msg-tools"><button class="icon-btn copy-btn" type="button" aria-label="Copy answer" title="Copy answer">${ICON.copy}</button></div>`;
}

async function askQuestion(text) {
  const question = (text ?? $("question").value).trim();
  if (!question || !state.activeId || state.asking) return;

  state.asking = true;
  $("sendBtn").disabled = true;
  $("question").value = "";
  autoGrow();
  renderChips(false);
  addMessage("", "user").textContent = question;
  const typing = addMessage('<div class="typing" aria-label="Thinking"><i></i><i></i><i></i></div>', "ai");

  try {
    const data = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ document_id: state.activeId, question }),
    });
    typing.className = `msg ai${data.answerable ? "" : " idk"}`;
    typing.innerHTML = answerHtml(data);
  } catch (error) {
    typing.className = "msg ai error";
    typing.innerHTML = `<div class="badge-idk" style="color:var(--rose)">${ICON.alert}<span>Something went wrong</span></div><div class="answer-text">${escapeHtml(error.message)}</div>`;
    toast(error.message, "error");
    if (error.message.startsWith("Document not found")) loadDocuments();
  } finally {
    state.asking = false;
    $("sendBtn").disabled = !state.activeId;
    scrollToBottom();
  }
}

function autoGrow() {
  const box = $("question");
  box.style.height = "auto";
  box.style.height = `${Math.min(box.scrollHeight, 140)}px`;
}

/* ---------- 7. Events ---------- */
function bindEvents() {
  const zone = $("dropzone");
  const input = $("fileInput");

  // Upload zone: click, keyboard, and drag and drop
  zone.addEventListener("click", () => { if (!state.uploading) input.click(); });
  zone.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && !state.uploading) { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => handleFile(input.files[0]));
  ["dragenter", "dragover"].forEach((name) => zone.addEventListener(name, (e) => { e.preventDefault(); zone.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((name) => zone.addEventListener(name, (e) => { e.preventDefault(); zone.classList.remove("dragover"); }));
  zone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
  // Stop the browser from opening a file that is dropped outside the zone
  ["dragover", "drop"].forEach((name) => window.addEventListener(name, (e) => e.preventDefault()));

  // Sidebar: choose or delete a document
  $("docList").addEventListener("click", (e) => {
    const pick = e.target.closest("[data-id]");
    const del = e.target.closest("[data-del]");
    if (del) deleteDocument(del.dataset.del);
    else if (pick) selectDocument(pick.dataset.id);
  });

  // Composer: Enter sends, Shift+Enter makes a new line
  $("question").addEventListener("input", autoGrow);
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); askQuestion(); }
  });
  $("sendBtn").addEventListener("click", () => askQuestion());
  $("chips").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (chip) askQuestion(chip.textContent);
  });

  // Inside answers: open a citation, or copy the answer (one listener handles every message)
  $("messages").addEventListener("click", (e) => {
    const cite = e.target.closest(".cite");
    if (cite) {
      const bubble = cite.closest(".msg");
      const panel = bubble.querySelector(`.quote-panel[data-i="${cite.dataset.i}"]`);
      const open = panel.classList.toggle("open");
      cite.setAttribute("aria-expanded", String(open));
      return;
    }
    const copy = e.target.closest(".copy-btn");
    if (copy) {
      const text = copy.closest(".msg").querySelector(".answer-text").innerText;
      navigator.clipboard.writeText(text).then(() => {
        copy.innerHTML = ICON.check;
        toast("Answer copied", "success");
        setTimeout(() => { copy.innerHTML = ICON.copy; }, 1600);
      }).catch(() => toast("Copy isn't allowed in this browser. Select the text and copy it instead.", "error"));
    }
  });
}

/* ---------- 8. Start ---------- */
bindEvents();
checkHealth();
loadDocuments();

// While this page is open, keep the session alive.
setInterval(() => api("/api/session/ping", { method: "POST" }).catch(() => {}), HEARTBEAT_MS);

// When the page is closed (or refreshed), tell the server. It deletes your documents after a short
// delay, and a refreshed page cancels that by loading the list again. sendBeacon is made for this:
// it still gets sent while the page is closing. It cannot add headers, so the ID goes in the body.
window.addEventListener("pagehide", () => {
  try {
    const body = new Blob([JSON.stringify({ session_id: SESSION_ID })], { type: "application/json" });
    navigator.sendBeacon(`${API}/api/session/leave`, body);
  } catch { /* nothing more we can do while closing */ }
});
// Coming back with the browser's Back button restores the old page without reloading it:
// reload the list so it matches the server (this also cancels the pending deletion).
window.addEventListener("pageshow", (event) => { if (event.persisted) loadDocuments(); });
