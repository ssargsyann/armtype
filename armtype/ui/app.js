"use strict";

// Keep editor state in the tab while authentication and navigation change.
const element = (id) => document.getElementById(id);
const source = element("source");
const output = element("result");
const skeleton = element("result-skeleton");
const resultStatus = element("result-status");
const card = element("word-card");
const field = element("replacement");
const auth = element("sign-in");
const guide = element("guide");
const notice = element("notice");
const state = { user: null, text: "", words: [], convertedSource: "", active: null, pending: null,
  authMode: "login", authBusy: false, busy: false, dictating: false, choices: [], undo: null, review: -1, selected: null };

// Send JSON to the same host and surface a short understandable failure to the user.
async function api(path, data, method) {
  const message = "Կապի խնդիր։ Փորձիր նորից։";
  const response = await fetch("/api/" + path, {
    method: method || (data === undefined ? "GET" : "POST"),
    headers: data === undefined ? {} : { "Content-Type": "application/json" },
    body: data === undefined ? undefined : JSON.stringify(data)
  }).catch(() => { throw new Error(message); });
  const result = await response.json().catch(() => null);
  if (!response.ok || !result || typeof result !== "object" || Array.isArray(result)) {
    const detail = !response.ok && typeof result?.detail === "string" ? result.detail : message;
    throw Object.assign(new Error(detail), { status: response.status });
  }
  return result;
}

// Store guide visibility alone in the browser so guest text stays in the tab.
function guideSeen() {
  try { return localStorage.getItem("armtype-guide-seen") === "yes"; } catch { return false; }
}
guide.addEventListener("close", () => {
  try { localStorage.setItem("armtype-guide-seen", "yes"); } catch { /* Browser storage is optional. */ }
});
element("help").addEventListener("click", () => guide.showModal());
for (const button of document.querySelectorAll(".dialog-close")) {
  button.addEventListener("click", () => button.closest("dialog").close());
}

// Switch views without discarding the current source text or result.
function navigate(path, push = true) {
  if (push && location.pathname !== path) history.pushState(null, "", path);
  element("landing").hidden = path !== "/";
  element("editor").hidden = path !== "/editor";
  element("corrections").hidden = path !== "/my-corrections";
  element("nav").hidden = path === "/";
  for (const link of document.querySelectorAll("nav a")) {
    if (link.dataset.route === path) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  closeCard();
  if (path === "/editor" && !guideSeen() && !guide.open) guide.showModal();
  if (path === "/my-corrections") loadChoices();
}
for (const link of document.querySelectorAll("[data-route]")) {
  link.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(link.dataset.route);
  });
}
window.addEventListener("popstate", () => navigate(location.pathname, false));

// Present one action notification and keep undo available until the next unrelated edit.
function say(message, undo = false) {
  notice.textContent = message;
  if (undo) {
    const button = document.createElement("button");
    button.className = "outline";
    button.textContent = "Չեղարկել";
    button.addEventListener("click", undoLast);
    notice.append(button);
  }
}

// Estimate a few lines using the editor width and keep the previous result in place.
function showResultLoading(message, input) {
  const columns = Math.max(12, Math.floor((output.clientWidth - 32) / 10));
  const bars = [];
  for (const line of input.trim().split(/\r?\n/u)) {
    for (let remaining = line.length; remaining > 0 && bars.length < 5; remaining -= columns) {
      const bar = document.createElement("span");
      bar.style.width = Math.min(100, Math.max(12, remaining / columns * 100)) + "%";
      bars.push(bar);
    }
    if (bars.length === 5) break;
  }
  skeleton.replaceChildren(...bars);
  output.setAttribute("aria-busy", "true");
  output.inert = true;
  element("copy").disabled = true;
  element("review").disabled = true;
  skeleton.hidden = false;
  resultStatus.textContent = message;
}

// Restore the existing result and its controls when the request settles.
function hideResultLoading() {
  skeleton.hidden = true;
  resultStatus.textContent = "";
  output.removeAttribute("aria-busy");
  output.inert = false;
  element("copy").disabled = !state.text;
  element("review").disabled = !state.words.some((word) => word.suggestion);
  recordSelection();
}

// Rebuild indexed word spans with text nodes so model output can never become HTML.
function render() {
  const fragment = document.createDocumentFragment();
  let cursor = 0;
  for (const [index, word] of state.words.entries()) {
    if (word.start < cursor || word.end > state.text.length) continue;
    const span = document.createElement("span");
    span.className = "word";
    span.dataset.word = String(index);
    span.textContent = state.text.slice(word.start, word.end);
    if (word.suggestion) span.classList.add("flagged");
    if (word.remembered) span.classList.add("remembered");
    if (word.automatic) span.classList.add("autocorrected");
    fragment.append(state.text.slice(cursor, word.start), span);
    cursor = word.end;
  }
  fragment.append(state.text.slice(cursor));
  output.replaceChildren(fragment);
  element("copy").disabled = !state.text;
  element("review").disabled = !state.words.some((word) => word.suggestion);
  state.selected = null;
  element("selected").disabled = true;
}

// Give every current word a manual-edit target, even when alignment is unavailable.
function plainWords(text, indexed = []) {
  const positions = new Map(indexed.map((word) => [word.start, word]));
  return Array.from(text.matchAll(/[\p{L}\p{N}_]+(?:[-'’][\p{L}\p{N}_]+)*/gu), (match) => {
    const start = match.index;
    const end = start + match[0].length;
    const word = positions.get(start);
    return word?.end === end ? word : { start, end, current: match[0] };
  });
}

// Discard stale word links only for the manually edited part of the result.
output.addEventListener("input", () => {
  const next = output.innerText;
  let from = 0;
  while (from < state.text.length && from < next.length && state.text[from] === next[from]) from++;
  let tail = 0;
  while (tail < state.text.length - from && tail < next.length - from &&
      state.text.at(-1 - tail) === next.at(-1 - tail)) tail++;
  const delta = next.length - state.text.length;
  const kept = state.words.flatMap((word) => word.end <= from ? [word] :
    word.start >= state.text.length - tail ? [{ ...word, start: word.start + delta, end: word.end + delta }] : []);
  state.text = next;
  state.words = plainWords(next, kept);
  state.undo = null;
  closeCard();
  element("copy").disabled = !next;
  element("review").disabled = !state.words.some((word) => word.suggestion);
  say("");
});
output.addEventListener("blur", () => {
  if (state.text && output.innerText !== output.textContent && !card.matches(":focus-within")) render();
});

// Move returned word positions into the full editor while keeping unaligned source ranges empty.
function offsetWords(words, outputOffset, sourceOffset) {
  return words.map((word) => ({
    ...word, start: word.start + outputOffset, end: word.end + outputOffset,
    sourceStart: word.sourceStart === null ? null : word.sourceStart + sourceOffset,
    sourceEnd: word.sourceEnd === null ? null : word.sourceEnd + sourceOffset
  }));
}

// Ignore stale responses after the source or result changes during a conversion.
async function convertSelection(part) {
  if (state.busy || state.dictating) return;
  const requested = source.value;
  const current = state.text;
  // Convert only added lines when the already edited source is an exact prefix.
  const appendedAt = !part && current && state.convertedSource &&
    requested.startsWith(state.convertedSource + "\n") ? state.convertedSource.length + 1 : 0;
  const input = part ? state.convertedSource.slice(part.sourceStart, part.sourceEnd) : requested.slice(appendedAt);
  if (!input.trim()) return source.focus();
  state.busy = true;
  closeCard();
  element("convert").disabled = true;
  element("selected").disabled = true;
  dictateButton.disabled = true;
  say("");
  showResultLoading("Փոխարկվում է…", input);
  try {
    const result = await api("convert", { text: input, remember: element("remember-enabled").checked });
    if (state.text !== current || source.value !== requested) return say("Տեքստը փոխվել է։ Նորից սեղմիր փոխարկման կոճակը։");
    if (result.truncated) return say("Մոդելի ելքը կիսատ է։ Փորձիր ավելի կարճ հատվածով։");
    state.undo = null;
    if (part) {
      const inserted = offsetWords(result.words, part.start, part.sourceStart);
      replaceRange(part.start, part.end, result.text, inserted);
    } else if (appendedAt) {
      const words = offsetWords(result.words, current.length + 1, appendedAt);
      state.text = current + "\n" + result.text;
      state.words = plainWords(state.text, [...state.words, ...words]);
      state.convertedSource = requested;
      state.review = -1;
      render();
    } else {
      state.text = result.text;
      state.words = plainWords(result.text, result.words);
      state.convertedSource = input;
      state.review = -1;
      render();
    }
    say([
      result.applied.length ? "Կիրառվեցին քո հիշած ուղղումները։" : "",
      result.auto_count ? "Ավտոմատ ուղղվեց " + result.auto_count + " բառ։ Սեղմիր նշված բառին, եթե ուզում ես չեղարկել։" : "",
      result.finish_reason === "preservation_failed" ? "Սկզբնական տեքստը պահպանվեց։ Փորձիր ավելի կարճ հատվածով։" : ""
    ].filter(Boolean).join(" "));
  } catch (error) {
    say(error.message);
  } finally {
    state.busy = false;
    element("convert").disabled = false;
    dictateButton.disabled = false;
    hideResultLoading();
  }
}
element("convert").addEventListener("click", () => convertSelection());
source.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    convertSelection();
  }
});
element("sample").addEventListener("click", () => {
  source.value = "lav or e\ngitem or galis es\nyes or no";
  source.focus();
});
element("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(state.text); say("Պատճենվեց։"); }
  catch { say("Ընտրիր տեքստը և պատճենիր ստեղնաշարով։"); }
});

// Switch to recognition only after the browser finishes sending the audio bytes.
function uploadRecording(audio) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const error = () => reject(new Error("Թելադրանքը չստացվեց։ Փորձիր նորից։"));
    request.upload.addEventListener("load", () => { resultStatus.textContent = "Խոսքը ճանաչվում է…"; });
    request.addEventListener("load", () => {
      if (request.status >= 200 && request.status < 300 && request.response) resolve(request.response);
      else if (typeof request.response?.detail === "string") reject(new Error(request.response.detail));
      else error();
    });
    for (const event of ["error", "abort", "timeout"]) request.addEventListener(event, error);
    request.open("POST", "/api/dictate");
    request.responseType = "json";
    request.timeout = 120000;
    request.send(audio);
  });
}

// Re-enable conversion after microphone permission fails or the clip settles.
function finishDictation() {
  state.dictating = false;
  dictateButton.disabled = false;
  element("convert").disabled = false;
  hideResultLoading();
}

// Use the browser recorder for short clips and release microphone access as soon as recording stops.
const dictateButton = element("dictate");
let recording = null;
dictateButton.addEventListener("click", async () => {
  if (recording?.state === "recording") {
    recording.stop();
    return;
  }
  if (state.busy || state.dictating) return;
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    say("Այս բրաուզերում ձայնագրումը հասանելի չէ։");
    return;
  }

  // Reserve the button while permission is pending and always release the microphone on failure.
  state.dictating = true;
  dictateButton.disabled = true;
  element("convert").disabled = true;
  element("selected").disabled = true;
  closeCard();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (location.pathname !== "/editor") {
      stream.getTracks().forEach((track) => track.stop());
      finishDictation();
      return;
    }
    const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"]
      .find((format) => MediaRecorder.isTypeSupported(format));
    const recorder = new MediaRecorder(stream, type ? { mimeType: type, audioBitsPerSecond: 64000 } : undefined);
    const chunks = [];
    let timer;
    let started;
    let failed = false;

    // Collect the final blob using MediaRecorder events and stop automatically at the length limit.
    recorder.addEventListener("dataavailable", (event) => { if (event.data.size) chunks.push(event.data); });
    recorder.addEventListener("error", () => { failed = true; });
    recorder.addEventListener("stop", async () => {
      clearTimeout(timer);
      stream.getTracks().forEach((track) => track.stop());
      recording = null;
      dictateButton.disabled = true;
      dictateButton.textContent = "🎙 Թելադրել";
      try {
        if (failed || !chunks.length) throw new Error("Ձայնագրությունը չստացվեց։ Փորձիր նորից։");
        if (location.pathname !== "/editor") return;

        // Send only the clip and append the recognized text without replacing existing edits.
        say("");
        const audio = new Blob(chunks, { type: recorder.mimeType || chunks[0].type });
        const characters = Math.max(12, Math.round((performance.now() - started) * .012));
        showResultLoading("Ձայնն ուղարկվում է…", "ա".repeat(characters));
        const result = await uploadRecording(audio);
        if (location.pathname !== "/editor") return;
        if (!result.text) return say("Խոսք չճանաչվեց։ Փորձիր նորից։");
        replaceRange(state.text.length, state.text.length, (state.text ? "\n" : "") + result.text);
        state.undo = null;
        say("Թելադրանքը պատրաստ է։");
      } catch (error) {
        say(error.message);
      } finally {
        finishDictation();
      }
    }, { once: true });
    started = performance.now();
    recorder.start();
    recording = recorder;
    timer = setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, 30000);
    dictateButton.textContent = "■ Ավարտել ձայնագրումը";
    dictateButton.disabled = false;
    say("Ձայնագրվում է…");
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    finishDictation();
    say(error.name === "NotAllowedError" ? "Թույլ տուր բրաուզերին օգտագործել խոսափողը։" : "Չհաջողվեց սկսել ձայնագրումը։");
  }
});

// Preserve model metadata outside the edited range, including other occurrences.
function replaceRange(start, end, replacement, inserted = []) {
  const delta = replacement.length - (end - start);
  const before = state.words.filter((word) => word.end <= start);
  const after = state.words.filter((word) => word.start >= end)
    .map((word) => ({ ...word, start: word.start + delta, end: word.end + delta }));
  state.text = state.text.slice(0, start) + replacement + state.text.slice(end);
  state.words = plainWords(state.text, [...before, ...inserted, ...after]);
  render();
}

// Read offsets in the editor, independent of the spans used for word markers.
function resultSelection() {
  const selection = window.getSelection();
  if (!selection?.rangeCount || !output.contains(selection.anchorNode) || !output.contains(selection.focusNode)) return null;
  const chosen = selection.getRangeAt(0);
  const prefix = chosen.cloneRange();
  prefix.selectNodeContents(output);
  prefix.setEnd(chosen.startContainer, chosen.startOffset);
  const start = prefix.toString().length;
  return { start, end: start + chosen.toString().length };
}

// Enable partial conversion only for complete words with trustworthy source spans.
function recordSelection() {
  state.selected = null;
  element("selected").disabled = true;
  const selection = resultSelection();
  if (!selection || selection.start === selection.end || output.textContent !== state.text) return;
  const {start, end} = selection;
  const words = state.words.filter((word) => word.start >= start && word.end <= end);
  if (!words.length || words.some((word) => word.sourceStart == null)) return;
  const first = words[0];
  const last = words.at(-1);
  if (state.text.slice(start, first.start).trim() || state.text.slice(last.end, end).trim()) return;
  state.selected = { start: first.start, end: last.end, sourceStart: first.sourceStart, sourceEnd: last.sourceEnd };
  element("selected").disabled = state.busy || state.dictating;
}
document.addEventListener("selectionchange", recordSelection);
element("selected").addEventListener("pointerdown", (event) => event.preventDefault());
element("selected").addEventListener("click", () => { if (state.selected) convertSelection(state.selected); });

// Place the popover beside the word and keep it reachable by keyboard.
function openCard(word, anchor, focus = false) {
  if (!word || state.busy || state.dictating || auth.open) return;
  state.active = word;
  card.hidden = false;
  element("card-notice").textContent = "";
  element("card-title").textContent = word.remembered ? "Քո հիշած ուղղումը" :
    word.automatic ? "Ավտոմատ ուղղում" : "Ուղղել բառը";
  element("original").textContent = word.original ? "Սկզբնական գրությունը՝ " + word.original : "";
  field.value = word.suggestion || word.current;
  element("save").disabled = word.position == null;
  element("term").hidden = !word.original || !/[A-Za-z]/.test(word.original) ||
    ["or", "es", "em"].includes(word.original.toLowerCase());
  element("revert-automatic").hidden = !word.automatic;
  element("good").disabled = !word.suggestion;
  updatePreview();
  const bounds = anchor.getBoundingClientRect();
  card.style.left = Math.max(12, Math.min(bounds.left, innerWidth - card.offsetWidth - 12)) + "px";
  card.style.top = Math.max(12, bounds.top - card.offsetHeight - 8 > 70 ?
    bounds.top - card.offsetHeight - 8 : Math.min(bounds.bottom + 9, innerHeight - card.offsetHeight - 12)) + "px";
  if (focus) field.focus({ preventScroll: true });
}
function closeCard() {
  card.hidden = true;
  state.active = null;
}

// Show the edited candidate inside its surrounding sentence using safe text nodes.
function updatePreview() {
  if (!state.active) return;
  const word = state.active;
  const before = state.text.slice(0, word.start).split(/[։.!?\n]/).at(-1);
  const after = state.text.slice(word.end).match(/^[^։.!?\n]*[։.!?]?/)?.[0] || "";
  const mark = document.createElement("mark");
  mark.textContent = field.value;
  element("sentence-preview").replaceChildren(before, mark, after);
}
field.addEventListener("input", updatePreview);
element("close-card").addEventListener("click", closeCard);
// Restore only the selected automatic change and leave it available as a suggestion.
element("revert-automatic").addEventListener("click", () => {
  const word = state.active;
  if (!word?.automatic) return;
  const original = word.automatic;
  const restored = { ...word, current: original, end: word.start + original.length,
    automatic: null, suggestion: word.current };
  replaceRange(word.start, word.end, original, [restored]);
  state.undo = null;
  closeCard();
  say("Չեղարկվեց։");
});
output.addEventListener("click", (event) => {
  const span = event.target.closest("[data-word]");
  const selection = window.getSelection();
  if (!selection?.isCollapsed) return;
  if (span && span.textContent === state.words[Number(span.dataset.word)]?.current) {
    openCard(state.words[Number(span.dataset.word)], span);
  } else {
    const position = resultSelection();
    if (position) openCard(state.words.find((word) => word.start <= position.start && position.start <= word.end), output);
  }
});
output.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || !event.altKey) return;
  const position = resultSelection();
  if (!position) return;
  event.preventDefault();
  const index = state.words.findIndex((word) => word.start <= position.start && position.start <= word.end);
  openCard(state.words[index], output.querySelector('[data-word="' + index + '"]') || output, true);
});
output.addEventListener("pointerover", (event) => {
  const span = event.target.closest(".flagged");
  if (event.pointerType === "mouse" && span && card.hidden && output.textContent === state.text &&
      window.getSelection()?.isCollapsed !== false) openCard(state.words[Number(span.dataset.word)], span);
});
document.addEventListener("pointerdown", (event) => {
  if (!card.hidden && !card.contains(event.target) && !output.contains(event.target)) closeCard();
});
window.addEventListener("resize", closeCard);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !card.hidden && !auth.open) { closeCard(); output.focus(); }
});
element("review").addEventListener("click", () => {
  const flagged = state.words.map((word, index) => word.suggestion ? index : -1).filter((index) => index >= 0);
  if (!flagged.length) return;
  state.review = (state.review + 1) % flagged.length;
  const index = flagged[state.review];
  render();
  const anchor = output.querySelector('[data-word="' + index + '"]');
  anchor.scrollIntoView({ block: "nearest" });
  openCard(state.words[index], anchor, true);
});

// Apply exactly the typed value, or capture it while the guest authenticates.
async function handleChoice(kind, save) {
  if (!state.active) return;
  const word = state.active;
  const replacement = kind === "accept" ? word.current : field.value.trim();
  if (!replacement || !/[\p{L}\p{N}_]/u.test(replacement)) {
    element("card-notice").textContent = "Գրիր բառ կամ տերմին։";
    return;
  }
  const choice = { word, kind, replacement, snapshot: state.text };
  if (save && !state.user && kind !== "accept") return openAuth(choice);
  await finishChoice(choice, save && Boolean(state.user));
}
element("apply").addEventListener("click", () => handleChoice("change", false));
element("save").addEventListener("click", () => handleChoice("change", true));
element("good").addEventListener("click", () => handleChoice("accept", true));
element("term").addEventListener("click", () => handleChoice("term", true));
field.addEventListener("keydown", (event) => {
  if (event.key === "Enter") { event.preventDefault(); handleChoice("change", false); }
});

// Keep a failed save out of the document so retries cannot apply to the wrong word.
async function finishChoice(choice, save) {
  if (choice.snapshot !== state.text) return say("Տեքստը փոխվել է։ Նորից ընտրիր բառը։");
  const { word, kind, replacement } = choice;
  let entry = null;
  const snapshot = { text: state.text, words: state.words };
  try {
    if (save) {
      if (state.busy) return;
      state.busy = true;
      const result = await api("choices", { context: word.context, position: word.position,
        original: word.original, previous: word.current, replacement, kind });
      entry = result.id;
    }
    if (state.text !== snapshot.text) return say("Ուղղումը հիշվեց։ Ընթացիկ տեքստը հասցրել է փոխվել։");
    const updated = { ...word, end: word.start + replacement.length, current: replacement,
      suggestion: null, remembered: entry };
    replaceRange(word.start, word.end, replacement, [updated]);
    state.undo = { ...snapshot, entry, after: state.text };
    closeCard();
    say(save ? "Հիշվեց «Իմ ուղղումները» բաժնում։" : kind === "accept" ? "Ընդգծումը հանվեց։" : "Բառը փոխվեց։", true);
  } catch (error) {
    if (error.status === 401 && kind !== "accept") {
      state.user = null;
      updateAccount();
      openAuth(choice);
    } else {
      say(error.message);
    }
  } finally {
    if (save) state.busy = false;
  }
}

// Undo the last text edit and its associated saved choice together.
async function undoLast() {
  const undo = state.undo;
  if (!undo || state.text !== undo.after || state.busy) return;
  state.busy = true;
  try {
    if (undo.entry) await api("choices/" + undo.entry, undefined, "DELETE");
    state.text = undo.text;
    state.words = undo.words;
    state.undo = null;
    render();
    say("Չեղարկվեց։");
  } catch (error) {
    say(error.message, true);
  } finally {
    state.busy = false;
  }
}

// Keep the pending action in memory and resume it after limited account prompts.
function openAuth(pending = null) {
  state.pending = pending;
  closeCard();
  setAuthMode("login");
  element("auth-intro").textContent = pending ? "Մուտք գործիր կամ գրանցվիր, որ պահես այս ուղղումը։" : "";
  element("apply-guest").hidden = !pending;
  element("auth-form").reset();
  if (!auth.open) auth.showModal();
}
function setAuthMode(mode) {
  state.authMode = mode;
  const register = mode === "register";
  element("auth-title").textContent = register ? "Գրանցվել" : "Մուտք գործել";
  element("submit-auth").textContent = element("auth-title").textContent;
  element("auth-mode").textContent = register ? "Մուտք գործել" : "Գրանցվել";
  element("password").autocomplete = register ? "new-password" : "current-password";
  element("auth-error").textContent = "";
}
element("auth-mode").addEventListener("click", () => setAuthMode(state.authMode === "login" ? "register" : "login"));
element("auth-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.authBusy) return;
  state.authBusy = true;
  element("submit-auth").disabled = true;
  try {
    const login = await api("session/" + state.authMode, { username: element("username").value, password: element("password").value });
    const pending = state.pending;
    state.pending = null;
    state.user = login.username;
    auth.close();
    element("auth-form").reset();
    updateAccount();
    if (pending) await finishChoice(pending, true);
    if (location.pathname === "/my-corrections") loadChoices();
  } catch (error) {
    element("auth-error").textContent = error.message;
  } finally {
    state.authBusy = false;
    element("submit-auth").disabled = false;
  }
});
element("apply-guest").addEventListener("click", () => {
  const pending = state.pending;
  state.pending = null;
  auth.close();
  if (pending) finishChoice(pending, false);
});
auth.addEventListener("close", () => { state.pending = null; element("password").value = ""; });

// Sign out without affecting the typed guest document.
function updateAccount() {
  element("account").textContent = state.user ? state.user + " · Դուրս գալ" : "Մուտք գործել";
  element("remember-toggle").hidden = !state.user;
}
element("account").addEventListener("click", async () => {
  if (!state.user) return openAuth();
  try {
    await api("session/logout", {});
    state.user = null;
    state.choices = [];
    updateAccount();
    if (location.pathname === "/my-corrections") loadChoices();
  } catch (error) { say(error.message); }
});

// Build the private memory list with safe text and entry-specific actions.
function drawChoices() {
  const content = element("choices-content");
  const search = element("search").value.trim().toLowerCase();
  element("search").hidden = !state.user;
  content.replaceChildren();
  if (!state.user) {
    const button = document.createElement("button");
    button.className = "primary";
    button.textContent = "Մուտք գործել";
    button.addEventListener("click", () => openAuth());
    content.append(button);
    return;
  }
  const matches = state.choices.filter((choice) => [choice.original, choice.replacement, choice.context]
    .some((value) => value.toLowerCase().includes(search)));
  if (!matches.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = search ? "Համապատասխան ուղղում չկա։" : "Հիշված ուղղումներ դեռ չկան։";
    content.append(empty);
  }
  for (const choice of matches) {
    const row = document.createElement("section");
    row.className = "choice-row";
    const title = document.createElement("strong");
    const info = document.createElement("p");
    const actions = document.createElement("div");
    actions.className = "choice-actions";
    title.textContent = choice.kind === "accept" ? "👍 " + choice.previous : choice.original + " → " + choice.replacement;
    info.textContent = (choice.context || "Միշտ պահել նույն ձևով") + " · Կիրառվել է " + choice.uses + " անգամ";
    for (const [label, handler] of [["Խմբագրել", () => editChoice(choice, info)],
      ["Մոռանալ", async () => {
        try { await api("choices/" + choice.id + "?forget=true", undefined, "DELETE"); await loadChoices(); }
        catch (error) { info.textContent = error.message; }
      }]]) {
      const button = document.createElement("button");
      button.className = "outline";
      button.textContent = label;
      button.addEventListener("click", handler);
      actions.append(button);
    }
    row.append(title, info, actions);
    content.append(row);
  }
}

// Allow a remembered spelling to be updated without editing any open document.
function editChoice(choice, container) {
  const input = document.createElement("input");
  const button = document.createElement("button");
  input.value = choice.replacement;
  input.maxLength = 160;
  input.setAttribute("aria-label", "Նոր տարբերակը");
  button.className = "primary";
  button.textContent = "Պահպանել";
  container.replaceChildren(input, button);
  input.focus();
  button.addEventListener("click", async () => {
    const replacement = input.value.trim();
    if (!replacement) return input.focus();
    button.disabled = true;
    try {
      await api("choices", { ...choice, replacement, kind: choice.kind === "term" ? "term" : "change" });
      await loadChoices();
    } catch (error) {
      button.disabled = false;
      container.append(document.createTextNode(error.message));
    }
  });
}
async function loadChoices() {
  if (state.user) {
    try { state.choices = (await api("choices")).choices; }
    catch (error) {
      if (error.status === 401) { state.user = null; updateAccount(); }
      else { element("choices-content").textContent = error.message; return; }
    }
  }
  drawChoices();
}
element("search").addEventListener("input", drawChoices);

// Render immediately and reconcile the existing session from the server.
navigate(location.pathname, false);
api("me").then(({ username }) => {
  state.user = username;
  updateAccount();
  if (location.pathname === "/my-corrections") loadChoices();
}).catch(() => {});
