// Shell of the app: addresses, the top bar, talking to the server, and the
// Library screen. Study and Review live in their own files.
import { study } from "./study.js";
import { review } from "./review.js";

export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "class" || k.includes("-") || !(k in node)) node.setAttribute(k, v === true ? "" : v);
    else node[k] = v;
  }
  node.append(...children.flat(3).filter(c => c !== null && c !== undefined && c !== false));
  return node;
}

export async function api(path, body, method = body === undefined ? "GET" : "POST") {
  const raw = body instanceof Blob;
  let response;
  try {
    response = await fetch(`/api/${path}`, {
      method,
      headers: method === "GET" ? {} : { "X-Kifu": "1" },
      body: method === "GET" ? undefined : raw ? body : JSON.stringify(body ?? {}),
    });
  } catch {
    throw new Error("The app is not running any more. Start it again, then reload this page.");
  }
  const data = await response.json().catch(() => ({ error: "The app gave no usable answer" }));
  if (!response.ok) throw new Error(data.error);
  return data;
}

let toastTimer;
const box = document.getElementById("toast");
export function toast(message, bad = false) {
  // An open dialog covers the page, so the message has to be inside it.
  (document.querySelector("dialog[open]") || document.body).append(box);
  box.textContent = message;
  box.className = bad ? "show bad" : "show";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (box.className = ""), bad ? 7000 : 3000);
}
export const fail = e => { console.error(e); toast(e.message, true); };

export const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(`kifu.${key}`)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(`kifu.${key}`, JSON.stringify(value)); } catch { /* private window */ } },
};

// ---------------------------------------------------------------- dialogs

export function openDialog(title, ...content) {
  const box = document.getElementById("dialog");
  box.replaceChildren(h("h2", {}, title), ...content);
  if (!box.open) box.showModal();
  return box;
}
export const closeDialog = () => document.getElementById("dialog").close();

function confirmBox(title, text, action, go) {
  openDialog(title, h("p", {}, text), h("div", { class: "row end" },
    h("button", { onclick: closeDialog }, "Keep it"),
    h("button", { class: "danger", onclick: () => { closeDialog(); go(); } }, action)));
}

// ---------------------------------------------------------------- KataGo

export const engine = {
  status: { state: "off", styles: [], message: "" },
  listeners: new Set(),
  timer: null,
  apply(status) {
    const changed = JSON.stringify(status) !== JSON.stringify(this.status);
    this.status = status;
    if (changed) { drawBar(); this.listeners.forEach(f => f(status)); }
    clearTimeout(this.timer);
    if (status.state === "starting") this.timer = setTimeout(() => this.refresh(), 1500);
  },
  async refresh() { try { this.apply(await api("engine")); } catch (e) { fail(e); } },
  async switch(on) {
    store.set("engine", on);
    try { this.apply(await api(`engine/${on ? "start" : "stop"}`, {})); } catch (e) { fail(e); }
  },
  autostart() { if (store.get("engine", true) && ["off"].includes(this.status.state)) this.switch(true); else this.refresh(); },
};

const ENGINE_WORDS = { off: "KataGo off", starting: "KataGo starting…", ready: "KataGo ready", missing: "KataGo not found", failed: "KataGo stopped" };

function engineDialog() {
  const s = engine.status;
  const field = (label, name, value, hint) => h("label", { class: "field" }, label, h("input", { name, value, spellcheck: false }), h("small", {}, hint));
  const form = h("form", {
    onsubmit: async e => {
      e.preventDefault();
      const f = new FormData(form), body = { speed: f.get("speed") };
      for (const k of ["program", "model", "human"]) if (f.get(k).trim() !== s[k]) body[k === "program" ? "katago" : k] = f.get(k);
      try { engine.apply(await api("engine/settings", body)); closeDialog(); toast("Engine settings saved"); } catch (err) { fail(err); }
    },
  },
    h("p", {}, h("strong", {}, ENGINE_WORDS[s.state]), s.message ? ` — ${s.message}` : ""),
    h("label", { class: "field" }, "Thinking per position",
      h("select", { name: "speed" }, [["quick", "Quick"], ["normal", "Normal"], ["deep", "Deep (slow without a strong graphics card)"]]
        .map(([v, t]) => h("option", { value: v, selected: v === s.speed }, t)))),
    h("details", { open: s.state === "missing" || s.state === "failed" }, h("summary", {}, "KataGo files"),
      field("KataGo program", "program", s.program, "Clear a field to let the app find the file again, in KaTrain's folder."),
      field("Network", "model", s.model, "The network that judges positions."),
      field("Human-style network", "human", s.human, "Needed for the 9-dan, 1-dan, 5-kyu and Classic pro styles.")),
    h("div", { class: "row end" },
      h("button", { type: "button", onclick: () => { engine.switch(!["ready", "starting"].includes(engine.status.state)); closeDialog(); } },
        ["ready", "starting"].includes(s.state) ? "Turn KataGo off" : "Start KataGo"),
      h("button", { type: "button", onclick: closeDialog }, "Cancel"), h("button", { class: "primary" }, "Save")));
  openDialog("KataGo", form);
}

// ---------------------------------------------------------------- top bar

let place = { screen: "library" };
export function setPlace(next) { place = next; drawBar(); }

function drawBar() {
  const { screen, book, problem, diagram } = place;
  const tab = (name, href, on) => h("a", { href, "aria-current": on ? "page" : null }, name);
  document.getElementById("bar").replaceChildren(...[
    h("a", { href: "#/", class: "brand" }, h("img", { src: "icon.svg", alt: "" }), "KIFU"),
    book && h("span", { class: "bookName" }, book.title),
    book && h("nav", { "aria-label": "Screens" },
      tab("Library", "#/", false),
      tab("Study", `#/study/${book.id}${problem ? `/${problem}` : ""}`, screen === "study"),
      tab("Review", `#/review/${book.id}${diagram ? `/${diagram}` : ""}`, screen === "review")),
    h("span", { class: "spacer" }),
    h("button", { class: `engine ${engine.status.state}`, onclick: engineDialog, title: engine.status.message || "KataGo settings" }, ENGINE_WORDS[engine.status.state]),
  ].filter(Boolean));
}

// ---------------------------------------------------------------- Library

function library(view) {
  let timer, stopped = false;
  const list = h("div", { class: "books" });
  const picker = h("input", { type: "file", accept: "application/pdf,.pdf", hidden: true, onchange: () => { add(picker.files[0]); picker.value = ""; } });
  const offers = h("div", { class: "offers" });
  const drop = h("div", { class: "drop" },
    h("div", {}, h("strong", {}, "Add a book"), h("p", {}, "Drop the PDF of a go book here: scanned or digital, problems or lessons. Text is read in English.")),
    h("div", { class: "row" }, offers, h("button", { onclick: () => picker.click() }, "Choose a PDF…")), picker);

  async function add(file) {
    if (!file) return;
    if (!/\.pdf$/i.test(file.name)) return toast("Only PDF files can be added", true);
    toast(`Adding ${file.name}…`);
    try { await begin(await api(`books?name=${encodeURIComponent(file.name)}`, file)); } catch (e) { fail(e); }
  }
  async function begin(book) {
    if (book.finished) toast("That book is already in your library");
    else await api(`books/${book.id}/convert`, {});
    await refresh();
  }
  const act = f => async () => { try { await f(); await refresh(); } catch (e) { fail(e); } };

  function card(b) {
    const remove = h("button", {
      class: "quiet", onclick: () => confirmBox(`Remove “${b.title}”?`, "Its progress and your corrections are deleted too. The PDF you added it from is not touched.",
        "Remove book", act(() => api(`books/${b.id}`, {}, "DELETE"))),
    }, "Remove");
    if (!b.finished) {
      return h("article", { class: "book" }, h("div", { class: "bookMain" }, h("h2", {}, b.title),
        h("progress", { max: b.pages, value: b.pagesDone, "aria-label": "Pages read" }),
        h("p", {}, b.converting ? `Reading page ${Math.min(b.pages, b.pagesDone + 1)} of ${b.pages}. This takes a few minutes, once per book.` : `Stopped after ${b.pagesDone} of ${b.pages} pages.`),
        b.error && h("p", { class: "error" }, b.error)),
        h("div", { class: "row" }, b.converting
          ? h("button", { onclick: act(() => api(`books/${b.id}/cancel`, {})) }, "Stop")
          : [h("button", { class: "primary", onclick: act(() => api(`books/${b.id}/convert`, {})) }, b.pagesDone ? "Resume" : "Read the book"), remove]));
    }
    if (!b.problems && !b.examples) {
      return h("article", { class: "book" }, h("div", { class: "bookMain" }, h("h2", {}, b.title),
        h("p", { class: "error" }, "No go diagrams were found in this PDF.")), h("div", { class: "row" }, remove));
    }
    return h("article", { class: "book" },
      h("div", { class: "bookMain" }, h("h2", {}, h("a", { href: `#/study/${b.id}` }, b.title)),
        h("progress", { max: b.problems || b.examples, value: b.problems ? b.solved : b.seen, "aria-label": "Progress" }),
        h("p", {}, b.problems ? `${b.solved} of ${b.problems} solved` : `${b.seen} of ${b.examples} diagrams read`, b.problems && b.examples ? ` · ${b.examples} other diagrams` : "", b.revisit ? ` · ${b.revisit} to revisit` : "",
          b.unsure ? [" · ", h("a", { href: `#/review/${b.id}` }, `${b.unsure} diagram${b.unsure > 1 ? "s" : ""} worth checking`)] : "")),
      h("div", { class: "row" },
        h("a", { class: "button primary", href: `#/study/${b.id}` }, b.last ? `Continue with ${b.last.name}` : "Start studying"),
        h("a", { class: "button", href: `/api/books/${b.id}/sgf.zip`, download: "" }, "Export SGF files"), remove));
  }

  async function refresh() {
    clearTimeout(timer);
    const data = await api("library");
    if (stopped) return;
    list.replaceChildren(...data.books.map(card));
    offers.replaceChildren(...(data.books.length ? [] : data.nearby).map(name =>
      h("button", { class: "primary", onclick: async () => { try { await begin(await api("nearby", { name })); } catch (e) { fail(e); } } }, `Add “${name.replace(/\.pdf$/i, "").replace(/_/g, " ")}”`)));
    drop.classList.toggle("small", data.books.length > 0);
    if (data.books.some(b => b.converting)) timer = setTimeout(() => refresh().catch(fail), 1200);
  }

  const over = e => { if (e.dataTransfer?.types.includes("Files")) { e.preventDefault(); drop.classList.add("over"); } };
  const leave = () => drop.classList.remove("over");
  const dropped = e => { e.preventDefault(); leave(); add(e.dataTransfer.files[0]); };
  document.addEventListener("dragover", over);
  document.addEventListener("dragleave", leave);
  document.addEventListener("drop", dropped);
  view.className = "library";
  view.append(h("h1", {}, "Library"), list, drop);
  setPlace({ screen: "library" });
  engine.refresh();
  refresh().catch(fail);
  return () => {
    stopped = true;
    clearTimeout(timer);
    document.removeEventListener("dragover", over);
    document.removeEventListener("dragleave", leave);
    document.removeEventListener("drop", dropped);
  };
}

// ---------------------------------------------------------------- addresses
// #/  ·  #/study/<book>/<problem>/<answer>  ·  #/review/<book>/<diagram>

let current = { key: null, leave: null, go: null };

async function route() {
  const [screen = "", book = "", ...rest] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  const key = `${screen}/${book}`;
  if (key === current.key && current.go) return current.go(...rest);
  current.leave?.();
  const mine = (current = { key, leave: null, go: null });
  const view = document.getElementById("view");
  view.replaceChildren();
  view.className = "loading";
  closeDialog();
  window.scrollTo(0, 0);
  try {
    if (screen === "study" || screen === "review") {
      const data = await (screen === "study" ? Promise.all([api(`books/${book}`)]) : Promise.all([api(`books/${book}`), api(`books/${book}/review`)]));
      if (mine !== current) return;
      Object.assign(mine, (screen === "study" ? study : review)(view, ...data));
      mine.go(...rest);
    } else {
      mine.leave = library(view);
    }
  } catch (e) {
    if (mine !== current) return;
    mine.key = null;
    setPlace({ screen: "library" });
    view.className = "library";
    view.replaceChildren(h("h1", {}, "That did not open"), h("p", {}, e.message), h("p", {}, h("a", { class: "button primary", href: "#/" }, "Go to the Library")));
  }
}

window.addEventListener("hashchange", route);
drawBar();
engine.refresh();
route();
