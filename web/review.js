// The Review screen: the scanned diagram next to what was read from it, with
// tools to correct stones, numbers, letters and text.
import { api, fail, h, setPlace, store, toast } from "./app.js";
import { Board, setSize } from "./go.js";

const TOOLS = [["B", "Black stone"], ["W", "White stone"], ["erase", "Erase"], ["num", "Number"], ["letter", "Letter"], ["triangle", "Triangle"], ["square", "Square"], ["circle", "Circle"], ["cross", "Cross"]];

export function review(view, book, diagrams) {
  let current, draft, dirty = false, tool = "B", nextNumber = 1, nextLetter = "A", filter = store.get("reviewFilter", "unsure");
  const unsure = d => d.issues.length > 0 && !d.edited;

  const list = h("aside", { class: "index" });
  const picture = h("img", { alt: "The diagram on the book's page" });
  const board = new Board({ onPoint: edit, ghost: () => (tool === "B" || tool === "W" ? tool : null), label: "What the app read" });
  const head = h("div", { class: "title" }), tools = h("div", { class: "row tools" }), form = h("div", { class: "fields" }), notes = h("div");
  view.className = "review";
  view.append(list, h("section", { class: "desk" }, head, notes,
    h("div", { class: "pair" }, h("figure", {}, h("figcaption", {}, "In the book"), picture), h("figure", {}, h("figcaption", {}, "What the app read"), board.svg)), tools, form));

  const shown = () => diagrams.filter(d => filter === "all" || (filter === "edited" ? d.edited : unsure(d)) || d === current);

  function drawList() {
    const names = { unsure: `To check (${diagrams.filter(unsure).length})`, edited: "Checked", all: "All" };
    list.replaceChildren(
      h("div", { class: "filters", role: "group", "aria-label": "Show" }, Object.entries(names).map(([k, name]) =>
        h("button", { "aria-pressed": String(filter === k), onclick: () => { store.set("reviewFilter", (filter = k)); drawList(); } }, name))),
      h("div", { class: "rows" }, shown().map(d => h("a", { href: `#/review/${book.id}/${d.id}`, class: unsure(d) ? "unsure" : d.edited ? "checked" : "", "aria-current": d === current ? "true" : null },
        d.title, h("small", {}, `page ${d.page + 1}`)))));
    list.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
  }

  function drawBoard() {
    const stones = Object.entries(draft.stones);
    board.show({
      position: new Map(stones.map(([p, s]) => [p, s.color])),
      numbers: new Map(stones.filter(([, s]) => s.num || s.labelled).map(([p, s]) => [p, s.num || "?"])),
      marks: new Map([...stones.filter(([, s]) => s.marked).map(([p, s]) => [p, s.marked === true ? "triangle" : s.marked]), ...Object.entries(draft.shapes)]), labels: new Map(Object.entries(draft.letters)),
    });
  }

  function drawTools() {
    tools.replaceChildren(
      ...TOOLS.map(([id, name]) => h("button", { class: "toggle", "aria-pressed": String(tool === id), onclick: () => { tool = id; drawTools(); } }, name)),
      tool === "num" && h("label", {}, "next", h("input", { type: "number", min: 1, max: 399, value: nextNumber, oninput: e => (nextNumber = Math.max(1, Math.min(399, +e.target.value || 1))) })) || "",
      tool === "letter" && h("label", {}, "next", h("input", { maxLength: 1, value: nextLetter, oninput: e => (nextLetter = /[a-z]/i.test(e.target.value) ? e.target.value : nextLetter) })) || "",
      h("small", { class: "soft" }, tool === "num" ? "Click stones in order; click a numbered stone again to clear it." : tool === "erase" ? "Click anything to remove it." : "Click the board on the right."));
  }

  function change() { dirty = true; drawBoard(); drawHead(); }

  function edit(p) {
    const s = draft.stones[p];
    if (tool === "B" || tool === "W") {
      if (s?.color === tool) delete draft.stones[p];
      else { draft.stones[p] = { num: null, marked: false, ...s, color: tool, labelled: false }; delete draft.shapes[p]; }
    } else if (tool === "erase") {
      delete draft.stones[p]; delete draft.letters[p]; delete draft.shapes[p];
    } else if (tool === "letter") {
      if (draft.letters[p]) delete draft.letters[p];
      else { draft.letters[p] = nextLetter; nextLetter = String.fromCharCode(nextLetter.charCodeAt(0) + (/[yz]/i.test(nextLetter) ? 0 : 1)); }
    } else if (tool !== "num") {
      if (s) { s.marked = s.marked === tool ? false : tool; s.num = null; s.labelled = false; }
      else if (draft.shapes[p] === tool) delete draft.shapes[p];
      else draft.shapes[p] = tool;
    } else {
      if (!s) return toast("Click a stone");
      if (s.num) s.num = null;
      else { s.num = nextNumber++; s.marked = false; }
      s.labelled = false;
    }
    if (tool === "num" || tool === "letter") drawTools();
    change();
  }

  function drawHead() {
    const at = shown().indexOf(current);
    const answer = book.problems.find(p => p.key === current.problem && p.kind === "problem")?.answers.findIndex(a => a.id === current.id) ?? -1;
    head.replaceChildren(h("h1", {}, current.title), h("span", { class: "spacer" }),
      current.edited && h("button", { class: "quiet", onclick: () => save(null) }, "Undo my corrections") || "",
      current.problem && h("a", { class: "button", href: `#/study/${book.id}/${current.problem}${answer >= 0 ? `/${answer + 1}` : ""}` }, "See it in Study") || "",
      at < shown().length - 1 && h("button", { class: "skip", onclick: next }, "Skip") || "",
      h("button", { class: "primary", onclick: () => save(draft) }, dirty ? "Save and go on" : "Looks right"));
    notes.replaceChildren(current.issues.length ? h("ul", { class: "issues" }, current.issues.map(i => h("li", {}, i))) : "");
  }

  function drawForm() {
    const field = (label, name, rows) => h("label", { class: "field" }, label,
      h(rows > 1 ? "textarea" : "input", { rows: rows > 1 ? rows : null, value: draft[name], oninput: e => { draft[name] = e.target.value; dirty = true; drawHead(); } }));
    // Move the whole diagram when the app put it on the wrong part of the board.
    const [, , columns, rows] = draft.region, whole = columns === draft.size && rows === draft.size;
    const slide = (dx, dy) => {
      const [col, row] = draft.region, name = p => String.fromCharCode(p.charCodeAt(0) + dx, p.charCodeAt(1) + dy);
      if (col + dx < 0 || row + dy < 0 || col + dx + columns > draft.size || row + dy + rows > draft.size) return toast("That is the edge of the board");
      for (const k of ["stones", "letters", "shapes"]) draft[k] = Object.fromEntries(Object.entries(draft[k]).map(([p, v]) => [name(p), v]));
      draft.region = [col + dx, row + dy, columns, rows];
      change();
    };
    form.replaceChildren(whole ? "" : h("div", { class: "row" }, h("span", {}, "Move the diagram on the board"),
      ...[["←", -1, 0, "left"], ["→", 1, 0, "right"], ["↑", 0, -1, "up"], ["↓", 0, 1, "down"]].map(([t, dx, dy, way]) => h("button", { "aria-label": `Move ${way}`, onclick: () => slide(dx, dy) }, t))),
      field("Caption (“Problem 12. Black to play”, “Problem 12: Correct Answer” or “Dia. 3”)", "caption", 1), field(/to play/i.test(draft.caption) ? "Question" : "Explanation", "description", 5),
      ...(draft.notes ? [field("Note under the diagram (such as “8: connects at 1”)", "notes", 1)] : []));
  }

  async function next() {
    const items = shown(), to = items[items.indexOf(current) + 1] || items.find(d => d !== current && unsure(d));
    if (to) location.hash = `#/review/${book.id}/${to.id}`;
    else if (!diagrams.some(unsure)) toast("Everything has been checked");
  }

  async function save(content) {
    const { id } = current;
    try {
      const was = shown(), after = was[was.indexOf(current) + 1];
      await api(`books/${book.id}/diagram/${id}`, { edit: content && (({ stones, letters, shapes, caption, description, notes, size, region: [col, row, columns, rows] }) => ({ stones, letters, shapes, caption, description, notes, size, col, row, columns, rows }))(content) });
      // A corrected problem position changes how its answers are read too.
      [diagrams, book] = await Promise.all([api(`books/${book.id}/review`), api(`books/${book.id}`)]);
      dirty = false;
      if (content && after) { toast("Saved"); location.hash = `#/review/${book.id}/${after.id}`; }
      else { toast(content ? "Saved" : "Back to what was read from the page"); open(id); }
    } catch (e) { fail(e); }
  }

  function open(id) {
    const found = diagrams.find(d => d.id === id) || diagrams.find(unsure) || diagrams[0];
    if (!found) throw new Error("There are no diagrams to review");
    current = found;
    draft = structuredClone(found);
    dirty = false;
    setSize(found.size);
    nextNumber = 1 + Math.max(0, ...Object.values(draft.stones).map(s => s.num || 0));
    nextLetter = "A";
    if (id !== found.id) history.replaceState(null, "", `#/review/${book.id}/${found.id}`);
    picture.src = `/api/books/${book.id}/diagram/${found.id}.png`;
    document.title = `Review · KIFU`;
    setPlace({ screen: "review", book, problem: found.problem, diagram: found.id });
    drawHead(); drawBoard(); drawTools(); drawForm(); drawList();
  }

  const warn = e => { if (dirty) e.preventDefault(); };
  // Ask before a link leads away from corrections that are not saved.
  const guard = e => {
    if (!dirty || !e.target.closest?.('a[href^="#"], .skip')) return;
    if (confirm("Leave this diagram without saving your corrections?")) dirty = false;
    else { e.preventDefault(); e.stopPropagation(); }
  };
  document.addEventListener("click", guard, true);
  window.addEventListener("beforeunload", warn);
  return {
    go: open,
    leave() {
      document.removeEventListener("click", guard, true);
      window.removeEventListener("beforeunload", warn);
      document.title = "KIFU";
      if (dirty) toast("Your unsaved corrections to that diagram were dropped", true);
    },
  };
}
