// The Study screen: try the problem, read the book's answers on the board, and
// ask KataGo about any position along the way.
import { api, engine, fail, h, setPlace, store, toast } from "./app.js";
import { Board, colorName, coord, other, play, position, setSize, toPoint, toXY } from "./go.js";

const isCorrect = a => /^correct answer/i.test(a.title);
const isWrong = a => /^(failure|wrong)/i.test(a.title);
const STYLE_LENGTH = 8;

// An answer as moves from the problem position, if it can be reached by
// playing from it. (Continuations start from later positions; some answers
// first replay a stone the problem already shows.)
function playable(problem, answer) {
  const start = position(problem.black, problem.white), gone = new Set(answer.removed);
  // The book draws a stone differently here and there; that does not matter.
  const slip = isCorrect(answer) && answer.moves[0]?.[0] === 1 && answer.black.length + answer.white.length + gone.size <= 3;
  if (!slip && answer.black.length + answer.white.length) return null;
  let i = 0;
  while (i < answer.moves.length && gone.has(answer.moves[i][2]) && start.get(answer.moves[i][2]) === answer.moves[i][1]) gone.delete(answer.moves[i++][2]);
  const moves = answer.moves.slice(i);
  return (slip || !gone.size) && moves.length && moves[0][1] === problem.turn && moves.every(m => m[2]) ? moves : null;
}

function answerLine(problem, answer, index) {
  const start = position(problem.black, problem.white);
  answer.removed.forEach(p => start.delete(p));
  answer.black.forEach(p => start.set(p, "B"));
  answer.white.forEach(p => start.set(p, "W"));
  const side = c => [...start].filter(([, v]) => v === c).map(([p]) => p);
  return {
    kind: "answer", index, black: side("B"), white: side("W"), player: answer.moves[0]?.[1] ?? problem.turn,
    moves: answer.moves.map(([n, color, p]) => ({ color, p, n })), step: answer.moves.length ? 1 : 0,
    labels: new Map(Object.entries(answer.labels)), marks: new Map(Object.entries(answer.marks)),
  };
}

export function study(view, book) {
  const byKey = new Map(book.problems.map(p => [p.key, p])), byNumber = new Map(book.problems.filter(p => p.kind === "problem").map(p => [p.num, p]).reverse());
  const examples = book.problems.some(p => p.kind === "example"), exercises = book.problems.some(p => p.kind === "problem");
  const isExample = () => problem.kind === "example";
  let progress = book.progress;
  let problem, line, tried, revealed, feedback, styled, analysis, verdict, ticket = 0, replyTimer;
  let showHints = false, showArea = store.get("area", false), filter = store.get("filter", "all"), nearby = store.get("nearby", true), section;

  const board = new Board({ onPoint: clickPoint, ghost: () => (busy() ? null : toMove()) });
  const index = h("aside", { class: "index", "aria-label": "Problems" });
  const controls = h("div", { class: "controls" });
  const meter = h("div", { class: "meter" });
  const panel = h("section", { class: "panel" });
  view.className = "study";
  view.append(index, h("section", { class: "table" }, board.svg, controls, meter), panel);

  // ------------------------------------------------------------ position

  function boards() {
    const out = [position(line.black, line.white)];
    for (const m of line.moves) out.push(play(out.at(-1), m.color, m.p, { force: true }));
    return out;
  }
  const toMove = () => (line.step ? other(line.moves[line.step - 1].color) : line.player);
  const busy = () => line.waiting || line.growing;
  const forEngine = (step = line.step) => ({ size: problem.size, black: line.black, white: line.white, player: line.player, moves: line.moves.slice(0, step).map(m => [m.color, m.p]) });

  function freshLine() {
    return {
      kind: "try", black: problem.black, white: problem.white, player: problem.turn, moves: [], step: 0,
      labels: new Map(Object.entries(problem.labels).filter(([, t]) => !/^\d/.test(t))),
      startNumbers: new Map(Object.entries(problem.labels).filter(([, t]) => /^\d/.test(t))),
      marks: new Map(Object.entries(problem.marks)),
    };
  }

  function setLine(next) {
    clearTimeout(replyTimer);
    line = next;
    draw();
  }

  function clickPoint(p) {
    if (busy()) return;
    const all = boards(), color = toMove();
    const next = play(all[line.step], color, p, { before: line.step ? all[line.step - 1] : null });
    if (!next) return toast(all[line.step].has(p) ? "There is already a stone there" : "That move is not allowed here");
    // Following the line that is on the board just steps through it.
    if (line.step < line.moves.length && line.moves[line.step].p === p && line.kind !== "try") return goTo(line.step + 1);
    const moves = line.moves.slice(0, line.step);
    if (line.kind === "try") {
      setLine({ ...line, moves: [...moves, { color, p, n: moves.length + 1 }], step: moves.length + 1 });
      return checkTry();
    }
    const from = line.kind === "explore" ? line.from : line.step;
    setLine({ ...line, kind: "explore", index: null, labels: new Map(), from, back: line.kind === "explore" ? line.back : { ...line },
      moves: [...moves.map((m, i) => (i < from ? { ...m, n: line.kind === "explore" ? m.n : null } : m)), { color, p, n: moves.length - from + 1 }], step: moves.length + 1 });
  }

  // ------------------------------------------------------------ trying

  function checkTry() {
    const mine = line.moves.length;
    const matches = problem.answers.map((a, i) => ({ a, i, moves: playable(problem, a) }))
      .filter(x => x.moves && x.moves.length >= mine && line.moves.every((m, k) => x.moves[k][2] === m.p));
    const hit = matches.find(x => isCorrect(x.a)) || matches[0];
    tried = true;
    const where = coord(line.moves[mine - 1].p);
    if (!hit) {
      const known = problem.answers.some(a => playable(problem, a));
      feedback = { tone: "off", title: known ? `${where} is not in the book's answers` : "This one has to be read",
        text: known ? (mine === 1 ? "Take it back and try again, or play on against KataGo to see why." : "You left the book's line here. Take it back, or play on against KataGo.")
          : "The book's answer starts from a later position. Show the answers to follow it." };
      if (mine === 1) saveStatus("tried");
      return draw();
    }
    const good = isCorrect(hit.a);
    if (mine === 1) saveStatus(good ? "solved" : "tried");
    const reply = hit.moves[mine];
    feedback = good
      ? { tone: "good", title: mine === 1 ? `${where} is the book's answer` : "Still on the book's line", text: reply ? "Play on: the opponent answers as in the book." : "", answer: hit.i }
      : { tone: isWrong(hit.a) ? "bad" : "off", title: `${where} is the book's “${hit.a.title}”`, text: "Take it back and try again, or read why.", answer: hit.i };
    if (!good || !reply) { if (good) { feedback.title = "That is the whole answer"; revealed = true; } return draw(); }
    line.waiting = true;
    draw();
    replyTimer = setTimeout(() => {
      line.waiting = false;
      line.moves.push({ color: reply[1], p: reply[2], n: mine + 1 });
      line.step = line.moves.length;
      if (line.moves.length === hit.moves.length) { feedback = { tone: "good", title: "That is the whole answer", text: "", answer: hit.i }; revealed = true; }
      draw();
    }, 450);
  }

  async function saveStatus(status, revisit) {
    try { progress = await api(`books/${book.id}/progress`, { key: problem.key, status, revisit }); drawIndex(); drawPanel(); } catch (e) { fail(e); }
  }

  // ------------------------------------------------------------ moving about

  function goTo(step) {
    if (line.waiting) return;
    step = Math.max(0, Math.min(line.moves.length, step));
    if (step !== line.step) { line.step = step; draw(); }
  }
  function takeBack() {
    clearTimeout(replyTimer);
    if (line.kind === "try") {
      let n = line.moves.length - 1;  // back to the reader's turn
      while (n > 0 && line.moves[n].color !== problem.turn) n--;
      feedback = null;
      return setLine({ ...line, waiting: false, moves: line.moves.slice(0, Math.max(0, n)), step: Math.max(0, n) });
    }
    if (line.kind === "explore") {
      const moves = line.moves.slice(0, line.step - 1);
      setLine(moves.length <= line.from ? line.back : { ...line, moves, step: moves.length });
    }
  }
  function openAnswer(i) {
    revealed = true;
    history.replaceState(null, "", `#/study/${book.id}/${problem.key}/${i + 1}`);
    setLine(answerLine(problem, problem.answers[i], i));
  }
  function startOver() {
    feedback = null;
    if (isExample()) return location.hash === `#/study/${book.id}/${problem.key}` ? dispatchEvent(new HashChangeEvent("hashchange")) : openProblem(problem.key);
    history.replaceState(null, "", `#/study/${book.id}/${problem.key}`);
    setLine(freshLine());
  }
  function openProblem(key) { location.hash = `#/study/${book.id}/${key}`; }
  function beside(delta) {
    const list = shown(), all = book.problems, here = all.indexOf(problem);
    const next = delta > 0 ? list.find(p => all.indexOf(p) > here) : [...list].reverse().find(p => all.indexOf(p) < here);
    if (next) openProblem(next.key); else toast(delta > 0 ? "That was the last one in this list" : "This is the first one in this list");
  }

  // ------------------------------------------------------------ KataGo

  async function askEngine() {
    const mine = ++ticket;
    analysis = verdict = null;
    drawMeter();
    if (engine.status.state !== "ready" || line.growing) return;
    await new Promise(r => setTimeout(r, 150));  // let quick stepping settle
    if (mine !== ticket) return;
    const near = problem.partial ? focus() : [], pos = forEngine(), last = line.step ? line.moves[line.step - 1] : null;
    const show = result => { if (mine === ticket && result) { analysis = result; drawBoard(); drawMeter(); } };
    try {
      show(await api("engine/analyse", { position: pos, slot: "board", quick: true, near }));
      if (mine !== ticket) return;
      const judged = last?.p ? api("engine/judge", { position: forEngine(line.step - 1), move: last.p, near }) : null;
      show(await api("engine/analyse", { position: pos, slot: "board", near }));
      const result = await judged;
      if (mine === ticket && result) { verdict = result; drawMeter(); }
    } catch (e) { if (mine === ticket) { analysis = { error: e.message }; drawMeter(); } }
  }

  // The part of the board the book's answers are about.
  function focus() {
    let spots = problem.answers.flatMap(a => a.moves.map(m => m[2])).filter(Boolean);
    if (!spots.length) spots = Object.keys(problem.marks).length ? Object.keys(problem.marks) : [...problem.black, ...problem.white];
    spots = [...spots, ...line.moves.map(m => m.p).filter(Boolean)].map(toXY);  // a longer line may wander
    const out = [];
    for (let x = 0; x < problem.size; x++) for (let y = 0; y < problem.size; y++) if (spots.some(([a, b]) => Math.max(Math.abs(a - x), Math.abs(b - y)) <= 3)) out.push(toPoint(x, y));
    return out;
  }

  // Let KataGo play a line from the position on the board, then explain it.
  function growLine(style) {
    if (busy()) return;
    const origin = line.kind === "style" ? line.back : { ...line };
    styled = { style, color: sideAt(origin) };
    setLine({ ...origin, kind: "style", style, labels: new Map(), from: origin.step, back: origin, index: null, explanation: null,
      moves: origin.moves.slice(0, origin.step).map(m => ({ ...m, n: null })) });
    playOn(line, true);
  }

  // Add moves to KataGo's line, as often as the reader asks.
  async function playOn(grown, first = false) {
    const start = grown.from, had = grown.moves.length, goal = had + STYLE_LENGTH;
    Object.assign(grown, { growing: true, goal, step: had });
    draw();
    try {
      while (grown.moves.length < goal && line === grown) {
        const m = await api("engine/style", { position: forEngine(grown.moves.length), style: grown.style, styled: styled.color, near: nearby ? focus() : [] });
        if (line !== grown) return;
        if (!m.point) { grown.over = true; break; }
        grown.moves.push({ color: m.color, p: m.point, n: grown.moves.length - start + 1 });
        grown.step = grown.moves.length;
        drawBoard(); drawControls(); drawPanel();
      }
      if (grown.moves.length > had) {
        const text = await api("engine/explain", { position: forEngine(start), line: grown.moves.slice(start).map(m => [m.color, m.p]), style: grown.style, styled: styled.color });
        if (line !== grown) return;
        grown.explanation = text;
        grown.step = had + 1;
      }
    } catch (e) {
      if (line !== grown) return;
      fail(e);
      grown.growing = false;
      if (first && grown.moves.length === had) return setLine(grown.back);
    }
    grown.growing = false;
    if (line === grown) draw();
  }
  const sideAt = l => (l.step ? other(l.moves[l.step - 1].color) : l.player);

  async function engineReply() {
    if (busy()) return;
    const mine = line;
    mine.waiting = true;
    drawPanel();
    try {
      const m = await api("engine/style", { position: forEngine(), style: "best", styled: toMove() });
      if (line !== mine) return;
      mine.waiting = false;
      if (!m.point) { toast("KataGo passes"); return draw(); }
      if (mine.kind === "try") setLine({ ...mine, kind: "explore", from: 0, back: freshLine() });
      clickPoint(m.point);
    } catch (e) { mine.waiting = false; fail(e); draw(); }
  }

  // ------------------------------------------------------------ drawing

  const bookLoss = v => (v < 0.3 ? "about 0" : v.toFixed(1));

  function drawBoard() {
    // Letters the book prints on stones stay there; others mark empty points.
    if (!line.labelsOnStones) line.labelsOnStones = new Set([...line.labels.keys()].filter(p => [...line.black, ...line.white].includes(p)));
    const all = boards(), now = all[line.step];
    const numbers = new Map(line.step === 0 || line.kind === "answer" || line.kind === "try" ? line.startNumbers || [] : []);
    if (line.step) numbers.clear();
    line.moves.slice(0, line.step).forEach(m => { if (m.p && m.n) numbers.set(m.p, m.n); });
    const last = line.step ? line.moves[line.step - 1].p : null;
    const hints = showHints && !line.growing && analysis?.moves ? analysis.moves.slice(0, 6).filter(m => m.point).map((m, i) => ({
      point: m.point, text: i === 0 ? "best" : m.loss < 0.05 ? "0" : `−${m.loss.toFixed(1)}`, tone: i === 0 ? "top" : m.loss < 1 ? "fine" : m.loss < 3 ? "slack" : "poor" })) : [];
    const free = p => !now.has(p);
    board.show({ position: now, numbers, marks: new Map([...line.marks].filter(([p]) => now.has(p) || line.step === 0 || line.kind === "answer")), last,
      labels: new Map([...line.labels].filter(([p]) => (free(p) || line.labelsOnStones?.has(p)) && !hints.some(x => x.point === p))), hints, ownership: showArea ? analysis?.ownership : null });
    board.svg.setAttribute("aria-label", `Go board, ${last ? `last move ${colorName(line.moves[line.step - 1].color)} ${coord(last)}` : "starting position"}, ${colorName(toMove())} to play`);
  }

  function drawControls() {
    const b = (label, title, go, off) => h("button", { title, "aria-label": title, onclick: go, disabled: off || line.waiting || line.growing }, label);
    const atStart = line.step === 0, atEnd = line.step === line.moves.length;
    const toggle = (text, on, title, flip) => h("button", { class: "toggle", "aria-pressed": String(on), title, onclick: flip }, text);
    controls.replaceChildren(
      h("div", { class: "row steps" }, b("⏮", "First move (Home)", () => goTo(0), atStart), b("◀", "Back one move (←)", () => goTo(line.step - 1), atStart),
        h("span", { class: "count" }, `${line.step} / ${line.moves.length}`),
        b("▶", "Forward one move (→)", () => goTo(line.step + 1), atEnd), b("⏭", "Last move (End)", () => goTo(line.moves.length), atEnd)),
      h("div", { class: "row" },
        toggle("KataGo's moves", showHints, "Mark the moves KataGo likes on the board (H)", flipHints),
        toggle("Territory", showArea, "Show whose area each point is likely to become (T)", flipArea)));
  }
  function flipHints() { showHints = !showHints; if (showHints) needEngine(); drawBoard(); drawControls(); }
  function flipArea() { store.set("area", (showArea = !showArea)); if (showArea) needEngine(); drawBoard(); drawControls(); }
  function needEngine() { if (["off", "failed"].includes(engine.status.state)) engine.switch(true); else if (engine.status.state === "missing") toast(engine.status.message, true); }

  function drawMeter() {
    const s = engine.status;
    if (s.state !== "ready") {
      return meter.replaceChildren(h("p", { class: "hintline" }, s.state === "starting" ? s.message : s.state === "off" ? "KataGo is off. " : `${s.message} `,
        s.state === "off" && h("button", { class: "link", onclick: () => engine.switch(true) }, "Turn it on for live feedback")));
    }
    if (analysis?.error) return meter.replaceChildren(h("p", { class: "hintline" }, analysis.error));
    const score = analysis?.score, chance = analysis ? analysis.winrate * 100 : 50;
    const lead = !analysis ? "KataGo is looking…" : Math.abs(score) < 0.5 ? "About even" : `${colorName(score > 0 ? "B" : "W")} leads by ${Math.abs(score).toFixed(1)}`;
    const m = line.step ? line.moves[line.step - 1] : null;
    const words = { excellent: "excellent", good: "good", slack: "a little slack", mistake: "a mistake", blunder: "a big mistake" };
    meter.replaceChildren(
      problem.partial ? h("p", { class: "hintline", title: "The rest of the board is empty here, so who leads overall says nothing." }, analysis ? "Only part of the board is shown: moves are judged within it." : "KataGo is looking…") : h("div", { class: "lead", title: "KataGo's estimate. The book gives no komi, so 6.5 points and Japanese rules are assumed." },
        h("div", { class: "bar" }, h("span", { style: `width:${chance}%` })), h("strong", {}, lead), analysis && h("span", {}, `Black wins ${Math.round(chance)}%`)),
      m?.p && h("p", { class: `verdict ${verdict?.grade || ""}` }, verdict
        ? [h("strong", {}, `${colorName(m.color)} ${coord(m.p)}: ${words[verdict.grade]}`), ` — costs ${bookLoss(verdict.loss)} points`,
          verdict.best && verdict.best !== m.p && verdict.loss >= 0.5 ? (line.kind === "try" && !showHints ? "; KataGo sees something better" : `; KataGo prefers ${coord(verdict.best)}`) : ""]
        : `Judging ${colorName(m.color)} ${coord(m.p)}…`) || "");
  }

  // Turn "Problem 130" and "Variation 2" in the book's text into links.
  function prose(text) {
    if (!text) return null;
    const out = [];
    let at = 0;
    for (const m of text.matchAll(/Problem (\d+)|\b(Correct Answer|Failure|Variation|Continuation|Wrong Answer)( \d+)?\b/g)) {
      const num = +m[1], i = m[2] ? problem.answers.findIndex(a => a.title.toLowerCase() === m[0].toLowerCase()) : -1;
      const go = m[1] ? num !== problem.num && byNumber.has(num) && (() => openProblem(byNumber.get(num).key)) : revealed && i >= 0 && i !== line.index && (() => openAnswer(i));
      if (!go) continue;
      out.push(text.slice(at, m.index), h("button", { class: "link", onclick: go }, m[0]));
      at = m.index + m[0].length;
    }
    return h("p", { class: "prose" }, ...out, text.slice(at));
  }

  function moveList(moves, from) {
    return h("ol", { class: "moves" }, moves.map((m, i) => h("li", {}, h("button", { "aria-current": line.step === from + i + 1 ? "step" : null, onclick: () => goTo(from + i + 1) },
      h("i", { class: `dot ${m.color}` }, m.n), h("b", {}, m.where), m.what))));
  }

  function drawPanel() {
    const entry = progress.problems[problem.key] || {}, answer = line.kind === "answer" ? problem.answers[line.index] : null;
    const ready = engine.status.state === "ready";
    const box = [];
    if (["try", "answer"].includes(line.kind) && isExample()) {
      box.push(h("p", { class: "ask" }, problem.answers.length ? "Step through the moves with ▶, or click the board to try your own." : "Click the board to try moves."));
    } else if (line.kind === "try") {
      if (feedback) {
        box.push(h("div", { class: `feedback ${feedback.tone}`, role: "status" }, h("strong", {}, feedback.title), feedback.text && h("p", {}, feedback.text),
          h("div", { class: "row" },
            feedback.answer !== undefined && h("button", { onclick: () => openAnswer(feedback.answer) }, "Read the explanation"),
            h("button", { onclick: takeBack }, "Take back"),
            feedback.tone !== "good" && ready && toMove() !== problem.turn && h("button", { onclick: engineReply, disabled: line.waiting }, "KataGo's reply"))));
      } else {
        box.push(h("p", { class: "ask" }, `Your move: click the board to play ${colorName(problem.turn)}.`));
      }
    } else {
      const back = { try: "the problem", answer: "the book's line", explore: "your line" }[line.back?.kind] || "the problem";
      if (line.kind === "explore") {
        box.push(h("div", { class: "feedback" }, h("strong", {}, "Trying your own moves"), h("div", { class: "row" },
          ready && h("button", { onclick: engineReply, disabled: line.waiting }, line.waiting ? "KataGo is thinking…" : "KataGo's reply"),
          h("button", { onclick: takeBack }, "Take back"), h("button", { onclick: () => setLine(line.back) }, `Back to ${back}`))));
      }
      if (line.kind === "style") {
        const s = engine.status.styles.find(x => x.id === line.style), e = line.explanation;
        box.push(h("article", { class: "explain" }, h("h3", {}, `${s?.name}: ${colorName(styled.color)} to play`), h("p", { class: "soft" }, s?.about),
          line.growing ? h("p", { role: "status" }, line.moves.length < line.goal ? `Playing it out… move ${line.moves.length - line.from + 1}` : "Working out what it achieves…") : null,
          e && [e.text.map(t => h("p", {}, t)), moveList(e.moves, line.from)],
          !line.growing && line.over && h("p", {}, "KataGo would play elsewhere or pass here."),
          h("div", { class: "row" },
            !line.growing && !line.over && h("button", { class: "primary", disabled: !ready || line.moves.length > 300, onclick: () => playOn(line) }, `Play ${STYLE_LENGTH} more moves`),
            h("button", { onclick: () => setLine(line.back) }, `Back to ${back}`))));
      }
    }

    const list = isExample() ? null : revealed ? h("div", { class: "answers" }, problem.answers.map((a, i) => {
      const open = answer === a;
      return h("div", { class: `answer ${isCorrect(a) ? "good" : isWrong(a) ? "bad" : ""}` },
        h("button", { class: "head", "aria-expanded": String(open), onclick: () => (open ? startOver() : openAnswer(i)) }, a.title),
        open && h("div", { class: "body" }, a.notes && h("p", { class: "soft" }, a.notes), prose(a.text) || h("p", { class: "soft" }, "The book's text for this diagram could not be read."),
          a.issues.length > 0 && h("p", { class: "soft" }, "The scan was unclear here. ", h("a", { href: `#/review/${book.id}/${a.id}` }, "Check it against the page")),
          a.issues.length === 0 && h("a", { class: "quietLink", href: `#/review/${book.id}/${a.id}` }, "Compare with the book's page")));
    })) : h("button", { class: tried ? "primary wide" : "wide", onclick: () => { revealed = true; saveStatus("seen"); openAnswer(Math.max(0, problem.answers.findIndex(isCorrect))); }, disabled: !problem.answers.length },
      problem.answers.length ? `Show the book's ${problem.answers.length > 1 ? `${problem.answers.length} answers` : "answer"}` : "The book's answer was not found");

    panel.replaceChildren(
      h("div", { class: "title" }, h("h1", {}, problem.name), h("span", { class: "turn" }, h("i", { class: `dot ${problem.turn}` }), isExample() ? `page ${problem.page + 1}` : `${colorName(problem.turn)} to play`), h("span", { class: "spacer" }),
        h("div", { class: "steps" }, h("button", { title: "Previous (P)", "aria-label": "Previous", onclick: () => beside(-1) }, "‹"), " ", h("button", { title: "Next (N)", onclick: () => beside(1) }, "Next ›"))),
      prose(problem.text) || h("p", { class: "soft" }, isExample() ? "The book has no text for this diagram that the app could find." : "The book gives no question text here."),
      isExample() && h("a", { class: "quietLink", href: `#/review/${book.id}/${problem.id}` }, problem.issues.length ? "The scan was unclear here: check it against the page" : "Compare with the book's page") || "",
      ...box,
      isExample() ? "" : h("section", {}, h("h2", {}, "The book"), list),
      h("section", {}, h("h2", {}, "KataGo plays it out"),
        h("p", { class: "soft" }, `Choose how ${colorName(line.kind === "style" ? styled.color : toMove())} should play from ${line.kind === "style" ? "the same" : "this"} position.`),
        h("div", { class: "styles" }, engine.status.styles.map(s => h("button", { title: s.about, "aria-pressed": String(line.kind === "style" && line.style === s.id), disabled: !ready || !s.available || busy(), onclick: () => growLine(s.id) }, s.name))),
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: nearby, onchange: e => store.set("nearby", (nearby = e.target.checked)) }), "Keep play around the problem")),
      h("div", { class: "row foot" },
        h("button", { class: "toggle", "aria-pressed": String(!!entry.revisit), title: "Keep this problem in your revisit list (R)", onclick: flipRevisit }, entry.revisit ? "★ Revisiting" : "☆ Revisit later"),
        (tried || revealed || !["try", isExample() ? "answer" : "try"].includes(line.kind)) && h("button", { onclick: () => { tried = revealed = false; startOver(); } }, "Start over"),
        h("a", { class: "button", href: `/api/books/${book.id}/sgf/${problem.key}`, download: "" }, "Save SGF")));
  }
  const flipRevisit = () => saveStatus(undefined, !progress.problems[problem.key]?.revisit);

  function shown() {
    const entry = p => progress.problems[p.key] || {};
    return book.problems.filter(p => p.kind === section && (filter === "all" || (filter === "revisit" ? entry(p).revisit : p.kind === "example" ? !entry(p).status : entry(p).status !== "solved")));
  }
  function drawIndex() {
    const study = section === "example", names = { all: "All", unsolved: study ? "Unread" : "Unsolved", revisit: "Revisit" }, list = shown();
    const words = p => { const e = progress.problems[p.key] || {}; return [p.name, { solved: "solved", tried: "tried", seen: study ? "read" : "answer seen" }[e.status], e.revisit && "to revisit"].filter(Boolean).join(", "); };
    const look = p => { const e = progress.problems[p.key] || {}; return `${e.status || ""} ${e.revisit ? "star" : ""}`; };
    const pick = (pressed, onclick, name) => h("button", { "aria-pressed": String(pressed), onclick }, name);
    let page = null;
    index.replaceChildren(
      examples && exercises ? h("div", { class: "filters", role: "group", "aria-label": "Part of the book" },
        [["problem", "Problems"], ["example", "Diagrams"]].map(([k, name]) => pick(section === k, () => { section = k; drawIndex(); }, name))) : "",
      h("div", { class: "filters", role: "group", "aria-label": "Show" }, Object.entries(names).map(([k, name]) => pick(filter === k, () => { store.set("filter", (filter = k)); drawIndex(); }, name))),
      !list.length ? h("p", { class: "soft" }, filter === "revisit" ? "Nothing here yet. Mark one with “Revisit later”." : study ? "You have been through them all." : "Every problem is solved.")
        : study || list.some(p => p.num === null) ? h("div", { class: "scroll rows" }, list.flatMap(p => {
          const head = p.page !== page && h("h4", {}, `Page ${p.page + 1}`);
          page = p.page;
          return [head, h("a", { href: `#/study/${book.id}/${p.key}`, class: look(p), title: words(p), "aria-current": p === problem ? "true" : null }, p.name)].filter(Boolean);
        }))
        : h("div", { class: "scroll numbers" }, list.map(p => h("a", { href: `#/study/${book.id}/${p.key}`, class: look(p), title: `${words(p)} (page ${p.page + 1})`, "aria-label": words(p), "aria-current": p === problem ? "true" : null }, p.num))),
      study ? "" : h("div", { class: "legend" }, h("span", { class: "solved" }, "solved"), h("span", { class: "tried" }, "tried"), h("span", { class: "seen" }, "answer seen")));
    const now = index.querySelector("[aria-current]");
    if (now) { const box = index.querySelector(".scroll"); box.scrollTop = Math.max(0, now.offsetTop - box.offsetTop - box.clientHeight / 2); }
  }

  function draw() { drawBoard(); drawControls(); drawPanel(); askEngine(); }

  // ------------------------------------------------------------ keys, start

  function keys(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, textarea, select, dialog") || document.querySelector("dialog[open]")) return;
    const go = { ArrowLeft: () => goTo(line.step - 1), ArrowRight: () => goTo(line.step + 1), Home: () => goTo(0), End: () => goTo(line.moves.length),
      n: () => beside(1), p: () => beside(-1), r: flipRevisit, h: flipHints, t: flipArea }[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (go) { e.preventDefault(); go(); }
  }
  document.addEventListener("keydown", keys);
  const engineChanged = () => { drawPanel(); askEngine(); };
  engine.listeners.add(engineChanged);
  engine.autostart();

  return {
    go(key, answer) {
      const next = byKey.get(key) || byKey.get(progress.last) || book.problems.find(p => p.kind === "problem") || book.problems[0];
      if (!next) throw new Error("No diagrams were found in this book");
      if (next.key !== key) history.replaceState(null, "", `#/study/${book.id}/${next.key}`);
      if (next !== problem) { problem = next; tried = revealed = showHints = false; feedback = null; }  // no spoilers
      setSize(problem.size);
      if (section !== problem.kind) { section = problem.kind; }
      document.title = `${problem.name} · KIFU`;
      setPlace({ screen: "study", book, problem: problem.key });
      line = freshLine();
      if (isExample() && problem.answers.length) {  // open at the start of its moves
        line = { ...answerLine(problem, problem.answers[0], 0), step: 0, startNumbers: line.startNumbers };
      }
      if (!isExample() && problem.answers[answer - 1]) { revealed = true; openAnswer(answer - 1); } else setLine(line);
      drawIndex();
      saveStatus(isExample() ? "seen" : undefined);
    },
    leave() {
      ticket++;
      clearTimeout(replyTimer);
      line = {};
      engine.listeners.delete(engineChanged);
      document.removeEventListener("keydown", keys);
      document.title = "KIFU";
    },
  };
}
