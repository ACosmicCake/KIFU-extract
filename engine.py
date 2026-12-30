"""KataGo for the study app: analysis, moves in a chosen style, explanations.

KataGo runs once in the background (its JSON "analysis" protocol) and is found
in KaTrain's folder unless data/settings.json says otherwise. Positions are
sent as {"black": [...], "white": [...], "player": "B", "moves": [["B","qd"]]}
with SGF points; scores and win rates are always from Black's side.

The styles follow KaTrain's AI strategies. KaTrain picks at random among moves
weighted by style; for study the choice here is the best such move, and a move
that throws away points is never shown just because it fits the style.
"""
import atexit
import glob
import json
import math
import os
import re
import shutil
import subprocess
import threading
from collections import OrderedDict

from library import ROOT, UserError, point, read_json, write_json
from pdf_to_sgf import board_point, group_and_liberties, neighbours, play, sgf_point

DATA = os.environ.get("KIFU_DATA", os.path.join(ROOT, "data"))
SETTINGS = os.path.join(DATA, "settings.json")
HOME = os.path.join(DATA, "katago")
KATRAIN = os.path.join(os.path.expanduser("~"), ".katrain")

VISITS = {"quick": 80, "normal": 250, "deep": 1000}

STYLES = OrderedDict([
    ("best", {"name": "KataGo's best", "about": "The strongest line KataGo finds, whatever its style."}),
    ("simple", {"name": "Simple", "about": "Settles the position: moves that make things clear cut and easy to play from, even if they cost a little."}),
    ("territory", {"name": "Territory", "about": "Prefers the third line and below, taking secure points."}),
    ("influence", {"name": "Influence", "about": "Prefers the fourth line and above, building outside strength."}),
    ("rank_9d", {"name": "9-dan player", "about": "What a 9-dan amateur would most likely play."}),
    ("rank_1d", {"name": "1-dan player", "about": "What a 1-dan amateur would most likely play."}),
    ("rank_5k", {"name": "5-kyu player", "about": "What a 5-kyu amateur would most likely play, mistakes included."}),
    ("proyear_1995", {"name": "Classic pro", "about": "What a professional of the 1990s, the book's era, would most likely play."}),
])
HUMAN = ("rank_", "proyear_")

CONFIG = """# Written by the app; edit data/settings.json instead.
logDir = {home}/logs
homeDataDir = {home}
reportAnalysisWinratesAs = BLACK
numAnalysisThreads = 2
numSearchThreadsPerAnalysisThread = 6
nnMaxBatchSize = 12
nnCacheSizePowerOfTwo = 19
nnMutexPoolSizePowerOfTwo = 15
"""


def find_files():
    """The KataGo programs to try, in order, and the two networks."""
    chosen = read_json(SETTINGS, {})
    exe = "*.exe" if os.name == "nt" else "*"
    local = [f for f in glob.glob(os.path.join(KATRAIN, "katago" + exe)) if "bs50" not in f]
    programs = [f for f in local if "opencl" in f] + [f for f in local if "avx2" in f]
    if shutil.which("katago"):
        programs.append(shutil.which("katago"))
    if chosen.get("katago"):
        programs = [chosen["katago"]]
    nets = sorted(glob.glob(os.path.join(KATRAIN, "*.bin.gz")) + glob.glob(os.path.join(KATRAIN, "*.txt.gz")), key=os.path.getsize)
    human = chosen.get("human") or next((f for f in nets if "human" in os.path.basename(f)), None)
    # The smallest network is far stronger than any reader and answers at once
    # even without a big graphics card.
    model = chosen.get("model") or next((f for f in nets if "human" not in os.path.basename(f)), None) or human
    return {"programs": programs, "model": model, "human": human, "speed": chosen.get("speed", "normal")}


def save_settings(new):
    current = read_json(SETTINGS, {})
    for key in ("katago", "model", "human"):
        if key in new:
            path = str(new[key] or "").strip().strip('"')
            if path and not os.path.isfile(path):
                raise UserError(f"There is no file at {path}")
            current[key] = path
    if "speed" in new:
        if new["speed"] not in VISITS:
            raise UserError("Unknown speed")
        current["speed"] = new["speed"]
    os.makedirs(DATA, exist_ok=True)
    write_json(SETTINGS, current)


# ---------------------------------------------------------------------------
# The KataGo process
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.state, self.message = "off", ""
        self.ready = threading.Event()
        self.waiting = {}   # query id -> {"event", "reply"}
        self.slots = {}     # a new query in a slot replaces the one before it
        self.cache = OrderedDict()
        self.count = 0
        self.files = {}

    def status(self):
        with self.lock:
            f = self.files or find_files()
            return {"state": self.state, "message": self.message, "speed": find_files()["speed"],
                    "program": f.get("program") or (f["programs"] or [""])[0],
                    "model": f["model"] or "", "human": f["human"] or "",
                    "styles": [dict(s, id=k, available=not k.startswith(HUMAN) or bool(f["human"])) for k, s in STYLES.items()]}

    def start(self):
        with self.lock:
            if self.state in ("starting", "ready"):
                return
            self.files = find_files()
            if not self.files["programs"] or not self.files["model"]:
                self.state = "missing"
                self.message = "KataGo was not found. Install KaTrain, or set the KataGo files in Engine settings."
                return
            self.state, self.message = "starting", "Starting KataGo…"
            self.ready.clear()
            threading.Thread(target=self._launch, args=(list(self.files["programs"]),), daemon=True).start()

    def _launch(self, programs):
        os.makedirs(os.path.join(HOME, "logs"), exist_ok=True)
        tuning = os.path.join(KATRAIN, "opencltuning")
        if os.path.isdir(tuning) and not os.path.isdir(os.path.join(HOME, "opencltuning")):
            shutil.copytree(tuning, os.path.join(HOME, "opencltuning"))
        config = os.path.join(HOME, "analysis.cfg")
        with open(config, "w", encoding="utf-8") as f:
            f.write(CONFIG.format(home=HOME.replace("\\", "/")))
        problem = "KataGo could not be started"
        for program in programs:
            command = [program, "analysis", "-config", config, "-model", self.files["model"]]
            if self.files["human"] and self.files["human"] != self.files["model"]:
                command += ["-human-model", self.files["human"]]
            try:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           cwd=os.path.dirname(program), text=True, encoding="utf-8", errors="replace", bufsize=1,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as e:
                problem = f"KataGo could not be started: {e}"
                continue
            with self.lock:
                if self.state != "starting":  # stopped meanwhile
                    process.kill()
                    return
                self.process = process
                self.files["program"] = program
            last = ""
            for line in process.stderr:
                last = line.strip() or last
                if "ready to begin handling requests" in line:
                    with self.lock:
                        self.state, self.message = "ready", ""
                    threading.Thread(target=self._read, args=(process,), daemon=True).start()
                    self.ready.set()
                elif self.state == "starting" and re.search(r"autotuning|^Tuning \d", line):
                    self.message = "KataGo is tuning itself to your graphics card. This takes a few minutes, only the first time."
            process.wait()
            if self.ready.is_set():
                self._fail(process, "KataGo stopped unexpectedly")
                return
            problem = f"KataGo could not be started: {re.sub(r'^[-0-9: ]+', '', last)[:200]}"
        with self.lock:
            if self.state == "starting":
                self.state, self.message = "failed", problem
                self.ready.set()

    def _fail(self, process, message):
        with self.lock:
            if self.process is process:
                self.state, self.message = "failed", message
                self.process = None
            for entry in self.waiting.values():
                entry["event"].set()
            self.waiting.clear()

    def _read(self, process):
        for line in process.stdout:
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if "warning" in reply and "rootInfo" not in reply:
                continue
            with self.lock:
                entry = self.waiting.get(reply.get("id"))
                if entry and "action" not in reply:
                    entry["reply"] = reply
                    del self.waiting[reply["id"]]
                    entry["event"].set()

    def stop(self):
        with self.lock:
            process, self.process = self.process, None
            self.state, self.message = "off", ""
            self.ready.set()
            for entry in self.waiting.values():
                entry["event"].set()
            self.waiting.clear()
            self.files = {}
        if process:
            process.kill()

    def _send(self, message):
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except (OSError, AttributeError):
            raise UserError("KataGo is not running")

    def query(self, position, visits, slot=None, **extra):
        """Ask KataGo about a position. Returns its reply, or None when a newer
        query in the same slot took over."""
        key, size = json.dumps([position, visits, extra], sort_keys=True), position["size"]
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            if self.state != "ready":
                raise UserError(self.message or "KataGo is not running")
            self.count += 1
            name = f"q{self.count}"
            entry = {"event": threading.Event(), "reply": None}
            old = self.slots.get(slot) if slot else None
            if old in self.waiting:
                self._send({"id": f"stop-{old}", "action": "terminate", "terminateId": old})
                self.waiting.pop(old)["event"].set()
            if slot:
                self.slots[slot] = name
            self.waiting[name] = entry
            self._send(dict({
                "id": name, "rules": "japanese", "komi": 6.5, "boardXSize": size, "boardYSize": size,
                "initialStones": [[c, board_point(point(p), size)] for c, ps in (("B", position["black"]), ("W", position["white"])) for p in ps],
                "initialPlayer": position["player"],
                "moves": [[c, board_point(point(p), size) if p else "pass"] for c, p in position["moves"]],
                "maxVisits": visits, "includeOwnership": True,
            }, **extra))
        entry["event"].wait(240)
        reply = entry["reply"]
        if reply is None:
            if self.state != "ready":
                raise UserError(self.message or "KataGo is not running")
            return None
        if "error" in reply:
            raise UserError(f"KataGo cannot analyse this position: {reply['error']}")
        if "rootInfo" not in reply:
            return None
        with self.lock:
            self.cache[key] = reply
            if len(self.cache) > 3000:
                self.cache.popitem(last=False)
        return reply


engine = Engine()
atexit.register(engine.stop)


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

def clean_position(raw):
    size = raw.get("size", 19)
    if not isinstance(size, int) or not 5 <= size <= 19:
        raise UserError("That board size is not supported")

    def on_board(p):
        if max(point(p)) >= size:
            raise UserError("A stone lies outside the board")
        return sgf_point(point(p))

    def pts(name):
        return sorted({on_board(p) for p in raw.get(name, [])})
    black, white = pts("black"), pts("white")
    if set(black) & set(white):
        raise UserError("A point has both a black and a white stone")
    moves = [[c, on_board(p) if p else ""] for c, p in raw.get("moves", [])]
    if raw.get("player") not in ("B", "W") or any(c not in ("B", "W") for c, _ in moves) or len(moves) > 400:
        raise UserError("That position is not valid")
    return {"size": size, "black": black, "white": white, "player": raw["player"], "moves": moves}


def to_play(position):
    if position["moves"]:
        return "W" if position["moves"][-1][0] == "B" else "B"
    return position["player"]


def board_of(position, count=None):
    board = {point(p): "B" for p in position["black"]}
    board.update({point(p): "W" for p in position["white"]})
    for c, p in position["moves"][:count]:
        if p:
            play(board, c, point(p), position["size"])
    return board


def sign(color):
    return 1 if color == "B" else -1


def to_sgf(move, size=19):
    if move.lower() == "pass":
        return ""
    return sgf_point(("ABCDEFGHJKLMNOPQRST".index(move[0]), size - int(move[1:])))


def candidates(reply, player, size):
    infos = sorted(reply["moveInfos"], key=lambda m: m["order"])
    if not infos:
        return []
    best = infos[0]["scoreLead"]
    return [{"point": to_sgf(m["move"], size), "visits": m["visits"], "score": m["scoreLead"], "winrate": m["winrate"],
             "loss": max(0.0, sign(player) * (best - m["scoreLead"])), "line": [to_sgf(p, size) for p in m["pv"]],
             "ownership": m.get("ownership")} for m in infos]


def visits_now(share=1.0):
    return max(20, int(VISITS[find_files()["speed"]] * share))


def free_points(position, near):
    """The empty points among `near`, for keeping to a part of the board."""
    return sorted({point(p) for p in near if max(point(p)) < position["size"]} - set(board_of(position)))


def analyse(position, slot=None, share=1.0, near=()):
    """Score, ownership and the moves KataGo considers."""
    limit = only(to_play(position), free_points(position, near), position["size"])
    reply = engine.query(position, visits_now(share), slot, **limit)
    if reply is None:
        return None
    moves = candidates(reply, to_play(position), position["size"])
    for m in moves:
        del m["ownership"]
    # Moves barely looked at have meaningless scores.
    floor = max(2, 0.02 * reply["rootInfo"]["visits"])
    return {"player": to_play(position), "score": reply["rootInfo"]["scoreLead"], "winrate": reply["rootInfo"]["winrate"],
            "visits": reply["rootInfo"]["visits"], "ownership": [round(v, 2) for v in reply["ownership"]],
            "moves": [m for i, m in enumerate(moves) if i == 0 or m["visits"] >= floor][:10]}


def judge(position, move, near=()):
    """How many points `move` loses against KataGo's best (in the `near` part
    of the board, if given: a diagram of a corner says nothing of the rest)."""
    player = to_play(position)
    points = free_points(position, near)
    reply = engine.query(position, visits_now(), **only(player, points + [point(move)] if points else [], position["size"]))
    moves = candidates(reply, player, position["size"]) if reply else []
    if not moves:
        return None
    best = moves[0]
    seen = next((m for m in moves if m["point"] == move), None)
    if seen is None or seen["visits"] < 0.1 * best["visits"]:
        reply = engine.query(position, visits_now(0.5), **only(player, [point(move)], position["size"]))
        seen = candidates(reply, player, position["size"])[0]
    loss = max(0.0, sign(player) * (best["score"] - seen["score"]))
    grade = next(name for limit, name in ((0.5, "excellent"), (1.5, "good"), (3, "slack"), (6, "mistake"), (999, "blunder")) if loss <= limit)
    return {"point": move, "loss": loss, "grade": grade, "best": best["point"], "score": seen["score"], "winrate": seen["winrate"]}


# ---------------------------------------------------------------------------
# Moves in a style
# ---------------------------------------------------------------------------

def edge_distance(p, size):  # 0 on the first line
    return min(p[0], size - 1 - p[0]), min(p[1], size - 1 - p[1])


def style_weight(style, p, size):
    dx, dy = edge_distance(p, size)
    if style == "influence":
        return 0.1 ** (max(0, 2.5 - dx) + max(0, 2.5 - dy))
    return 0.5 ** max(0, min(dx, dy) - 2.5)


def only(player, points, size):
    """Query option that limits the next move to some points."""
    return {"allowMoves": [{"player": player, "moves": [board_point(p, size) for p in points], "untilDepth": 1}]} if points else {}


def pick_simple(position, player, near):
    """KaTrain's "simple ownership": after the move, as much as possible of the
    board should be settled."""
    reply = engine.query(position, visits_now(), includeMovesOwnership=True, **only(player, near, position["size"]))
    options = [m for m in candidates(reply, player, position["size"]) if m["ownership"] and m["loss"] <= 1.75 and m["visits"] >= 3]
    if not options:
        return candidates(reply, player, position["size"])[0]["point"]
    board = board_of(position)
    last = [point(p) for _, p in position["moves"][-2:] if p]

    def cost(m):
        mine = sum(abs(o) for o in m["ownership"] if o * sign(player) > 0)
        theirs = sum(abs(o) for o in m["ownership"] if o * sign(player) < 0)
        if not m["point"]:
            return m["loss"] - mine - 0.5 * theirs
        p = point(m["point"])
        attach = any(board.get(q, player) != player for q in neighbours(p, position["size"]))
        away = bool(last) and all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 7 for q in last)
        return m["loss"] + attach + 0.5 * away - mine - 0.5 * theirs

    return min(options, key=cost)["point"]


def pick_by_line(position, player, style, near):
    """Territory / influence: natural moves on the preferred lines that do not
    cost more than three points."""
    base = engine.query(position, visits_now(), includePolicy=True, **only(player, near, position["size"]))
    best = candidates(base, player, position["size"])[0]
    size = position["size"]
    points = [(i % size, i // size) for i in range(size * size)]
    likely = {p: v * style_weight(style, p, size) for p, v in zip(points, base["policy"]) if v > 0 and (not near or p in near)}
    shortlist = [p for p in sorted(likely, key=likely.get, reverse=True)[:8] if likely[p] > 0.01 * max(likely.values())]
    if not shortlist or not best["point"]:
        return best["point"]
    reply = engine.query(position, visits_now(), **only(player, shortlist, position["size"]))
    found = []
    for m in candidates(reply, player, position["size"]):
        loss = sign(player) * (best["score"] - m["score"])
        if m["point"] and m["visits"] >= 3 and loss <= 3:
            found.append((math.log(likely[point(m["point"])]) - 0.7 * max(0, loss), m["point"]))
    return max(found)[1] if found else best["point"]


def pick_human(position, player, profile, near):
    reply = engine.query(position, visits_now(0.3), includePolicy=True, overrideSettings={"humanSLProfile": profile})
    policy, size = reply["humanPolicy"], position["size"]
    allowed = [p[1] * size + p[0] for p in near if policy[p[1] * size + p[0]] > 0] or range(len(policy))
    i = max(allowed, key=policy.__getitem__)
    return "" if i == size * size else sgf_point((i % size, i // size))


def style_move(position, style, styled, near=()):
    """The next move of a line in which `styled` plays in the given style. The
    opponent answers with KataGo's best, except that players of a rank meet
    their equals. `near` keeps both sides to a part of the board."""
    if style not in STYLES:
        raise UserError("Unknown style")
    player, near = to_play(position), free_points(position, near)
    if style.startswith(HUMAN):
        if not find_files()["human"]:
            raise UserError("This style needs KataGo's human-style network")
        move = pick_human(position, player, style, near)
    elif style == "best" or player != styled:
        reply = engine.query(position, visits_now(), **only(player, near, position["size"]))
        move = candidates(reply, player, position["size"])[0]["point"]
    elif style == "simple":
        move = pick_simple(position, player, near)
    else:
        move = pick_by_line(position, player, style, near)
    return {"color": player, "point": move}


# ---------------------------------------------------------------------------
# Explaining a line from what KataGo sees before and after it
# ---------------------------------------------------------------------------

NAMES = {"B": "Black", "W": "White"}


def region_name(p, size=19):
    third = size / 3
    column = "left" if p[0] + 0.5 < third else "right" if p[0] + 0.5 > 2 * third else ""
    row = "upper" if p[1] + 0.5 < third else "lower" if p[1] + 0.5 > 2 * third else ""
    if column and row:
        return f"{row} {column}"
    if column:
        return f"{column} side"
    return {"upper": "top", "lower": "bottom", "": "centre"}[row]


def describe_move(board, color, p, last, size=19):
    """In a few words, what a move does. `board` is the position before it."""
    enemy = "W" if color == "B" else "B"
    after = dict(board)
    play(after, color, p, size)
    taken = sum(c == enemy for c in board.values()) - sum(c == enemy for c in after.values())
    if taken:
        return f"captures {taken} stone{'s' * (taken > 1)}"
    near = list(neighbours(p, size))
    enemies = [q for q in near if board.get(q) == enemy]
    friends = [q for q in near if board.get(q) == color]
    if any(len(group_and_liberties(after, q, size)[1]) == 1 for q in enemies):
        return "atari"
    if len({frozenset(group_and_liberties(board, q, size)[0]) for q in friends}) > 1:
        return "connects"
    diagonal = [(p[0] + a, p[1] + b) for a in (-1, 1) for b in (-1, 1)]
    if enemies and not friends:
        if any(board.get(d) == color and any(q in enemies for q in neighbours(d, size)) for d in diagonal):
            return "hane"
        return "attaches"
    if friends:
        return "extends"
    side = board_side(p, size)
    for a, b in ((2, 0), (-2, 0), (0, 2), (0, -2)):  # an enemy stone one space nearer the edge
        q, between = (p[0] + a, p[1] + b), (p[0] + a // 2, p[1] + b // 2)
        if board.get(q) == enemy and between not in board and sum(edge_distance(q, size)) < sum(edge_distance(p, size)) and min(edge_distance(p, size)) >= 3:
            return "caps"
    if any(board.get(d) == color for d in diagonal):
        return "diagonal move"
    for steps, name in ((((2, 0), (0, 2)), "one-space jump"), (((2, 1), (1, 2)), "knight's move"),
                        (((3, 0), (0, 3)), "two-space jump"), (((3, 1), (1, 3)), "large knight's move")):
        if any(board.get((p[0] + a * i, p[1] + b * j)) == color for a, b in steps for i in (-1, 1) for j in (-1, 1)):
            return name
    if last and abs(p[0] - last[0]) + abs(p[1] - last[1]) > 8:
        return f"plays elsewhere, {side}"
    if any(board.get((p[0] + a, p[1] + b)) == enemy for a in range(-3, 4) for b in range(-3, 4)):
        return f"approaches, {side}"
    return f"takes a big point, {side}"


def board_side(p, size=19):
    name = region_name(p, size)
    return f"in the {name}" if name not in ("left side", "right side", "top", "bottom") else (
        f"on the {name}" if "side" in name else f"at the {name}")


def clusters(board):
    """Stones of one colour close enough to be spoken of together."""
    left, out = set(board), []
    while left:
        group, todo = set(), [left.pop()]
        while todo:
            p = todo.pop()
            group.add(p)
            for q in [q for q in left if board[q] == board[p]
                      and (max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= 1 or (abs(p[0] - q[0]), abs(p[1] - q[1])) in ((2, 0), (0, 2)))]:
                left.discard(q)
                todo.append(q)
        out.append(group)
    return out


def explain(start, line, style, styled):
    """Say in words what a line does, comparing KataGo's view of the position
    before and after it."""
    start = clean_position(start)
    end = dict(start, moves=start["moves"] + line)
    before, after = engine.query(start, visits_now()), engine.query(clean_position(end), visits_now())
    if before is None or after is None:
        return None
    board, size = board_of(start), start["size"]
    moves, last = [], next((point(p) for _, p in reversed(start["moves"]) if p), None)
    walk = dict(board)
    for n, (c, p) in enumerate(line, 1):
        what = describe_move(walk, c, point(p), last, size) if p else "passes"
        moves.append({"n": n, "color": c, "point": p, "where": board_point(point(p), size) if p else "pass", "what": what})
        if p:
            play(walk, c, point(p), size)
            last = point(p)

    own0, own1 = before["ownership"], after["ownership"]
    at = lambda own, p: own[p[1] * size + p[0]]
    text = []

    def lead(score):
        if abs(score) < 0.5:
            return "about even"
        return f"{NAMES['B' if score > 0 else 'W']} ahead by {abs(score):.1f}"

    s0, s1 = before["rootInfo"]["scoreLead"], after["rootInfo"]["scoreLead"]
    cost = sign(styled) * (s0 - s1)
    judged = "loses nothing" if cost < 0.7 else f"costs {NAMES[styled]} about {cost:.1f} points against best play"
    text.append(f"The line {judged}: {lead(s0)} before, {lead(s1)} after.")

    changes = []
    for group in clusters(board):
        c = board[next(iter(group))]
        was, now = (sum(sign(c) * at(o, p) for p in group) / len(group) for o in (own0, own1))
        if abs(now - was) >= 0.25:
            changes.append((abs(now - was) * len(group), group, c, was, now))
    for _, group, c, was, now in sorted(changes, key=lambda x: -x[0])[:3]:
        cx, cy = sum(p[0] for p in group) / len(group), sum(p[1] for p in group) / len(group)
        where = board_point(min(group, key=lambda p: (abs(p[0] - cx) + abs(p[1] - cy), p)), size)
        name = f"{NAMES[c]}'s stone at {where}" if len(group) == 1 else f"{NAMES[c]}'s {len(group)} stones around {where}"
        percent = lambda v: f"{round(50 + 50 * v)}%"
        verb = "safer" if now > was else "weaker"
        text.append(f"{name} end{'s' * (len(group) == 1)} up {verb}: {percent(now)} likely to live, from {percent(was)}.")

    areas = {}
    for y in range(size):
        for x in range(size):
            if (x, y) not in board and (x, y) not in walk:
                name = region_name((x, y), size)
                areas[name] = areas.get(name, 0) + at(own1, (x, y)) - at(own0, (x, y))
    for name, gain in sorted(areas.items(), key=lambda a: -abs(a[1]))[:2]:
        if abs(gain) >= 3:
            text.append(f"{NAMES['B' if gain > 0 else 'W']} gains roughly {abs(gain):.0f} points of territory "
                        + ("on" if "side" in name else "at" if name in ("top", "bottom") else "in") + f" the {name}.")
    return {"style": STYLES[style]["about"], "moves": moves, "text": text, "score": s1, "cost": cost}
