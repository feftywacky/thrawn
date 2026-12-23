#!/usr/bin/env python3
"""Plays search experiments with fastchess on any number of machines, steered by one file in the repository.

    screen.py start SHARD HOURS | wait SECONDS | status

A machine plays whatever tools/screen_plan.json says on the branch it follows, and looks again every few minutes, so
pushing a new plan redirects every machine. A plan is one of

  switches  The tuning build (make TUNE=1) of "commit" carries every candidate change as a switch (src/switches.h). A
            game pair takes one opening and gives one side a random half of the switches and the other side exactly the
            other half, so every pair compares each switch being on with it being off, and one run measures all of them
            at the precision a match of its own would give each. "on" are held on for both sides, "off" left out.
  match     The normal build of "commit" with the options "a" against that of "base" with the options "b".

Pair `n` of shard `s` has the number s * 100000 + n, and that number alone decides its opening and its switches, so a
result line only lists scores: one digit per pair, 0 to 4, twice the points of the first side (the drawn half of the
switches, or "commit").
"""
import json, os, random, re, subprocess, sys, threading, time, traceback, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
W = os.path.expanduser("~/screen")
BRANCH = "claude/magical-ritchie-ys7gip"
SLOTS = os.cpu_count() or 4
FASTCHESS = f"{W}/fc/fastchess"
ARCH = "avx512" if "avx512_vnni" in open("/proc/cpuinfo").read() else "avx2"


def sh(command):
    for attempt in range(4):
        if subprocess.run(command, shell=True, stdin=subprocess.DEVNULL).returncode == 0: return
        time.sleep(5 * 2 ** attempt)
    raise RuntimeError(command)


def book(): return [l for l in open(f"{HERE}/cloud_match_openings.txt").read().split("\n") if l.strip()]


def fetch_plan():
    sh(f"git -C {ROOT} fetch -q origin {BRANCH}")
    return json.loads(subprocess.check_output(["git", "-C", ROOT, "show", "FETCH_HEAD:tools/screen_plan.json"], text=True))


def build(commit, tune):
    """Path of the engine built from `commit`."""
    name = f"thrawn-{commit[:12]}{'-tune' if tune else ''}"
    if not os.path.exists(f"{W}/{name}"):
        source = f"{W}/src-{name}"
        if not os.path.isdir(source):
            sh(f"git init -q {source}")
        sh(f"cd {source} && git fetch -q --depth 1 https://github.com/feftywacky/thrawn {commit} && git checkout -q -f FETCH_HEAD")
        sh(f"make -C {source} -j{SLOTS} {'TUNE=1' if tune else ''} ARCH=x86-64-{ARCH} BUILD_DIR={W}/new OUTPUT_NAME={name} > {W}/{name}.log 2>&1")
        os.replace(f"{W}/new/{name}", f"{W}/{name}")
    return f"{W}/{name}"


def build_fastchess():
    if not os.path.exists(FASTCHESS):
        if not os.path.isdir(f"{W}/fc"): sh(f"git init -q {W}/fc")
        sh(f"cd {W}/fc && git fetch -q --depth 1 https://github.com/Disservin/fastchess refs/tags/v1.8.3-alpha && git checkout -q -f FETCH_HEAD")
        sh(f"make -C {W}/fc -j{SLOTS} > {W}/fc.log 2>&1")


def switches(engine, plan):
    out = subprocess.run([engine], input="uci\nquit\n", capture_output=True, text=True, timeout=60).stdout
    names = re.findall(r"option name (Sw\w+)", out)
    held = set(plan.get("on", [])) | set(plan.get("off", []))
    assert held <= set(names), held - set(names)
    return [n for n in names if n not in held]


def draw(plan, pair, names):
    """(opening number, the switches of the first side) of a pair; the other side has the rest of `names`."""
    rng = random.Random(f"{plan['id']}/{pair}")
    return rng.randrange(10 ** 9), [n for n in names if rng.random() < 0.5]


def sides(plan):
    """What the pairs of a plan are played with: a function from a pair's number to its opening and its two sides."""
    lines = book()
    if plan["mode"] == "match":
        a, b = build(plan["commit"], plan.get("tune", False)), build(plan["base"], plan.get("tune", False))
        return lambda pair: (lines[draw(plan, pair, [])[0] % len(lines)], (a, plan.get("a", {})), (b, plan.get("b", {})))
    engine = build(plan["commit"], True); names = switches(engine, plan); on = plan.get("on", [])
    def choose(pair):
        opening, first = draw(plan, pair, names)
        return (lines[opening % len(lines)], (engine, {n: 1 for n in [*on, *first]}),
                (engine, {n: 1 for n in [*on, *(n for n in names if n not in first)]}))
    return choose


def play(plan, pair, opening, first, second):
    """(twice the points of the first side over the pair, abnormal endings)."""
    folder = f"{W}/game{pair}"; os.makedirs(folder, exist_ok=True)
    open(f"{folder}/opening.epd", "w").write(opening + "\n")
    def side(name, engine, options): return ["-engine", f"cmd={engine}", f"name={name}", *(f"option.{k}={v}" for k, v in options.items())]
    command = [FASTCHESS, *side("A", *first), *side("B", *second), "-each", f"tc={plan['tc']}", "timemargin=200", "option.Threads=1",
               f"option.Hash={plan['hash']}", "-openings", "file=opening.epd", "format=epd", "order=sequential", "-rounds", "1", "-games", "2",
               "-repeat", "-concurrency", "1", "-resign", "movecount=3", "score=400", "twosided=true",
               "-draw", "movenumber=34", "movecount=8", "score=10", "-recover"]
    out = subprocess.run(command, capture_output=True, text=True, timeout=3600, cwd=folder, stdin=subprocess.DEVNULL).stdout
    subprocess.run(["rm", "-rf", folder])
    ends = re.findall(r"Finished game \d+ \((\w) vs \w\): (\S+) \{(.*?)\}", out)
    if len(ends) != 2: raise RuntimeError(out[-600:])
    points = sum(1 if r == "1/2-1/2" else 2 * ((r == "1-0") == (white == "A")) for white, r, _ in ends)
    return points, [e for _, _, e in ends if re.search(r"time|disconnect|illegal|stall|crash|abandon", e, re.I)]


def results_path(plan_id, shard): return f"{W}/results-{plan_id}-{shard}.json"


def load(plan_id, shard):
    path = results_path(plan_id, shard)
    return json.load(open(path)) if os.path.exists(path) else {"pairs": {}, "odd": {}}


def serve(shard, hours):
    end = time.time() + 3600 * hours; build_fastchess()
    plan = fetch_plan()
    while time.time() < end:
        state = load(plan["id"], shard); lock = threading.Lock(); changed = threading.Event()
        following = max([int(k) for k in state["pairs"]], default=-1) + 1
        open(f"{W}/playing", "w").write(str(plan["id"]))
        choose = sides(plan); limit = plan.get("pairs") or 10 ** 9
        def slot():
            nonlocal following
            while time.time() < end and not changed.is_set():
                with lock:
                    if following >= limit: return
                    n = following; following += 1
                pair = shard * 100000 + n
                try: points, odd = play(plan, pair, *choose(pair))
                except Exception as e: points, odd = None, [repr(e)[-300:]]; time.sleep(5)
                with lock:
                    if points is not None: state["pairs"][str(n)] = points
                    if odd: state["odd"][str(n)] = odd
                    path = results_path(plan["id"], shard)
                    json.dump(state, open(path + ".new", "w")); os.replace(path + ".new", path)
        threads = [threading.Thread(target=slot) for _ in range(SLOTS)]
        for t in threads: t.start(); time.sleep(2)
        latest = plan
        while time.time() < end and latest == plan:
            time.sleep(150)
            try: latest = fetch_plan()
            except Exception: traceback.print_exc()
        changed.set()
        for t in threads: t.join()
        plan = latest


def working(): return subprocess.run(["pgrep", "-f", "screen.py serve"], capture_output=True).returncode == 0


def status():
    shard = int(open(f"{W}/shard").read())
    current = int(open(f"{W}/playing").read()) if os.path.exists(f"{W}/playing") else 0
    for plan_id in range(max(1, current - 1), current + 1):
        state = load(plan_id, shard); pairs = {int(k): v for k, v in state["pairs"].items()}
        text = "".join(str(pairs.get(i, ".")) for i in range(max(pairs, default=-1) + 1))
        odd = sum(len(v) for v in state["odd"].values())
        print(f"RESULT plan={plan_id} shard={shard} pairs={len(pairs)} odd={odd}{list(state['odd'].items())[:2] if odd else ''} "
              f"crc={zlib.crc32(text.encode()):08x} scores={text}", flush=True)
    print(f"cpus={SLOTS} {ARCH} " + ("STILL RUNNING" if working() else "NOT RUNNING, last log: " + open(f"{W}/serve.log").read()[-1500:]), flush=True)


def start(shard, hours):
    if working(): return status()
    os.makedirs(W, exist_ok=True); open(f"{W}/shard", "w").write(str(shard))
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "serve", str(shard), str(hours)], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=open(f"{W}/serve.log", "a"), stderr=subprocess.STDOUT)
    time.sleep(5); status()


def wait(seconds):
    end = time.time() + seconds
    while time.time() < end and working(): time.sleep(5)
    status()


if __name__ == "__main__":
    a = sys.argv[1:]
    {"start": lambda: start(int(a[1]), float(a[2])), "serve": lambda: serve(int(a[1]), float(a[2])),
     "wait": lambda: wait(int(a[1])), "status": status}[a[0]]()
