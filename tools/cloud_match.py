#!/usr/bin/env python3
"""One shard of a 1,000-game match, for a cloud session: Chimaera (50B net, scale 214) with
the SPSA-tuned constants against the v3.3 release, 120+1, one thread, default hash.

    cloud_match.py setup | start SHARD | wait SECONDS | status

A shard is 25 of the 500 openings beside this script, played with both colours; shards 0 to 19 share none.
`start` again after an interruption plays only the openings still missing.
"""
import collections, glob, hashlib, json, os, random, re, struct, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.expanduser("~/match"); os.makedirs(W, exist_ok=True); os.chdir(W)
SHARDS, PAIRS = 20, 25
OPENINGS = os.path.join(HERE, "cloud_match_openings.txt")
def sh(c): subprocess.run(c, shell=True, check=True, stdout=open("setup.log", "a"), stderr=subprocess.STDOUT)
def get(url, name, sha):
    if not os.path.exists(name): sh(f"curl -fsSL --retry 5 -m 300 -o {name} '{url}'")
    assert hashlib.sha256(open(name, "rb").read()).hexdigest().startswith(sha), name
def bench(e):
    o = subprocess.run([e], input="bench\nquit\n", capture_output=True, text=True, timeout=180).stdout
    return re.findall(r"(\d+) nodes (\d+) nps", o)[-1]
def setup():
    # Both engines use the same instruction set. The baseline is the official v3.3 release binary.
    arch = "avx512" if "avx512_vnni" in open("/proc/cpuinfo").read() else "avx2"
    get(f"https://github.com/feftywacky/thrawn/releases/download/v3.3/thrawn-v3.3-linux-x64-{arch}", "thrawn-3.3", {"avx512": "ee3c0b25c4117a60", "avx2": "501d5d8d59597409"}[arch])
    os.chmod("thrawn-3.3", 0o755)
    get("https://raw.githubusercontent.com/feftywacky/thrawn-nnue/aba54e18d03e98820dce8295beda863b09d5119b/results/spsa-10b-s214.json", "spsa.json", "948faa79f0339986")
    for d, url, ref in (("new", "feftywacky/thrawn", "ae58e7eab1123d42d297f14beb945a0fa6b633d2"), ("fc", "Disservin/fastchess", "refs/tags/v1.8.3-alpha")):
        # By commit or tag, not by branch: a branch may be rewritten while the match runs.
        if not os.path.isdir(d): sh(f"git init -q {d} && git -C {d} fetch -q --depth 1 https://github.com/{url} {ref} && git -C {d} checkout -q FETCH_HEAD")
    rev = subprocess.check_output("git -C new rev-parse HEAD", shell=True, text=True)
    assert rev.startswith("ae58e7e"), rev
    # The tuned constants become the compile-time ones; the tuned scale goes into the net's header.
    vals = {k: round(v) for k, v in json.load(open("spsa.json"))["values"].items()}
    names = {n: (i or r, bool(r)) for n, i, r in re.findall(r'\{"(\w+)", (?:nullptr|&(\w+)), (?:nullptr|&(\w+)),', open("new/src/tune.cpp").read())}
    assert set(names) == set(vals)
    sh("git -C new checkout -q -- src/constants.h")
    c = open("new/src/constants.h").read()
    for n, v in vals.items():
        if n == "EvalScalePercent": continue
        c, k = re.subn(rf"(TUNABLE \w+ {names[n][0]} = )[-\d.]+;", rf"\g<1>{v / 100 if names[n][1] else v};", c)
        assert k == 1, n
    open("new/src/constants.h", "w").write(c)
    net = bytearray(open("new/nn/chimaera-50b-s214.nnue", "rb").read())
    assert struct.unpack_from("<i", net, 36)[0] == 214
    struct.pack_into("<i", net, 36, round(214 * vals["EvalScalePercent"] / 100)); open("tuned.nnue", "wb").write(net)
    ps = [subprocess.Popen(f"make -C {d} -j2 {a} > {d}.log 2>&1", shell=True) for d, a in (
        ("new", f"ARCH=x86-64-{arch} NNUE_FILE={W}/tuned.nnue BUILD_DIR={W} OUTPUT_NAME=chimaera-tuned"),
        ("fc", ""))]
    assert not any([p.wait() for p in ps]), "build failed"
    a, b = bench("./chimaera-tuned"), bench("./thrawn-3.3")
    print("SETUP cpus", os.cpu_count(), arch, "bench new", *a, "base", *b)
    assert (a[0], b[0]) == ("2221752", "2091576"), "bench mismatch"
    print("SETUP OK")
def openings(s):
    return open(OPENINGS).read().split("\n")[s * PAIRS:(s + 1) * PAIRS]
def key(fen): return " ".join(fen.split()[:4])
def results():
    s = int(open("shard").read()); index = {key(f): i for i, f in enumerate(openings(s))}
    pairs, term, plies = collections.defaultdict(dict), collections.Counter(), 0
    for f in sorted(glob.glob("games*.pgn")):
        for g in re.split(r"(?=\[Event )", open(f).read()):
            t = dict(re.findall(r'\[(\w+) "(.*)"\]', g))
            if t.get("Result") not in ("1-0", "0-1", "1/2-1/2"): continue
            white = t["White"] == "new"
            p = "d" if t["Result"][1] == "/" else "w" if (t["Result"] == "1-0") == white else "l"
            i = index[key(t["FEN"])]
            if white in pairs[i]: continue
            pairs[i][white] = p; term[t.get("Termination")] += 1; plies += int(t.get("PlyCount", 0))
    return s, pairs, term, plies
def status():
    s, pairs, term, plies = results()
    # per opening: result as White then as Black, from the new engine's side; '-' = not played
    text = " ".join(f"{i}:{p.get(True, '-')}{p.get(False, '-')}" for i, p in sorted(pairs.items()))
    n = sum(term.values()); c = collections.Counter("".join("".join(p.values()) for p in pairs.values()))
    live = subprocess.run(["pgrep", "-x", "fastchess"], capture_output=True).returncode == 0
    print(f"RESULT shard={s} games={n}/{2 * PAIRS} W={c['w']} L={c['l']} D={c['d']} plies={plies} term={dict(term)} running={live} pairs=[{text}]", flush=True)
    return n, live
def start(s):
    assert subprocess.run(["pgrep", "-x", "fastchess"], capture_output=True).returncode, "already running"
    open("shard", "w").write(str(s))
    done = {i for i, p in results()[1].items() if len(p) == 2}
    todo = [f for i, f in enumerate(openings(s)) if i not in done]
    k = len(glob.glob("games*.pgn")); open(f"open{k}.epd", "w").write("\n".join(todo) + "\n")
    cmd = (f"fc/fastchess -engine cmd={W}/chimaera-tuned name=new -engine cmd={W}/thrawn-3.3 name=base -each tc=120+1 option.Threads=1 "
           f"-openings file=open{k}.epd format=epd order=sequential -rounds {len(todo)} -games 2 -repeat -concurrency {os.cpu_count()} "
           f"-resign movecount=3 score=400 twosided=true -recover -pgnout file=games{k}.pgn").split()
    subprocess.Popen(cmd, stdout=open(f"fc{k}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(5); status()
def wait(sec):
    end = time.time() + sec
    while time.time() < end and subprocess.run(["pgrep", "-x", "fastchess"], capture_output=True).returncode == 0: time.sleep(5)
    status()
if __name__ == "__main__":
    a = sys.argv[1:]
    {"setup": setup, "start": lambda: start(int(a[1])), "wait": lambda: wait(int(a[1])), "status": status}[a[0]]()
