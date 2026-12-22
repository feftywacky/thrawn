#!/usr/bin/env python3
"""SPSA tuning of Thrawn's search constants with fastchess.

Needs a tuning build of the engine (`make TUNE=1`), which lists its tunable
constants as UCI spin options, and fastchess.

    tools/spsa.py --engine build/thrawn-tune --fastchess ../fastchess/fastchess \
        --book book.epd --games 20000 --workers 28 --state spsa.json

A batch draws a random direction, plays `--pairs` game pairs between the
constants moved a step along it and a step against it, and moves the constants
toward the side that won. `--workers` batches run at the same time, each with
its own direction and one game at a time, so no core waits for a batch to
finish; a batch starts from the values as they are when it starts and its
result is applied to the values as they are when it ends. The step of a
constant ends at a twentieth of its range; steps and learning rates both decay
slowly.

The state file is rewritten after every batch and a run given an existing
state file continues it, so a machine that is taken away loses the batches in
flight. Only parameters named in --only (comma-separated, default: all) move.
"""
import argparse
import concurrent.futures
import json
import pathlib
import random
import re
import subprocess
import sys
import threading
import time

BUILT_IN = {"hash", "threads", "move overhead"}
ALPHA, GAMMA = 0.602, 0.101
STEP_FRACTION_END = 1 / 20
ATTEMPTS = 3


def tunables(engine):
    """(name, default, min, max) of every spin option of a tuning build."""
    out = subprocess.run([engine], input="uci\nquit\n", capture_output=True, text=True, timeout=30).stdout
    found = []
    for line in out.splitlines():
        match = re.match(r"option name (.+) type spin default (-?\d+) min (-?\d+) max (-?\d+)", line)
        if match and match.group(1).lower() not in BUILT_IN:
            found.append((match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4))))
    return found


def play(args, plus, minus, seed):
    """(wins of `plus` minus wins of `minus`, games, draws) over one batch."""
    def engine(name, values):
        return ["-engine", f"cmd={args.engine}", f"name={name}", *(f"option.{k}={v}" for k, v in values.items())]

    command = [
        args.fastchess, *engine("plus", plus), *engine("minus", minus),
        "-each", f"tc={args.tc}", f"option.Hash={args.hash}", "option.Threads=1",
        "-openings", f"file={args.book}", "format=epd", "order=random", "-srand", str(seed),
        "-rounds", str(args.pairs), "-games", "2", "-repeat", "-concurrency", "1", "-recover",
    ]
    out = ""
    for _ in range(ATTEMPTS):
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout).stdout
        except subprocess.TimeoutExpired:
            out = "timed out"
            continue
        # fastchess reports from the first engine's point of view; the last block is the final one.
        scores = re.findall(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", out)
        if scores and int(scores[-1][0]) == 2 * args.pairs:
            games, wins, losses, draws = map(int, scores[-1])
            return wins - losses, games, draws
    raise RuntimeError("no complete result from fastchess:\n" + out[-2000:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--fastchess", required=True)
    parser.add_argument("--book", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--games", type=int, default=20000, help="games in the whole run")
    parser.add_argument("--pairs", type=int, default=2, help="game pairs per batch")
    parser.add_argument("--workers", type=int, default=2, help="batches played at the same time")
    parser.add_argument("--tc", default="5+0.05")
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--only", default="")
    parser.add_argument("--learning-rate", type=float, default=0.002,
                        help="final learning rate; higher moves faster and noisier")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds allowed to one batch")
    parser.add_argument("--report", type=int, default=100, help="batches between printed lines")
    args = parser.parse_args()

    chosen = {name.strip().lower() for name in args.only.split(",") if name.strip()}
    params = [p for p in tunables(args.engine) if not chosen or p[0].lower() in chosen]
    if not params:
        sys.exit("the engine lists no tunable options: is it a TUNE=1 build?")

    state_path = pathlib.Path(args.state)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if set(state["values"]) != {p[0] for p in params}:
            sys.exit("the state file is for another set of parameters")
    else:
        state = {"batches": 0, "games": 0, "values": {name: float(default) for name, default, _, _ in params}}

    total = max(1, args.games // (2 * args.pairs))
    stability = 0.1 * total
    lock = threading.Lock()
    rng = random.Random(args.seed * 1_000_003 + state["batches"])
    issued = state["batches"]
    started = time.time()
    window = {"games": 0, "draws": 0}

    def batch():
        nonlocal issued
        with lock:
            if issued >= total:
                return False
            issued += 1
            k = issued
            plus, minus, moves = {}, {}, {}
            for name, _, low, high in params:
                step_end = (high - low) * STEP_FRACTION_END
                step = step_end * total ** GAMMA / k ** GAMMA
                rate_end = args.learning_rate * step_end ** 2
                rate = rate_end * (stability + total) ** ALPHA / (stability + k) ** ALPHA / step ** 2
                flip = rng.choice((-1, 1))
                value = state["values"][name]
                plus[name] = round(min(high, max(low, value + step * flip)))
                minus[name] = round(min(high, max(low, value - step * flip)))
                moves[name] = (rate * step * flip, low, high)

        result, games, draws = play(args, plus, minus, args.seed * 10_000_000 + k)

        with lock:
            for name, (move, low, high) in moves.items():
                state["values"][name] = min(high, max(low, state["values"][name] + move * result))
            state["batches"] += 1
            state["games"] += games
            # Replaced in one step, so a reader never sees half a file.
            partial = state_path.with_suffix(".tmp")
            partial.write_text(json.dumps(state, indent=1))
            partial.replace(state_path)
            window["games"] += games
            window["draws"] += draws
            if state["batches"] % args.report == 0 or state["batches"] == total:
                minutes = (time.time() - started) / 60
                print(f"batch {state['batches']}/{total}: {state['games']} games, "
                      f"{100 * window['draws'] / max(1, window['games']):.0f}% draws lately, {minutes:.1f} min", flush=True)
                print("  " + ", ".join(f"{name} {state['values'][name]:.1f}" for name, *_ in params), flush=True)
                window.update(games=0, draws=0)
        return True

    def worker():
        while batch():
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in [pool.submit(worker) for _ in range(args.workers)]:
            future.result()

    print("\nfinal values (default -> tuned):")
    for name, default, _, _ in params:
        print(f"  {name:28} {default:7d} -> {round(state['values'][name]):7d}")


if __name__ == "__main__":
    main()
