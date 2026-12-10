#!/usr/bin/env python3
"""SPSA tuning of Thrawn's search constants with fastchess.

Needs a tuning build of the engine (`make TUNE=1`), which lists its tunable
constants as UCI spin options, and fastchess.

    tools/spsa.py --engine build/thrawn-tune --fastchess ../fastchess/fastchess \
        --book book.epd --iterations 1500 --pairs 10 --concurrency 20 --state spsa.json

Each iteration draws a random direction, plays `--pairs` game pairs between
the constants moved a step along it and a step against it, and moves the
constants toward the side that won. Steps and learning rates follow the
schedule fishtest and OpenBench use: the step of a constant ends at a
twentieth of its range, and both decay slowly over the run.

The state file is rewritten after every iteration and a run given an existing
state file continues it, so a machine that is taken away loses one iteration.
Only parameters named in --only (comma-separated, default: all) are moved.
"""
import argparse
import json
import math
import pathlib
import random
import re
import subprocess
import sys
import time

BUILT_IN = {"hash", "threads", "move overhead"}
ALPHA, GAMMA = 0.602, 0.101
LEARNING_RATE_END = 0.002
STEP_FRACTION_END = 1 / 20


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
    """Wins of the `plus` values minus wins of the `minus` values over the pairs."""
    def engine(name, values):
        return ["-engine", f"cmd={args.engine}", f"name={name}", *(f"option.{k}={v}" for k, v in values.items())]

    command = [
        args.fastchess, *engine("plus", plus), *engine("minus", minus),
        "-each", f"tc={args.tc}", f"option.Hash={args.hash}", "option.Threads=1",
        "-openings", f"file={args.book}", "format=epd", "order=random", "-srand", str(seed),
        "-rounds", str(args.pairs), "-games", "2", "-repeat",
        "-concurrency", str(args.concurrency), "-recover",
    ]
    out = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout).stdout
    # fastchess reports from the first engine's point of view; the last block is the final one.
    scores = re.findall(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", out)
    if not scores:
        raise RuntimeError("no result in the fastchess output:\n" + out[-2000:])
    games, wins, losses, draws = map(int, scores[-1])
    return wins - losses, games, draws


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--fastchess", required=True)
    parser.add_argument("--book", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--pairs", type=int, default=10, help="game pairs per iteration")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--tc", default="5+0.05")
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--only", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600, help="seconds allowed to one iteration")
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
        state = {"iteration": 0, "games": 0, "values": {name: float(default) for name, default, _, _ in params}}

    total = args.iterations
    stability = 0.1 * total
    rng = random.Random(args.seed * 1_000_003 + state["iteration"])
    started = time.time()
    for k in range(state["iteration"] + 1, total + 1):
        plus, minus, moves = {}, {}, {}
        for name, _, low, high in params:
            step_end = (high - low) * STEP_FRACTION_END
            step = step_end * total ** GAMMA / k ** GAMMA
            rate_end = LEARNING_RATE_END * step_end ** 2
            rate = rate_end * (stability + total) ** ALPHA / (stability + k) ** ALPHA / step ** 2
            flip = rng.choice((-1, 1))
            value = state["values"][name]
            plus[name] = round(min(high, max(low, value + step * flip)))
            minus[name] = round(min(high, max(low, value - step * flip)))
            moves[name] = (rate * step * flip, low, high)

        result, games, draws = play(args, plus, minus, args.seed * 100_000 + k)
        for name, (move, low, high) in moves.items():
            state["values"][name] = min(high, max(low, state["values"][name] + move * result))
        state["iteration"], state["games"] = k, state["games"] + games
        state_path.write_text(json.dumps(state, indent=1))
        elapsed = time.time() - started
        print(f"iteration {k}/{total}: plus-minus {result:+d} in {games} games ({draws} draws), "
              f"{state['games']} games so far, {elapsed / 60:.1f} min", flush=True)
        if k % 25 == 0 or k == total:
            print("  " + ", ".join(f"{name} {state['values'][name]:.1f}" for name, *_ in params), flush=True)

    print("\nfinal values (default -> tuned):")
    for name, default, _, _ in params:
        print(f"  {name:28} {default:7d} -> {round(state['values'][name]):7d}")


if __name__ == "__main__":
    main()
