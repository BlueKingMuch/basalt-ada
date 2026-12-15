"""Opt-in dual-GPU HTTP test. Give the server its normal --gpu order and pack arguments."""
import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urljoin
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MODEL = "peer-test"
PROMPT = "Write a numbered list of the squares and cubes of all integers from 1 to 1000, one per line."


def until(check, timeout=300):
    deadline = time.monotonic() + timeout
    while not (value := check()):
        if time.monotonic() > deadline:
            raise TimeoutError(check)
        time.sleep(0.05)
    return value


class Run:
    def __init__(self, path, port):
        self.path = path
        self.base = f"http://127.0.0.1:{port}/v1/"
        self.start = time.monotonic()

    def record(self, **row):
        row["time"] = time.monotonic() - self.start
        row["offset"] = self.log.stat().st_size
        with (self.path / "events.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
        if "streams" in row:
            del row["streams"]
        print(json.dumps(row), flush=True)

    def send(self, route, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(urljoin(self.base, route), data=data, headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=600)

    def http(self, route, body=None):
        with self.send(route, body) as response:
            assert response.status == 200
            return json.load(response)

    def status(self):
        return self.http("peers")["peers"][0]

    def change(self, action, uuid, **options):
        before = time.monotonic()
        result = self.http("peers", dict(action=action, uuid=uuid, **options))
        ms = 1000 * (time.monotonic() - before)
        assert result["changed"], result
        peer = result["peers"][0]
        self.record(action=action, ms=ms, **peer)
        assert peer["uuid"] == uuid
        return peer, ms

    def stream(self, text, count, barrier, started):
        body = dict(model=MODEL, temperature=0, seed=177, max_tokens=count, stream=True,
                    chat_template_kwargs={"enable_thinking": False}, messages=[dict(role="user", content=text)])
        points, content = [], []
        timings = usage = finish = None
        barrier.wait(timeout=30)
        begin = time.monotonic()
        with self.send("chat/completions", body) as response:
            assert response.status == 200 and "text/event-stream" in response.headers["Content-Type"]
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                value = line[5:].strip()
                if value == b"[DONE]":
                    break
                msg = json.loads(value)
                assert "error" not in msg, msg
                timings = msg.get("timings") or timings
                usage = msg.get("usage") or usage
                for choice in msg["choices"]:
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta", {})
                    fragment = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                    if fragment:
                        points.append(time.monotonic() - self.start)
                        content.append(fragment)
                        started.set()
            else:
                raise RuntimeError("stream closed before [DONE]")
        assert content and usage and timings and finish in ("length", "stop"), (usage, finish, timings)
        return dict(start=begin - self.start, end=time.monotonic() - self.start, points=points, finish=finish,
                    sha=hashlib.sha256("".join(content).encode()).hexdigest(), usage=usage, timings=timings)

    def group(self, tag, c, change=None, prompt=PROMPT, count=96):
        barrier = threading.Barrier(c)
        events = [threading.Event() for _ in range(c)]
        with concurrent.futures.ThreadPoolExecutor(c) as pool:
            jobs = [pool.submit(self.stream, f"[{tag} {i}] {prompt}", count, barrier, ev) for i, ev in enumerate(events)]
            if change:
                for job, ev in zip(jobs, events):
                    if not ev.wait(timeout=60):
                        raise RuntimeError(job.result())
                assert all(not job.done() for job in jobs)
                begin = time.monotonic() - self.start
                change()
                end = time.monotonic() - self.start
            rows = [job.result() for job in jobs]
        if change:
            gaps = []
            for row in rows:
                points = row["points"]
                assert points[0] <= begin and points[-1] > end, (points, begin, end)
                gaps.append(next(x for x in points if x > end) - max(x for x in points if x <= begin))
            self.record(c=c, transition=tag, largest_bracketing_gap_ms=max(gaps) * 1000)
        tokens = sum(row["usage"]["completion_tokens"] for row in rows)
        wall = max(row["end"] for row in rows) - min(row["start"] for row in rows)
        self.record(c=c, phase=tag, tokens=tokens, http_tps=tokens / wall, streams=rows)
        return rows

    def filled(self):
        def step():
            p = self.status()
            self.record(action="progress", **p)
            assert p["state"] in ("filling", "active")
            assert p["expert_slots"] == p["resident_experts"] + p["pending_experts"]
            return p["state"] == "active" and not p["pending_experts"] and p["resident_experts"] > 0
        until(step)

    def pools(self):
        text = self.log.read_text(errors="replace")
        pairs = re.findall(r"pool pos=.*?ok=(\d+).*?drift=(-?\d+)", text)
        assert pairs and all(pair == ("1", "0") for pair in pairs), set(pairs)
        self.record(pools=len(pairs), drift=0)
        return text


@contextlib.contextmanager
def serve(path, args, extra, replay=False):
    path.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    run = Run(path, port)
    cmd = [sys.executable, "-B", "-u", "-m", "serve.server", "--host", "127.0.0.1", "--port", str(port),
           "--engine-bin", args.engine, "--model", args.model, "--alias", MODEL, "--request-lines",
           "--max-running", "16", "--idle-unload", "0", "--prompt-cache", "0", *extra]
    cmd += ["--exp", "resource_trace=1,concur9_logit_hash=1", "--reproducible"] if replay else ["--exp", "resource_trace=1"]
    print(cmd, flush=True)
    env = dict(os.environ, HOME=str(path), XDG_CACHE_HOME=str(path / ".cache"))
    server = path / "server.log"
    with server.open("w") as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env)
        try:
            def ready():
                text = server.read_text(errors="replace")
                if proc.poll() is not None:
                    raise RuntimeError(text[-2000:])
                return re.search(r"weights\s+loaded, ctx=", text)
            until(ready)
            run.log = next((path / ".cache/basalt").glob("*/engine.log"))
            yield run
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def live(run, args):
    initial = run.status()
    uuid = initial["uuid"]
    assert not args.uuid or uuid == args.uuid
    assert initial["state"] == "active"
    run.record(action="initial", **initial)
    for c in (8, 1):
        run.group("active", c)
        initial = run.status()

        def drain():
            p, _ = run.change("drain", uuid)
            assert p["state"] == "drained" and not p["expert_slots"] and not p["expert_cache_mib"]
            assert p["vram_free_mib"] - initial["vram_free_mib"] >= args.min_released_mib
            assert p["vram_free_mib"] >= args.min_free_mib

        run.group("drain", c, drain)
        assert not run.http("peers", dict(action="drain", device=initial["device"]))["changed"]
        run.group("drained", c)
        if c == 8:
            rows = run.group("long", 1, prompt="Read these entries. " + " Test entry." * 1800 + PROMPT, count=16)
            assert rows[0]["usage"]["prompt_tokens"] > 3000
        assert run.status()["vram_free_mib"] >= args.min_free_mib

        def attach():
            p, ms = run.change("attach", uuid)
            assert ms < 1000 and p["state"] == "filling" and p["pending_experts"] > 0

        run.group("attach", c, attach)
        run.filled()
        assert not run.http("peers", dict(action="attach", pci_bus_id=initial["pci_bus_id"]))["changed"]
        run.group("recovered", c, count=160)
        run.pools()
    run.change("drain", uuid)
    p, _ = run.change("attach", uuid, reserve_mib=initial["reserve_mib"] * 2)
    assert p["state"] == "filling" and 0 < p["expert_slots"] < initial["expert_slots"]
    p, ms = run.change("drain", uuid)
    assert ms < 1000 and p["vram_free_mib"] >= args.min_free_mib
    run.change("attach", uuid)
    until(lambda: 0 < run.status()["resident_experts"])
    assert run.status()["state"] == "filling"
    p, ms = run.change("drain", uuid)
    assert ms < 1000 and p["vram_free_mib"] >= args.min_free_mib
    text = run.pools()
    counts = [int(n) for n in re.findall(r"basalt peer: CUDA\d+ drained .*first_peer_entries=(\d+)", text)]
    assert len(counts) >= 3 and counts[2] > counts[1] > counts[0] > 0, counts
    run.record(peer_hits=counts)
    run.http("unload", {})
    assert run.http("peers")["peers"] == []
    run.http("load", {})
    p = run.status()
    assert p["state"] == "drained" and p["vram_free_mib"] >= args.min_free_mib
    assert "peer tiers start drained" in run.log.read_text(errors="replace")
    run.record(action="reloaded", **p)
    run.group("cold-drained", 1, count=16)
    run.change("attach", uuid)
    run.filled()
    run.group("cold-recovered", 8, count=32)
    run.pools()


def replay(run, interrupt):
    uuid = run.status()["uuid"]
    result = []
    for phase in ("before", "drain", "attach"):
        if phase != "before":
            p, _ = run.change(phase, uuid)
            assert p["state"] == ("drained" if phase == "drain" else "active")
        start = run.log.stat().st_size
        row = run.group(phase, 1)[0]
        block = run.log.read_bytes()[start:].decode(errors="replace")
        hashes = re.findall(r"LH \d+ (\d+) (\w+)", block)
        result.append((row["sha"], hashes))
        assert len(hashes) >= row["usage"]["completion_tokens"], (len(hashes), row["usage"])
    if interrupt:
        # Force more than one physical chunk in a single solo admission.
        start = run.log.stat().st_size
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(run.group, "interrupt", 1, None, " Test entry." * 1200 + PROMPT, 16)
            def reading():
                return any(s["state"] == "prefill" and 0 < (s.get("prefill_done") or 0) < s["prompt_tokens"]
                           for s in run.http("/slots"))

            until(lambda: reading() or future.done())
            assert not future.done()
            run.change("drain", uuid)
            assert not future.done()
            rows = future.result()
        assert rows[0]["usage"]["prompt_tokens"] > 3000
        part = run.log.read_bytes()[start:].decode(errors="replace")
        before, after = part.split("basalt peer: CUDA", 1)
        assert "pool pos=0 " in before and re.search(r"pool pos=[1-9]\d* ", after)
    run.pools()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("--uuid")
    parser.add_argument("--min-released-mib", type=int, default=1)
    parser.add_argument("--min-free-mib", type=int, default=1)
    args, extra = parser.parse_known_args()
    base = Path(tempfile.mkdtemp(prefix="peer-live-", dir=Path.cwd()))
    print(f"Logs in {base}", flush=True)
    with serve(base / "stream", args, extra) as run:
        live(run, args)
    if "--prefill" in extra:
        extra[extra.index("--prefill") + 1] = "256"
    else:
        extra += ["--prefill", "256"]
    with serve(base / "one", args, extra, replay=True) as run:
        first = replay(run, False)
    with serve(base / "two", args, extra, replay=True) as run:
        second = replay(run, True)
    assert first == second, "different output or accepted logits across identical peer transitions"
    print("Identical streaming output and logits", sum(len(h) for _, h in first), flush=True)


if __name__ == "__main__":
    main()
