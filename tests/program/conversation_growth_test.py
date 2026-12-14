#!/usr/bin/env python3
"""Exercise the serving admission limit, RAM eviction and SSD resume on an offloaded pack."""
from pathlib import Path
import re
import sys
import tempfile

from conversation_restore_test import Engine, default_fixtures, fixture


def run(eng, prompt, output):
    eng.send(f"BGEN 0 {output} {','.join(map(str, prompt))}")
    reused, emitted = 0, []
    while True:
        line = eng.read()
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "REUSED":
            reused = int(fields[1])
        elif fields[0] == "BT":
            emitted.extend(map(int, fields[2:]))
        elif fields[0] == "T":
            emitted.append(int(fields[1]))
        elif fields[0] == "BDONE" or (fields[0] == "BADM" and fields[2] == "0"):
            if not emitted:
                raise RuntimeError(f"admission failed at {len(prompt)} rows, {line}")
            print(f"prompt={len(prompt)} reply={len(emitted)} reused={reused}", flush=True)
            return reused, emitted


def concurrent_growth(eng, prompt, full):
    # Keep slot 1 decoding while slot 0 grows to the last extent. An
    # admission that must wait is retried once its competitor finishes,
    # just as in the server. Neither request may be dropped.
    reply = 128
    other = [3000] + prompt[1:len(full) + 1 - reply]
    jobs = {1: (other, reply), 0: (full, 1)}
    live, done = set(), set()
    offset = Path(eng.log.name).stat().st_size
    pending = list(jobs)
    admitting = False
    waiting = False
    while pending or live:
        if pending and not admitting and not waiting:
            b = pending[0]
            ids, count = jobs[b]
            eng.send(f"BGEN {b} {count} {','.join(map(str, ids))}")
            admitting = True
        f = eng.read().split()
        if not f:
            continue
        if f[0] == "BADM":
            assert admitting and int(f[1]) == pending[0] and f[2] != "0", f
            live.add(pending.pop(0))
            admitting = False
        elif f[0] == "BWAIT":
            assert live and admitting, f
            admitting, waiting = False, True
        elif f[0] == "BDONE":
            waiting = False
            assert int(f[2]) > 0, f
            live.remove(int(f[1]))
            done.add(int(f[1]))
    trace = Path(eng.log.name).read_bytes()[offset:].decode(errors="replace")
    assert done == set(jobs)
    assert re.search(r"interleaved=1|sample phase=decode slots=2|KV pool: a request .* waits|swapped out", trace)
    print(f"concurrent prompts={len(other)},{len(full)} finished={sorted(done)}", flush=True)


def test(engine, model, extra):
    context, running, slots = 262144, 2, 1
    base = fixture(default_fixtures(model), "prose")
    prompt = (base * (context // len(base) + 1))[:context]
    # The arena indexes conversations from two extents. Distinguish the very
    # first token so even a common-root hit cannot satisfy these assertions.
    histories = [[i + 1000] + prompt[:1024] for i in range(2 * (running + slots) ** 2)]
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="kv-growth-") as tmp:
        log = Path.cwd() / "conversation_growth.log"
        cmd = [engine, "--model", model, "--serve", "--max-running", str(running),
               "--max-context", str(context), "--prompt-cache", "4", "--conversation-cache-mib", "2048",
               "--conversation-cache-slots", str(slots), "--conversation-cache-min-tokens", "0",
               "--kv-ssd-path", tmp, "--kv-ssd-gb", "8", "--kv-ssd-extent-cells", "256",
               "--exp", "resource_trace=1", "--stall-seconds", "900", *extra]
        print(cmd, flush=True)
        eng = Engine(cmd, log)
        try:
            for i, ids in enumerate(histories):
                _, reply = run(eng, ids, 32)
                histories[i] = ids + reply + base[:16]
            for i in (-2, 0):
                offset = log.stat().st_size
                reused, _ = run(eng, histories[i], 256)
                trace = log.read_bytes()[offset:].decode(errors="replace")
                # The last verify segment can follow the last saved turn.
                # Require the mounted position itself and its original hash.
                assert reused > 0 and f"restore slot=0 pos={reused} " in trace, (i, reused)
                assert ("from disk (kv_ssd)" in trace) == (i == 0), (i, reused)
            # Request::prepare_prompt reserves eight cells beyond the reply.
            # Fill the largest legal request, exercising the last KV extent.
            full = prompt[:context - 8 - 1]
            concurrent_growth(eng, prompt, full)
            for i in range(running + slots):
                run(eng, [2000 + i] + prompt[:1024], 1)
            offset = log.stat().st_size
            reused, _ = run(eng, full, 1)
            trace = log.read_bytes()[offset:].decode(errors="replace")
            assert reused == len(full) - 1 and "from disk (kv_ssd)" in trace, (reused, trace[-800:])
        finally:
            eng.stop()
        text = log.read_text(errors="replace")
        assert f"slot 0 takes {context - 8 - 2} tokens" in text
        assert "conversation cache: restored" in text
        assert re.search(r"(?:from disk|disk hit|disk tier: loaded|loaded .*disk)", text)
        saved = set()
        restored = []
        for op, pos, size, digest, mass in re.findall(
                r"(save|restore) slot=\d+ pos=(\d+) bytes=(\d+) hash=(\w+) mass=([\d.]+)", text):
            key = pos, size, digest, mass
            if op == "save":
                saved.add(key)
            else:
                assert key in saved and float(mass) > 0, key
                restored.append(key)
        assert len(set(restored)) >= 3 and int(restored[-1][0]) == len(full) - 1, restored
        assert not re.search(r"cap_refusals=[1-9]", text)
        pools = re.findall(r"pool pos=.*?ok=(\d+).*?drift=(-?\d+)", text)
        assert pools and set(pools) == {("1", "0")}, set(pools)
        assert not re.search(r"KV pool.*(?:refused|no room)|refused.*KV pool", text, re.I)
        print(f"histories={len(histories)} restores={restored} pools={len(pools)} context={context}")


if __name__ == "__main__":
    test(sys.argv[1], sys.argv[2], sys.argv[3:])
