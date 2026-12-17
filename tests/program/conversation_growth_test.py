#!/usr/bin/env python3
"""Exercise the serving admission limit, RAM eviction and SSD resume on an offloaded pack."""
from pathlib import Path
import os
import re
import struct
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
        assert fields[0] != "BWAIT" and (fields[0] != "BDONE" or fields[3] in ("length", "stop")), fields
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
            assert int(f[2]) > 0 and f[3] in ("length", "stop"), f
            live.remove(int(f[1]))
            done.add(int(f[1]))
    trace = Path(eng.log.name).read_bytes()[offset:].decode(errors="replace")
    assert done == set(jobs)
    assert re.search(r"interleaved=1|sample phase=decode slots=2|KV pool: a request .* waits|preempted at", trace)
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


def preemption(engine):
    with tempfile.TemporaryDirectory(prefix="kv-ssd-preemption-") as tmp:
        image = Path(tmp) / "row.bin"
        image.write_bytes(struct.pack("<5if", 0x31455653, 1, 1, 1, 1, 37.0))
        for tier in range(4):
            preempt_pairs(engine, tier, image)


def preempt_pairs(engine, tier, image):
    # The small pool exercises replay and both admission orders. The larger one holds a
    # single full-context request. A snapshot of its longer prompts exceeds the RAM cache.
    cmd = [engine] + ([str(tier)] if tier else [])
    if tier == 3:
        cmd.append(str(image.parent / "arena"))
    eng = Engine(cmd, Path.cwd() / f"kv_preemption_{tier}.log")
    try:
        for i in range(12 if tier else 16):
            first, second = [(23, 44), (44, 23), (25, 26)][i % 3]
            jobs = {0: ([i + 1] * first, 10), 1: ([i + 2] * second, 10)}
            if tier:
                jobs = {0: ([i + 1] * (550 + i), 14), 1: ([i + 31] * 1002, 14)}
                if i % 2 == 0:
                    jobs[0][0][2] = 200
                jobs[1][0][2] = 200
            def command(b):
                ids, n = jobs[b]
                prefix = f"BGENI {b} {n} {image}" if 200 in ids else f"BGEN {b} {n}"
                return f"{prefix} {','.join(map(str, ids))}"
            eng.send(command(0) + "\n" + command(1))
            replies = {0: [], 1: []}
            done, active, wait = set(), set(), []
            while len(done) < 2:
                f = eng.read().split()
                if not f or f[0] not in ("BADM", "BWAIT", "BT", "BDONE"):
                    continue
                b = int(f[1])
                if f[0] == "BADM":
                    assert f[2] != "0", f
                    active.add(b)
                elif f[0] == "BWAIT":
                    assert active and b not in active
                    wait.append(b)
                elif f[0] == "BT":
                    replies[b].extend(map(int, f[2:]))
                else:
                    assert f[3] == "length" and int(f[2]) == jobs[b][1], f
                    done.add(b)
                    active.remove(b)
                    if wait:
                        eng.send(command(wait.pop()))
            for b, (ids, n) in jobs.items():
                ids = [37 if t == 200 else t for t in ids]
                expected = []
                for _ in range(n):
                    expected.append(sum(ids + expected) % 127 + 1)
                assert replies[b] == expected, (i, b, replies[b], expected)
    finally:
        eng.stop()
    assert eng.p.returncode == 0
    trace = Path(eng.log.name).read_text(errors="replace")
    assert trace.count("preempted at") == trace.count("resumes at") > 0
    assert not re.search(r"the KV pool (had|has) no room", trace)
    if tier:
        assert "replay on return" not in trace
        where = "its cells on SSD" if tier == 3 else "its cells in RAM"
        assert trace.count(where) >= 12, trace[-2000:]
        print(f"tier {tier}: 24 complete replies with text and image snapshots, {where}")
    else:
        assert "replay on return" in trace and "its cells in RAM" in trace and "waits for slot" in trace
        print("32 complete replies with RAM swap, token replay and BWAIT")


def pressure(engine, model, tiers, extra):
    context = 8192
    base = fixture(default_fixtures(model), "prose")
    prompt = (base * (context // len(base) + 1))[:context]
    # The runner can reserve a share of the actual card for this test
    # without changing the full-context test's load configuration.
    reserve = os.environ.get("BASALT_TEST_VRAM_RESERVE_MIB")
    if reserve:
        if "--vram-reserve-mib" in extra:
            extra[extra.index("--vram-reserve-mib") + 1] = reserve
        else:
            extra.extend(["--vram-reserve-mib", reserve])
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="kv-pressure-") as tmp:
        log = Path.cwd() / f"kv_pressure_{tiers}.log"
        cmd = [engine, "--model", model, "--serve", "--max-running", "2",
               "--max-context", str(context), "--kv-cache-tiers", str(tiers),
               "--conversation-cache-mib", "512", "--conversation-cache-min-tokens", "0",
               "--kv-ssd-path", tmp, "--kv-ssd-gb", "1", "--kv-ssd-extent-cells", "256",
               "--kv-ssd-max-gb-day", "2", "--exp", "resource_trace=1", "--stall-seconds", "900", *extra]
        print(cmd, flush=True)
        eng = Engine(cmd, log)
        histories = []
        try:
            for i in range(32):
                ids = [1000 + i] + prompt[:1024]
                reused, reply = run(eng, ids, 16)
                assert reused == 0
                histories.append(ids + reply + base[:16])
                if i == 6 and tiers == 3:
                    # An uncached branch still on disk, before exhausting the write budget.
                    offset = log.stat().st_size
                    reused, _ = run(eng, histories[2], 16)
                    assert reused and "from disk (kv_ssd)" in log.read_bytes()[offset:].decode(errors="replace")
            # A recently parked turn, then branches older than the combined tiers.
            for i in (-2, 0, -1, 1):
                reused, _ = run(eng, histories[i], 16)
                if i == -2:
                    assert (reused > 0) == (tiers > 1), (tiers, i, reused)
                if i == 0 or tiers == 1:
                    assert reused == 0, (tiers, i, reused)
            concurrent_growth(eng, prompt, prompt[:context - 9])
        finally:
            eng.stop()
        assert eng.p.returncode == 0, eng.p.returncode
        text = log.read_text(errors="replace")
        assert f"KV tiers {tiers}: RAM " in text
        assert bool(list(Path(tmp).glob("*.bka"))) == (tiers == 3)
        assert not re.search(r"KV pool.*(?:refused|no room)|refused.*KV pool", text, re.I)
        # cap_refusals counts SSD writes. The protocol checks above
        # require a normal end for every request, even after this gate.
        if tiers == 3:
            assert "daily write budget reached" in text and re.search(r"cap_refusals=[1-9]", text)
        pools = re.findall(r"pool pos=.*?ok=(\d+).*?drift=(-?\d+)", text)
        assert pools and set(pools) == {("1", "0")}, set(pools)
        saved, restored = set(), []
        for op, pos, size, digest, mass in re.findall(
                r"(save|restore) slot=\d+ pos=(\d+) bytes=(\d+) hash=(\w+) mass=([\d.]+)", text):
            key = pos, size, digest, mass
            if op == "save":
                saved.add(key)
            else:
                assert key in saved and size == "49168" and float(mass) > 0, key
                restored.append(key)
        assert bool(restored) == (tiers > 1), restored
        print(f"tiers={tiers} histories={len(histories)} restores={restored} pools={len(pools)} context={context}")


if __name__ == "__main__":
    if sys.argv[2:] == ["--preemption"]:
        preemption(sys.argv[1])
    elif sys.argv[3:4] == ["--tiers"]:
        pressure(sys.argv[1], sys.argv[2], int(sys.argv[4]), sys.argv[5:])
    else:
        test(sys.argv[1], sys.argv[2], sys.argv[3:])
