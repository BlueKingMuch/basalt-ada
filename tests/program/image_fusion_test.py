#!/usr/bin/env python3
"""A prompt's pictures read inside its text parts give what pictures read as parts of their own give (`--serve`).

    image_fusion_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Two engines read the same conversations at temperature 0 in chunks of 256 rows: one reads a part's text and pictures
together, the other (`--exp image_blocks=1`) reads each picture as a part of its own between the text.

A row's bits follow the chunk it is read in (two chunk sizes of one text prompt already differ), so the two reads
agree bit for bit where their chunks are the same rows, and as closely as two chunk sizes do where they are not:

  1. `aligned`: text and five pictures of different grids (one a video group), every one a whole number of chunks, so
     both engines read the same chunks. Every generated token and the hash of every generated row's logits must be
     the same in both: for the prompt, for its next turn with one more picture read in the slot that holds the
     conversation, and for that turn after another conversation took the slot (the conversation comes back through
     a checkpoint).
  2. `mixed`: the encoder's own grids with text of any length between them, so chunks hold text and picture rows and
     end inside pictures. The probabilities of the first generated row's likeliest tokens (the same context in both
     engines) must agree within ten times what a third engine with chunks of 512 rows moves them by.
  3. `many`: more pictures than a running state's head has entries, as 2, and no request is refused.

In each engine a next turn that came back through a checkpoint must be restored and give its first row within the
same bound of what it gave in place (the same tokens and hashes where every expert stays where it was).

Experts the CPU pool computes round differently from the card's, and the pool's share of a chunk follows the read, so
the engines run with --prefill-cpu-share 0 unless the arguments say otherwise: with a pool share the same chunks no
longer give the same bits. The engine encodes the pictures itself (ENC), so it needs a pack with a vision encoder.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TOKENS = 24
TOP = 5
CHUNK = 256
MAGIC = 0x31455653
# (width, height) of the encoded pictures: five different grids of merged tokens
SIZES = [(832, 640), (320, 320), (448, 224), (224, 448), (512, 128)]
# the aligned prompt's pictures, (nx, ny): each a whole number of chunks
ALIGNED = [(16, 16), (32, 8), (8, 32), (64, 4), (16, 32)]
MANY = 300   # pictures of the long conversation: more than a head names one by one


def words(first_special: int) -> list[int]:
    """The plain tokens of the bench prompts, in order: what the test's text is made of."""
    out: list[int] = []
    for name in ("conv", "prose", "struct"):
        line = (ROOT / "data" / "bench" / f"{name}.ids").read_text().splitlines()[0]
        out += [int(t) for t in line.split(",") if t.strip() and int(t) < first_special]
    return out


def special_ids(model: str) -> dict[str, int]:
    from serve.engine import modelfile
    vocab = json.loads(modelfile.tokenizer_files(modelfile.ModelFile(model))["vocab.json"].decode("utf-8"))
    names = ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>")
    missing = [n for n in names if n not in vocab]
    if missing:
        raise RuntimeError(f"the pack's vocabulary has no {', '.join(missing)}")
    return {n: vocab[n] for n in names}


def write_png(path: Path, w: int, h: int, seed: int) -> None:
    """A deterministic picture: bands, boxes and noise, 8-bit RGB."""
    rows = bytearray()
    state = seed * 2654435761 % (1 << 32)
    for y in range(h):
        rows.append(0)
        for x in range(w):
            state = (state * 1664525 + 1013904223) % (1 << 32)
            box = ((x // 48 + seed) % 3 == 0) != ((y // 32) % 2 == 0)
            rows += bytes(((x * 255 // w + seed * 40) % 256 if box else 240, (y * 255 // h) % 256, (state >> 24) if (x + y) % 7 == 0 else 32))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b""))


class Record:
    """One picture's rows as an embeddings file holds them."""

    def __init__(self, n: int, nx: int, ny: int, width: int, rows: bytes):
        self.n, self.nx, self.ny, self.width, self.rows = n, nx, ny, width, rows

    def bytes(self) -> bytes:
        return struct.pack("<5i", MAGIC, self.n, self.nx, self.ny, self.width) + self.rows


def read_record(path: Path) -> Record:
    data = path.read_bytes()
    magic, n, nx, ny, width = struct.unpack_from("<5i", data)
    if magic != MAGIC or len(data) != 20 + n * width * 4:
        raise RuntimeError(f"{path}: not one embeddings record")
    return Record(n, nx, ny, width, data[20:])


class Turn:
    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.hashes: list[str] = []
        self.profiles: list[tuple[bytes, bytes]] = []
        self.logprobs: list[dict[int, float]] = []   # per generated row: its likeliest tokens
        self.reused = -1


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log_path = log_path
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("READY"):
                break

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited unexpectedly (see {self.log_path})")
        line = line.rstrip("\n")
        if line.startswith("ERR") or line.startswith("ENC ERR"):
            raise RuntimeError(line)
        return line

    def encode(self, image: Path, out: Path) -> Record:
        self.send(f"ENC {image} {out}")
        while not self.read().startswith("ENC OK"):
            pass
        return read_record(out)

    def turn(self, ids: list[int], emb: Path) -> Turn:
        """BGENI into slot 0 until its BDONE."""
        start = self.log_path.stat().st_size
        self.send(f"BGENI 0 {TOKENS} logprobs={TOP} {emb} {','.join(map(str, ids))}")
        t = Turn()
        while True:
            f = self.read().split()
            if f[0] == "T":
                t.tokens.append(int(f[1]))
            elif f[0] == "BT":
                t.tokens.extend(int(x) for x in f[2:])
            elif f[0] == "BP":
                t.logprobs.append({int(k): float(v) for k, v in (x.split(":") for x in f[4:])})
            elif f[0] == "REUSED":
                t.reused = int(f[1])
            elif (f[0] == "BADM" and f[2] == "0") or f[0] == "BDONE":
                break
        self.log.flush()
        with self.log_path.open("rb") as log:
            log.seek(start)
            lines = log.read()
        t.profiles = re.findall(rb"demand: save slot=0 pos=(\d+) bytes=\d+ hash=([0-9a-f]+)", lines)
        first = len(ids) - 1   # the row of the last prompt token gives the first generated token
        for slot, pos, value in re.findall(rb"LH (\d+) (\d+) ([0-9a-f]{16})", lines):
            if int(slot) != 0 or int(pos) < first:
                continue
            if int(pos) != first + len(t.hashes):
                raise RuntimeError(f"non-contiguous LH positions at {int(pos)}")
            t.hashes.append(value.decode())
        if len(t.hashes) != len(t.tokens) or not t.tokens or len(t.logprobs) != len(t.tokens):
            raise RuntimeError(f"{len(t.hashes)} hashes and {len(t.logprobs)} logprob rows for {len(t.tokens)} tokens")
        return t

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def spread(a: Turn, b: Turn) -> float:
    """The largest difference in probability between the two first rows, over the likeliest tokens of either (a token
    only one of them lists counts as what that one gives it)."""
    pa, pb = a.logprobs[0], b.logprobs[0]
    return max(abs((math.exp(pa[k]) if k in pa else 0.0) - (math.exp(pb[k]) if k in pb else 0.0)) for k in set(pa) | set(pb))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    for flag, value in (("--short-read", "0"), ("--spec", "8"), ("--prefill-cpu-share", "0")):
        if flag not in extra:
            extra += [flag, value]
    ids = special_ids(args.model)
    pad, vpad, vs, ve = (ids[n] for n in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"))
    pool = words(min(ids.values()) - 16)

    def text(n: int, salt: int) -> list[int]:
        return [pool[(salt * 31 + i * (1 + salt % 5)) % len(pool)] for i in range(n)]

    with tempfile.TemporaryDirectory(prefix="basalt_image_fusion_") as tmp:
        tmp_dir = Path(tmp)
        base = [args.engine, "--model", args.model, "--serve", "--max-running", "2", "--prompt-cache", "6",
                "--conversation-cache-mib", "2048", "--vision", "--reproducible", "--exp", "concur9_logit_hash=1"]
        prompts: dict[str, tuple[list[int], Path]] = {}

        def build(name: str, parts: list, before: bytes = b"") -> None:
            """A prompt from text (id lists) and pictures (Record, pad id), and its embeddings file."""
            out: list[int] = []
            blob = before
            for part in parts:
                if isinstance(part, list):
                    out += part
                else:
                    rec, pad_id = part
                    out += [vs] + [pad_id] * rec.n + [ve]
                    blob += rec.bytes()
            path = tmp_dir / f"{name}.sve"
            path.write_bytes(blob)
            prompts[name] = (out, path)

        results: dict[str, dict[str, Turn]] = {}
        records: list[Record] = []
        follow: dict[str, list] = {}
        for mode, flags in (("together", ["--prefill", str(CHUNK)]), ("apart", ["--prefill", str(CHUNK), "--exp", "image_blocks=1"]),
                            ("wide", ["--prefill", str(2 * CHUNK)])):
            eng = Engine(base + flags + extra, tmp_dir / f"{mode}.log")
            try:
                if not records:   # every engine reads the rows the first one encoded
                    for i, (w, h) in enumerate(SIZES):
                        write_png(tmp_dir / f"p{i}.png", w, h, i + 1)
                        records.append(eng.encode(tmp_dir / f"p{i}.png", tmp_dir / f"p{i}.sve"))
                    print("pictures: " + ", ".join(f"{r.nx}x{r.ny}" for r in records))
                    if len({(r.nx, r.ny) for r in records}) < 4:
                        raise RuntimeError("the test needs pictures of at least four different grids")
                    width = records[0].width
                    rows = b"".join(r.rows for r in records)   # every encoded row, to cut pictures of other grids from
                    n_rows = len(rows) // (4 * width)

                    def cut(n: int, nx: int, ny: int, at: int) -> Record:
                        return Record(n, nx, ny, width, b"".join(rows[(r % n_rows) * 4 * width:(r % n_rows + 1) * 4 * width] for r in range(at, at + n)))

                    # aligned: <start> and <end> count as text, the last token is the first window's
                    made = [cut(nx * ny, nx, ny, 97 * i) for i, (nx, ny) in enumerate(ALIGNED)]
                    aligned: list = [text(CHUNK - 1, 1)]
                    for i, rec in enumerate(made):
                        aligned += [(rec, vpad if i == 2 else pad), text(CHUNK - 2 if i + 1 < len(made) else CHUNK, 2 + i)]
                    build("aligned", aligned)
                    # (the next turn's read starts at the reply's last token, which has no cell yet)
                    follow["aligned"] = [text(CHUNK - 2, 20), (made[1], pad), text(CHUNK, 21)]
                    mixed = [text(300, 31), (records[0], pad), text(40, 32), (records[1], pad), text(3, 33), (records[2], vpad),
                             text(200, 34), (records[3], pad), (records[4], pad), text(60, 35)]
                    build("mixed", mixed)
                    follow["mixed"] = [text(40, 36), (records[1], pad), text(40, 37)]
                    many: list = [text(120, 41)]
                    for i in range(MANY):
                        many += [(cut(4, 2, 2, 4 * i), vpad if i % 3 == 2 else pad), text(2, 100 + i)]
                    many.append(text(60, 42))
                    build("many", many)
                    follow["many"] = [text(40, 43), (records[4], pad), text(40, 44)]
                    build("other", [text(400, 50)])
                    build("text", [text(1500, 51)])
                run = results.setdefault(mode, {})
                if mode == "wide":   # the engine's own rounding between two chunk sizes: a text prompt and the mixed one
                    run["text"] = eng.turn(*prompts["text"])
                    run["mixed"] = eng.turn(*prompts["mixed"])
                    continue
                run["text"] = eng.turn(*prompts["text"])
                for name in ("aligned", "mixed", "many"):
                    prompt, emb = prompts[name]
                    run[name] = eng.turn(prompt, emb)
                    if mode == "together":   # the next turn: the conversation, its reply, a question with a picture
                        build(name + "+", [prompt + run[name].tokens] + follow[name], emb.read_bytes())
                    nxt, emb2 = prompts[name + "+"]
                    run[name + " next"] = eng.turn(nxt, emb2)
                    eng.turn(*prompts["other"])
                    run[name + " next, restored"] = eng.turn(nxt, emb2)
            finally:
                eng.stop()

    failures = 0
    t, a, wide = results["together"], results["apart"], results["wide"]
    # 1. the same chunks: the same bits
    for name in ("aligned", "aligned next", "aligned next, restored"):
        same_t, same_h = t[name].tokens == a[name].tokens, t[name].hashes == a[name].hashes
        failures += not (same_t and same_h)
        if t[name].profiles or a[name].profiles:
            same_p = t[name].profiles == a[name].profiles
            failures += not same_p
            print(f"{name}: checkpoint routing profiles {'match' if same_p else 'DIFFER'}")
        print(f"{name}: {len(t[name].tokens)} tokens, reused {t[name].reused}: tokens {'match' if same_t else 'DIFFER'}, "
              f"logit hashes {'match' if same_h else 'DIFFER'}")
    # 2. other chunks: as close as the engine's own chunk sizes are
    own = max(spread(t["text"], wide["text"]), spread(t["mixed"], wide["mixed"]))
    bound = 10.0 * own
    print(f"chunks of {CHUNK} against {2 * CHUNK} rows move a first row's probabilities by {own:.2e} "
          f"(text {spread(t['text'], wide['text']):.2e}, mixed {spread(t['mixed'], wide['mixed']):.2e})")
    for name in ("mixed", "mixed next", "mixed next, restored", "many", "many next", "many next, restored"):
        d = spread(t[name], a[name])
        first = t[name].tokens[0] == a[name].tokens[0]
        ok = d <= bound
        failures += not ok
        print(f"{name}: the first row's probabilities differ by {d:.2e} (bound {bound:.2e}): {'ok' if ok else 'TOO FAR'}; "
              f"first token {'same' if first else 'other'}, {sum(x == y for x, y in zip(t[name].tokens, a[name].tokens))}/{TOKENS} tokens same")
    # 3. a conversation that comes back through a checkpoint goes on as it did in place
    for mode, run in (("together", t), ("apart", a)):
        for name in ("aligned", "mixed", "many"):
            live, back = run[name + " next"], run[name + " next, restored"]
            restored = back.reused >= len(prompts[name][0])
            d = spread(live, back)
            ok = restored and d <= bound
            failures += not ok
            print(f"{mode}, {name}: the next turn after another conversation reused {back.reused} of {len(prompts[name + '+'][0])} "
                  f"tokens ({'restored' if restored else 'NOT restored'}), first row {d:.2e} from in place: {'ok' if d <= bound else 'TOO FAR'}; "
                  f"tokens {'match' if live.tokens == back.tokens else 'differ'}, logit hashes {'match' if live.hashes == back.hashes else 'differ'}")
    print("image_fusion_test: " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
