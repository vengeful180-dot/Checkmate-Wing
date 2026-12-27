"""Check the frozen Wing Wild Hunter weights and optionally smoke-test a UCI binary."""
import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import threading
import zlib

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/runs/wild-hunter/play.cmn"
SHA256 = "55cb85839e620e2c38015a4091a821e2c7d69d4ca36a86e3a5e52c48e212434d"
HUNTER = "9d3b75d2fcf4eba94cee7ca77a3d349123ff052c02869f75a157cd80ffa8472c"
POLICY = "a83adb004a309f57307094c1183700eb4263630da7a29a2a6993c6a1c0f6d440"
SECTIONS = (
    (b"CMSUM01\0", (24, 352, 3, 128, 1, 16, 16), 6943809),
    (b"SPARK01\0", (64, 3, 4, 16, 80, 2), 181378),
    (b"DQPAIR01", (64, 16, 2, 1152), 20480),
)


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def verify_model():
    weights = memoryview(MODEL.read_bytes())
    pos = 0
    count = 0
    for magic, shape, length in SECTIONS:
        header = struct.Struct("<8s" + "I" * (len(shape) + 2))
        check(pos + header.size <= len(weights), "Missing model header")
        tag, *dims, n, checksum = header.unpack_from(weights, pos)
        check(tag == magic and tuple(dims) == shape and n == length, "Wrong model layout")
        pos += header.size
        end = pos + 4 * n
        check(end <= len(weights), "Truncated model section")
        check(zlib.crc32(weights[pos:end]) == checksum, "Invalid model section CRC")
        count += n
        pos = end
        if magic == SECTIONS[0][0]:
            check(hashlib.sha256(weights[:end]).hexdigest() == HUNTER, "Unexpected Hunter prefix")
    check(pos == len(weights), "Unexpected bytes after the quiet ordering head")
    check(hashlib.sha256(weights).hexdigest() == SHA256, "Weight SHA-256 mismatch")
    table = (ROOT / "src/wild-hunter/crown15_weights.hpp").read_bytes()
    check(hashlib.sha256(table).hexdigest() == POLICY, "Quiet policy SHA-256 mismatch")
    part = table.decode().split("bake(Table{", 1)[1].split("}", 1)[0]
    quiet = len(re.findall(r"-?\d+", part))
    check(quiet == 1152 and count + quiet + 26 == 7146845, "Incorrect parameter count")
    print("Wing Wild Hunter model and policy verified, 7,146,845 coefficients")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", type=Path)
    parser.add_argument("--wine", action="store_true", help="run the Windows executable under Wine")
    args = parser.parse_args()
    verify_model()
    if args.engine is None:
        return
    command = (["wine"] if args.wine else []) + [str(args.engine.resolve())]
    # Wait for bestmove before sending quit. Perft alone never exercises
    # the network projection or attention path.
    with tempfile.TemporaryDirectory() as work, subprocess.Popen(
            command, cwd=work, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(70, proc.kill)
        watchdog.start()
        output = []
        try:
            proc.stdin.write("uci\nsetoption name KPK value false\nucinewgame\nisready\n"
                             "model\nposition startpos\ngo perft 4\nposition startpos\ngo nodes 24000\n")
            proc.stdin.flush()
            for line in proc.stdout:
                output.append(line.strip())
                if line.startswith("bestmove "):
                    break
            if proc.poll() is None:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
            check(proc.wait(timeout=10) == 0, "Engine exited abnormally")
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
    check(not any("rejected" in line for line in output), "UCI option rejected")
    check(any(line.startswith("info string prism ") for line in output), "Transformer did not run")
    legal = {f"bestmove {file}2{file}{rank}" for file in "abcdefgh" for rank in "34"}
    legal.update("bestmove " + m for m in ("b1a3", "b1c3", "g1f3", "g1h3"))
    check(output and output[-1] in legal, "Expected a legal starting move")
    names = ("id name Checkmate Wing Wild Hunter", "id name Checkmate Wing Wild Trial")
    check(any(name in output for name in names), "Wrong engine name")
    for fragment in ("uciok", "readyok", "parameters 7146845 ", "payload_bytes 14696524",
                     "Nodes searched: 197281"):
        check(fragment in "\n".join(output), "Missing engine response " + fragment)
    print("UCI setup, model discovery, depth-four perft and 24,000-node search verified")


if __name__ == "__main__":
    main()
