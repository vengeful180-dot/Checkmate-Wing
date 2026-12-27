"""Verify Hunter's frozen network, compiled-in policy and UCI engine. Standard Python 3."""
import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/runs/hunter/play.cmn"
SHA256 = "9d3b75d2fcf4eba94cee7ca77a3d349123ff052c02869f75a157cd80ffa8472c"
POLICY_SHA256 = "a83adb004a309f57307094c1183700eb4263630da7a29a2a6993c6a1c0f6d440"


def require(ok, message):
    if not ok:
        sys.exit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", type=Path)
    parser.add_argument("--wine", action="store_true", help="run the Windows executable under Wine")
    args = parser.parse_args()
    data = MODEL.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA256, "Hunter network checksum failed")
    magic, *shape, count, crc = struct.unpack_from("<8s9I", data)
    require(magic == b"CMSUM01\x00" and shape == [24,352,3,128,1,16,16], "Hunter header mismatch")
    require(count == 6943809 and len(data) == 44+count*4, "Hunter network size mismatch")
    require(zlib.crc32(memoryview(data)[44:]) == crc, "Hunter payload CRC mismatch")
    table = (ROOT / "src/hunter/crown15_weights.hpp").read_bytes()
    require(hashlib.sha256(table).hexdigest() == POLICY_SHA256, "Hunter policy checksum failed")
    part = table.decode().split("bake(Table{", 1)[1].split("}", 1)[0]
    require(len(re.findall(r"-?\d+", part)) == 1152, "Unexpected move policy length")
    print("Hunter model and policy OK, 6,944,987 coefficients")
    if args.engine is None:
        return
    command = (["wine"] if args.wine else []) + [str(args.engine.resolve())]
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(command, cwd=work, text=True, capture_output=True, timeout=70,
               input="uci\nsetoption name KPK value false\nucinewgame\nisready\nmodel\nposition startpos\ngo perft 4\nquit\n",
               check=True)
    require("rejected" not in result.stdout, "UCI option rejected")
    for fragment in ("id name Checkmate Wing Hunter", "uciok", "readyok", "parameters 6944987 ",
                     "payload_bytes 13889092", "Nodes searched: 197281"):
        require(fragment in result.stdout, "Missing engine response " + fragment)
    print("UCI, model loading outside the install folder, weight count and depth-4 perft OK")


if __name__ == "__main__":
    main()
