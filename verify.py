"""Verify the frozen Wing model and the installed engine. Standard Python 3."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/runs/peakFlank/step32768.cmn"
SHA256 = "b829ae13cc48f9403286b77d70176f1392155ed7baa389db0a0afe129e84ecef"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", type=Path)
    parser.add_argument("--wine", action="store_true", help="run the Windows executable under Wine")
    args = parser.parse_args()
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA256:
        sys.exit("Model checksum failed")
    print("Wing weights OK", SHA256)
    if not args.engine:
        return
    command = (["wine"] if args.wine else []) + [str(args.engine.resolve())]
    # Run outside the installation directory to check UCI GUI launches.
    with tempfile.TemporaryDirectory() as work:
        p = subprocess.run(command, cwd=work, text=True, capture_output=True, timeout=60, check=True,
                           input="uci\nisready\nucinewgame\nmodel\nposition startpos\ngo perft 4\nquit\n")
    for fragment in ("id name Checkmate Peak Wing", "uciok", "readyok", "parameters 4815211 ",
                     "Nodes searched: 197281"):
        if fragment not in p.stdout:
            sys.exit("Missing engine response: " + fragment)
    print("UCI, default model path, parameter count and depth-4 perft OK")


if __name__ == "__main__":
    main()
