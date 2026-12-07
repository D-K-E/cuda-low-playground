#!/usr/bin/env python3
"""Generate drills/NN_* from drills/solutions/NN_* (.cu and .py).

Each solution marks its answer with
        // SOLUTION BEGIN                     (or  # SOLUTION BEGIN  in Python)
        ...
        // SOLUTION END stub: <code that makes the stub compile/run, may be empty>
The stub keeps everything else (header, helpers, tests) and replaces each marked region
by a TODO plus the stub code.

Fix-it drills (62+) use a second form, where the stub starts from whole working-but-slow code:
        // SOLUTION BEGIN
        ...the fast answer
        // SOLUTION ELSE
        ...the slow code the stub starts from
        // SOLUTION END
Usage: gen_stubs.py                 all drills -> drills/   (OVERWRITES your work!)
       gen_stubs.py 08 09           only drills 08 and 09 -> drills/
       gen_stubs.py --out DIR       all drills -> DIR (used by verify.sh, touches nothing else)
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOL = ROOT / "drills" / "solutions"
OUT = ROOT / "drills"
REGION = re.compile(
    r"^([ \t]*)(//|#) SOLUTION BEGIN\n.*?^[ \t]*(?://|#) SOLUTION END stub:[ \t]*(.*?)\n", re.S | re.M)
ELSE_REGION = re.compile(
    r"^([ \t]*)(//|#) SOLUTION BEGIN\n(?:(?!SOLUTION END).)*?^[ \t]*(?://|#) SOLUTION ELSE\n(.*?)"
    r"^[ \t]*(?://|#) SOLUTION END[ \t]*\n", re.S | re.M)

args = sys.argv[1:]
if args[:1] == ["--out"]:
    OUT = pathlib.Path(args[1]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    args = args[2:]
only = {f"{int(a):02d}" for a in args}
files = sorted(p for p in SOL.glob("[0-9][0-9]_*") if p.suffix in (".cu", ".py") and (not only or p.name[:2] in only))
for src in files:
    text = src.read_text()
    assert REGION.search(text) or ELSE_REGION.search(text), f"{src.name}: no SOLUTION region"

    def repl_else(m):
        indent, comment, slow = m.group(1), m.group(2), m.group(3)
        return f"{indent}{comment} TODO: this works but is slow. Make it fast (see TASK in the header)\n" + slow

    def repl(m):
        indent, comment, stub = m.group(1), m.group(2), m.group(3).strip()
        lines = [f"{indent}{comment} TODO: implement (see TASK in the header)"]
        if stub:
            lines.append(f"{indent}{stub}")
        return "\n".join(lines) + "\n"

    (OUT / src.name).write_text(REGION.sub(repl, ELSE_REGION.sub(repl_else, text)))
print(f"stubs written to {OUT}: {len(files)}")
