#!/usr/bin/env python3
"""Rebuild this proof from source and audit every named theorem.

Run with lake env python3 verify.py from this directory after fetching
the pinned Lean/mathlib dependencies. No third-party Python packages.
"""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MODULES = ["ShadeMemory", "Costs", "Index", "Replay", "Continuation", "Dynamic", "Allocation", "Propagation", "Forgetting", "Route", "Merge", "Wait"]
STANDARD = {"propext", "Classical.choice", "Quot.sound"}


def fail(message):
    raise SystemExit(message)


def inventory():
    """The modules use one declared namespace and unindented theorems."""
    declarations = []
    lines = [f"import {name}" for name in MODULES] + [
        "", "-- All named theorems in the accompanying modules."
    ]
    for module in MODULES:
        source = Path(module + ".lean").read_text(encoding="utf-8")
        ns, = re.findall(r"^namespace ([.\w]+)$", source, re.M)
        if re.search(r"\b(sorry|admit|axiom|native_decide|unsafe)\b", source):
            fail(f"Review prohibited declarations or proof escapes in {module}")
        names = re.findall(r"^theorem (\S+)", source, re.M)
        if len(names) != len(re.findall(r"^\s*(?:.*?\s+)?(?:theorem|lemma)\s+", source, re.M)):
            fail("Review theorem inventory in " + module)
        declarations.extend(f"{ns}.{name}" for name in names)
        lines.extend(["", "-- " + module])
        lines.extend(f"#print axioms {ns}.{name}" for name in names)
    if len(declarations) != len(set(declarations)):
        fail("Duplicate theorem")
    return declarations, "\n".join(lines) + "\n"


def lean(env, *args):
    result = subprocess.run(["lean", "-j1", *args], env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode or "warning:" in result.stdout or "error:" in result.stdout:
        fail(result.stdout)
    return result.stdout


def audit(names, report):
    pattern = r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
    entries = re.findall(pattern, report)
    if [entry[0] for entry in entries] != names:
        fail("Audit output does not match the source inventory.\n" + report)
    used = set()
    for name, axioms in entries:
        dependencies = {a.strip() for a in axioms.split(",") if a.strip()}
        if dependencies - STANDARD:
            fail(f"Unexpected axioms for {name}: {dependencies - STANDARD}")
        used |= dependencies
    return sorted(used)


def main():
    os.chdir(Path(__file__).resolve().parent)
    names, expected = inventory()
    if sys.argv[1:] == ["--write-audit"]:
        Path("Audit.lean").write_text(expected, encoding="utf-8")
        return
    if sys.argv[1:]:
        fail("Expected no arguments or --write-audit")
    if Path("Audit.lean").read_text(encoding="utf-8") != expected:
        fail("Review Audit.lean. Its declaration inventory is out of date.")
    with tempfile.TemporaryDirectory(prefix="shade-lean-") as directory:
        env = os.environ.copy()
        env["LEAN_PATH"] = os.pathsep.join([directory, env.get("LEAN_PATH", "")])
        print(lean(env, "--version").strip(), flush=True)
        for module in MODULES:
            source = module + ".lean"
            digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
            out = str(Path(directory) / (module + ".olean"))
            lean(env, "-o", out, source)
            print(f"PASS  {source:20}  SHA256 {digest}", flush=True)
        report = lean(env, "Audit.lean")
        used = audit(names, report)
        print(report.rstrip())
        print(f"Verified {len(names)} named theorems, including auxiliary results.")
        print("Axiom dependencies across the collection: " + ", ".join(used))
        print("No additional axioms or proof placeholders detected.")


if __name__ == "__main__":
    main()
