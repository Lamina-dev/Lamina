#!/usr/bin/env python3
"""Run each Lamina calculator case in a separate process and collect TSV results."""

import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent.parent
HEADER = "id\timage\trow\tstatus\tinput\texpected\toutput\tbranches\tdetail\tconditions"
COMPLETE = {"SOLVED", "CONDITIONAL", "NO_SOLUTION"}
STATUSES = COMPLETE | {"PARTIAL", "UNEVALUATED", "ERROR"}


def collect_case(command, case, work, verify, timeout):
    case_id, image, row = case
    try:
        result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=timeout)
        output = result.stdout
        process = f"exit {result.returncode}"
    except subprocess.TimeoutExpired as error:
        output = error.stdout or b""
        process = f"timeout {timeout:g}s"

    lines = output.decode("utf-8", errors="replace").splitlines()
    rows = [line.split("\t") for line in lines if re.match(r"^[LDIQO]\d+\t", line)]
    summaries = [line.split("\t") for line in lines if line.startswith("SUMMARY\t")]
    fields = rows[0] if len(rows) == 1 else []
    if (len(fields) < 8 or fields[:3] != list(case) or fields[3] not in STATUSES):
        detail = " | ".join(line.replace("\t", " ") for line in lines if line != HEADER)
        fields = [case_id, image, row, "ERROR", "", "", "", "", f"invalid result rows: {detail}"]
    status = fields[3]
    complete = (len(fields) == 10 and len(summaries) == 1 and summaries[0][1:2] == ["total=1"]
                and summaries[0][2:].count(status + "=1") == 1)
    fields.extend([""] * (10 - len(fields)))
    verdict, _, evidence = fields[8].partition(": ")
    if not complete:
        fields[8] = f"incomplete protocol; {fields[8]}"
        verdict, evidence = "UNVERIFIED", ""
    elif not verdict:
        verdict = "NOT_RUN"
    elif not evidence or verdict not in {"PROVEN", "CONDITIONAL", "NUMERIC", "UNVERIFIED", "MISMATCH"}:
        verdict = "UNVERIFIED"

    if verify and case_id.startswith("O") and status in COMPLETE:
        count = fields[6].count(" OR ") + 1
        branches = fields[7].split(" | ")
        missing = [str(i) for i in range(1, count + 1)
                   if not any(b.startswith(f"{i}: PROVEN: ") for b in branches)]
        if missing:
            fields[8] += "; unproven branches: " + ", ".join(missing)
            if verdict == "PROVEN":
                verdict = "UNVERIFIED"

    failed = (process != "exit 0" or not complete or status not in COMPLETE
              or verdict == "MISMATCH" or (verify and verdict != "PROVEN"))
    return fields[:10] + [process, verdict, evidence], failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lamina", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="require symbolic proof on the stated domain")
    parser.add_argument("--timeout", type=float, help="per-case deadline in seconds")
    parser.add_argument("--raw", action="store_true", help="omit the suite's domain assumptions")
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args(argv)
    executable = args.lamina.resolve()
    examples = ROOT / "examples"
    cases = []
    for name in ("calculator_cases.lm", "calculator_ode.lm"):
        cases.extend(re.findall(r'^[ \t]*\("([LDIQO][0-9]+)", (\d+), (\d+),',
                                (examples / name).read_text(encoding="utf-8"), re.MULTILINE))
    requested = set(args.cases)
    if len(requested) != len(args.cases) or len({case[0] for case in cases}) != len(cases):
        parser.error("duplicate calculator case ID")
    unknown = requested - {case[0] for case in cases}
    if unknown:
        parser.error("unknown cases: " + ", ".join(sorted(unknown)))
    if requested:
        cases = [case for case in cases if case[0] in requested]
    template = (examples / "cas_calculator_suite.lm").read_text(encoding="utf-8")
    selection = 'let selected = ""'
    if template.count(selection) != 1:
        raise ValueError("expected one case-selection binding in the Lamina entry point")
    verification = "let verify = false"
    if template.count(verification) != 1:
        raise ValueError("expected one verification binding in the Lamina entry point")
    if args.verify:
        template = template.replace(verification, "let verify = true")
    if args.raw:
        template = template.replace("let raw = false", "let raw = true")
    totals = Counter()
    failed = False
    print(HEADER + "\tprocess\tverification\tevidence", flush=True)
    with tempfile.TemporaryDirectory(prefix="lamina-calculator-") as directory:
        work = Path(directory)
        for name in ("calculator_support.lm", "calculator_cases.lm", "calculator_ode.lm"):
            shutil.copy2(examples / name, work / name)
        shutil.copytree(ROOT / "modules/std", work / "modules/std",
                        ignore=shutil.ignore_patterns("_lm_cache"))
        entry = work / "cas_calculator_suite.lm"
        for case_id, image, row in cases:
            entry.write_text(template.replace(selection, f'let selected = "{case_id}"'), encoding="utf-8")
            fields, case_failed = collect_case([str(executable), str(entry)], (case_id, image, row),
                                               work, args.verify, args.timeout)
            failed |= case_failed
            totals[fields[3]] += 1
            totals["process:" + fields[10]] += 1
            totals["verification:" + fields[11]] += 1
            print("\t".join(fields), flush=True)
    print("SUMMARY\ttotal=" + str(len(cases)) + "".join(
        f"\t{status}={count}" for status, count in sorted(totals.items())), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
