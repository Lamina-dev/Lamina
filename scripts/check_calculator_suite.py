#!/usr/bin/env python3
"""Run each Lamina calculator case in a separate process and collect TSV results."""

import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent.parent
HEADER = "id\timage\trow\tstatus\tinput\texpected\toutput\tdetail\tconditions"
COMPLETE = {"SOLVED", "CONDITIONAL", "NO_SOLUTION"}
STATUSES = COMPLETE | {"PARTIAL", "UNEVALUATED", "ERROR"}


def collect_case(command, case, work):
    case_id, image, row = case
    output = []
    with subprocess.Popen(command, cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            output.append(line.rstrip("\n"))
            if "ParseError at " in line:
                output.append(process.stdout.readline().rstrip("\n"))
                process.kill()
                break
        code = process.wait()
    rows = [line for line in output if line.startswith(case_id + "\t")]
    if (len(rows) == 1 and len(rows[0].split("\t")) == 9
            and rows[0].split("\t")[3] in STATUSES
            and any(line.startswith("SUMMARY\ttotal=1\t") for line in output)):
        fields = rows[0].split("\t")
        if code:
            fields[7] = "; ".join(filter(None, (fields[7], f"process exit {code}")))
        return "\t".join(fields), code != 0 or fields[3] not in COMPLETE
    detail = " | ".join(line.replace("\t", " ") for line in output if line and line != HEADER)
    return "\t".join((case_id, image, row, "ERROR", "", "", "",
                      f"process exit {code}: {detail}", "")), True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lamina", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args(argv)
    executable = args.lamina.resolve()
    examples = ROOT / "examples"
    cases = []
    for name in ("calculator_cases.lm", "calculator_ode.lm"):
        cases.extend(re.findall(r'calculator_support\.Case\("([LDIQO][0-9]+)", (\d+), (\d+),',
                                (examples / name).read_text(encoding="utf-8")))
    requested = set(args.cases)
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
    totals = Counter()
    failed = False
    print(HEADER, flush=True)
    with tempfile.TemporaryDirectory(prefix="lamina-calculator-") as directory:
        work = Path(directory)
        for name in ("calculator_support.lm", "calculator_cases.lm", "calculator_ode.lm"):
            shutil.copy2(examples / name, work / name)
        shutil.copytree(ROOT / "modules/std", work / "modules/std",
                        ignore=shutil.ignore_patterns("_lm_cache"))
        entry = work / "cas_calculator_suite.lm"
        for case_id, image, row in cases:
            entry.write_text(template.replace(selection, f'let selected = "{case_id}"'), encoding="utf-8")
            result, case_failed = collect_case([str(executable), str(entry)], (case_id, image, row), work)
            status = result.split("\t")[3]
            failed |= case_failed
            totals[status] += 1
            print(result, flush=True)
    print("SUMMARY\ttotal=" + str(sum(totals.values())) + "".join(
        f"\t{status}={count}" for status, count in sorted(totals.items())), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
