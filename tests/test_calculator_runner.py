#!/usr/bin/env python3
"""Calculator TSV aggregation uses the process result independently of proof diagnostics."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "calculator_runner", Path(__file__).resolve().parents[1] / "scripts/check_calculator_suite.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class CalculatorRunnerTest(unittest.TestCase):
    def run_result(self, status="SOLVED", detail="", code=0, summary=True, verify=False):
        row = "\t".join(("D01", "2", "1", status, "z^2", "2*z", "2*z", detail, ""))
        lines = [runner.HEADER, row]
        if summary:
            lines.append(f"SUMMARY\ttotal=1\t{status}=1")
        program = "\n".join(f"print({line!r})" for line in lines) + f"\nraise SystemExit({code})\n"
        popen = subprocess.Popen

        def launch(_command, **kwargs):
            return popen([sys.executable, "-c", program], **kwargs)

        with tempfile.TemporaryDirectory(prefix="calculator-runner-test-") as directory:
            root = Path(directory)
            examples = root / "examples"
            examples.mkdir()
            (root / "modules/std").mkdir(parents=True)
            (examples / "calculator_cases.lm").write_text(
                'calculator_support.Case("D01", 2, 1, "derivative")', encoding="utf-8")
            for name in ("calculator_support.lm", "calculator_ode.lm"):
                (examples / name).write_text("", encoding="utf-8")
            (examples / "cas_calculator_suite.lm").write_text(
                'let selected = ""\nlet verify = false\n', encoding="utf-8")
            output = io.StringIO()
            args = ["--lamina", sys.executable, "D01"]
            if verify:
                args.insert(0, "--verify")
            with patch.object(runner, "ROOT", root), patch.object(runner.subprocess, "Popen", launch), \
                    redirect_stdout(output):
                result = runner.main(args)
        return result, output.getvalue()

    def test_failure_after_answer(self):
        code, output = self.run_result(detail="MISMATCH: derivative differs", code=7, verify=True)
        self.assertEqual(code, 1)
        fields = output.splitlines()[1].split("\t")
        self.assertEqual(fields[3], "SOLVED")
        self.assertEqual(fields[6], "2*z")
        self.assertIn("MISMATCH", fields[7])
        self.assertIn("process exit 7", fields[7])

    def test_complete_success(self):
        code, output = self.run_result()
        self.assertEqual(code, 0)
        self.assertIn("SUMMARY\ttotal=1\tSOLVED=1", output)

    def test_unknown_proof_is_diagnostic(self):
        code, output = self.run_result(
            status="CONDITIONAL", detail="UNVERIFIED: proof unknown", verify=True)
        self.assertEqual(code, 0)
        self.assertIn("CONDITIONAL\tz^2\t2*z\t2*z\tUNVERIFIED: proof unknown", output)

    def test_unevaluated_fails(self):
        code, output = self.run_result(status="UNEVALUATED")
        self.assertEqual(code, 1)
        self.assertIn("SUMMARY\ttotal=1\tUNEVALUATED=1", output)

    def test_partial_result_retains_its_status(self):
        code, output = self.run_result(status="PARTIAL")
        self.assertEqual(code, 1)
        self.assertIn("SUMMARY\ttotal=1\tPARTIAL=1", output)
        self.assertEqual(output.splitlines()[1].split("\t")[3], "PARTIAL")

    def test_incomplete_protocol_fails(self):
        code, output = self.run_result(summary=False)
        self.assertEqual(code, 1)
        self.assertEqual(output.splitlines()[1].split("\t")[3], "ERROR")


if __name__ == "__main__":
    unittest.main()
