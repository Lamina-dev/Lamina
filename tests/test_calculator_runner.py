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
    def run_result(self, status="SOLVED", detail="", code=0, summary=True, verify=False,
                   answer="2*z", copies=1):
        row = "\t".join(("D01", "2", "1", status, "z^2", "2*z", answer, "", detail, ""))
        lines = [runner.HEADER] + [row] * copies
        if summary:
            lines.append(f"SUMMARY\ttotal=1\t{status}=1")
        program = "\n".join(f"print({line!r})" for line in lines) + f"\nraise SystemExit({code})\n"
        popen = subprocess.Popen

        def launch(_command, **kwargs):
            return popen([sys.executable, "-X", "utf8", "-c", program], **kwargs)

        with tempfile.TemporaryDirectory(prefix="calculator-runner-test-") as directory:
            root = Path(directory)
            examples = root / "examples"
            examples.mkdir()
            (root / "modules/std").mkdir(parents=True)
            (examples / "calculator_cases.lm").write_text(
                r'        ("D01", 2, 1, "derivative", "z^2", "2*z", "derivative(\"real\",z,z,z^2)", [], [])',
                encoding="utf-8")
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
        self.assertEqual(fields[10:12], ["exit 7", "MISMATCH"])

    def test_complete_success(self):
        code, output = self.run_result()
        self.assertEqual(code, 0)
        self.assertIn("SUMMARY\ttotal=1\tSOLVED=1", output)

        self.assertIn("verification:NOT_RUN=1", output)

    def test_strict_proof(self):
        for detail in ("", "UNVERIFIED: proof unknown", "NUMERIC: three points",
                       "CONDITIONAL: unresolved premises", "MISMATCH: derivative differs"):
            with self.subTest(detail=detail):
                code, output = self.run_result(detail=detail, verify=True)
                self.assertEqual(code, 1)
                self.assertIn("SOLVED\tz^2\t2*z\t2*z", output)
        code, output = self.run_result(status="CONDITIONAL", detail="PROVEN: symbolic equality",
                                       verify=True)
        self.assertEqual(code, 0)
        self.assertIn("verification:PROVEN=1", output)

    def test_missing_or_duplicate_row(self):
        for copies in (0, 2):
            code, output = self.run_result(copies=copies)
            self.assertEqual(code, 1)
            self.assertIn("invalid result rows", output)

    def test_timeout(self):
        fields, failed = runner.collect_case([sys.executable, "-c", "import time; time.sleep(10)"],
                                             ("D01", "2", "1"), None, True, 0.1)
        self.assertTrue(failed)
        self.assertEqual(fields[10], "timeout 0.1s")

    def test_missing_branch(self):
        row = "O01\t6\t1\tSOLVED\tode\ty\ty=0 OR y=x\t1: PROVEN: residual\tPROVEN: equation\t"
        command = [sys.executable, "-c", f"print({row!r}); print('SUMMARY\\ttotal=1\\tSOLVED=1')"]
        fields, failed = runner.collect_case(command, ("O01", "6", "1"), None, True, None)
        self.assertTrue(failed)
        self.assertIn("unproven branches: 2", fields[8])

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
        self.assertIn("incomplete protocol", output)

    def test_verification_error_retains_answer(self):
        code, output = self.run_result(answer="2*z  (z ≠ 0)", detail="DomainError: subs",
                                       code=2, summary=False, verify=True)
        self.assertEqual(code, 1)
        fields = output.splitlines()[1].split("\t")
        self.assertEqual(fields[3], "SOLVED")
        self.assertEqual(fields[6], "2*z  (z ≠ 0)")
        self.assertIn("DomainError: subs", fields[8])
        self.assertEqual(fields[10], "exit 2")


if __name__ == "__main__":
    unittest.main()
