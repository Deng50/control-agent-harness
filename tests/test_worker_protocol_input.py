import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from control_harness.protocol_input import ProtocolInput
from control_harness.runtime import OperationContext


class ProtocolInputTests(unittest.TestCase):
    def test_multichunk_request_preserves_raw_utf8_for_confirmation(self):
        header = json.dumps({"values": "测试" * 90000}, ensure_ascii=False)
        with tempfile.TemporaryFile() as src:
            src.write(header.encode("utf-8") + b'\r\n{"command":"cancel"}\n')
            src.seek(0)
            stream = ProtocolInput(src.fileno())
            ctx = OperationContext()
            ctx.bind_raw_request(stream.request())
            self.assertEqual(ctx._case_raw_request, header)
            self.assertTrue(stream.cancelled())

    def test_missing_or_invalid_first_line_fails_without_starting_a_job(self):
        root = Path(__file__).resolve().parents[1]
        for body in (b"", b"not-json\n"):
            with self.subTest(body=body):
                run = subprocess.run([sys.executable, "-B", "-m", "control_harness", "--protocol"],
                                     input=body, capture_output=True, timeout=10, cwd=root,
                                     env={**os.environ, "PYTHONPATH": str(root / "src")})
                self.assertEqual(run.returncode, 1)
                error = json.loads(run.stdout)
                self.assertEqual((error["event"], error["error_type"]), ("error", "JSONDecodeError"))

    def test_request_and_fragmented_cancellation_on_one_pipe(self):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", buffering=0), os.fdopen(write_fd, "wb", buffering=0) as sender:
            stream = ProtocolInput(read_fd)
            sender.write(b'{"operation":"test"}\r\n{"command":"noop"}\n{"com')
            self.assertEqual(json.loads(stream.request()), {"operation": "test"})
            self.assertFalse(stream.cancelled())
            sender.write(b'mand":"cancel"}\n')
            self.assertTrue(stream.cancelled())
            self.assertTrue(stream.cancelled())

    def test_owner_disconnect_requests_cancellation(self):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", buffering=0):
            stream = ProtocolInput(read_fd)
            os.close(write_fd)
            self.assertTrue(stream.cancelled())

    def test_cli_cancel_and_elapsed_time_budget(self):
        root = Path(__file__).resolve().parents[1]
        code = """
from unittest.mock import patch
from control_harness.cli import main
def numerical_job(request, context):
    context.check()
    raise AssertionError("Expected the cancellation or deadline at the first numerical step")
with patch("control_harness.operations.run_operation", numerical_job):
    raise SystemExit(main())
"""
        for limit, extra, expected in ((30, b'{"command":"cancel"}\n', "Cancelled"), (0, b"", "TimeoutError")):
            with self.subTest(expected=expected), subprocess.Popen(
                    [sys.executable, "-B", "-c", code, "--protocol", "--timeout", str(limit)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")}) as worker:
                try:
                    worker.stdin.write(b'{"operation":"numerical_step"}\n' + extra)
                    worker.stdin.flush()
                    worker.wait(timeout=30)
                    events = [json.loads(line) for line in worker.stdout]
                    self.assertEqual(worker.returncode, 1)
                    self.assertEqual([event["event"] for event in events], ["started", "error"])
                    self.assertEqual(events[-1]["error_type"], expected)
                finally:
                    if worker.poll() is None:
                        worker.kill()

    def test_protocol_worker_can_import_native_extensions_after_start(self):
        # The Host keeps stdin open while the numerical adapter imports
        # scipy.signal. Waiting for the child *before* closing stdin is essential.
        root = Path(__file__).resolve().parents[1]
        code = """
from unittest.mock import patch
from control_harness.cli import main
def numerical_job(request, context):
    context.check()
    from scipy.signal import cont2discrete
    return {"status": "completed"}
with patch("control_harness.operations.run_operation", numerical_job):
    raise SystemExit(main())
"""
        with subprocess.Popen([sys.executable, "-B", "-c", code, "--protocol"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")}) as worker:
            try:
                worker.stdin.write(b'{"operation":"load_numerical_source"}\n')
                worker.stdin.flush()
                worker.wait(timeout=30)
                lines = [json.loads(line) for line in worker.stdout]
                self.assertEqual([event["event"] for event in lines], ["started", "result"], lines)
                self.assertEqual(worker.returncode, 0)
            finally:
                if worker.poll() is None:
                    worker.kill()
