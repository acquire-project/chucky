"""Exercise direct and buffered camera replay through the benchmark CLI."""

import json
import subprocess
import sys
import unittest


BENCH = sys.argv.pop(1)
BACKEND = sys.argv.pop(1)


class CameraReplayTest(unittest.TestCase):
    def run_bench(self, *options):
        return subprocess.run(
            [BENCH, "--backend", BACKEND, "--side", "256", "--threads", "2",
             "--frames", "4", *options],
            capture_output=True, text=True, timeout=30,
        )

    def test_camera_replay(self):
        for writer in ((), ("--buffer-bytes", "65536", "--drain-bytes", "32768")):
            with self.subTest(writer=writer):
                result = self.run_bench("--fps", "10", "--camera-buffers", "4", *writer)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report["frames"], 4)
                self.assertEqual(report["accepted_frames"], 4)
                self.assertEqual(report["camera_buffers"], 4)
                self.assertEqual(report["camera_stop"], "complete")
                self.assertGreaterEqual(report["buffer_return_ms"]["p50"], 0)
                self.assertEqual(report["abandoned_bytes"], 0)
                if writer:
                    self.assertGreater(report["downstream_calls"], report["frames"])

    def test_two_frame_latency_percentiles(self):
        result = self.run_bench("--frames", "2", "--fps", "5", "--camera-buffers", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["accepted_frames"], 2)
        for key in ("buffer_return", "caller", "downstream", "completion",
                    "submission_to_forward", "lateness"):
            ms = report[f"{key}_ms"]
            self.assertLessEqual(ms["p50"], ms["p95"], key)
            self.assertEqual(ms["p95"], ms["max"], key)
            self.assertEqual(ms["p99"], ms["max"], key)

    def test_high_rate_report_counts_only_accepted_frames(self):
        result = self.run_bench("--side", "512", "--frames", "8",
                                "--fps", "1000000", "--camera-buffers", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        accepted = report["accepted_frames"]
        self.assertLessEqual(0, accepted)
        self.assertLessEqual(accepted, 8)
        if accepted == 8:
            self.assertEqual(report["camera_stop"], "complete")
        else:
            self.assertIn(report["camera_stop"], ("pool_exhausted", "producer_late"))
        self.assertEqual(report["downstream_calls"], accepted)
        self.assertEqual(report["abandoned_bytes"], 0)
        measured = report["gib_s"] * report["wall_s"]
        rounding = (report["gib_s"] + report["wall_s"] + 1) * 1e-6
        self.assertAlmostEqual(measured, accepted * 512 * 512 * 2 / 2**30,
                               delta=rounding)
        for key in ("buffer_return", "caller", "downstream", "completion",
                    "submission_to_forward", "lateness"):
            self.assertEqual(report[f"{key}_ms"] is None, accepted == 0)

    def test_legacy_modes(self):
        for fps in ("0", "10"):
            with self.subTest(fps=fps):
                result = self.run_bench("--fps", fps)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report["frames"], 4)
                self.assertNotIn("camera_buffers", report)
                self.assertNotIn("accepted_frames", report)
                self.assertNotIn("buffer_return_ms", report)

    def test_camera_requires_rate_and_buffers(self):
        for options in (("--camera-buffers", "1"), ("--camera-buffers", "1", "--fps", "0"),
                        ("--camera-buffers", "0", "--fps", "1")):
            with self.subTest(options=options):
                self.assertEqual(self.run_bench(*options).returncode, 2)


if __name__ == "__main__":
    unittest.main()
