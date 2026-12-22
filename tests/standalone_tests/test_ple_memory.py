# SPDX-License-Identifier: Apache-2.0
"""Linux-only disposable checks for the host-side PLE keeper. No Docker needed."""

import ctypes
import json
import mmap
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "qwen4-sm75"))
import ple_memory as locked


def vm_lck():
    with open("/proc/self/status") as status:
        return next(int(s.split()[1]) for s in status if s.startswith("VmLck:")) * 1024


def fault_on_access(region):
    # Real Linux fixture: VMA locked but no pages present in this process.
    address, length, _ = region
    ptr = ctypes.c_void_p(address)
    locked.check(locked.LIBC.munlock(ptr, length), "munlock")
    locked.check(locked.LIBC.madvise(ptr, length, mmap.MADV_DONTNEED), "MADV_DONTNEED")
    locked.check(locked.LIBC.mlock2(ptr, length, 1), "mlock2(MLOCK_ONFAULT)")


class TestLock(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.table = Path(folder.name) / "table.bin"
        run_dir = patch.object(locked, "RUN_DIR", self.table.parent)
        run_dir.start()
        self.addCleanup(run_dir.stop)
        self.expected = 12 * mmap.PAGESIZE
        self.table.write_bytes(b"x" * (self.expected - 1))
        self.before = vm_lck()
        self.addCleanup(lambda: self.assertEqual(vm_lck(), self.before))
        env = patch.dict(os.environ, QWEN4_PLE_CHECK_SECONDS="0.01")
        env.start()
        self.addCleanup(env.stop)

    def test_incomplete_rss_with_full_vmlck(self):
        with locked.pinned(self.table) as region:
            self.assertEqual(locked.mapping_rss(region[0]), self.expected)
            self.assertEqual(vm_lck(), self.before + self.expected)
            fault_on_access(region)
            self.assertEqual(vm_lck(), self.before + self.expected)
            self.assertEqual(locked.mapping_rss(region[0]), 0)
            self.assertEqual(locked.refresh(*region), self.expected)
            self.assertEqual(locked.mapping_rss(region[0]), self.expected)

    def test_guard_and_idle_recovery(self):
        seen = threading.Event()
        calls = []
        refresh = locked.refresh

        def observe(*region):
            calls.append(region[0])
            if len(calls) == 1:
                fault_on_access(region)
                raise OSError("temporary fault")
            rss = refresh(*region)
            if rss == self.expected:
                seen.set()
            return rss

        with patch.object(locked, "headroom", return_value=self.expected - mmap.PAGESIZE):
            with (
                self.assertRaises(BlockingIOError),
                locked.pinned(self.table),
            ):
                self.fail("Insufficient headroom must defer the lock")
            with (
                patch.object(locked, "headroom", side_effect=[-1, self.expected]),
                patch.object(locked, "refresh", observe),
            ):
                keeper = locked.TableKeeper(self.table)
                try:
                    self.assertTrue(seen.wait(5))
                    self.assertEqual(len(set(calls)), 1)
                    self.assertEqual(vm_lck(), self.before + self.expected)
                finally:
                    keeper.close()

    def test_cleanup_skips_mapped_even_after_fd_close(self):
        candidates = {locked.identity(self.table): self.table}
        # Restrict the process walk to this unprivileged test process.
        with patch.object(Path, "glob", return_value=[Path("/proc/self")]):
            with locked.pinned(self.table):  # libc map, all table FDs already closed
                self.assertEqual(list(locked.unused(candidates)), [])
            self.assertEqual(list(locked.unused(candidates)), [self.table])

    def test_retired_files_survive_open_handle_and_mapping_until_retry(self):
        ledger = locked.ScratchLedger("model")
        other = self.table.with_name("other")
        other.touch()
        ledger.record("old", {locked.identity(self.table): self.table})
        with patch.object(Path, "glob", return_value=[Path("/proc/self")]):
            with self.table.open("rb"):
                ledger.retire_except(None)
            self.assertTrue(self.table.exists())
            with locked.pinned(self.table):
                locked.ScratchLedger("model").retire_except("new")
            self.assertTrue(self.table.exists())
            locked.ScratchLedger("model").retire_except("new")
        self.assertFalse(self.table.exists())
        self.assertFalse(ledger.path.exists())
        self.assertTrue(other.exists())

    def test_replaced_path_forgotten_without_unlink(self):
        ledger = locked.ScratchLedger("model")
        ledger.record("old", {locked.identity(self.table): self.table})
        self.table.rename(self.table.with_name("original"))
        self.table.write_bytes(b"replacement")
        with patch.object(Path, "glob", return_value=[Path("/proc/self")]):
            locked.ScratchLedger("model").retire_except(None)
        self.assertEqual(self.table.read_bytes(), b"replacement")
        self.assertFalse(ledger.path.exists())

    def test_watcher_restart_retains_live_generation_and_recovers_missed_die(self):
        cfg = {
            "Id": "same-container",
            "Config": {"Env": ["VLLM_QWEN4_PLE_NF4_PATH=/table", "VLLM_QWEN4_PLE_NF4_WARMUP=0"]},
            "State": {"Running": True, "StartedAt": "first"},
        }
        file = {locked.identity(self.table): self.table}

        @contextmanager
        def stream(*args):
            yield iter(["Created mmap file /dev/shm/vllm_offload_...\n"])

        def inspect(*args, **kwargs):
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps([cfg]))

        with (
            patch.object(Path, "glob", return_value=[Path("/proc/self")]),
            patch.object(locked, "docker_stream", stream),
            patch.object(locked, "scratch", side_effect=[file, {}, {}]),
            patch.object(subprocess, "run", inspect),
        ):
            # Crash between mmap and API readiness, then restart the watcher
            # while the owner is still live but the file is temporarily closed.
            locked.attach("model", locked.ScratchLedger("model"))
            locked.attach("model", locked.ScratchLedger("model"))
            self.assertTrue(self.table.exists())
            cfg["State"]["StartedAt"] = "second"
            locked.attach("model", locked.ScratchLedger("model"))
        self.assertFalse(self.table.exists())

    def test_unavailable_daemon_preserves_files_removed_container_retires_them(self):
        ledger = locked.ScratchLedger("model")
        ledger.record("live", {locked.identity(self.table): self.table})
        failure = subprocess.CompletedProcess([], 1, stderr="Cannot connect to the Docker daemon")
        with (
            patch.object(Path, "glob", return_value=[Path("/proc/self")]),
            patch.object(subprocess, "run", return_value=failure),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                locked.attach("model", ledger)
            self.assertTrue(self.table.exists())
            failure.stderr = "Error: No such container: model"
            locked.attach("model", locked.ScratchLedger("model"))
            self.assertFalse(self.table.exists())

    def test_engine_generation_lifetime(self):
        ready = threading.Event()
        actual_run = subprocess.run
        actual_refresh = locked.refresh
        cfg = {
            "Id": "test-generation",
            "Config": {
                "Cmd": ["--model", str(self.table.parent)],
                "Env": [f"VLLM_QWEN4_PLE_NF4_PATH={self.table}"],
            },
            "State": {"Running": True, "Pid": os.getpid(), "StartedAt": "test"},
        }
        files = {locked.identity(self.table): self.table}
        retired = []
        retire = locked.ScratchLedger.retire_except

        def docker_inspect(args, **kwargs):
            if args[0] != "docker":
                return actual_run(args, **kwargs)
            self.assertEqual(args[1], "inspect")
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps([cfg]))

        def observe(*region):
            result = actual_refresh(*region)
            ready.set()
            return result

        def events():
            self.assertTrue(ready.wait(5))
            yield "die other\n"
            self.assertEqual(vm_lck(), self.before + self.expected)
            cfg["State"]["Running"] = False
            yield "die model\n"
            self.assertEqual(vm_lck(), self.before)
            self.assertEqual(retired, [files])
            ready.clear()
            cfg["State"].update(Running=True, StartedAt="next")
            yield "start model\n"
            self.assertTrue(ready.wait(5))
            self.assertEqual(vm_lck(), self.before + self.expected)

        @contextmanager
        def stream(action, *args):
            if action == "events":
                yield events()
            else:
                self.assertEqual(vm_lck(), self.before)
                yield iter(["Application startup complete.\n"])

        def observe_retirement(ledger, owner):
            self.assertEqual(vm_lck(), self.before)
            if owner is None:
                retired.append({key: path for key, (path, _) in ledger.objects.items()})
            retire(ledger, owner)

        with (
            patch.object(locked, "docker_stream", stream),
            patch.object(locked, "unused", return_value=()),
            patch.object(locked, "scratch", return_value=files),
            patch.object(locked.ScratchLedger, "retire_except", observe_retirement),
            patch.object(locked, "refresh", observe),
            patch.object(subprocess, "run", docker_inspect),
        ):
            with self.assertRaisesRegex(SystemExit, "Docker event stream closed"):
                locked.watch("model")
            cfg["Config"]["Env"].append("VLLM_QWEN4_PLE_NF4_WARMUP=0")
            self.assertIsNone(locked.attach("model", locked.ScratchLedger("model")))


if __name__ == "__main__":
    unittest.main()
