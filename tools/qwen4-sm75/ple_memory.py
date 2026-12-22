#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Host-side memory lifecycle for Qwen4 in vLLM 2080 Ti Definitive Edition.

Local integration for github.com/weicj's SM75 fork of upstream vLLM.
Run on the Docker host with the target container name as the only argument.
"""

import ctypes
import json
import mmap
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def docker_stream(*args):
    with subprocess.Popen(["docker", *args], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
        try:
            yield proc.stdout
        finally:
            if proc.poll() is None:
                proc.terminate()


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino


def mappings(proc):
    with (proc / "maps").open() as stream:
        for line in stream:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[4] != "0":
                dev = os.makedev(*(int(x, 16) for x in parts[3].split(":")))
                yield (dev, int(parts[4])), parts[5].rstrip()


def unused(files):
    """Check both open handles and mappings, including mappings with closed FDs."""
    candidates = dict(files)
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            for key, _ in mappings(proc):
                candidates.pop(key, None)
            for fd in (proc / "fd").iterdir():
                try:
                    candidates.pop(identity(fd), None)
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        if not candidates:
            break
    for key, path in candidates.items():
        try:
            if identity(path) == key:
                yield path
        except FileNotFoundError:
            continue


def scratch(container):
    """Record only the shared-memory objects mapped by this engine generation."""
    files = {}
    processes = subprocess.check_output(["docker", "top", container, "-eo", "pid,comm"], text=True)
    for row in processes.splitlines()[1:]:
        pid, name = row.split(maxsplit=1)
        if not name.startswith(("VLLM::Engine", "VLLM::Worker")):
            continue
        try:
            for key, path in mappings(Path("/proc") / pid):
                if re.fullmatch(r"/dev/shm/(vllm_offload_[\da-f-]+\.mmap|psm_[\da-f]+)", path):
                    files[key] = Path(path)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return files


RUN_DIR = Path("/run")


class ScratchLedger:
    """Remember observed objects across watcher restarts, as long as /dev/shm lives."""

    def __init__(self, name):
        self.path = RUN_DIR / f"qwen4-ple-memory-{name}.json"
        try:
            rows = json.loads(self.path.read_text())
        except FileNotFoundError:
            rows = []
        self.objects = {(dev, ino): (Path(path), owner) for dev, ino, path, owner in rows}

    def save(self):
        if not self.objects:
            self.path.unlink(missing_ok=True)
            return
        rows = [[*key, str(path), owner] for key, (path, owner) in self.objects.items()]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(self.path)

    def record(self, owner, files):
        self.objects.update((key, (path, owner)) for key, path in files.items())
        self.save()

    def retire_except(self, current):
        expired = {key: path for key, (path, owner) in self.objects.items() if owner != current}
        if not expired:
            return
        released = 0
        for path in unused(expired):
            path.unlink(missing_ok=True)
            released += 1
        pending = 0
        for key, path in expired.items():
            try:
                if identity(path) == key:
                    pending += 1
                    continue
            except FileNotFoundError:
                pass
            del self.objects[key]
        self.save()
        print(f"Retired staging and IPC files: released {released}, still in use {pending}")


LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.restype = ctypes.c_void_p
MADV_POPULATE_READ = getattr(mmap, "MADV_POPULATE_READ", 22)  # Linux uapi


def headroom():
    with open("/proc/zoneinfo") as zones:
        high = sum(int(s.split()[1]) for s in zones if s.strip().startswith("high "))
    with open("/proc/meminfo") as info:
        available = next(int(s.split()[1]) for s in info if s.startswith("MemAvailable:"))
    return available * 1024 - high * mmap.PAGESIZE


def mapping_rss(address):
    # Locked in smaps is prorated between sharers. VmLck includes nonpresent
    # pages. Measure this process's actual mapping after migration/compaction.
    prefix = f"{address:x}-"
    with open("/proc/self/smaps") as maps:
        for line in maps:
            if line.startswith(prefix):
                for field in maps:
                    if field.startswith("Rss:"):
                        return int(field.split()[1]) * 1024
    raise OSError("PLE mapping missing from /proc/self/smaps")


def check(result, operation):
    if result:
        code = ctypes.get_errno()
        raise OSError(code, f"{operation}: {os.strerror(code)}")


@contextmanager
def pinned(table):
    size = table.stat().st_size
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    expected = pages * mmap.PAGESIZE
    # MemAvailable includes reclaimable file cache. Locking a page already
    # in that cache still takes it out of the reclaimable pool.
    budget = headroom()
    if expected > budget:
        raise BlockingIOError(f"PLE needs {expected} bytes, headroom {budget}")

    length = ctypes.c_size_t(size)
    with table.open("rb") as fp:
        address = LIBC.mmap(None, length, mmap.PROT_READ, mmap.MAP_SHARED, fp.fileno(), 0)
    check(address == ctypes.c_void_p(-1).value, "mmap")
    pointer = ctypes.c_void_p(address)
    try:
        check(LIBC.mlock(pointer, length), "mlock")
        yield address, length, expected
    finally:
        # munmap releases this mapping's mlock, including a partial failed lock.
        check(LIBC.munmap(pointer, length), "munmap")


def refresh(address, length, expected):
    before = mapping_rss(address)
    if before != expected:
        check(LIBC.madvise(ctypes.c_void_p(address), length, MADV_POPULATE_READ),
              "MADV_POPULATE_READ")
        after = mapping_rss(address)
        print(f"PLE refault RSS bytes {before} -> {after}, expected {expected}")
        return after
    return before


class TableKeeper:
    """One lock per engine generation. Keep Docker's event reader unblocked."""

    def __init__(self, table):
        self.period = float(os.environ["QWEN4_PLE_CHECK_SECONDS"])
        if not self.period > 0:
            raise ValueError("QWEN4_PLE_CHECK_SECONDS must be positive")
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.hold, args=(table,), daemon=True)
        self.thread.start()

    def hold(self, table):
        waiting = False
        while not self.stop.is_set():
            try:
                with pinned(table) as region:
                    first = True
                    while not self.stop.is_set():
                        try:
                            rss = refresh(*region)
                            if first:
                                print(f"PLE mlock bytes {region[2]}, mapping RSS {rss}")
                                first = False
                        except OSError as error:
                            # Keep the successful mlock across transient fault errors.
                            print(f"PLE refresh failed: {error}")
                        self.stop.wait(self.period)
                return
            except (OSError, subprocess.CalledProcessError) as error:
                if not waiting:
                    print(f"Waiting for PLE lock: {error}")
                    waiting = True
                self.stop.wait(self.period)

    def close(self):
        self.stop.set()
        self.thread.join()


def after_load(cfg, ple):
    args = cfg["Config"]["Cmd"]
    root = Path("/proc") / str(cfg["State"]["Pid"]) / "root"
    models = [args[args.index("--model") + 1]]
    if "--speculative-config" in args:
        draft = json.loads(args[args.index("--speculative-config") + 1]).get("model")
        if draft:
            models.append(draft)
    shards = {}
    for model in models:
        if os.path.isabs(model):
            for path in (root / model.lstrip("/")).glob("*.safetensors"):
                if not path.name.startswith("model-fp8-ple-"):
                    shards[identity(path)] = path

    # Only after the GPU loader has finished. No global drop_caches or swapoff.
    for path in unused(shards):
        with path.open("rb") as fp:
            os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    return TableKeeper(root / ple.lstrip("/"))


def attach(name, ledger):
    result = subprocess.run(["docker", "inspect", "--type", "container", name],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        # A removed container has no active generation. An unavailable daemon
        # gives no such information, so leave its recorded objects alone.
        if "No such container" not in result.stderr and "No such object" not in result.stderr:
            result.check_returncode()
        ledger.retire_except(None)
        return
    cfg = json.loads(result.stdout)[0]
    state = cfg["State"]
    container = cfg["Id"]
    owner = f"{container}@{state['StartedAt']}" if state["Running"] else None
    ledger.retire_except(owner)
    env = dict(item.split("=", 1) for item in cfg["Config"]["Env"] if "=" in item)
    ple = env.get("VLLM_QWEN4_PLE_NF4_PATH")
    if not state["Running"] or not ple:
        return
    print(f"Tracking {name} {container[:12]} since {state['StartedAt']}")
    with docker_stream("logs", "--since", state["StartedAt"], "--follow", container) as lines:
        for line in lines:
            ready = "Application startup complete." in line
            if ready or "Created mmap file /dev/shm/vllm_offload_" in line:
                ledger.record(owner, scratch(container))
            if ready:
                break
        else:
            return
    print(f"Tracking {len(ledger.objects)} shared-memory objects including pending cleanup")
    if env.get("VLLM_QWEN4_PLE_NF4_WARMUP") != "0":
        return after_load(cfg, ple)


def watch(name):
    # Subscribe before inspecting so that a restart during the warmup is seen.
    ledger = ScratchLedger(name)

    keeper = None

    def release():
        nonlocal keeper
        if keeper is not None:
            keeper.close()
            keeper = None

    def track():
        nonlocal keeper
        release()
        try:
            keeper = attach(name, ledger)
        except (OSError, subprocess.CalledProcessError) as error:
            # A stop during startup can remove /proc/<pid>/root or break
            # docker top. Keep the captured mappings until the die event.
            print(f"Could not finish startup handling for {name}: {error}")

    with docker_stream("events", "--since", str(time.time()), "--filter", "type=container",
                       "--filter", "event=start", "--filter", "event=die",
                       "--format", "{{.Action}} {{.Actor.Attributes.name}}") as events:
        try:
            track()
            for line in events:
                # A restart may already have completed before a queued die
                # event is read. Reconcile against the actual running generation.
                if line.strip() in (f"die {name}", f"start {name}"):
                    track()
        finally:
            release()
    raise SystemExit("Docker event stream closed")


if __name__ == "__main__":
    watch(sys.argv[1])
