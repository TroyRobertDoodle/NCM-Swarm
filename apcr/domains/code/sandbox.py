"""Isolated execution of model-generated Python. Nothing here ever runs candidate code on the Windows host.

Backends, tried in order:
1. Docker: `docker` CLI works and the image is already present (never pulled). --network none, memory/CPU/pids
   limits, read-only root, noexec tmpfs, all capabilities dropped, nobody user, timeout.
2. WSL: python3 inside WSL in fresh user+mount+net+pid namespaces (`unshare -rmnpf`): no network, a private /proc,
   /mnt (the Windows drives), /home, /run (WSL interop socket), /tmp and /dev/shm covered by empty noexec tmpfs,
   root filesystem remounted read-only, empty environment, ulimit -v/-t/-f/-u (set inside the namespace), and
   `timeout -s KILL`.
   Every one of these is mandatory: if the probe shows any is unavailable, the backend is refused.
3. Otherwise SandboxUnavailable. There is no unsafe fallback.

The harness runs inside the sandbox, loads each job's code and runs each test with a per-test timer. Its result line
is tagged with a random nonce. Candidate code shares the harness process, so a deliberately adversarial candidate could
still find the nonce or override __eq__; this guards against accidents, not against an adversary (see report).
"""
import base64
import functools
import json
import secrets
import subprocess
import time

DOCKER_IMAGE = "python:3.12-slim"
MEM_MB, FSIZE_MB, NPROC, TMP_MB = 512, 16, 32, 64
PER_TEST_S, MAX_WALL_S = 5.0, 300

HARNESS = r'''
import contextlib, io, json, os, signal, sys
def _alarm(*a):
    raise TimeoutError("per-test time limit")
def _err(e):
    return (type(e).__name__ + ": " + str(e))[:300]
def main():
    p = json.loads(sys.stdin.read())
    nonce, limit, out = p.pop("nonce"), p["timeout"], sys.stdout
    signal.signal(signal.SIGALRM, _alarm)
    results = []
    for job in p["jobs"]:
        r = dict(loaded=False, error=None, passed=[], errors=[])
        ns = {"__name__": "__candidate__"}
        sink = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                signal.setitimer(signal.ITIMER_REAL, limit)
                try:
                    exec(compile(job["code"], "<candidate>", "exec"), ns)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            r["loaded"] = callable(ns.get(job["entry_point"]))
            if not r["loaded"]:
                r["error"] = "entry point %r not defined" % job["entry_point"]
        except BaseException as e:
            r["error"] = _err(e)
        for t in job["tests"]:
            ok, err = False, r["error"]
            if r["loaded"]:
                try:
                    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                        signal.setitimer(signal.ITIMER_REAL, limit)
                        try:
                            exec(compile(t, "<test>", "exec"), dict(ns))
                        finally:
                            signal.setitimer(signal.ITIMER_REAL, 0)
                    ok, err = True, None
                except BaseException as e:
                    err = _err(e)
            r["passed"].append(ok)
            r["errors"].append(err)
            sink.seek(0); sink.truncate()
        results.append(r)
    out.write("\n" + nonce + json.dumps(results) + "\n")
    out.flush()
    os._exit(0)  # skip any atexit hooks the candidate registered
main()
'''

WSL_PROTECTIONS = ["user+mount+net+pid namespaces (unshare -rmnpf)", "no network", "private /proc",
                   "/mnt /home /run /tmp /dev/shm hidden by noexec tmpfs", "read-only root fs", "empty environment",
                   f"ulimit -v {MEM_MB}MB", "ulimit -t", f"ulimit -f {FSIZE_MB}MB", f"ulimit -u {NPROC} (per user namespace)",
                   "timeout -s KILL"]
DOCKER_PROTECTIONS = ["--network none", f"--memory {MEM_MB}m", "--cpus 1", "--pids-limit 64", "--read-only",
                      "noexec tmpfs /tmp", "--cap-drop ALL", "no-new-privileges", "user nobody", "timeout -s KILL"]


class SandboxUnavailable(RuntimeError):
    pass


def _ok(cmd, timeout=60, stdin=None) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _wsl_script(wall: float) -> str:
    h = base64.b64encode(HARNESS.encode()).decode()
    t = f"mount -t tmpfs -o noexec,nosuid,nodev,size={TMP_MB}m tmpfs"
    hide = " && ".join(f"{t} {d}" for d in ("/mnt", "/home", "/run", "/dev/shm", "/tmp"))
    # inner script has no single quotes; the payload arrives on stdin, never on the command line
    # ulimit -u is set inside the new user namespace: the kernel (>= 5.14 ucounts) then counts only sandbox processes,
    # whereas the real uid's count also includes processes ps cannot see (e.g. the WSLg system distro)
    inner = (f"{hide} && mount -o remount,bind,ro / && cd /tmp && echo {h} | base64 -d > h.py "
             f"&& ulimit -v {MEM_MB * 1024} -t {int(wall) + 1} -f {FSIZE_MB * 1024} -u {NPROC} "
             f"&& exec timeout -s KILL {int(wall)} env -i PATH=/usr/bin:/bin HOME=/tmp python3 -I h.py || exit 98")
    return f"exec unshare -rmnpf --mount-proc --kill-child bash -c '{inner}'"


@functools.lru_cache(maxsize=1)
def detect() -> dict | None:
    """Pick a backend once per process. Only trivial probes are run."""
    d = _ok(["docker", "image", "inspect", DOCKER_IMAGE], timeout=30)
    if d is not None and d.returncode == 0:
        return dict(backend="docker", image=DOCKER_IMAGE, protections=DOCKER_PROTECTIONS)
    probe = json.dumps(dict(nonce="N", timeout=2, jobs=[dict(code="def f():\n    return 1\n", entry_point="f", tests=["assert f() == 1"])]))
    w = _ok(["wsl.exe", "-e", "bash", "-c", _wsl_script(10)], timeout=90, stdin=probe.encode())
    if w is not None and w.returncode == 0 and b'N[{"loaded": true' in w.stdout:
        v = _ok(["wsl.exe", "-e", "sh", "-c", "python3 --version; uname -r"], timeout=30)
        return dict(backend="wsl", protections=WSL_PROTECTIONS,
                    versions=v.stdout.decode(errors="replace").split("\n")[:2] if v else [])
    return None


def describe() -> dict:
    """Backend record for results; raises if no safe backend exists."""
    b = detect()
    if b is None:
        raise SandboxUnavailable("no safe sandbox: need Docker with image " + DOCKER_IMAGE +
                                 " present, or WSL with python3, timeout and unprivileged user namespaces (unshare -rmnpf). "
                                 "Refusing to run model code on the host.")
    return b


def run_jobs(jobs: list[dict], per_test_s: float = PER_TEST_S) -> dict:
    """jobs: [{code, entry_point, tests: [python source]}]. Returns {backend, protections, status, results, wall_ms, stderr}.
    results is None when the harness produced no result line (crash, kill, timeout): callers must treat that as failure."""
    b = describe()
    n = sum(len(j["tests"]) + 1 for j in jobs)
    wall = min(MAX_WALL_S, 5 + per_test_s * n)
    nonce = secrets.token_hex(16)
    payload = json.dumps(dict(nonce=nonce, timeout=per_test_s, jobs=jobs)).encode()
    if b["backend"] == "docker":
        cmd = ["docker", "run", "--rm", "-i", "--pull", "never", "--network", "none", "--memory", f"{MEM_MB}m",
               "--memory-swap", f"{MEM_MB}m", "--cpus", "1", "--pids-limit", "64", "--read-only",
               "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={TMP_MB}m", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--user", "65534:65534", "-w", "/tmp", "--env", "HOME=/tmp",
               DOCKER_IMAGE, "timeout", "-s", "KILL", str(int(wall)), "python3", "-I", "-c", HARNESS]
    else:
        cmd = ["wsl.exe", "-e", "bash", "-c", _wsl_script(wall)]
    t0 = time.perf_counter()
    p = _ok(cmd, timeout=wall + 60, stdin=payload)
    ms = (time.perf_counter() - t0) * 1000
    rec = dict(backend=b["backend"], protections=b["protections"], wall_ms=round(ms, 1), results=None)
    if p is None:
        return {**rec, "status": "host_timeout", "stderr": ""}
    out = p.stdout.decode(errors="replace")
    for line in reversed(out.splitlines()):
        if line.startswith(nonce):
            try:
                rec["results"] = json.loads(line[len(nonce):])
            except json.JSONDecodeError:
                break
            if len(rec["results"]) != len(jobs):
                rec["results"] = None
            break
    status = "ok" if rec["results"] is not None else f"no_result(rc={p.returncode})"
    return {**rec, "status": status, "stderr": p.stderr.decode(errors="replace")[-500:]}
