"""Isolated execution of model-generated Python. Nothing here ever runs candidate code on the Windows host.

Backends, tried in order:
1. Docker: `docker` CLI works and the image is already present (never pulled). --network none, memory/CPU/pids
   limits, read-only root, noexec tmpfs, all capabilities dropped, nobody user, timeout.
2. WSL: python3 inside WSL in fresh user+mount+net+pid namespaces (`unshare -rmnpf`): no network, a private /proc,
   /mnt (the Windows drives), /home, /run (WSL interop socket), /tmp and /dev/shm covered by empty noexec tmpfs,
   root filesystem remounted read-only, empty environment, ulimit -v/-t/-f/-u (set inside the namespace), and
   `timeout -s KILL` (outside the namespace, so nothing inside can reach it).
   Every one of these is mandatory: if the probe shows any is unavailable, the backend is refused.
3. Otherwise SandboxUnavailable. There is no unsafe fallback.

Process split inside the sandbox. The harness (trusted) never imports or executes candidate code. Each job's code
runs in its own child `python3 -I` process (WSL: in a further nested user namespace, so it holds no capability over
the harness). The trusted test source runs in the harness; every top-level callable the candidate defines appears
there as a proxy that sends the call's arguments to the child and gets back the return value or exception name. Values
cross only as tagged JSON of builtin types (None/bool/int/float/str/bytes/complex/range, list/tuple/set/frozenset/dict,
iterators as lists), decoded by the harness into fresh builtin objects, so the comparison in the test (`==`, assert,
isinstance, ...) is always the harness's own. A child is replaced after a timeout or crash, and every process except
the harness is SIGKILLed and reaped after each job. The harness makes itself non-dumpable and a subreaper (prctl);
under WSL it is pid 1 of its pid namespace. The result line carries an HMAC-SHA256 of the results under a random key
sent on stdin, which the harness never writes out; the host accepts only a line whose tag verifies.

Threat model: the candidate is hostile Python with full control of its own process.
Prevented: faking a pass by printing anything (the child's stdout/stderr are /dev/null; a forged result line has no
valid tag), sys.exit/os._exit/killing itself (no reply = failure), monkeypatching builtins, assert, sys.modules or
__eq__ (only the child is affected; returned objects of other types are rejected), seeing hidden test source or
expected values (they never leave the harness), reading the harness's memory, environment or fds via /proc or ptrace
(non-dumpable, child lacks CAP_SYS_PTRACE), signalling the WSL harness (pid-1 protection; SIGINT ignored), and one job
interfering with a later job (sweep between jobs).
Not prevented: a candidate that legitimately or by luck returns the expected values (e.g. hard-coding dev-test
outputs it was shown); denial of service on its own job (spurious timeouts, exhausting its own limits, killing the
Docker harness: always fail-closed); kernel or WSL/Docker escapes; timing side channels. Tests that pass non-builtin
values (lambdas, custom classes) to the candidate, inspect candidate objects, or rely on in-place mutation of
arguments cannot run under this design and count as failures. Under Docker, `timeout` is pid 1 with the same uid, so
a candidate may tamper with it (drop or replay the genuine result line: no forgery, but a denial of service).
"""
import base64
import functools
import hmac
import json
import secrets
import subprocess
import time

DOCKER_IMAGE = "python:3.12-slim"
MEM_MB, FSIZE_MB, NPROC, TMP_MB = 512, 16, 32, 64
PER_TEST_S, MAX_WALL_S = 5.0, 300
MARK = "APCR-RESULT "

# shared by harness and child: values cross the process boundary only as tagged JSON of builtin types
CODEC = r'''
import json, sys
sys.setrecursionlimit(30000)  # values nested thousands deep must cross (a crash here only fails the job)
_SEQ = {list: "L", tuple: "T", set: "S", frozenset: "F"}
_MAKE = dict(L=list, T=tuple, S=set, F=frozenset, I=iter)
def enc(v):
    t = type(v)
    if v is None or t in (bool, int, float, str):
        return v
    if t in _SEQ:
        return [_SEQ[t]] + [enc(x) for x in v]
    if t is dict:
        return ["D"] + [[enc(k), enc(x)] for k, x in v.items()]
    if t is bytes:
        return ["B", v.hex()]
    if t is complex:
        return ["C", v.real, v.imag]
    if t is range:
        return ["R", v.start, v.stop, v.step]
    if hasattr(t, "__next__"):  # generator, map, zip...: arrives as an iterator over the items
        return ["I"] + [enc(x) for x in v]
    raise TypeError("cannot transfer a value of type " + t.__name__)
def dec(x):
    if type(x) is not list:
        return x
    tag, rest = x[0], x[1:]
    if tag in _MAKE:
        return _MAKE[tag]([dec(y) for y in rest])
    if tag == "D":
        return {dec(k): dec(v) for k, v in rest}
    if tag == "B":
        return bytes.fromhex(rest[0])
    if tag == "C":
        return complex(float(rest[0]), float(rest[1]))
    if tag == "R":
        return range(int(rest[0]), int(rest[1]), int(rest[2]))
    raise ValueError("bad value tag")
def _err(e):
    return (type(e).__name__ + ": " + str(e))[:300]
'''

CHILD = CODEC + r'''
import os
def main():
    rx = os.fdopen(os.dup(0), "r", encoding="utf-8")
    tx = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    def send(**m):
        tx.write(json.dumps(m) + "\n")
        tx.flush()
    ns = {"__name__": "__candidate__"}
    try:
        exec(compile(json.loads(rx.readline()), "<candidate>", "exec"), ns)
    except BaseException as e:
        return send(error=_err(e))
    send(names=[k for k, v in ns.items() if not k.startswith("__") and callable(v) and not isinstance(v, type)])
    for line in rx:
        name, args, kwargs = json.loads(line)
        try:
            send(value=enc(ns[name](*dec(args), **dec(kwargs))))
        except BaseException as e:
            send(exc=[type(e).__name__, str(e)[:300]])
main()
'''

HARNESS = CODEC + r'''
import builtins, contextlib, ctypes, hmac, io, os, signal, subprocess, sys
class CandidateError(Exception):
    pass
def _alarm(*a):
    raise TimeoutError("per-test time limit")
def timed(fn, limit):
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
def sweep():
    """SIGKILL every other process we may signal in this namespace and reap them (we are their (sub)reaper)."""
    for _ in range(10000):
        try:
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            pass
    os._exit(97)  # could not get a clean namespace: no result, which the host treats as failure
def _rebuild(exc):
    name, msg = str(exc[0]), str(exc[1])
    cls = getattr(builtins, name, None)
    if isinstance(cls, type) and issubclass(cls, Exception):
        try:
            return cls(msg)
        except Exception:
            pass
    return CandidateError(name + ": " + msg)
class Child:
    def __init__(self, cmd, code):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        r = self.rpc(code)
        if "error" in r:
            raise CandidateError(str(r["error"]))
        self.names = [str(n) for n in r["names"]]
    def rpc(self, msg):
        self.broken = True
        self.p.stdin.write((json.dumps(msg) + "\n").encode())
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise CandidateError("candidate process exited")
        r = json.loads(line)
        if type(r) is not dict:
            raise CandidateError("malformed reply")
        self.broken = False
        return r
class Holder:
    """The job's child process, started on demand and replaced after a timeout or crash."""
    def __init__(self, cmd, code):
        self.cmd, self.code, self.child = cmd, code, None
    def get(self):
        if self.child is None:
            try:
                self.child = Child(self.cmd, self.code)
            except BaseException:
                self.reset()
                raise
        return self.child
    def reset(self):
        if self.child is not None:
            for f in (self.child.p.stdin, self.child.p.stdout):
                with contextlib.suppress(OSError):
                    f.close()
        self.child = None
        sweep()
def proxy(holder, name):
    def call(*args, **kwargs):
        r = holder.get().rpc([name, enc(args), enc(kwargs)])
        if "exc" in r:
            raise _rebuild(r["exc"])
        return dec(r["value"])
    call.__name__ = call.__qualname__ = name
    return call
def main():
    p = json.loads(sys.stdin.read())
    key, limit, out = p.pop("key").encode(), p["timeout"], sys.stdout
    cmd = list(p["prefix"]) + [sys.executable, "-I", "-c", p["child"]]
    libc = ctypes.CDLL(None, use_errno=True)
    # subreaper: orphans come back to us for sweep(); non-dumpable: children cannot ptrace us or open /proc/<us>/*
    if libc.prctl(36, 1, 0, 0, 0) != 0 or libc.prctl(4, 0, 0, 0, 0) != 0 or libc.prctl(3, 0, 0, 0, 0) != 0:
        os._exit(96)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGALRM, _alarm)
    results = []
    for job in p["jobs"]:
        r = dict(loaded=False, error=None, passed=[], errors=[])
        holder, names, sink = Holder(cmd, job["code"]), [], io.StringIO()
        try:
            names = timed(holder.get, limit).names
            r["loaded"] = job["entry_point"] in names
            if not r["loaded"]:
                r["error"] = "entry point %r not defined" % job["entry_point"]
        except BaseException as e:
            r["error"] = _err(e)
        for t in job["tests"]:
            ok, err = False, r["error"]
            if r["loaded"]:
                ns = {"__name__": "__test__"}
                ns.update((n, proxy(holder, n)) for n in names)
                try:
                    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                        timed(lambda: exec(compile(t, "<test>", "exec"), ns), limit)
                    ok, err = True, None
                except BaseException as e:
                    err = _err(e)
                if holder.child is None or holder.child.broken:
                    holder.reset()
            r["passed"].append(ok)
            r["errors"].append(err)
            sink.seek(0); sink.truncate()
        holder.reset()
        results.append(r)
    sweep()
    body = json.dumps(results)
    out.write("\n" + "APCR-RESULT " + hmac.new(key, body.encode(), "sha256").hexdigest() + body + "\n")
    out.flush()
    os._exit(0)
main()
'''

WSL_PROTECTIONS = ["user+mount+net+pid namespaces (unshare -rmnpf)", "no network", "private /proc",
                   "/mnt /home /run /tmp /dev/shm hidden by noexec tmpfs", "read-only root fs", "empty environment",
                   f"ulimit -v {MEM_MB}MB", "ulimit -t", f"ulimit -f {FSIZE_MB}MB", f"ulimit -u {NPROC} (per user namespace)",
                   "timeout -s KILL (outside the namespace)", "candidate in a separate python3 -I process in a nested user namespace",
                   "harness non-dumpable pid 1, values only as builtin-typed JSON", "HMAC-tagged result line"]
DOCKER_PROTECTIONS = ["--network none", f"--memory {MEM_MB}m", "--cpus 1", "--pids-limit 64", "--read-only",
                      "noexec tmpfs /tmp", "--cap-drop ALL", "no-new-privileges", "user nobody", "timeout -s KILL",
                      "candidate in a separate python3 -I process", "harness non-dumpable, values only as builtin-typed JSON",
                      "HMAC-tagged result line"]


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
    # the harness is exec'd as pid 1 of the pid namespace; timeout stays outside, out of the candidate's reach
    inner = (f"{hide} && mount -o remount,bind,ro / && cd /tmp && echo {h} | base64 -d > h.py "
             f"&& ulimit -v {MEM_MB * 1024} -t {int(wall) + 1} -f {FSIZE_MB * 1024} -u {NPROC} "
             f"&& exec env -i PATH=/usr/bin:/bin HOME=/tmp python3 -I h.py || exit 98")
    return f"exec timeout -s KILL {int(wall)} unshare -rmnpf --mount-proc --kill-child bash -c '{inner}'"


def _payload(key: str, per_test_s: float, jobs: list[dict], backend: str) -> bytes:
    prefix = ["unshare", "-U"] if backend == "wsl" else []  # Docker: already uid nobody with no capabilities
    return json.dumps(dict(key=key, timeout=per_test_s, jobs=jobs, child=CHILD, prefix=prefix)).encode()


def _parse(raw: bytes, key: str) -> list | None:
    """Results from the last line whose HMAC verifies; anything else on stdout is ignored."""
    for line in reversed(raw.decode(errors="replace").splitlines()):
        if line.startswith(MARK):
            tag, body = line[len(MARK):len(MARK) + 64], line[len(MARK) + 64:]
            if hmac.compare_digest(tag.encode(), hmac.new(key.encode(), body.encode(), "sha256").hexdigest().encode()):
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    return None
    return None


@functools.lru_cache(maxsize=1)
def detect() -> dict | None:
    """Pick a backend once per process. Only trivial probes are run."""
    d = _ok(["docker", "image", "inspect", DOCKER_IMAGE], timeout=30)
    if d is not None and d.returncode == 0:
        return dict(backend="docker", image=DOCKER_IMAGE, protections=DOCKER_PROTECTIONS)
    key = secrets.token_hex(32)
    probe = [dict(code="def f():\n    return 1\n", entry_point="f", tests=["assert f() == 1"])]
    w = _ok(["wsl.exe", "-e", "bash", "-c", _wsl_script(10)], timeout=90, stdin=_payload(key, 2, probe, "wsl"))
    if w is not None and w.returncode == 0 and _parse(w.stdout, key) == [dict(loaded=True, error=None, passed=[True], errors=[None])]:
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
    results is None when the harness produced no verified result line (crash, kill, timeout): callers must treat that as failure."""
    b = describe()
    n = sum(len(j["tests"]) + 1 for j in jobs)
    wall = min(MAX_WALL_S, 5 + per_test_s * n)
    key = secrets.token_hex(32)
    payload = _payload(key, per_test_s, jobs, b["backend"])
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
    res = _parse(p.stdout, key)
    rec["results"] = res if isinstance(res, list) and len(res) == len(jobs) else None
    status = "ok" if rec["results"] is not None else f"no_result(rc={p.returncode})"
    return {**rec, "status": status, "stderr": p.stderr.decode(errors="replace")[-500:]}
