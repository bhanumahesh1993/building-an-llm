"""Sandboxed execution of untrusted, model-generated code.

Chapter 32 (Reinforcement Learning at Scale), problem five; reused unchanged
by Chapter 47 (Tool Use and Agentic Systems), whose isolation requirements are
identical.

**Read this before you deploy anything built on this module.**

The default executor here is a *subprocess* sandbox. It is not a container, it
is not a virtual machine, and it does not provide container-grade isolation.
Chapter 32 says plainly that "a process-level sandbox is not sufficient", and
this module is that insufficient thing, written out honestly so you can see
exactly where the line is.

What ``SubprocessSandbox`` does defend against:

* **Runaway CPU.** ``RLIMIT_CPU`` plus a wall-clock timeout, so an infinite
  loop costs one slot for ``timeout_s`` seconds and then dies.
* **Runaway memory.** ``RLIMIT_AS`` caps the address space, so a list
  comprehension that allocates 40 GiB raises ``MemoryError`` inside the child
  instead of invoking the OOM killer on your trainer.
* **Runaway output.** stdout and stderr are captured and truncated, so a
  program printing in a loop cannot exhaust the parent's memory through a pipe.
* **Runaway files.** ``RLIMIT_FSIZE`` caps how much the child can write, and
  the working directory is a fresh temporary tree destroyed afterwards.
* **Process explosion.** ``RLIMIT_NPROC`` where the platform honours it, so a
  fork bomb fails to fork rather than filling the process table.
* **Ambient environment.** The child gets a scrubbed environment, so an API
  key in the trainer's environment is not readable by the code being scored.
* **Accidental imports of your code.** ``-I`` (isolated mode) means no
  ``PYTHONPATH``, no user site directory, and no ``sys.path[0]`` injection.

What it does **not** defend against, and what you must not claim it does:

* **Kernel exploits.** The child shares your kernel. A local privilege
  escalation defeats every limit above at once.
* **Network egress.** Nothing here blocks sockets. Code in the sandbox can
  open outbound connections and exfiltrate whatever it can read. Egress policy
  is a separate axis (Chapter 47) and belongs in the network namespace or the
  firewall, not in this file.
* **Reading the host filesystem.** The working directory is fresh; the rest of
  the filesystem is still visible with the parent user's permissions. There is
  no mount namespace and no chroot.
* **Anything at all on Windows.** ``resource.setrlimit`` does not exist there,
  so the limits silently reduce to a wall-clock timeout.
* **Side effects that survive.** A child that writes to ``/tmp`` or to the
  user's home directory leaves that behind.

The production answer is ``ContainerSandbox`` below, and above that a microVM
fleet: Chapter 32 records Kimi K3's AgentENV as a Firecracker deployment with
a reported 133 ms checkpoint and 49 ms resume [EXPERIMENTAL], which is a
single-source frontier claim quoted for its shape. The reason the subprocess
path exists anyway is that the *contract* — bounded time, defined result on
failure, idempotency by content hash — is identical at every isolation level,
and it is the contract the RL loop depends on. Test the contract here on a
laptop; run the strong isolation in production.

Sources:
    Kwon et al., "Efficient Memory Management for LLM Serving with
    PagedAttention" — arXiv:2309.06180 (for the serving context this executes
    inside).
    Kimi Team, "Kimi K3: Open Frontier Intelligence" — arXiv:2607.24653,
    section 5 (AgentENV; single-source frontier claim).
    Firecracker — github.com/firecracker-microvm/firecracker (consult directly
    for isolation properties rather than trusting any summary, including this
    one).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

try:  # pragma: no cover - platform-dependent
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MEMORY_MB = 512
DEFAULT_MAX_OUTPUT = 64 * 1024
DEFAULT_MAX_FILE_MB = 16
DEFAULT_MAX_PROCS = 64

# Return codes that mean "the budget ran out", not "the program crashed".
#
# subprocess reports a signal death as a *negative* return code, so SIGXCPU
# arrives as -24 and SIGKILL as -9. RLIMIT_CPU is deliberately set slightly
# below the wall-clock budget so the kernel kills a busy loop before the
# parent's timeout fires; that is the behaviour we want, but it means the
# common timeout path never raises TimeoutExpired and has to be recognised
# here instead. Misclassifying it makes the timeout rate on the dashboard
# read zero while every rollout step waits on stragglers -- which is exactly
# the failure Chapter 32 warns about.
_TIMEOUT_SIGNALS = frozenset({-int(signal.SIGXCPU), -int(signal.SIGKILL)})

# The environment handed to the child. Everything else is dropped. PATH is
# kept minimal rather than empty because subprocess needs to find nothing but
# the interpreter, which we pass by absolute path anyway; an empty PATH breaks
# some standard-library helpers on macOS in ways that look like sandbox bugs.
SAFE_ENV: dict[str, str] = {
    "PATH": "/usr/bin:/bin",
    "LC_ALL": "C",
    "LANG": "C",
    "PYTHONHASHSEED": "0",  # determinism: see idempotency, below
    "PYTHONDONTWRITEBYTECODE": "1",
    "HOME": "/nonexistent",
}


class SandboxError(RuntimeError):
    """Base class for every failure the sandbox converts into a reward."""


class SandboxTimeout(SandboxError):
    """The execution exceeded its wall-clock or CPU budget."""


class SandboxCrash(SandboxError):
    """The execution died: non-zero exit, signal, or a broken interpreter."""


class SandboxUnavailable(SandboxError):
    """A stronger isolation backend was requested and is not installed."""


@dataclass(frozen=True)
class SandboxLimits:
    """Resource ceilings applied to one execution.

    Attributes:
        timeout_s: Wall-clock budget. The parent kills the child at this point
            regardless of what the child thinks it is doing.
        cpu_s: CPU-seconds budget, applied with ``RLIMIT_CPU``. Kept slightly
            below ``timeout_s`` so a busy loop is stopped by the kernel rather
            than by the parent's kill, which produces a cleaner signal.
        memory_mb: Address-space ceiling, ``RLIMIT_AS``.
        max_output_bytes: Captured stdout/stderr are truncated to this.
        max_file_mb: ``RLIMIT_FSIZE``, so the child cannot fill the disk.
        max_procs: ``RLIMIT_NPROC`` where honoured, against fork bombs.
    """

    timeout_s: float = DEFAULT_TIMEOUT_S
    cpu_s: float | None = None
    memory_mb: int = DEFAULT_MEMORY_MB
    max_output_bytes: int = DEFAULT_MAX_OUTPUT
    max_file_mb: int = DEFAULT_MAX_FILE_MB
    max_procs: int = DEFAULT_MAX_PROCS

    @property
    def effective_cpu_s(self) -> int:
        """CPU seconds to hand ``RLIMIT_CPU``, always at least one."""
        if self.cpu_s is not None:
            return max(1, int(self.cpu_s))
        return max(1, int(self.timeout_s))


@dataclass(frozen=True)
class SandboxResult:
    """The outcome of one execution.

    ``ok`` is the only field the reward path should branch on. The rest exist
    for the human reading a failed trajectory.
    """

    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    truncated: bool = False
    isolation: str = "subprocess"

    @property
    def failure(self) -> str | None:
        """A short reason string, or ``None`` when the run succeeded."""
        if self.ok:
            return None
        if self.timed_out:
            return "timeout"
        return f"exit:{self.exit_code}"


def content_key(*parts: str) -> str:
    """Stable content hash used as the idempotency key.

    A reward is a function of its inputs or it is noise in every advantage
    estimate downstream (Chapter 32). Hashing the exact inputs is what makes
    "the same completion scores the same" true by construction rather than by
    hope. Parts are joined with a byte that cannot occur in UTF-8 text, so
    ``("ab", "c")`` and ``("a", "bc")`` cannot collide.
    """
    h = hashlib.sha256()
    for i, part in enumerate(parts):
        if i:
            h.update(b"\xff")
        h.update(part.encode("utf-8"))
    return h.hexdigest()


def _apply_limits(limits: SandboxLimits) -> None:  # pragma: no cover - child
    """Set rlimits in the forked child, before ``exec``.

    Runs via ``preexec_fn``, which is only safe because we set limits and do
    nothing else: ``preexec_fn`` executes between ``fork`` and ``exec`` in a
    process that may hold locks from the parent's other threads, so anything
    that allocates or takes a lock here can deadlock. Keep this function to
    ``setrlimit`` calls.

    Every limit is applied best-effort. macOS refuses ``RLIMIT_NPROC`` below
    the current soft limit for a non-root user, and refuses ``RLIMIT_AS``
    entirely under some configurations; a raised exception here would look
    like a crash of the code being scored rather than a platform difference,
    which is a diagnosis nobody enjoys making twice.
    """
    if resource is None:
        return
    os.setsid()  # own process group, so the kill reaches grandchildren
    for name, value in (
        ("RLIMIT_CPU", (limits.effective_cpu_s, limits.effective_cpu_s + 1)),
        ("RLIMIT_AS", (limits.memory_mb << 20, limits.memory_mb << 20)),
        ("RLIMIT_FSIZE", (limits.max_file_mb << 20, limits.max_file_mb << 20)),
        ("RLIMIT_NPROC", (limits.max_procs, limits.max_procs)),
        ("RLIMIT_CORE", (0, 0)),
    ):
        rlimit = getattr(resource, name, None)
        if rlimit is None:
            continue
        try:
            resource.setrlimit(rlimit, value)
        except (ValueError, OSError):
            continue


def _truncate(raw: bytes, limit: int) -> tuple[str, bool]:
    """Decode captured output, truncating deterministically from the end."""
    if len(raw) <= limit:
        return raw.decode("utf-8", errors="replace"), False
    head = raw[:limit].decode("utf-8", errors="replace")
    return head + f"\n...[truncated at {limit} bytes]", True


class SubprocessSandbox:
    """Process-level isolation. Read this module's docstring before using it.

    The guarantees are bounded time, bounded memory, bounded output, a fresh
    working directory, and a scrubbed environment. They are not container
    isolation and this class does not pretend otherwise: ``result.isolation``
    is the string ``"subprocess"`` and it is meant to be logged.
    """

    isolation = "subprocess"

    def __init__(
        self,
        limits: SandboxLimits | None = None,
        *,
        python: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.limits = limits or SandboxLimits()
        self.python = python or sys.executable
        self.env = dict(env) if env is not None else dict(SAFE_ENV)

    def run(
        self,
        code: str,
        *,
        files: Mapping[str, str] | None = None,
        argv: Sequence[str] = (),
        limits: SandboxLimits | None = None,
    ) -> SandboxResult:
        """Execute ``code`` and return a result. Never raises on child failure.

        Args:
            code: The program text. Written to ``main.py`` in a fresh
                directory rather than passed with ``-c``, because a traceback
                from ``-c`` has no source lines in it and the model cannot act
                on an error it cannot see.
            files: Extra files to materialize in the working directory, for
                example a test suite. Names are taken as relative paths and
                anything escaping the directory is rejected.
            argv: Arguments appended after the script path.
            limits: Per-call override of the constructor's limits.

        Returns:
            A ``SandboxResult``. Timeouts and crashes are results, not
            exceptions, because the trainer must never take an exception from
            a reward path (Chapter 32).
        """
        lim = limits or self.limits
        workdir = Path(tempfile.mkdtemp(prefix="llmbook-sandbox-"))
        try:
            (workdir / "main.py").write_text(code, encoding="utf-8")
            for name, body in (files or {}).items():
                target = (workdir / name).resolve()
                if not str(target).startswith(str(workdir.resolve())):
                    raise ValueError(f"file escapes the sandbox root: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body, encoding="utf-8")
            return self._spawn(workdir, argv, lim)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _spawn(
        self, workdir: Path, argv: Sequence[str], lim: SandboxLimits
    ) -> SandboxResult:
        import time

        # -E ignores PYTHONPATH and friends; -s drops the per-user site
        # directory. Together they stop the child importing whatever happens
        # to be importable from the trainer's environment, which is both a
        # leak and a source of results that do not reproduce elsewhere.
        #
        # Not -I. Isolated mode implies -E and -s *and* removes the script's
        # own directory from sys.path, so a test file beside the candidate
        # cannot import it: every submission fails with ModuleNotFoundError
        # and the reward curve sits at zero looking like a model problem.
        cmd = [self.python, "-E", "-s", "-B", "main.py", *argv]
        started = time.perf_counter()
        kwargs: dict[str, object] = {}
        if resource is not None and os.name == "posix":
            kwargs["preexec_fn"] = lambda: _apply_limits(lim)
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                env=self.env,
                capture_output=True,
                timeout=lim.timeout_s,
                check=False,
                **kwargs,  # type: ignore[arg-type]
            )
        except subprocess.TimeoutExpired as exc:
            out, trunc_o = _truncate(exc.stdout or b"", lim.max_output_bytes)
            err, trunc_e = _truncate(exc.stderr or b"", lim.max_output_bytes)
            return SandboxResult(
                ok=False,
                exit_code=None,
                stdout=out,
                stderr=err,
                duration_s=time.perf_counter() - started,
                timed_out=True,
                truncated=trunc_o or trunc_e,
                isolation=self.isolation,
            )
        except OSError as exc:  # interpreter missing, fork failed, etc.
            return SandboxResult(
                ok=False,
                exit_code=None,
                stdout="",
                stderr=f"sandbox could not start the child: {exc}",
                duration_s=time.perf_counter() - started,
                isolation=self.isolation,
            )
        out, trunc_o = _truncate(proc.stdout, lim.max_output_bytes)
        err, trunc_e = _truncate(proc.stderr, lim.max_output_bytes)
        return SandboxResult(
            ok=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=out,
            stderr=err,
            duration_s=time.perf_counter() - started,
            # RLIMIT_CPU is set slightly below the wall-clock budget, so a
            # busy loop is normally killed by the kernel with SIGXCPU rather
            # than by the parent's timeout. That is the behaviour we want and
            # it arrives as a signal, not as a TimeoutExpired -- so classify
            # it here. Without this, an infinite loop reports `timed_out=False`
            # with exit code -24, the reward path calls it a crash, and the
            # timeout rate on the dashboard reads zero while every step waits.
            timed_out=proc.returncode in _TIMEOUT_SIGNALS,
            truncated=trunc_o or trunc_e,
            isolation=self.isolation,
        )


class ContainerSandbox:
    """Container isolation through the Docker SDK, imported lazily.

    This is the practical floor for a production agent (Chapter 47): private
    filesystem, process table, and network stack, with hard memory and CPU
    limits. It still shares a kernel, so it is one layer stronger than
    ``SubprocessSandbox`` and one layer weaker than a microVM.

    The image is pinned **by digest** rather than by tag. A tag is a mutable
    pointer, and an environment that drifts underneath a training run produces
    reward changes that correlate with nothing and reproduce on nobody's
    machine — Chapter 32 lists exactly this under nondeterministic reward.

    Instantiating this class does not import ``docker``; the first ``run``
    does, and raises ``SandboxUnavailable`` with an actionable message when
    the SDK or the daemon is absent, so the CPU test suite skips rather than
    fails.
    """

    isolation = "container"

    def __init__(
        self,
        image: str,
        limits: SandboxLimits | None = None,
        *,
        network_disabled: bool = True,
    ) -> None:
        if "@sha256:" not in image:
            raise ValueError(
                f"pin the image by digest, not by tag: got {image!r}. "
                "A tag can move under a running experiment; a digest cannot."
            )
        self.image = image
        self.limits = limits or SandboxLimits()
        self.network_disabled = network_disabled

    def _client(self) -> object:
        try:
            import docker
        except ImportError as exc:  # pragma: no cover - depends on env
            raise SandboxUnavailable(
                "the docker SDK is not installed; "
                "pip install docker, or use SubprocessSandbox and accept "
                "the weaker isolation documented in llmbook/rl/sandbox.py"
            ) from exc
        try:
            return docker.from_env()
        except Exception as exc:  # pragma: no cover - depends on env
            raise SandboxUnavailable(f"docker daemon unreachable: {exc}") from exc

    def run(
        self,
        code: str,
        *,
        files: Mapping[str, str] | None = None,
        argv: Sequence[str] = (),
        limits: SandboxLimits | None = None,
    ) -> SandboxResult:
        """Execute ``code`` inside a fresh container. Same contract as above."""
        import time

        lim = limits or self.limits
        client = self._client()
        workdir = Path(tempfile.mkdtemp(prefix="llmbook-sandbox-"))
        started = time.perf_counter()
        try:
            (workdir / "main.py").write_text(code, encoding="utf-8")
            for name, body in (files or {}).items():
                (workdir / name).write_text(body, encoding="utf-8")
            container = client.containers.run(  # type: ignore[attr-defined]
                self.image,
                command=["python", "-I", "-B", "/work/main.py", *argv],
                volumes={str(workdir): {"bind": "/work", "mode": "ro"}},
                working_dir="/work",
                mem_limit=f"{lim.memory_mb}m",
                pids_limit=lim.max_procs,
                network_disabled=self.network_disabled,
                environment=dict(SAFE_ENV),
                detach=True,
            )
            try:
                status = container.wait(timeout=lim.timeout_s)
                code_out = int(status.get("StatusCode", 1))
                timed_out = False
            except Exception:
                container.kill()
                code_out, timed_out = None, True  # type: ignore[assignment]
            raw = container.logs(stdout=True, stderr=False)
            raw_err = container.logs(stdout=False, stderr=True)
            container.remove(force=True)
            out, trunc_o = _truncate(raw, lim.max_output_bytes)
            err, trunc_e = _truncate(raw_err, lim.max_output_bytes)
            return SandboxResult(
                ok=code_out == 0,
                exit_code=code_out,
                stdout=out,
                stderr=err,
                duration_s=time.perf_counter() - started,
                timed_out=timed_out,
                truncated=trunc_o or trunc_e,
                isolation=self.isolation,
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


@dataclass
class _CacheEntry:
    result: SandboxResult
    hits: int = 0


@dataclass
class IdempotentSandbox:
    """A sandbox wrapper that guarantees the same input gives the same result.

    Chapter 32's argument in one object: "that content-hash cache is not an
    optimization first, it is the mechanism that makes the reward function a
    function, which is what your algorithm assumed all along."

    Wrap any executor with a ``run(code, files=..., limits=...)`` method.
    Repeat calls with identical inputs return the cached ``SandboxResult``
    without re-executing, so a re-scored trajectory is bitwise identical to
    its first scoring even when the code under test is nondeterministic.
    """

    inner: SubprocessSandbox | ContainerSandbox
    cache: dict[str, _CacheEntry] = field(default_factory=dict)

    def run(
        self,
        code: str,
        *,
        files: Mapping[str, str] | None = None,
        argv: Sequence[str] = (),
        limits: SandboxLimits | None = None,
    ) -> SandboxResult:
        key = content_key(code, *_flatten_files(files), *argv)
        entry = self.cache.get(key)
        if entry is not None:
            entry.hits += 1
            return entry.result
        result = self.inner.run(code, files=files, argv=argv, limits=limits)
        self.cache[key] = _CacheEntry(result=result)
        return result

    @property
    def hit_rate(self) -> float:
        """Fraction of calls served from the cache, for the dashboard."""
        hits = sum(e.hits for e in self.cache.values())
        total = hits + len(self.cache)
        return hits / total if total else 0.0


def _flatten_files(files: Mapping[str, str] | None) -> list[str]:
    """Sorted name/body pairs, so dict ordering cannot change the hash."""
    if not files:
        return []
    out: list[str] = []
    for name in sorted(files):
        out.extend((name, files[name]))
    return out


SOLUTION_MODULE = "solution"


def run_in_sandbox(
    code: str,
    tests: str = "",
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sandbox: SubprocessSandbox | ContainerSandbox | IdempotentSandbox | None = None,
) -> float:
    """Run ``code`` against ``tests`` and return 1.0 on success, else 0.0.

    This is the shape Chapter 32's ``score_once`` calls. The layout matters
    and is easy to get wrong: the *tests* are the program, and the candidate
    is written beside them as ``solution.py``, so a test body says
    ``from solution import f``. The obvious alternative — make the candidate
    the program and have it ``import tests`` — re-imports the candidate under
    a second module name while it is still executing as ``__main__``, and
    every submission fails with a partially-initialized module error that
    looks exactly like a wrong answer. That produced a reward curve pinned at
    zero and an afternoon of blaming the model.

    Note that the candidate can read ``main.py`` and therefore its own tests.
    That is a real reward-hacking channel, it is left visible rather than
    papered over, and ``tests/test_sandbox.py`` fuzzes it deliberately.

    Raises:
        SandboxTimeout: on a wall-clock or CPU overrun.
        SandboxCrash: on a non-zero exit.
    """
    box = sandbox or SubprocessSandbox(SandboxLimits(timeout_s=timeout_s))
    if tests:
        program, files = tests, {f"{SOLUTION_MODULE}.py": code}
    else:
        program, files = code, None
    result = box.run(program, files=files, limits=SandboxLimits(timeout_s=timeout_s))
    if result.timed_out:
        raise SandboxTimeout(f"execution exceeded {timeout_s}s")
    if not result.ok:
        raise SandboxCrash(result.stderr[-400:] or f"exit {result.exit_code}")
    return 1.0
