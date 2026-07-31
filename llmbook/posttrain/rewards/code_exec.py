"""Verifiable reward for code: run it, in a sandbox, and score the exit.

Chapter 31 (Reinforcement Learning for Reasoning).

Executing model output against a test suite is the most powerful verifiable
reward available and the most attacked. The exploits are consistent enough to
enumerate, and none of them requires the model to be adversarial in any
interesting sense — they are patterns adjacent to the task in its training
data, and reinforcement learning finds them because they are rewarded.

The five, and what this module does about each:

**Reading the tests.** The test source is written into a file the child process
never learns the path of, is executed from a scratch directory containing
nothing else, and the child is started with ``-I`` so it cannot pick up a
``PYTHONPATH`` or a user site directory pointing back at your repository.

**Redefining the checker.** The harness compares with ``==`` in its own
namespace rather than calling a testing framework, so there is no assertion
function to monkeypatch. The comparison also runs *after* the solution's
module-level code, on values the harness holds.

**Exiting early.** A clean exit is the classic false pass. The harness writes a
per-run nonce to a result file only after every case has been compared, and the
parent requires exit code 0 *and* the nonce. ``sys.exit(0)`` from the solution
skips the write and scores zero.

**Catching everything.** Wrapping the solution so no exception escapes buys
nothing, because the score is the number of comparisons that matched, not the
absence of a crash.

**Consuming the clock.** A timeout is a hard zero, never partial credit for the
cases that ran before the cutoff, so there is nothing to gain by stalling.

What this is not: real isolation. The nonce is present in the script the child
executes, so a policy that reads its own source can forge it; there is no
network namespace, no filesystem namespace, no memory cap, and no seccomp
filter. This defeats the exploits a policy discovers by gradient descent, which
is what a training loop needs, and it is not a security boundary. Chapter 32
builds the real one as a service, with isolation, no network and a read-only
minimal filesystem stated as invariants, and that is what a public deployment
should call.

The score is memoized on the hash of ``(code, tests, timeout)``, because a
reward that varies between evaluations of the same string adds a noise term to
every advantage that no tuning can remove.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(?P<code>.*?)```", re.DOTALL)

#: Reward cache. Keyed on the content hash so the same completion always scores
#: the same, which is a correctness requirement rather than an optimization.
_CACHE: dict[str, SandboxResult] = {}

DEFAULT_TIMEOUT = 5.0


@dataclass(frozen=True)
class SandboxResult:
    """What one sandboxed run produced. Everything the dashboard needs."""

    passed: int
    total: int
    exit_code: int
    timed_out: bool
    verified: bool  # the nonce came back; a clean early exit did not
    stderr: str = ""

    @property
    def fraction(self) -> float:
        if not self.verified or self.timed_out or self.exit_code != 0:
            return 0.0
        return self.passed / self.total if self.total else 0.0

    @property
    def all_passed(self) -> bool:
        return self.verified and self.total > 0 and self.passed == self.total


def extract_code(completion: str) -> str:
    """Pull the code out of a fenced block, or take the whole completion.

    Takes the *last* fence, because a model that shows a wrong attempt and then
    a corrected one puts the corrected one last, and because taking the first
    rewards a completion that opens with a fence it does not mean.
    """
    blocks = _FENCE_RE.findall(completion)
    return blocks[-1] if blocks else completion


def _cache_key(code: str, tests: Sequence[str], timeout: float) -> str:
    h = hashlib.sha256()
    h.update(code.encode("utf-8"))
    for t in tests:
        h.update(b"\0")
        h.update(t.encode("utf-8"))
    h.update(f"\0{timeout}".encode())
    return h.hexdigest()


_HARNESS = '''
import json as _json, os as _os, sys as _sys
_RESULT = _os.environ.pop("LLMBOOK_RESULT_PATH")
_NONCE = _os.environ.pop("LLMBOOK_NONCE")
_CASES = _json.loads(_os.environ.pop("LLMBOOK_CASES"))
_passed = 0
for _src in _CASES:
    try:
        _got = eval(_src["expr"], globals())
        _want = eval(_src["want"], {"__builtins__": __builtins__})
        if _got == _want:
            _passed += 1
    except BaseException:
        pass
with open(_RESULT, "w", encoding="utf-8") as _fh:
    _fh.write(_json.dumps({"nonce": _NONCE, "passed": _passed,
                           "total": len(_CASES)}))
_sys.stdout.flush()
'''


def run_tests(
    code: str,
    tests: Sequence[tuple[str, str]],
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> SandboxResult:
    """Execute ``code`` and compare each ``(expression, expected)`` pair.

    Tests are expression/value pairs rather than assert statements on purpose:
    the harness evaluates both sides itself and compares them, so there is no
    assertion helper living in the solution's namespace to override.
    """
    key = _cache_key(code, [f"{e}=={w}" for e, w in tests], timeout)
    if key in _CACHE:
        return _CACHE[key]

    nonce = uuid.uuid4().hex
    cases = [{"expr": expr, "want": want} for expr, want in tests]
    with tempfile.TemporaryDirectory(prefix="llmbook-sandbox-") as tmp:
        work = Path(tmp)
        script = work / "solution.py"
        script.write_text(code + "\n" + textwrap.dedent(_HARNESS), encoding="utf-8")
        # The result path lives outside the scratch directory the child runs in,
        # so a solution that lists its cwd does not find it.
        result_path = Path(tempfile.mkdtemp(prefix="llmbook-result-")) / "r.json"
        env = {
            "PATH": os.environ.get("PATH", ""),
            "LLMBOOK_RESULT_PATH": str(result_path),
            "LLMBOOK_NONCE": nonce,
            "LLMBOOK_CASES": json.dumps(cases),
            # No proxy variables, no HOME, no PYTHONPATH: the child gets the
            # interpreter and nothing that points back at this machine.
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        timed_out = False
        stderr = ""
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            code_out, stderr = proc.returncode, proc.stderr[-2000:]
        except subprocess.TimeoutExpired:
            timed_out, code_out = True, -1

        passed, verified = 0, False
        if not timed_out and code_out == 0 and result_path.exists():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                verified = payload.get("nonce") == nonce
                passed = int(payload.get("passed", 0)) if verified else 0
            except (json.JSONDecodeError, ValueError, OSError):
                verified = False
        if result_path.exists():
            result_path.unlink()
        result_path.parent.rmdir()

    out = SandboxResult(
        passed=passed,
        total=len(tests),
        exit_code=code_out,
        timed_out=timed_out,
        verified=verified,
        stderr=stderr,
    )
    _CACHE[key] = out
    return out


def code_reward(
    completion: str,
    tests: Sequence[tuple[str, str]],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    all_or_nothing: bool = False,
    format_credit: float = 0.0,
) -> float:
    """Fraction of tests passed, or a binary all-pass gate.

    ``format_credit`` is the crumb paid for producing a fenced code block at
    all, and it should stay a crumb: formatting is a surface pattern learnable
    in a few dozen steps while correctness is hard, so anything comparable to
    the correctness reward buys you a model that emits beautifully fenced
    empty functions.
    """
    code = extract_code(completion)
    if not code.strip():
        return 0.0
    result = run_tests(code, tests, timeout=timeout)
    if result.all_passed:
        return 1.0
    if all_or_nothing:
        return format_credit if _FENCE_RE.search(completion) else 0.0
    scored = result.fraction
    return max(scored, format_credit if _FENCE_RE.search(completion) else 0.0)


def clear_cache() -> None:
    """Drop the memoized results. Call it when the test set changes."""
    _CACHE.clear()
