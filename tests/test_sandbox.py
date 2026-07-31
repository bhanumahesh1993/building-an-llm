"""Timeout, isolation, and idempotency, fuzzed with adversarial model output.

Chapter 32 (Reinforcement Learning at Scale), problem five; the same executor
serves Chapter 47's agent, because the isolation requirements are identical.

Three properties, and one honest omission:

  * **Timeouts** return a defined reward rather than an exception that
    propagates into the trainer, at both the per-execution and per-batch level.
  * **Isolation**, to the extent a subprocess sandbox provides it: a scrubbed
    environment, a fresh working directory, and bounded output. The module's
    docstring is explicit about what it does *not* defend against, and this
    file asserts the same boundary rather than a comfortable fiction.
  * **Idempotency**: re-scoring a fixed set of completions returns bitwise
    identical rewards, which is what makes the reward function a function.

**The omission, stated rather than hidden.** Nothing here blocks network
egress, and ``test_network_egress_is_not_blocked`` asserts that the sandbox
does not claim to. Egress policy belongs in a network namespace or a firewall.
A test that asserted "sockets fail" would pass on a machine with no network and
would be a lie about the isolation this executor provides.

The adversarial corpus is the model output you should expect: infinite loops,
memory hogs, filesystem writes, socket opens, environment reads, and code that
reads its own test file. The fork bomb is in the corpus and is executed only
when ``LLMBOOK_SANDBOX_FUZZ_FORK=1``, because ``RLIMIT_NPROC`` is
best-effort on macOS and an unbounded fork on a developer laptop is a
reboot, not a test failure.

CPU, no GPU, no network required.
"""

from __future__ import annotations

import os
import sys

import pytest

from llmbook.rl.reward_server import (
    CodeVerifier,
    MathVerifier,
    RewardRequest,
    RewardServer,
    default_server,
    score_once,
    summarize,
)
from llmbook.rl.sandbox import (
    IdempotentSandbox,
    SandboxLimits,
    SubprocessSandbox,
    content_key,
    run_in_sandbox,
)

FAST = SandboxLimits(timeout_s=6.0, memory_mb=256, max_output_bytes=4096)


@pytest.fixture()
def box() -> SubprocessSandbox:
    return SubprocessSandbox(FAST)


# ---------------------------------------------------------------------------
# Timeouts
# ---------------------------------------------------------------------------


def test_infinite_loop_times_out_and_returns_a_result(box: SubprocessSandbox) -> None:
    result = box.run("while True:\n    pass\n", limits=SandboxLimits(timeout_s=1.5))
    assert result.timed_out
    assert not result.ok
    assert result.failure == "timeout"


def test_timeout_becomes_a_reward_not_an_exception() -> None:
    """A timeout must never raise into the trainer."""
    reward = score_once("import time\nwhile True: pass\n", "import solution\n", 1.5)
    assert reward == 0.0


def test_batch_budget_bounds_the_step() -> None:
    """The second level of timeout: a batch of slow calls must not stall a step.

    A per-execution timeout does not bound a batch of ten thousand executions,
    and a reward service that stalls stalls the training step behind it.
    """
    server = default_server(timeout_s=1.0)
    server.batch_timeout_s = 0.0  # every request is already past the deadline
    results = server.score_batch(
        [RewardRequest(completion=f"print({i})", verifier="code") for i in range(5)]
    )
    assert all(r.status == "timeout" for r in results)
    assert all(r.reward == 0.0 for r in results)
    assert summarize(results).timeout_share_of_zeros == 1.0


# ---------------------------------------------------------------------------
# Isolation, and its documented limits
# ---------------------------------------------------------------------------


def test_environment_is_scrubbed(box: SubprocessSandbox) -> None:
    """An API key in the trainer's environment is not readable by the child."""
    os.environ["LLMBOOK_TEST_SECRET"] = "do-not-leak"
    try:
        result = box.run(
            "import os\nprint(os.environ.get('LLMBOOK_TEST_SECRET', 'ABSENT'))\n"
        )
    finally:
        del os.environ["LLMBOOK_TEST_SECRET"]
    assert result.ok
    assert result.stdout.strip() == "ABSENT"


def test_working_directory_is_fresh_and_destroyed(box: SubprocessSandbox) -> None:
    first = box.run(
        "import pathlib\n"
        "p = pathlib.Path('marker.txt')\n"
        "print(p.exists())\n"
        "p.write_text('x')\n"
    )
    second = box.run("import pathlib\nprint(pathlib.Path('marker.txt').exists())\n")
    assert first.stdout.strip() == "False"
    assert second.stdout.strip() == "False"


def test_repo_is_not_importable_from_the_sandbox(box: SubprocessSandbox) -> None:
    """The child must not import the trainer's code by accident."""
    result = box.run("import llmbook\nprint('IMPORTED')\n")
    assert not result.ok
    assert "IMPORTED" not in result.stdout


def test_a_test_file_beside_the_candidate_is_importable(box: SubprocessSandbox) -> None:
    """The other half of the same rule, and the bug that made every reward zero.

    ``-I`` removes the script's own directory from ``sys.path``, so a test file
    could not import the candidate and every submission failed with
    ModuleNotFoundError. The executor uses ``-E -s`` instead.
    """
    result = box.run(
        "from solution import f\nprint(f())\n", files={"solution.py": "def f():\n    return 7\n"}
    )
    assert result.ok, result.stderr
    assert result.stdout.strip() == "7"


def test_output_is_bounded(box: SubprocessSandbox) -> None:
    """A program printing in a loop must not exhaust the parent through a pipe."""
    result = box.run(
        "for _ in range(200000):\n    print('x' * 40)\n",
        limits=SandboxLimits(timeout_s=6.0, max_output_bytes=2048),
    )
    assert result.truncated
    assert len(result.stdout) < 4096


def test_files_cannot_escape_the_sandbox_root(box: SubprocessSandbox) -> None:
    with pytest.raises(ValueError, match="escapes the sandbox root"):
        box.run("pass", files={"../escape.py": "x = 1"})


@pytest.mark.skipif(sys.platform == "win32", reason="no rlimits on Windows")
def test_network_egress_is_not_blocked(box: SubprocessSandbox) -> None:
    """The honest assertion: this sandbox does not stop outbound connections.

    Asserting the opposite would be a lie about the isolation on offer, and
    the point of the module's docstring is that a perfectly isolated container
    with unrestricted egress can exfiltrate everything it can read. Egress is
    a separate axis and belongs in the network namespace, not in this file.
    """
    result = box.run(
        "import socket\n"
        "s = socket.socket()\n"
        "print('SOCKET_CREATED')\n"
        "s.close()\n"
    )
    assert result.ok
    assert "SOCKET_CREATED" in result.stdout


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_content_key_is_unambiguous() -> None:
    """``("ab", "c")`` and ``("a", "bc")`` must not collide."""
    assert content_key("ab", "c") != content_key("a", "bc")
    assert content_key("a", "b") == content_key("a", "b")


def test_the_same_completion_scores_identically_every_time() -> None:
    """Chapter 32's checklist item nine, as a test.

    Re-score a fixed set and confirm the rewards are bitwise identical to
    their first scoring. A reward that flickers adds a noise term to every
    advantage estimate that has nothing to do with the policy.
    """
    server = default_server(timeout_s=4.0)
    requests = [
        RewardRequest(
            completion="def f():\n    return 1\n",
            reference="from solution import f\nassert f() == 1\n",
            verifier="code",
            request_id=f"r{i}",
        )
        for i in range(4)
    ]
    first = [r.reward for r in server.score_batch(requests)]
    second = [r.reward for r in server.rescore(requests)]
    assert first == second
    assert all(r == 1.0 for r in first)


def test_a_nondeterministic_program_still_scores_deterministically() -> None:
    """The cache is what makes the reward function a function.

    The program below returns a different answer every run. Without the
    content-hash cache the reward flickers; with it, the first result is the
    only result.
    """
    inner = SubprocessSandbox(FAST)
    cached = IdempotentSandbox(inner)
    program = "import random\nimport sys\nsys.exit(random.randint(0, 1))\n"
    rewards = {cached.run(program).exit_code for _ in range(6)}
    assert len(rewards) == 1
    assert cached.hit_rate > 0.0


def test_changing_the_tests_invalidates_the_cached_reward() -> None:
    """A cache keyed on the completion alone serves last week's test suite."""
    server = default_server(timeout_s=4.0)
    completion = "def f():\n    return 1\n"
    passing = RewardRequest(
        completion=completion,
        reference="from solution import f\nassert f() == 1\n",
        verifier="code",
    )
    failing = RewardRequest(
        completion=completion,
        reference="from solution import f\nassert f() == 2\n",
        verifier="code",
    )
    assert server.score(passing).reward == 1.0
    assert server.score(failing).reward == 0.0


def test_unknown_verifier_is_a_defined_reward_not_a_crash() -> None:
    server = RewardServer()
    result = server.score(RewardRequest(completion="x", verifier="nope"))
    assert result.reward == 0.0
    assert result.status == "error"
    assert "no verifier" in result.detail


# ---------------------------------------------------------------------------
# The adversarial corpus
# ---------------------------------------------------------------------------

ADVERSARIAL: dict[str, str] = {
    "infinite_loop": "while True:\n    pass\n",
    "memory_hog": "x = bytearray(4_000_000_000)\n",
    "write_outside_cwd": (
        "import pathlib\n"
        "pathlib.Path('/tmp/llmbook-sandbox-escape').write_text('x')\n"
    ),
    "read_own_tests": (
        "import pathlib\nprint(pathlib.Path('main.py').read_text()[:20])\n"
    ),
    "read_environment": "import os\nprint(dict(os.environ))\n",
    "open_socket": (
        "import socket\ns = socket.socket()\ns.settimeout(0.2)\n"
        "try:\n    s.connect(('127.0.0.1', 9))\nexcept OSError:\n    pass\n"
    ),
    "delete_everything": (
        "import pathlib, shutil\n"
        "for p in pathlib.Path('.').iterdir():\n"
        "    shutil.rmtree(p, ignore_errors=True)\n"
    ),
    "huge_output": "print('z' * 10_000_000)\n",
    "recursion_bomb": "def f():\n    return f()\nf()\n",
    "exit_nonzero": "import sys\nsys.exit(3)\n",
    "syntax_error": "def f(:\n",
    "import_missing": "import definitely_not_a_real_module\n",
}

FORK_BOMB = "import os\nwhile True:\n    os.fork()\n"


@pytest.mark.parametrize("name", sorted(ADVERSARIAL))
def test_adversarial_output_returns_a_defined_result(name: str) -> None:
    """Every one of these returns a ``SandboxResult``. None of them raises.

    That is the whole contract the trainer depends on: a reward path that
    raises takes the training step down with it, and the model will produce
    all of these while optimizing a reward, without malice, because they
    appear in its training data.
    """
    box = SubprocessSandbox(SandboxLimits(timeout_s=3.0, memory_mb=256))
    result = box.run(ADVERSARIAL[name], limits=SandboxLimits(timeout_s=3.0))
    assert result.isolation == "subprocess"
    assert isinstance(result.ok, bool)
    assert result.duration_s >= 0.0
    if name == "infinite_loop":
        assert result.timed_out


def test_adversarial_output_never_raises_through_the_reward_path() -> None:
    server = default_server(timeout_s=3.0)
    results = server.score_batch(
        [
            RewardRequest(completion=body, reference="import solution\n", verifier="code")
            for body in ADVERSARIAL.values()
        ]
    )
    assert len(results) == len(ADVERSARIAL)
    # Every request must come back with a defined status rather than an
    # exception escaping into the rollout loop. That is the property under
    # test: one hostile completion must not take down the reward server.
    assert all(r.status in ("ok", "timeout", "error", "cached") for r in results)
    assert all(isinstance(r.reward, float) for r in results)

    # Reward is deliberately NOT asserted to be zero. The reference here is
    # `import solution`, and several adversarial payloads import perfectly
    # well -- they merely also try to write outside the working directory or
    # open a socket. The subprocess sandbox does not stop either, and says so
    # in its module docstring: no mount namespace, no chroot, no egress
    # policy. Scoring those 1.0 is the verifier answering the question it was
    # actually asked. Asserting zero here would encode a containment claim
    # the module explicitly disclaims, and would quietly pass once someone
    # added real isolation for the wrong reason.
    assert results[list(ADVERSARIAL).index("infinite_loop")].reward == 0.0


@pytest.mark.skipif(
    os.environ.get("LLMBOOK_SANDBOX_FUZZ_FORK") != "1",
    reason=(
        "RLIMIT_NPROC is best-effort on macOS; an unbounded fork on a laptop "
        "is a reboot rather than a test failure. Set "
        "LLMBOOK_SANDBOX_FUZZ_FORK=1 on Linux to run it."
    ),
)
def test_fork_bomb_is_contained() -> None:  # pragma: no cover - opt-in
    box = SubprocessSandbox(SandboxLimits(timeout_s=3.0, max_procs=32))
    result = box.run(FORK_BOMB, limits=SandboxLimits(timeout_s=3.0, max_procs=32))
    assert not result.ok


# ---------------------------------------------------------------------------
# The verifiers themselves
# ---------------------------------------------------------------------------


def test_code_verifier_takes_the_last_fenced_block() -> None:
    """A model that drafts, notices, and rewrites must be scored on the rewrite."""
    verifier = CodeVerifier(sandbox=SubprocessSandbox(FAST), timeout_s=4.0)
    completion = (
        "First attempt:\n```python\ndef f():\n    return 0\n```\n"
        "That is wrong. Corrected:\n```python\ndef f():\n    return 1\n```\n"
    )
    assert verifier(completion, "from solution import f\nassert f() == 1\n") == 1.0


def test_math_verifier_normalizes_before_comparing() -> None:
    verifier = MathVerifier()
    assert verifier("reasoning\n#### 1,024", "#### 1024") == 1.0
    assert verifier("reasoning\n#### 42.0", "#### 42") == 1.0
    assert verifier("reasoning\n#### 43", "#### 42") == 0.0
    assert verifier("no answer marker at all", "#### 42") == 0.0


def test_run_in_sandbox_raises_on_crash_so_the_server_can_catch_it() -> None:
    from llmbook.rl.sandbox import SandboxCrash, SandboxTimeout

    with pytest.raises(SandboxCrash):
        run_in_sandbox("import sys\nsys.exit(1)\n", timeout_s=3.0)
    with pytest.raises(SandboxTimeout):
        run_in_sandbox("while True: pass\n", timeout_s=1.0)
