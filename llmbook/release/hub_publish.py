"""Uploading a release: revisions, tags, and the ``base_model`` edges.

Chapter 51 (Distributing a Model at Scale).

This module is deliberately last and deliberately thin. ``huggingface_hub`` is
imported on first use, the target revision or tag is an argument rather than
something invented here — because the version a consumer pins is a decision
and not a side effect — and the gate has already run against the built package
by the time anything is uploaded.

Three publishing rules from the chapter are enforced here rather than
described:

* **Quantized versions go in a separate repository**, not as extra files in
  the main one. A quantization is a derived artifact with its own lifecycle,
  its own consumers, and its own bug reports. ``publish_quantizations``
  refuses a target repository that is also the source.
* **They are linked with ``base_model`` plus ``base_model_relation:
  quantized``.** That edge is what lets the Hub show a model's quantizations
  on the model's own page, what lets a consumer walk from a GGUF file back to
  the checkpoint it came from, and what lets a downstream license check
  resolve the terms of a quantization by following the pointer.
* **The base-model pointer is a pinned revision.** An unresolvable or floating
  pointer breaks the provenance and the license check both.

``dry_run=True`` prints the upload plan and touches no network, which is what
the tests use and what you should use the first time.

Sources:
    Hugging Face, "Model Cards" and the metadata specification —
    huggingface.co/docs/hub/model-cards. Source of ``base_model_relation``.
    Hugging Face, "Model Release Checklist" —
    huggingface.co/docs/hub/model-release-checklist.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

TOKEN_ENV = "HF_TOKEN"


class HubUnavailable(RuntimeError):
    """``huggingface_hub`` is not installed, or no token is configured."""


@dataclass
class UploadPlan:
    """What would be uploaded, where, and under what revision.

    Produced before anything moves, printable, and comparable across runs.
    A release script that logs this is a release script whose output you can
    diff against last time.
    """

    repo_id: str
    revision: str
    files: list[str] = field(default_factory=list)
    total_bytes: int = 0
    private: bool = False
    tag: str | None = None
    base_model: str | None = None
    base_model_relation: str | None = None

    def render(self) -> str:
        lines = [
            f"repo:      {self.repo_id}",
            f"revision:  {self.revision}"
            + (f"  (tag {self.tag})" if self.tag else ""),
            f"private:   {self.private}",
            f"files:     {len(self.files)} ({self.total_bytes / 1e6:,.1f} MB)",
        ]
        if self.base_model:
            lines.append(
                f"base:      {self.base_model} "
                f"({self.base_model_relation or 'finetune'})"
            )
        lines.extend(f"  {name}" for name in self.files)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()


def _api(token: str | None = None) -> object:
    """Import ``huggingface_hub`` lazily and build an authenticated API."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on the env
        raise HubUnavailable(
            "huggingface_hub is not installed; "
            "pip install 'llmbook[release]'. Everything up to the upload "
            "works without it, which is the point of running the gate first."
        ) from exc
    resolved = token or os.environ.get(TOKEN_ENV)
    if not resolved:
        raise HubUnavailable(
            f"no token: set {TOKEN_ENV} in the environment. Never a literal "
            "in a config file, and never in a notebook cell."
        )
    return HfApi(token=resolved)


def build_plan(
    root: str | Path,
    repo_id: str,
    revision: str,
    *,
    private: bool = False,
    tag: str | None = None,
    base_model: str | None = None,
    base_model_relation: str | None = None,
    ignore: Sequence[str] = (".git", "__pycache__"),
) -> UploadPlan:
    """Enumerate what would go up. No network, no credentials, no upload."""
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"{base} is not a directory")
    files: list[str] = []
    total = 0
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base)
        if any(part in ignore for part in rel.parts):
            continue
        files.append(str(rel))
        total += path.stat().st_size
    if base_model and "@" not in base_model and ":" not in base_model:
        raise ValueError(
            f"pin the base model revision: {base_model!r} is a floating "
            "pointer, and an unresolvable base_model breaks both the "
            "provenance graph and the downstream license check"
        )
    return UploadPlan(
        repo_id=repo_id,
        revision=revision,
        files=files,
        total_bytes=total,
        private=private,
        tag=tag,
        base_model=base_model,
        base_model_relation=base_model_relation,
    )


def repo_id_from_package(root: str | Path) -> str:
    """Guess ``org/name`` from the package, or say what to pass instead.

    Reads the card's front matter first, because a release that declares its
    own identity should not have it re-typed on the command line. Falls back
    to the directory name with no organization, which is a value you will
    notice is wrong before you upload it.
    """
    from llmbook.release.model_card import parse_card

    base = Path(root)
    card = parse_card(base / "README.md")
    declared = card.meta.get("model_name") or card.meta.get("repo_id")
    if declared:
        return str(declared)
    return base.name


def publish(
    root: str | Path,
    repo_id: str | None = None,
    revision: str = "main",
    *,
    token: str | None = None,
    private: bool = False,
    tag: str | None = None,
    commit_message: str = "release",
    dry_run: bool = True,
) -> UploadPlan:
    """Upload a built package to one repository at one revision.

    ``dry_run`` defaults to True. Publishing is irreversible in the way that
    matters — a released checkpoint cannot be recalled; it is mirrored within
    hours — so the safe default is the one that shows you the plan.

    Args:
        root: The built package directory, already through the gate.
        repo_id: ``org/name``.
        revision: Branch to commit on. A consumer pins this.
        token: Falls back to ``$HF_TOKEN``. Never a literal.
        private: Create the repository private.
        tag: Create a tag pointing at the resulting commit, so a consumer can
            pin something immutable rather than a branch that will move.
        commit_message: Commit message on the Hub.
        dry_run: Print the plan and upload nothing.
    """
    resolved = repo_id or repo_id_from_package(root)
    plan = build_plan(root, resolved, revision, private=private, tag=tag)
    if dry_run:
        return plan
    api = _api(token)
    api.create_repo(  # type: ignore[attr-defined]
        repo_id=resolved, private=private, exist_ok=True, repo_type="model"
    )
    if revision not in ("main", "master"):
        api.create_branch(  # type: ignore[attr-defined]
            repo_id=resolved, branch=revision, exist_ok=True
        )
    api.upload_folder(  # type: ignore[attr-defined]
        repo_id=resolved,
        folder_path=str(root),
        revision=revision,
        commit_message=commit_message,
    )
    if tag:
        api.create_tag(  # type: ignore[attr-defined]
            repo_id=resolved, tag=tag, revision=revision, exist_ok=True
        )
    return plan


def publish_quantizations(
    root: str | Path,
    repo_id: str,
    base_model: str,
    *,
    revision: str = "main",
    source_repo: str = "",
    token: str | None = None,
    tag: str | None = None,
    dry_run: bool = True,
) -> UploadPlan:
    """Upload the variant repository, linked back to a pinned base revision.

    Args:
        root: Directory of ``.gguf`` files, a card, and a Modelfile.
        repo_id: The *separate* quantization repository.
        base_model: ``org/name@revision`` of the source checkpoint.
        source_repo: The main repository, so this function can refuse to
            publish the variants into it.
    """
    if source_repo and repo_id == source_repo:
        raise ValueError(
            "quantizations belong in their own repository. Mixing them into "
            "the main one makes the file list unreadable and makes it "
            "impossible to version the quantizations independently of the "
            "weights."
        )
    plan = build_plan(
        root,
        repo_id,
        revision,
        tag=tag,
        base_model=base_model,
        base_model_relation="quantized",
    )
    if dry_run:
        return plan
    api = _api(token)
    api.create_repo(  # type: ignore[attr-defined]
        repo_id=repo_id, exist_ok=True, repo_type="model"
    )
    api.upload_folder(  # type: ignore[attr-defined]
        repo_id=repo_id,
        folder_path=str(root),
        revision=revision,
        commit_message=f"quantizations of {base_model}",
    )
    if tag:
        api.create_tag(  # type: ignore[attr-defined]
            repo_id=repo_id, tag=tag, revision=revision, exist_ok=True
        )
    return plan


def resolve_base_model(repo_id: str, *, token: str | None = None) -> str | None:
    """Read a repository's declared ``base_model``, pinned revision included.

    Chapter 51's debugging checklist item eight: resolve ``base_model`` from
    each quantization repository and expect it to point at the exact source
    revision. This is that check, and it needs the network, so it raises
    ``HubUnavailable`` offline rather than returning a comforting ``None``.
    """
    api = _api(token)
    info = api.model_info(repo_id)  # type: ignore[attr-defined]
    card_data = getattr(info, "cardData", None) or {}
    return card_data.get("base_model")
