"""Freeze a task spec and write the file its form is drawn from.

The form file carries what a rater needs and nothing else: not which model the
labels will test, and not the registry's other columns.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ingest import labels_paths, write_file
from .spec import SLACK_S, SpecError, Task, load_task, media_kind

FORMAT = "mmmdata-labels-form"
FORMAT_VERSION = 1


def form(task: Task) -> dict[str, Any]:
    """The form file's content for *task*."""
    missing = [s for s in task.items if not task.media[s]]
    if missing:
        raise SpecError(f"{task.task_id}: the items table gives no media file for {', '.join(missing[:5])}"
                        f"{', ...' if len(missing) > 5 else ''}")
    if task.shape == "segment" and (still := [s for s in task.items if media_kind(task.media[s]) == "image"]):
        raise SpecError(f"{task.task_id}: an image has no time to segment: {', '.join(still[:5])}")
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "task_id": task.task_id,
        "spec_version": task.spec_version,
        "title": task.title,
        "shape": task.shape,
        "card": task.card,
        "slack_s": SLACK_S,
        "levels": [
            {"id": lv.id, "name": lv.name, "within": lv.within, "max_s": lv.max_s,
             "questions": [{"id": q.id, "type": q.type, "prompt": q.prompt, "required": q.required, "min": q.min,
                            "max": q.max, "choices": list(q.choices), "max_length": q.max_length}
                           for q in lv.questions.values()]}
            for lv in task.levels.values()],
        "items": [{"stimulus_id": s, "media": task.media[s], "kind": media_kind(task.media[s]), "length_s": length}
                  for s, length in task.items.items()],
    }


def publish(task_dir: str | Path, labels_dir: str | Path | None = None,
            registry_dir: str | Path | None = None) -> tuple[Task, Path]:
    """Copy the spec to ``tasks/`` and write ``forms/<task_id>.json``.

    Publishing the same files again only rewrites the form. Different files
    under a version that is already frozen are refused.
    """
    if labels_dir is None or registry_dir is None:
        default_labels, default_registry = labels_paths()
        labels_dir, registry_dir = labels_dir or default_labels, registry_dir or default_registry
    task_dir, labels_dir = Path(task_dir), Path(labels_dir)
    if not labels_dir.is_dir():
        raise SpecError(f"no labels directory {labels_dir} (config [paths] labels_dir)")
    task = load_task(task_dir, registry_dir)
    content = form(task)
    frozen = labels_dir / "tasks" / task.task_id / task.spec_version
    if frozen.exists():
        if load_task(frozen, registry_dir).sha256 != task.sha256:
            raise SpecError(f"{task.task_id} {task.spec_version} is already published with different content; "
                            "give the change a new spec_version")
    else:
        # The items table first: a directory without task.toml is not a spec yet.
        for name in (task.items_file, "task.toml"):
            write_file(frozen / name, (task_dir / name).read_bytes()).chmod(0o440)
    out = labels_dir / "forms" / f"{task.task_id}.json"
    return task, write_file(out, (json.dumps(content, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
