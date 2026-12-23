"""Build dcm2bids configuration dicts from structured session definitions.

This module contains pure functions with no filesystem I/O.  All inputs are
dataclasses or simple dicts; the output is a plain ``dict`` ready for
``json.dumps()``.
"""

from __future__ import annotations

from .session_defs import AnatDef, SessionDef, TaskDef


def _b0_id(group: str, subject: str, session: str) -> str:
    """Build a B0FieldIdentifier string.

    >>> _b0_id("encoding", "sub-03", "ses-06")
    'B0map_encoding_sub03_ses06'
    """
    sub = subject.replace("-", "")
    ses = session.replace("-", "")
    return f"B0map_{group}_{sub}_{ses}"


def _task_entities(task: TaskDef, run: int, run_entity: bool) -> str:
    """``custom_entities`` for a BOLD or SBRef: the task, and the run if any.

    The run is written explicitly rather than left to dcm2bids, which numbers
    same-named files by AcquisitionTime: an aborted series that was repeated
    would take a number and shift every later run, and a missing run would
    compress the rest.

    >>> _task_entities(TaskDef("motor", "localizer_motor_run{n}", "first", 2), 2, True)
    'task-motor_run-02'
    """
    entities = f"task-{task.task_label}"
    if run_entity:
        entities += f"_run-{run:02d}"
    return entities


def _runs_by_label(tasks: tuple[TaskDef, ...]) -> dict[str, list[int]]:
    """Run numbers per task label, across every TaskDef carrying that label.

    One label can be split over several TaskDefs (by fieldmap group, or an
    un-numbered protocol followed by a ``_run2`` one), so whether a label gets
    a ``run`` entity is decided here, not per TaskDef.
    """
    runs: dict[str, list[int]] = {}
    for task in tasks:
        for run in task.run_numbers():
            seen = runs.setdefault(task.task_label, [])
            if run in seen:
                raise ValueError(
                    f"run {run} of task {task.task_label!r} is defined by more "
                    "than one task entry; give each entry distinct run numbers "
                    "in the overrides"
                )
            seen.append(run)
    return runs


def _build_bold_description(
    task: TaskDef,
    run: int,
    subject: str,
    session: str,
    *,
    run_entity: bool = False,
    series_number: int | None = None,
    protocol_override: str | None = None,
    series_description: str | None = None,
) -> dict:
    """Build a single BOLD description entry.

    ``series_description`` matches a SeriesDescription that differs from the
    ProtocolName, e.g. a scanner re-reconstruction (``<protocol>_RR``).
    ``run_entity`` adds ``run-NN`` (see ``_task_entities``)."""
    protocol = protocol_override if protocol_override else task.protocol_name(run)
    desc: dict = {
        "id": f"task_{task.task_label}"
        + (f"_run-{run}" if task.is_multi_run else ""),
        "datatype": "func",
        "suffix": "bold",
        "custom_entities": _task_entities(task, run, run_entity),
        # SeriesDescription, not MultibandAccelerationFactor, separates the
        # BOLD from its SBRef (whose description carries a "_SBRef" suffix).
        # The multiband field is absent from sub-06/07's DICOM export, which
        # silently matched nothing; SeriesDescription == ProtocolName holds for
        # all 609 already-converted runs and for the new cohort alike.
        "criteria": {
            "ProtocolName": protocol,
            "SeriesDescription": series_description or protocol,
        },
        "sidecar_changes": {
            "TaskName": task.task_label,
        },
    }
    if series_number is not None:
        desc["criteria"]["SeriesNumber"] = str(series_number)
    if task.fmap_group and task.fmap_group != "none":
        desc["sidecar_changes"]["B0FieldSource"] = _b0_id(
            task.fmap_group, subject, session
        )
    return desc


def _build_sbref_description(
    task: TaskDef,
    run: int,
    subject: str,
    session: str,
    *,
    run_entity: bool = False,
    series_number: int | None = None,
    protocol_override: str | None = None,
    series_description: str | None = None,
) -> dict:
    """Build a single SBRef description entry."""
    if series_description:
        sbref_desc = f"{series_description}_SBRef"
    elif protocol_override:
        sbref_desc = f"{protocol_override}_SBRef"
    else:
        sbref_desc = task.sbref_description(run)
    desc: dict = {
        "id": f"task_{task.task_label}"
        + (f"_run-{run}" if task.is_multi_run else ""),
        "datatype": "func",
        "suffix": "sbref",
        "custom_entities": _task_entities(task, run, run_entity),
        "criteria": {
            "SeriesDescription": sbref_desc,
        },
        "sidecar_changes": {
            "TaskName": task.task_label,
        },
    }
    if series_number is not None:
        desc["criteria"]["SeriesNumber"] = str(series_number)
    if task.fmap_group and task.fmap_group != "none":
        desc["sidecar_changes"]["B0FieldSource"] = _b0_id(
            task.fmap_group, subject, session
        )
    return desc


def _build_anat_description(anat: AnatDef) -> dict:
    """Build an anatomical / DWI description entry."""
    return {
        "id": anat.suffix if anat.datatype == "anat" else f"{anat.suffix}_dir-{anat.acq}",
        "datatype": anat.datatype,
        "suffix": anat.suffix,
        "custom_entities": anat.custom_entities,
        "criteria": {
            "SeriesDescription": anat.series_description,
        },
    }


def _build_fmap_description_seriesnumber(
    direction: str,
    series_number: int,
    group: str,
    intended_for: list[str],
    subject: str,
    session: str,
) -> dict:
    """Build a fieldmap description matched by SeriesNumber."""
    # dcm2bids matches criteria with fnmatch, so an unwildcarded string is an
    # exact match. The description suffix is not stable across cohorts --
    # "se_epi_ap" (sub-03/04/05), "se_epi_ap_encoding" and "se_epi_ap
    # retrieval" (sub-06/07, separator varying by session) -- so anchor on the
    # direction and let SeriesNumber, already exact, do the disambiguation.
    series_desc = f"se_epi_{direction.lower()}*"
    return {
        "datatype": "fmap",
        "suffix": "epi",
        "custom_entities": f"dir-{direction}",
        "criteria": {
            "SeriesDescription": series_desc,
            "SeriesNumber": str(series_number),
        },
        "sidecar_changes": {
            "B0FieldIdentifier": _b0_id(group, subject, session),
        },
    }


def _build_fmap_description_seriesdesc(
    direction: str,
    group: str,
    intended_for: list[str],
    subject: str,
    session: str,
    series_number: int | None = None,
    b0_group: str | None = None,
) -> dict:
    """Build a fieldmap description matched by SeriesDescription suffix.

    When *series_number* is provided, it is added to ``criteria`` alongside
    ``SeriesDescription`` for hybrid matching (needed when two fmap pairs
    share the same SeriesDescription suffix).

    When *b0_group* is provided, it is used for the B0FieldIdentifier instead
    of *group* (allows decoupling the SeriesDescription suffix from the
    B0FieldIdentifier name).
    """
    series_desc = f"se_epi_{direction.lower()}_{group}"
    criteria: dict = {
        "SeriesDescription": series_desc,
    }
    if series_number is not None:
        criteria["SeriesNumber"] = str(series_number)
    return {
        "datatype": "fmap",
        "suffix": "epi",
        "custom_entities": f"dir-{direction}",
        "criteria": criteria,
        "sidecar_changes": {
            "B0FieldIdentifier": _b0_id(b0_group or group, subject, session),
        },
    }


FieldmapInfo = dict[str, dict[str, int]]
"""Mapping from fmap group name to ``{"ap": series_num, "pa": series_num}``."""


def build_config(
    subject: str,
    session: str,
    session_def: SessionDef,
    fmap_info: FieldmapInfo | None = None,
    *,
    run_protocols: dict[str, dict[int, str]] | None = None,
    run_series: dict[str, dict[int, dict[str, int]]] | None = None,
    run_descriptions: dict[str, dict[int, str]] | None = None,
    fmap_desc_map: dict[str, str] | None = None,
    run_entity: tuple[str, ...] | None = None,
) -> dict:
    """Build a complete dcm2bids config dict.

    This is a pure function: same inputs always produce the same output.

    Parameters
    ----------
    subject : str
        Subject ID including prefix (e.g. ``"sub-03"``).
    session : str
        Session ID including prefix (e.g. ``"ses-06"``).
    session_def : SessionDef
        The session type definition (from ``session_defs``).
    fmap_info : dict, optional
        Fieldmap series numbers, keyed by group name.  Required when
        ``session_def.fmap_strategy == "series_number"``.  Example::

            {"encoding": {"ap": 10, "pa": 11},
             "retrieval": {"ap": 28, "pa": 30}}
    run_protocols : dict, optional
        Per-task, per-run ProtocolName overrides.  Example::

            {"FINretrieval": {1: "free_recall_retrieval_run1_attempt2"}}
    run_series : dict, optional
        Per-task, per-run SeriesNumber constraints for BOLD/SBRef.  Example::

            {"FINretrieval": {2: {"bold": 45, "sbref": 44}}}
    run_descriptions : dict, optional
        Per-task, per-run BOLD SeriesDescription, for a series whose
        description differs from its ProtocolName (the SBRef is matched as
        ``<description>_SBRef``).  Example::

            {"TBretrieval": {1: "cued_recall_retrieval_run1_RR"}}
    run_entity : tuple of str, optional
        Task labels that keep a ``run-NN`` entity even with one run in the
        session, so the file is named like the same run in every other
        session (and like its events, which the inventory always numbers).
        Example: ``("TBencoding",)`` for an aborted session holding only
        encoding run 1.

    Returns
    -------
    dict
        A dcm2bids-compatible config dict with a ``"descriptions"`` key.

    Raises
    ------
    ValueError
        If series_number strategy is used but ``fmap_info`` is missing
        required groups, or two task entries define the same run of a label.
    """
    descriptions: list[dict] = []

    # --- Anatomical / DWI ---
    for anat in session_def.anat:
        descriptions.append(_build_anat_description(anat))

    # --- Functional tasks ---
    # A label with more than one run in the session names each run itself;
    # a label with one run keeps no run entity, as dcm2bids would give it,
    # unless the overrides list it in ``run_entity``.
    runs_by_label = _runs_by_label(session_def.tasks)
    keep_run = set(run_entity or ())
    unknown = keep_run - set(runs_by_label)
    if unknown:
        raise ValueError(f"run_entity names task labels not in the session: {sorted(unknown)}")
    for task in session_def.tasks:
        run_entity_here = len(runs_by_label[task.task_label]) > 1 or task.task_label in keep_run
        for run in task.run_numbers():
            proto_ovr = (
                run_protocols.get(task.task_label, {}).get(run)
                if run_protocols else None
            )
            run_meta = (
                run_series.get(task.task_label, {}).get(run)
                if run_series else None
            )
            bold_sn = run_meta.get("bold") if run_meta else None
            sbref_sn = run_meta.get("sbref") if run_meta else None
            desc_ovr = (
                run_descriptions.get(task.task_label, {}).get(run)
                if run_descriptions else None
            )

            descriptions.append(
                _build_bold_description(
                    task, run, subject, session,
                    series_number=bold_sn,
                    run_entity=run_entity_here,
                    protocol_override=proto_ovr,
                    series_description=desc_ovr,
                )
            )
            if task.has_sbref:
                descriptions.append(
                    _build_sbref_description(
                        task, run, subject, session,
                        series_number=sbref_sn,
                        run_entity=run_entity_here,
                        protocol_override=proto_ovr,
                        series_description=desc_ovr,
                    )
                )

    # --- Fieldmaps ---
    for group in session_def.fmap_groups:
        intended_for = session_def.task_ids_for_fmap_group(group)

        if session_def.fmap_strategy == "series_number":
            if fmap_info is None or group not in fmap_info:
                raise ValueError(
                    f"fmap_info missing group {group!r} for "
                    f"{subject}/{session} (strategy=series_number)"
                )
            series = fmap_info[group]
            for direction, key in [("AP", "ap"), ("PA", "pa")]:
                descriptions.append(
                    _build_fmap_description_seriesnumber(
                        direction, series[key], group,
                        intended_for, subject, session,
                    )
                )
        elif session_def.fmap_strategy == "series_description":
            desc_suffix = (
                fmap_desc_map.get(group, group) if fmap_desc_map else group
            )
            for direction, key in [("AP", "ap"), ("PA", "pa")]:
                sn = None
                if fmap_info and group in fmap_info:
                    sn = fmap_info[group].get(key)
                descriptions.append(
                    _build_fmap_description_seriesdesc(
                        direction, desc_suffix,
                        intended_for, subject, session,
                        series_number=sn,
                        b0_group=group,
                    )
                )

    return {"descriptions": descriptions}
