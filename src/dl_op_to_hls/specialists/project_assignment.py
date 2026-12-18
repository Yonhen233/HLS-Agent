"""Trusted completion criteria and skills for bounded Codegen assignments."""
from __future__ import annotations

from copy import deepcopy
from ..core.experiment_memory import digest
from ..core.feedback_coverage import extend_read_coverage
from ..core.observation_delivery import model_read_view
from .project_experiment import validate_experiment

from ..core.context_budget import CONTEXT_BUDGET_POLICY

from ..core.project_contracts import normalize_assignment, FEEDBACK_SCHEDULE
from ..core.project_control import CONTROL_POLICY

from ..core.project_work import WORK_POLICY
POLICY = {"version": 10, "supervision": 1, "work": WORK_POLICY, "context_budget": CONTEXT_BUDGET_POLICY, "source_history": "git_worktrees_v1",
    "feedback_interval": FEEDBACK_SCHEDULE["decision_interval"], "feedback_schedule": FEEDBACK_SCHEDULE,
          "assignment_contract": CONTROL_POLICY}
SKILLS = {
    "functional": "Read the implementation and public diagnostics, explain the numerical or interface failure, repair it and check C simulation.",
    "synthesis": "Inspect the same source and HLS reports, obtain a successful synthesis for a functionally verified revision.",
    "metric": "Use synthesis measurements to locate a dependency, memory, timing or resource bottleneck. Choose a local change, compare results and preserve functionality.",
}


def assignment_spec(inputs, limits):
    """Validate the requested milestone against owner-defined hardware limits."""
    inputs = normalize_assignment(inputs)
    kind = inputs.get("milestone", "functional")
    if "experiment" in inputs:
        experiment = inputs["experiment"]
        validate_experiment(experiment, limits)
        # An experiment is dispatched by its public checker stage. The legacy
        # metric field on a planner proposal is never a tool or an acceptance bound.
        return {
            "milestone": "functional" if experiment["stage"] == "csim" else "synthesis",
            "metric": None,
            "experiment": deepcopy(experiment),
        }
    if kind not in SKILLS:
        raise InvalidMilestone("Unknown Codegen milestone")
    metric = inputs.get("metric")
    if kind == "metric" and metric not in limits:
        raise InvalidMilestone(
            "A hardware milestone needs one of the declared limits: " + ", ".join(sorted(limits))
        )
    if kind != "metric" and metric:
        raise InvalidMilestone(
            "Use experiment.pointer for functional observations; only a metric milestone selects a hardware limit"
        )
    spec = {"milestone": kind, "metric": metric or None, "intent": inputs["intent"]}
    return spec


class InvalidMilestone(ValueError):
    """A planner can correct the milestone without changing the owner's contract."""


def record_read_group(progress, records, store):
    """Record navigation coverage once per group; never infer understanding or force a phase."""
    new_facts = False
    read_only = bool(records)
    recent = []
    expanded = []
    for record in records:
        tool, result = record['tool'], record['result']
        if tool not in {'project.inspect', 'project.read', 'context.read_observation'}:
            read_only = False
            continue
        if result.get('status') != 'success':
            continue
        advanced = False
        if tool == 'project.read':
            source = digest([result['path'], result['sha256']])
            lines = progress.setdefault('source_lines', {}).setdefault(source, {})
            # Only count characters actually delivered, including a partially returned last line.
            delivered = result['content'].splitlines()
            for i, line in enumerate(delivered, result['start']):
                key = str(i)
                if len(line) > lines.get(key, -1):
                    lines[key] = len(line)
                    advanced = True
            recent.append({"tool":tool, "path":result['path'], "sha256":result['sha256'],
                           "start":result['start'], "delivered_lines":len(delivered)})
        elif tool == 'project.inspect':
            fingerprint = digest({k:v for k,v in result.items() if k != 'evidence_receipt'})
            inspections = progress.setdefault('inspections', {})
            if fingerprint not in inspections:
                inspections[fingerprint] = result.get('revision')
                advanced = True
            recent.append({"tool":tool, "revision":result.get("revision")})
        else:
            origin = result['reference']
            advanced = extend_read_coverage(progress.setdefault('observation_ranges', {}), origin, result, store)
            # Discovering a directory/key is useful even if it has no inline scalar value.
            for entry in model_read_view(result).get('entries', []):
                key = digest([origin, entry['read']['pointer']])
                paths = progress.setdefault('directory_paths', {})
                if key not in paths:
                    paths[key] = True
                    advanced = True
            recent.append({"tool":tool, "source_sha256":origin, "pointer":result.get("pointer",""),
                           "offset":result.get("offset",0), "kind":result.get("kind")})
        if advanced:
            expanded.append(recent[-1])
            new_facts = True
    if recent:
        progress['recent'] = recent[-4:]
        if expanded:
            progress['last_expansion'] = expanded[-4:]
    progress['streak'] = progress.get('streak', 0) + 1 if read_only and not new_facts else 0
    return False  # Coverage is navigation metadata, never a decision or authority gate.


def read_progress_view(progress):
    """Share bounded locations and the reason for yielding, without granting another task's read capability."""
    return {key:progress[key] for key in ("streak","recent","last_expansion") if key in progress}


def assignment_proof(proof, spec):
    """Expose both verdicts. Only Runtime evidence can complete a milestone."""
    view = dict(proof)
    revision = proof["revision"]
    def passed(stage):
        """Recognize a passing stage only when bound to the current revision."""
        result = proof.get(stage, {})
        return result.get("revision") == revision and result.get("passed") is True
    local_pass = passed("csim")
    if spec["milestone"] in {"synthesis", "metric"}:
        local_pass = local_pass and passed("csynth")
    if spec["milestone"] == "metric":
        local_pass = local_pass and proof["checks"].get(spec["metric"]) is True
    view.update(passed=local_pass and "experiment" not in spec and spec.get("intent") != "investigation", project_passed=proof["passed"], assignment=deepcopy(spec))
    return view
