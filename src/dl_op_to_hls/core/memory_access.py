"""Run-scoped memory policy; local trace/checkpoints remain available when off."""
import json


def memory_disabled(context):
    return (context.get("memory_access_policy") or {}).get("mode") == "disabled"


def bind_memory_access(context, state):
    requested = state.task.get("memory_policy", {"mode": "enabled"})
    if not isinstance(requested, dict) or set(requested) != {"mode"} or requested["mode"] not in {"enabled", "disabled"}:
        raise ValueError("Task memory_policy must contain mode=enabled or disabled")
    policy = {"mode": requested["mode"]}
    path = context["run_dir"] / "memory_access_policy.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != policy:
        raise ValueError("Memory access policy changed on resume")
    if policy["mode"] == "disabled" and (state.rag_context or state.retrieved_memories or state.promoted_memories):
        raise ValueError("Disabled-memory run cannot inherit retrieved or promoted memory")
    context["memory_access_policy"] = policy
    if memory_disabled(context):
        context["memory_context"] = []
        context["evolution_guidance"] = []
    artifact = context["artifact_manager"].write_json("memory_access_policy.json", policy, "run_policy")
    state.artifacts["memory_access_policy"] = str(artifact)


def memory_tool_blocked(name, context):
    if not memory_disabled(context):
        return False
    local_tools = {"memory.write_short_term", "memory.compress_run_context"}
    return ((name.startswith("memory.") and name not in local_tools)
            or name.startswith("rag.") or name == "parameter_advisor.recommend")
