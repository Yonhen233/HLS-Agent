"""llm layer implementation for candidate_generator.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from ..core.errors import AgentRuntimeError, build_error
from ..core.candidate_sandbox import CandidateSandbox
from . import prompts
from .guards import LLMGuard
from .schemas import CANDIDATE_GENERATION_SCHEMA
from .trace import emit_llm_event


KNOWN_OPERATOR_SEMANTICS = {"Dense", "MatMul", "ReLU", "Add", "ScaleShift", "Conv2D"}


def candidate_generation_contract_errors(op_spec: dict[str, Any]) -> list[str]:
    """Reject candidates that cannot be checked against an independent oracle."""

    op_type = str(op_spec.get("op_type") or "").strip()
    contract = op_spec.get("candidate_contract") if isinstance(op_spec.get("candidate_contract"), dict) else {}
    errors: list[str] = []
    if op_type not in KNOWN_OPERATOR_SEMANTICS:
        if not str(contract.get("operation") or "").strip():
            errors.append(f"Unknown operator {op_type or '<missing>'} requires candidate_contract.operation")
        if not str(contract.get("signature") or "").strip():
            errors.append(f"Unknown operator {op_type or '<missing>'} requires candidate_contract.signature")
        testbench = contract.get("testbench") if isinstance(contract.get("testbench"), dict) else {}
        if not (testbench.get("expected_formula") or testbench.get("reference_output")):
            errors.append(
                f"Unknown operator {op_type or '<missing>'} requires an independent golden oracle in candidate_contract.testbench"
            )
    return errors


class LLMCandidateGenerator:
    """Coordinate LLMCandidateGenerator within the candidate_generator boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    def __init__(self, guard: LLMGuard | None = None):
        """Implement the internal __init__ helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            guard: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        self.guard = guard or LLMGuard()
        self.sandbox = CandidateSandbox()

    def generate(
        self,
        *,
        op_spec: dict[str, Any],
        rag_context: list[dict[str, Any]],
        run_dir: str,
        client,
        permission_gate,
    ) -> dict[str, Any]:
        """Execute generate at the candidate_generator boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            op_spec: Value supplied by the caller and validated by the surrounding schema.
            rag_context: Value supplied by the caller and validated by the surrounding schema.
            run_dir: Value supplied by the caller and validated by the surrounding schema.
            client: Value supplied by the caller and validated by the surrounding schema.
            permission_gate: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        contract_errors = self.validate_operator_contract(op_spec)
        if contract_errors:
            raise AgentRuntimeError(
                build_error(
                    "UnsupportedOperatorError",
                    "; ".join(contract_errors),
                    recoverable=False,
                    source="llm.generate_hls_candidate",
                    suggested_action="Use a static NHWC group=1 Conv2D contract or split the operator before generation.",
                    details={"contract_errors": contract_errors},
                )
            )
        hls_contract = self._hls_contract(op_spec)
        from ..memory.context import record_delivery
        pinned = client.context.get("memory_context", [])
        guidance = self._select_experience_guidance(op_spec, client.context)
        payload, combined, delivery_selection = self._request_payload(op_spec, pinned, guidance, hls_contract, client.context)
        reuse_context = [item for item in combined if item.get("memory_type") != "evaluated_experience"]
        guidance = [item for item in combined if item.get("memory_type") == "evaluated_experience"]
        delivery_hash = record_delivery(client.context, reuse_context + guidance, "candidate_generation", selection=delivery_selection, task=op_spec)
        result = client.complete_json(
            system_prompt=prompts.resolve_prompt(client.context, "candidate_generator"),
            user_prompt=json.dumps(payload, ensure_ascii=False),
            schema=CANDIDATE_GENERATION_SCHEMA,
            temperature=0.2,
        )
        guard = self.guard.validate_candidate_files(result, run_dir)
        if guard["status"] != "valid":
            raise AgentRuntimeError(
                build_error(
                    "PermissionDeniedError",
                    "; ".join(guard["errors"]),
                    recoverable=False,
                    source="llm.generate_hls_candidate",
                )
            )
        sandbox_result = self.sandbox.scan_candidate_payload(result, contract=hls_contract)
        if sandbox_result["status"] != "valid":
            debug_artifact = self._write_rejected_candidate_artifact(result, sandbox_result, client)
            raise AgentRuntimeError(
                build_error(
                    "PermissionDeniedError",
                    "CandidateSandbox rejected generated HLS code.",
                    recoverable=False,
                    source="llm.generate_hls_candidate",
                    details={
                        "violations": sandbox_result["violations"],
                        "llm_debug_artifact": debug_artifact,
                    },
                )
            )
        target_root = Path(run_dir).resolve()
        files = result.get("files", [])
        written: list[str] = []
        for item in files:
            relative_path = item["relative_path"]
            content = item.get("content", "")
            output_path = (target_root / relative_path).resolve()
            decision = permission_gate.check_write_path(str(output_path))
            if decision["decision"] != "allow":
                raise AgentRuntimeError(
                    build_error(
                        "PermissionDeniedError",
                        decision["reason"],
                        recoverable=False,
                        source="llm.generate_hls_candidate",
                    )
                )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
            written.append(str(output_path))
        emit_llm_event(
            client.context,
            "LLMCandidateGenerated",
            {
                "run_id": client.context.get("run_id"),
                "candidate_name": result.get("candidate_name"),
                "file_count": len(written),
            },
        )
        from ..memory.experience import digest, file_digest
        sources = {Path(path).relative_to(target_root).as_posix(): Path(path).read_text(encoding="utf-8") for path in written}
        roles = {Path(item["relative_path"]).as_posix(): item.get("role") for item in files}
        implementation_sources = {name: value for name, value in sources.items()
            if Path(name).suffix in {".h", ".hpp", ".cpp"} and "testbench" not in Path(name).stem.lower()
            and not Path(name).stem.lower().startswith(("tb_", "test_")) and roles.get(name) != "testbench"}
        revision = {"sources": sources, "implementation_sources": implementation_sources, "delivery_sha256": delivery_hash}
        revision_path = target_root / "candidate_history" / (digest(revision) + ".json")
        revision_path.parent.mkdir(parents=True, exist_ok=True)
        revision_path.write_text(json.dumps(revision, ensure_ascii=False), encoding="utf-8")
        emit_llm_event(client.context, "CandidateRevisionRecorded", {"run_id": client.context.get("run_id"),
            "path": str(revision_path), "sha256": file_digest(revision_path), "evidence_refs": [str(revision_path)],
            "delivery_sha256": delivery_hash})
        declarations = {str(item.get("memory_id")): item for item in result.get("experience_decisions", []) if isinstance(item, dict)}
        for item in reuse_context + guidance:
            declaration = declarations.get(str(item.get("id")), {})
            decision = declaration.get("decision", "unresolved")
            if decision not in {"adopted", "rejected", "unresolved"}:
                decision = "unresolved"
            emit_llm_event(client.context, "MemoryUseDeclared", {"run_id": client.context.get("run_id"),
                "memory_id": item.get("id"), "decision": decision, "reason": declaration.get("reason", "No explicit model declaration"),
                "declaration_only": True, "candidate_revision": str(revision_path),
                "evidence_refs": [str(revision_path)] + item.get("evidence_refs", [])})
            from ..memory.design_experience import check_application
            application = check_application(item, declaration, implementation_sources)
            if application is not None:
                application.update(candidate_revision=str(revision_path),
                                   candidate_revision_sha256=file_digest(revision_path), delivery_sha256=delivery_hash)
                application_path = target_root / 'candidate_history' / ('application_' + digest(application) + '.json')
                application_path.write_text(json.dumps(application, ensure_ascii=False), encoding='utf-8')
                emit_llm_event(client.context, 'MemoryApplicationChecked', {
                    'run_id': client.context.get('run_id'), **application,
                    'artifact_path': str(application_path), 'artifact_sha256': file_digest(application_path)})
        return {
            "status": "candidate_generated",
            "source": "llm_generated",
            "files": written,
            "requires_verification": True,
            "candidate_name": result.get("candidate_name"),
            "assumptions": result.get("assumptions", []),
            "sandbox_scan": sandbox_result,
            "reuse_context": {
                "candidate_count": len(rag_context),
                "accepted_count": len(reuse_context),
                "policy": "typed evidence and task-scoped advisory methods; fresh verification required",
                "sources": [item.get("source_id") or item.get("source_run_id") for item in reuse_context],
            },
        }

    @staticmethod
    def _request_payload(op_spec, pinned, guidance, hls_contract, context, max_tokens=None):
        """Pack advice after bounding repair state and accounting for the full user body."""
        from copy import deepcopy
        from ..core.prompt_projection import project_payload, report_view, source_reference, error_view
        from ..core.token_budget import TokenBudgetManager
        from ..memory.context import select_context
        from ..core.context_budget import input_budget
        max_tokens = input_budget(context, explicit_limit=max_tokens)
        task = deepcopy(op_spec)
        repair = task.pop('candidate_generation_context', {})
        if repair:
            repair['source_reference'] = source_reference(repair, context, 'candidate_repair')
            if isinstance(repair.get('last_error'), dict):
                repair['last_error'] = error_view(repair['last_error'], context)
            for key in ('task','op_spec'):
                if repair.get(key) == task:
                    repair[key] = {'context_ref':'op_spec'}
            if isinstance(repair.get('last_report'), dict):
                repair['last_report'] = report_view(repair['last_report'])
            if isinstance(repair.get('repair_evidence'), dict):
                evidence = repair['repair_evidence']
                repair['repair_evidence'] = {key:evidence[key] for key in
                    ('status','error_type','diagnosis','repair_hint','matched_lines','artifact_path') if key in evidence}
            repair = project_payload(repair, context, 'candidate_repair_view', max_tokens)
        payload = {'op_spec':task, 'candidate_generation_context':repair,
            'verified_reuse_context':[], 'evaluated_experience_guidance':[], 'hls_contract':hls_contract,
            'constraints':['Write files only under candidate/ relative path',
                'requires_verification must be true', 'Do not mark candidate as verified',
                'Experience guidance is advisory; current inputs require fresh functional and synthesis evidence',
                'For each supplied experience ID, return experience_decisions with adopted/rejected/unresolved and a concrete reason. This is a declaration, not evidence of benefit.',
                'For an adopted concrete_design_proposal, also return application with target_file, an exact target_snippet from the emitted implementation, parameters and inspections. Bind the actual code; unresolved inspections must stay unresolved. Structure matches do not prove correctness or benefit.',
                'Context source references identify complete evidence files; do not claim to have read their contents.']}
        payload = project_payload(payload, context, 'candidate_input', max_tokens,
            protected=('op_spec','hls_contract','constraints','verified_reuse_context','evaluated_experience_guidance'))
        manager = TokenBudgetManager()
        candidates = [item for item in pinned if item.get('memory_type') != 'evaluated_experience'] + guidance
        budget = max(0, max_tokens - manager.estimate_tokens(payload))
        base_context = deepcopy(payload)
        while True:
            chosen, selection = select_context(task, candidates, budget, context.get('memory_incident'),
                current_context=base_context,
                capabilities=('independent_integer_reference', 'quantization_preservation'))
            payload['verified_reuse_context'] = [item for item in chosen if item.get('memory_type') != 'evaluated_experience']
            payload['evaluated_experience_guidance'] = [item for item in chosen if item.get('memory_type') == 'evaluated_experience']
            overflow = manager.estimate_tokens(payload) - max_tokens
            if overflow <= 0:
                return payload, chosen, selection
            if not chosen or budget == 0:
                raise ValueError('Candidate prompt contract exceeds its context budget')
            budget = max(0, budget-overflow)

    @staticmethod
    def _hls_contract(op_spec: dict[str, Any]) -> dict[str, Any]:
        """Extract only static guard data; code generation still needs verification."""

        type_text = " ".join(
            str(op_spec.get(key, ""))
            for key in ("dtype", "precision", "input_dtype", "output_dtype")
        )
        match = re.search(r"(?:ap_)?fixed\s*<\s*(\d+)", type_text, flags=re.IGNORECASE)
        contract = {
            "data_bitwidth": int(match.group(1)) if match else None,
            "max_complete_partition_elements": int(op_spec.get("max_complete_partition_elements", 256)),
            "top_function": op_spec.get("top_function") or op_spec.get("name"),
            "operator": op_spec.get("op_type"),
            "input_shape": op_spec.get("input_shape"),
            "output_shape": op_spec.get("output_shape"),
            "schedule_policy": {
                "mode": "evidence_driven",
                "initial_candidate": "minimal_synthesizable_structure",
                "max_new_schedule_hypotheses_per_repair": 1,
                "must_preserve_functional_contract": True,
            },
        }
        if str(op_spec.get("op_type")) == "Conv2D":
            params = op_spec.get("operator_params") or op_spec.get("params") or {}
            contract["conv2d"] = {
                "layout": params.get("layout", "NHWC"),
                "weight_layout": "HWIO (kernel_h, kernel_w, input_channel, output_channel)",
                "kernel_size": params.get("kernel_size") or params.get("kernel"),
                "stride": params.get("stride", [1, 1]),
                "padding": params.get("padding", "valid"),
                "groups": params.get("groups", 1),
                "output_channels": params.get("output_channels") or params.get("out_channels"),
                "weights": params.get("weights"),
                "bias": params.get("bias"),
            }
        return contract

    @staticmethod
    def validate_operator_contract(op_spec: dict[str, Any]) -> list[str]:
        """Execute validate_operator_contract at the candidate_generator boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            op_spec: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        errors = candidate_generation_contract_errors(op_spec)
        if str(op_spec.get("op_type")) != "Conv2D":
            return errors
        params = op_spec.get("operator_params") or op_spec.get("params") or {}
        shape = op_spec.get("input_shape")
        if not isinstance(shape, list) or len(shape) != 3 or not all(isinstance(value, int) and value > 0 for value in shape):
            errors.append("Conv2D input_shape must be static [height, width, channels]")
        if str(params.get("layout", "NHWC")).upper() != "NHWC":
            errors.append("Conv2D LLM candidate currently requires NHWC layout")
        if int(params.get("groups", 1)) != 1:
            errors.append("Grouped/depthwise Conv2D is not supported")
        kernel = params.get("kernel_size") or params.get("kernel")
        if not isinstance(kernel, list) or len(kernel) != 2 or not all(isinstance(value, int) and value > 0 for value in kernel):
            errors.append("Conv2D kernel_size must contain two static positive integers")
        stride = params.get("stride", [1, 1])
        if not isinstance(stride, list) or len(stride) != 2 or not all(isinstance(value, int) and value > 0 for value in stride):
            errors.append("Conv2D stride must contain two static positive integers")
        if str(params.get("padding", "valid")).lower() not in {"valid", "same"}:
            errors.append("Conv2D padding must be valid or same")
        if not isinstance(params.get("weights"), list) or not isinstance(params.get("bias"), list):
            errors.append("Conv2D weights and bias must be explicit static arrays")
        return errors

    @staticmethod
    def _select_experience_guidance(op_spec: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
        """Admit pinned, scoped runtime guidance independently of model-supplied tool arguments."""
        from ..memory.experience import applicability
        from ..memory.context import compatible

        versions = (context.get("release_manifest") or {}).get("evolution") or []
        current = applicability(op_spec)
        accepted = []
        for item in context.get("evolution_guidance") or []:
            scope = item.get("applicability")
            if (item.get("memory_type") == "evaluated_experience" and item.get("source") in versions
                    and isinstance(scope, dict)
                    and compatible(op_spec, item.get("transfer_scope") or scope, context.get("memory_incident"))):
                from ..memory.context import project
                accepted.append(project(item))
        return accepted

    @staticmethod
    def _select_reuse_context(op_spec: dict[str, Any], rag_context: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Implement the internal _select_reuse_context helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            op_spec: Value supplied by the caller and validated by the surrounding schema.
            rag_context: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        from ..memory.context import select_context
        return select_context(op_spec, [item for item in rag_context if item.get("memory_type") != "evaluated_experience"], token_budget=2200)[0]

    def _write_rejected_candidate_artifact(self, candidate: dict[str, Any], sandbox_result: dict[str, Any], client) -> str | None:
        """Implement the internal _write_rejected_candidate_artifact helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            candidate: Value supplied by the caller and validated by the surrounding schema.
            sandbox_result: Value supplied by the caller and validated by the surrounding schema.
            client: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        artifact_manager = getattr(client, "context", {}).get("artifact_manager")
        if artifact_manager is None:
            return None
        files = []
        for item in candidate.get("files", []):
            content = str(item.get("content", ""))
            files.append(
                {
                    "relative_path": item.get("relative_path"),
                    "role": item.get("role"),
                    "content": content,
                }
            )
        payload = {
            "candidate_name": candidate.get("candidate_name"),
            "requires_verification": candidate.get("requires_verification"),
            "assumptions": candidate.get("assumptions", []),
            "sandbox_scan": sandbox_result,
            "files": files,
        }
        try:
            return str(
                artifact_manager.write_json(
                    f"llm_debug/rejected_candidate_{int(time.time() * 1000)}.json",
                    payload,
                    "llm_debug",
                )
            )
        except Exception:
            return None
