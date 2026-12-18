"""Persistent TodoPlan decision loop for contract-based HLS work."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from ..core.context_budget import input_budget
from ..core.project_contracts import (INTENTS, PLANNER_WORK_SCHEMA, QUERY_SCHEMA, normalize_assignment,
    proposal_identity, planner_history, read_planner_source, PlannerReadError)
from ..core.hls_wait import scheduled_hls
from ..core.errors import AgentRuntimeError, build_error
from ..core.experiment_memory import digest as receipt_digest
from ..core.incidents import record_replacements
from ..core.json_schema import validate_json_schema
from ..core.project_decision import decide_json, UnsettledDecision, InvalidDecisionResponse
from ..core.model_context import candidate_snapshot
from ..core.project_workspace import digest, project_service, save_json
from ..core.project_candidates import retained_candidate, candidate_catalog, candidate_view
from ..core.prompt_projection import project_payload
from ..memory import project_agent as memory
from ..skills.task_scope import bind_task_skill, skill_digest
from ..core.project_supervision import ProjectSupervisionMixin
from ..specialists.project_assignment import POLICY, InvalidMilestone, assignment_spec
from ..specialists.project_experiment import EXPERIMENT, InvalidPredictions, UnavailableObservation

from ..core.project_commands import CommandLog, decision_view
from ..core import project_milestones
from ..core.protocol_commit import ProjectCommitMixin
from ..core.project_work import PROFILES, READ_TOOLS, internal_assignment, observation_catalog
from ..llm.decision_codec import ProposalValidationError

from ..core.project_control import (command_schema, CommandRejected, bind_assignment, blocked_result,
    validate_binding, validate_result, assignment_result)
from .project_scheduler import ProjectSchedulerMixin
from .todo import TodoItem
SCHEMA = command_schema()


def applies(task):
    """Identify tasks with an executable immutable HLS project contract."""
    return task.get("task_type") == "hls_project" and bool(task.get("project_contract")) and not task.get("capability_boundary")


class ProjectCoordinator(ProjectSupervisionMixin, ProjectCommitMixin, ProjectSchedulerMixin):
    """Own the plan, role boundaries and durable transitions for one project."""
    def __init__(self, runtime, state):
        """Attach the scheduler to the checkpointed board and the pinned project."""
        self.runtime = runtime
        self.state = state
        self.context = runtime.context
        self.service = project_service(self.context)
        self.board = state.telemetry["project_coordination"]
        if self.board["policy"] != POLICY:
            raise ValueError("Project coordination policy changed on resume")
        self.context["project_coordination"] = True
        self.context["project_work_state"] = self.board
        self.context['project_skill_registry'] = self.runtime.skill_registry
        self.init_supervision()
        self.board.setdefault("planner_work_state", {})
        from ..core.project_requirements import capability_coverage
        self.board['capability_coverage'] = capability_coverage(self.service.contract)
        self.board.setdefault("assignments", {})
        self.board.setdefault("commands", [])
        self.board.setdefault('state_version', 0)
        self.init_scheduler()
        self.command_log = CommandLog(self.context)
        for record in self.command_log.pending(self.board['state_version']):
            self.install_command(record)
        for path in sorted(self.command_log.root.glob('[0-9]*.json')):
            self.complete_terminal_command(self.command_log.read(path))
        self.drain_memory_outbox()

    def checkpoint(self, reason):
        """Commit the Todo list, evidence receipts and budget at the same decision boundary."""
        self.state.evidence_receipts = list(self.context.get("evidence_receipts", []))
        self.runtime.todo_manager.save(self.state.run_id, self.runtime.todo_manager.todo_list)
        self.runtime._create_session_checkpoint(self.state, reason)

    def emit(self, name, data):
        """Append a project event to the shared run trace."""
        self.context["hooks"].emit(name, {"run_id": self.state.run_id, **data})

    def recall(self, phase):
        """Retrieve scoped experience once per technical phase."""
        recalls = self.board.setdefault("recall", {})
        problem = self.board.get('planner_work_state', {}).get('strategy') or self.board.get('reason') or self.state.objective
        key = digest({'phase': phase, 'problem': problem})
        if key not in recalls:
            result = memory.invoke(self.context, self.runtime.agent.registry, "memory.recall_explained",
                                   {"phase": phase, "problem": problem})
            recalls[key] = result.get("results", [])
        suppressed = {item['memory_id'] for item in self.board.get('memory_outbox', {}).values()
                      if item['outcome'] in {'not_applicable', 'counterevidence'}}
        self.state.retrieved_memories = [r for r in recalls[key] if r['id'] not in suppressed]
        self.context["memory_context"] = list(self.state.retrieved_memories)

    def retain_experience(self):
        """Merge independently admitted experience at a phase or terminal boundary."""
        retained = memory.invoke(self.context, self.runtime.agent.registry, "memory.retain_explained",
                                 {"revisions": list(dict.fromkeys(revision for row in self.board['results']
                                     for revision in (row['revision'], (row.get('expert_work_summary') or {}).get('revision'))
                                     if revision))})
        saved = {item["id"]: item for item in self.state.promoted_memories}
        saved.update({item["id"]: item for item in retained.get("promoted", [])})
        self.state.promoted_memories = list(saved.values())
        if retained:
            path = self.context["artifact_manager"].write_json("memory/promoted_memories.json",
                {"run_id": self.state.run_id, "promoted_memories": self.state.promoted_memories}, "memory_promoted")
            self.state.artifacts["promoted_memories"] = str(path)

    def view(self):
        """Build the planner view from explicit assignments and current revision evidence."""
        proof = self.service.accept()
        if any(proof.get(stage, {}).get("reason") == "Build evidence is missing or modified" for stage in ("csim", "csynth")):
            raise ValueError("Build evidence integrity failed; preserve the original revision for owner review")
        pending = self.board.get("plan", {})
        if self.board.get('milestone_dag'):
            pending = project_milestones.view(pending, *project_milestones.outcomes(self.board),
                                              self.board.get('scheduled_work'))
        retained = retained_candidate(self.service)
        history_access = planner_history(self.board, self.context)
        history_access.pop('recent', None)  # The immutable source is shared, not inlined twice.
        results = self.board['results']
        latest = results[-1].get('assignment_result') if results else None
        if latest:
            latest = project_payload(latest, self.context, 'latest_assignment_return', 3000,
                protected=('assignment_id', 'assignment_sha256', 'lifecycle', 'goal_evidence_met',
                           'revision', 'summary_freshness', 'return_reason'))
        return {"objective": self.state.task.get("description") or self.state.objective,
                "limits": self.service.contract["limits"], "plan": pending,
                "decision_memory": decision_view(self.board, self.context),
                "active_assignment": self.board.get("active_todo"),
                "command_feedback": self.board.get("command_feedback"),
                "active_work": self.board['assignments'].get(self.board.get('active_todo'), {}).get('work_checkpoint'),
                "assignments": [{"id": k, "lifecycle": v["lifecycle"], "goal": v["contract"]["goal"],
                                 "intent": v["contract"]["intent"]} for k, v in self.board["assignments"].items()],
                "candidate": candidate_snapshot(proof),
                "history": [{k: v for k, v in r.items() if k not in {'assignment_result', 'expert_work_summary'}}
                            for r in results[-8:]],
                "latest_return": latest, "history_access": history_access,
                "planner_work_state": self.board.get("planner_work_state", {}),
                "query_result": self.board.get("query_result"),
                "completed_evidence_reads": self.board.get('read_results', []),
                "pending_evidence_reads": len(self.board.get('read_queue', [])),
                "capability_coverage": self.board['capability_coverage'],
                "work_capabilities": self.work_capabilities(),
                "plan_reason": self.board.get("reason"), "memory": self.state.retrieved_memories,
                "strategy_review_reason": self.board.get("strategy_review_reason"),
                "assignment_correction": self.board.get("assignment_correction"),
                "retained_candidate": ({k:v for k,v in retained.items() if k not in {"source_dir", "receipts"}}
                                       if retained else None),
                "source_control": self.service.git.view() if self.service.git else None,
                "candidates": candidate_view(self.service),
                "independently_verified": self.verified(proof)}

    def verified(self, proof):
        """Require independent current-revision proof and resolved execution errors."""
        verified = (self.state.verification or {}).get("project_contract_evidence") or {}
        return bool(proof["passed"] and verified.get("passed") and verified.get("revision") == proof["revision"]
                    and (self.state.verification or {}).get('scope') != 'stage_check'
                    and not any(not e.get("resolved") for e in self.state.errors))

    def handoff(self, reason, kind="owner_review"):
        """Close automatic work and retain the outstanding assignment and its evidence."""
        root = Path(self.context["run_dir"])
        path = root / "project_handoff.json"
        active = self.board.get('active_todo')
        row = self.board.get('assignments', {}).get(active)
        if row and row.get('lifecycle') not in {'returned', 'blocked_owner'}:
            row.update(lifecycle='blocked_owner', result=blocked_result(
                row['contract'], root, self.service.revision(), reason))
        # A specialist may already have recorded a richer integrity/capacity handoff.
        if not path.exists():
            save_json(path, {"status": "owner_review_required", "automatic_resume_allowed": False,
                             "reason": reason, "revision": self.service.revision(), "work": self.board["results"],
                             "planner_work_state": self.board.get('planner_work_state'),
                             "capability_coverage": self.board.get('capability_coverage'),
                             "active_assignment": self.board.get('active_todo'), "waiting_job": self.board.get('waiting'),
                             "outstanding_return": row.get('result') if row else None,
                             "required_resolution": "Resolve the stated evidence/capability or contract gap before authorizing further work."})
        self.state.telemetry["project_handoff"] = json.loads(path.read_text(encoding="utf-8"))
        self.state.artifacts["project_handoff"] = str(path)
        detail = self.state.telemetry["project_handoff"].get("reason")
        if isinstance(detail, str):
            reason = detail
        elif isinstance(detail, dict):
            reason = str(detail.get("reason") or detail.get("error_type") or reason)
        if not any(e.get("message")==reason and not e.get("resolved") for e in self.state.errors):
            self.state.errors.append(build_error("ProjectOwnerReviewRequired",reason,recoverable=False,
                source="TodoPlan",details={"handoff":str(path)}).to_dict())
        self.runtime._mark_blocked(self.state, reason, {"source": "TodoPlan"}, kind=kind)
        self.publish_candidate(accepted=False)
        self.board["stage"] = "closed"
        self.checkpoint("project_owner_review_required")

    def publish_candidate(self, *, accepted):
        """Select a deliverable without certifying a partial solution or overwriting the last working branch."""
        working = self.service.revision()
        try:
            best = retained_candidate(self.service)
        except (OSError, ValueError) as error:
            if accepted:
                raise
            best = None
            self.board["retention_error"] = str(error)
        selected = working if accepted or not best else best["revision"]
        delivery = {
            "working_revision": working,
            "selected_revision": selected,
            "retained": best,
            "independently_accepted": accepted,
            "retention_error": self.board.get("retention_error"),
            "source_control": self.service.source_identity(selected) if best or accepted else {},
            "working_branch": self.service.git.active if self.service.git else None,
        }
        if best or accepted:
            self.state.artifacts["delivered_candidate"] = str(self.service.root / "revisions" / selected / "src")
        self.board["delivery"] = delivery
        save_json(Path(self.context["run_dir"]) / "project_delivery.json", delivery)

    def start_branch(self, todo):
        """Apply one planner-pinned branch transition, without resetting later work."""
        branches = self.board.setdefault("branch_starts", {})
        branch = branches.get(todo.id)
        revision = todo.inputs["start_revision"]
        if branch and branch["destination"] != revision:
            raise ValueError("Persisted branch destination changed")
        if branch and branch["done"]:
            return
        identity = self.service.source_identity(revision)
        if not branch:
            branch = {"origin": self.service.diagnostic_baseline(), "destination": revision,
                      "origin_branch": self.service.git.active, "done": False}
            branches[todo.id] = branch
            self.checkpoint("candidate_branch_pinned")
        selected = todo.inputs.get("selected_branch")
        if selected:
            if self.service.git.head(selected) != todo.inputs["start_commit"]:
                raise ValueError("Selected exploration branch advanced before dispatch")
            self.service.git.activate(selected, expected=branch["origin_branch"])
        else:
            commit = todo.inputs.get("start_commit", identity["commit"])
            if self.service.git.blobs(commit) != self.service.git.blobs(identity["commit"]):
                raise ValueError("Pinned branch source differs from its revision")
            self.service.git.fork(todo.id, commit, purpose=getattr(todo, "description", "Planner-selected exploration"))
        branch["done"] = True
        branch["branch"] = self.service.git.active
        self.emit("ProjectCandidateBranchStarted", {"todo": todo.id, **branch})
        self.checkpoint("candidate_branch_started")

    def assignment_inputs(self, decision):
        """Bind strategy and branch choices once before dispatch, independently of prose identity."""
        decision = internal_assignment(decision)
        intent = decision['intent']
        if 'experiment' in decision and intent != 'experiment':
            raise InvalidMilestone('Only an experiment assignment can carry an experiment contract')
        if 'stage' in decision and intent != 'stage_check':
            raise InvalidMilestone('Only a stage_check assignment can select an independent stage')
        if intent in {'investigation', 'stage_check', 'acceptance'} and 'metric' in decision:
            raise InvalidMilestone('This assignment does not optimize a hardware metric')
        if intent == "experiment" and not decision.get("experiment"):
            raise InvalidMilestone("An experiment assignment requires a measurable question")
        spec = assignment_spec(decision, self.service.contract["limits"])
        spec.update(intent=intent, context_mode=decision["context"]["mode"], profile=decision.get('profile'))
        spec['return_conditions'] = list(decision['return_conditions'])
        if decision.get('exploration'):
            spec['exploration'] = decision['exploration']
        if decision["context"]["mode"] == "resume":
            decision = {**decision, "continue_from": decision["context"]["assignment_id"]}
            if spec['context_mode'] != 'resume':
                raise InvalidMilestone('A pinned expert continuation requires explicit resume context')
            previous = next((t for t in self.state.todos if t.id == decision['continue_from']), None)
            returned = self.board['assignments'].get(decision['continue_from'], {})
            if (previous is None or previous.assigned_tool != 'project.optimize' or
                    returned.get('lifecycle') != 'returned' or intent in {'stage_check', 'acceptance'}):
                raise InvalidMilestone('Continue only an existing Codegen assignment in this project')
            spec['continue_from'] = previous.id
            journal = Path(self.context['run_dir']) / 'programs' / (hashlib.sha256(previous.id.encode()).hexdigest()[:24] + '.json')
            if not journal.is_file():
                raise InvalidMilestone('Previous expert has no committed journal')
            saved = json.loads(journal.read_text(encoding='utf-8'))
            if saved.get('pending'):
                raise InvalidMilestone('Previous expert has pending effects; recover them before another assignment')
            spec['continuation_journal'] = {'todo_id': previous.id, 'sha256': hashlib.sha256(journal.read_bytes()).hexdigest()}
        if intent == 'stage_check':
            if 'stage' not in decision:
                raise InvalidMilestone('A stage check must name csim or csynth')
            spec['stage'] = decision['stage']
            spec['milestone'] = 'functional' if decision['stage'] == 'csim' else 'synthesis'
        source = decision['source']
        start = source['kind']
        if (start != 'working' or source.get('fork')) and self.service.git is None:
            raise InvalidMilestone('Candidate and branch selection require the project Git store')
        decision = {**decision, 'source_id': source.get('id'), 'new_branch': source.get('fork', False)}
        if start in {"retained", "candidate"}:
            best = (retained_candidate(self.service) if start == "retained"
                    else candidate_catalog(self.service).get(decision.get("source_id")))
            if not best:
                raise InvalidMilestone("Select an existing measured permanent candidate")
            spec["start_revision"] = best["revision"]
            spec["start_commit"] = best["source_control"]["commit"]
        elif start == "branch":
            if self.service.git is None:
                raise InvalidMilestone("This project has no Git exploration branches")
            name = decision.get("source_id")
            branch = self.service.git.state["branches"].get(name)
            if not branch or not branch["ready"] or branch.get("closed") or branch["kind"] != "working":
                raise InvalidMilestone("Select an existing open exploration branch")
            commit = self.service.git.head(name)
            blobs = self.service.git.blobs(commit)
            hashes = {n: hashlib.sha256(blobs[Path(n).as_posix()]).hexdigest()
                      for n in self.service.contract["files"]}
            revision = digest({"contract": self.service.contract, "sources": hashes})
            self.service.source_identity(revision)
            spec.update(start_revision=revision, start_commit=commit, selected_branch=name)
        elif decision.get("new_branch"):
            revision = self.service.diagnostic_baseline()
            spec.update(start_revision=revision, start_commit=self.service.git.head())
        spec['source_revision'] = spec.get('start_revision', self.service.revision())
        return spec

    def work_capabilities(self):
        profiles = {}
        for profile, (intent, role, tool) in PROFILES.items():
            todo = TodoItem(id='capability_preview', title='Capability preview', description='Capability preview',
                status='pending', priority=1, dependencies=[], assigned_tool=tool,
                assigned_specialist=role, inputs={'intent': intent}, outputs=None, error=None)
            bind_task_skill(self.runtime.skill_registry, todo, self.runtime.selected_skill,
                            has_report=bool(self.state.report), task=self.state.task)
            capability = deepcopy(todo.context_scope['task_skill'])
            if profile == 'readonly':
                capability['allowed_tools'] = [t for t in capability['allowed_tools'] if t in READ_TOOLS]
            profiles[profile] = capability
        return {'profiles': profiles, 'public_sources': list(self.service.contract['files']),
                'observations': observation_catalog(self.service.contract['limits']),
                'private_reference_and_inputs_readable': False,
                'meaning': 'Codegen may read/edit/test and run local experiments within its profile. Verification is independent.'}

    def prepare_delegate(self, proposal, command_id, has_plan=False, *, milestone_id=None, dependencies=(),
                         node_epoch=None, scheduled=False):
        """Compile and bind exactly the planner's assignment; never select queued work."""
        if self.board.get('active_todo') and not (scheduled and proposal['profile'] == 'readonly'):
            raise CommandRejected('An assignment still has unfinished effects')
        if not (self.board.get('plan') or has_plan):
            raise CommandRejected('Supply the initial strategy as plan_update with this assignment')
        intent = internal_assignment(proposal)['intent']
        if intent in {'stage_check', 'acceptance'} and proposal['context']['mode'] != 'new':
            raise CommandRejected('Verification uses independent new context')
        spec = self.assignment_inputs(proposal)
        if milestone_id is not None:
            spec['plan_milestone_id'] = milestone_id
        verification = intent in {'stage_check', 'acceptance'}
        if node_epoch is not None:
            spec['dag_node_epoch'] = node_epoch
            if scheduled and intent == 'investigation':
                proof = self.service.accept()
                if proof['revision'] != spec['source_revision']:
                    raise ValueError('Reader source changed before its snapshot was pinned')
                snapshot_sha = digest(proof)
                directory = Path(self.context['run_dir']) / 'project_reader_evidence'
                directory.mkdir(exist_ok=True)
                path = directory / (snapshot_sha + '.json')
                if not path.exists():
                    save_json(path, proof)
                spec['reader_evidence_sha256'] = snapshot_sha
            # Working-source verification must agree with its direct implementation receipts.
            # An explicitly selected candidate or branch is pinned by assignment_inputs instead.
            if verification and proposal['source']['kind'] == 'working':
                revisions = set()
                for dependency in dependencies:
                    row = self.board['assignments'][dependency]
                    if row['contract']['intent'] in {'implementation', 'stage_check', 'acceptance'}:
                        revisions.add(row['result']['revision'])
                if revisions and revisions != {spec['source_revision']}:
                    raise CommandRejected('Verification source differs from its predecessor evidence. '
                                          'Select the intended measured candidate or revise the dependencies.')
        role = 'VerificationSpecialist' if verification else 'CodegenSpecialist'
        tool = 'project.accept' if verification else 'project.optimize'
        identifier = 'assignment_' + command_id[:24]
        todo = TodoItem(id=identifier, title=proposal['goal'], description=proposal['goal'],
            status='pending', priority=1, dependencies=list(dependencies), assigned_tool=tool,
            assigned_specialist=role, inputs=spec, outputs=None, error=None)
        bind_task_skill(self.runtime.skill_registry, todo, self.runtime.selected_skill,
                        has_report=bool(self.state.report), task=self.state.task)
        todo.context_scope['task_skill'] = deepcopy(self.work_capabilities()['profiles'][proposal['profile']])
        capability = {**todo.context_scope['task_skill'],
                      'public_sources': list(self.service.contract['files']),
                      'measurement': {'tool': ('project.accept' if verification else 'project.check')
                                      if intent != 'investigation' else None,
                                      'stages': [] if intent == 'investigation' else
                                          [spec['stage']] if intent == 'stage_check' else ['csim', 'csynth'],
                                      'private_inputs_available': False},
                      'observations': observation_catalog(self.service.contract['limits'])}
        contract = bind_assignment(identifier, proposal, spec, role, capability)
        todo.inputs = {**spec, 'binding': {'id': identifier, 'sha256': contract['sha256']}}
        return {'todo': todo.to_dict(), 'contract': contract}

    def reject(self, choice, error):
        packet = {'reason': str(error), 'category': getattr(error, 'category', 'command_rejected'),
                  'effects': 'none', 'proposal_sha256': digest(choice) if self.board.get('milestone_dag') else proposal_identity(choice,
                      revision=self.service.revision(), contract=self.service.contract)}
        previous = self.board.get('command_feedback')
        self.board.pop('pending_decision', None)
        self.board['command_feedback'] = packet
        self.board.setdefault('rejected_commands', []).append({'choice': choice, **packet})
        self.emit('ProjectCommandRejected', packet)
        if previous == packet:
            self.handoff('Repeated unchanged rejected command without new evidence: ' + str(error))
        else:
            self.checkpoint('project_command_rejected')

    def propose(self):
        """One decision produces one typed command with a durable acceptance boundary."""
        view = self.view()
        available = (['continue_work', 'return_work', 'read', 'handoff'] if view.get('active_assignment')
                     else ['delegate', 'read', 'handoff'] + (['finish'] if view['independently_verified'] else []))
        milestone_dag = bool(self.board.get('milestone_dag'))
        parallel = bool(self.board.get('parallel_dag'))
        if parallel and not view.get('active_assignment'):
            available.insert(0, 'schedule')
        decision_schema = command_schema(available, milestone_dag=milestone_dag, parallel_dag=parallel)
        view['available_commands'] = available
        feedback = self.feedback_view()
        if feedback:
            view['goal_feedback'] = feedback
            view['feedback_basis'] = feedback['basis']
        user = project_payload({**view,
                                'decision_round': self.board['round'],
                                'command_sequence': len(self.board['commands'])},
            self.context, 'todo_decision', input_budget(self.context, self.runtime.llm_client),
            protected=('objective', 'limits', 'plan', 'command_feedback', 'retained_candidate', 'latest_return', 'decision_memory', 'planner_work_state', 'active_work', 'goal_feedback'))
        planner_client = self.runtime.llm_client.fork_context(self.context, role='TodoPlanDecision')
        choice = decide_json(planner_client, planner_client.context, system_prompt=(
            "You are the continuing TodoPlan Agent and sole project decision maker. Submit ONE typed command. "
            "Supply optional plan_update (strategy/milestones) WITH an action; no standalone set_plan command exists. "
            "On the first delegate include plan_update. " + (
                "Plan meaningful goals as milestones with a stable id, goal and depends_on IDs. "
                "Copy each milestone goal exactly into its assignment. "
                "You may add, replace or remove pending milestones as evidence changes. Send the full updated graph, "
                "preserve active and completed nodes verbatim, and use only the declared milestone fields. "
                "Every remaining milestone must complete before finish. You may put independent immutable evidence reads "
                "in delegate.background_reads to collect while an HLS job runs. " if milestone_dag else
                "Later update the plan when strategy changes. "
            ) +
            ("Use schedule with assignments [{milestone_id,assignment}] to authorize several DAG nodes at once. "
             "The Scheduler runs only dependency-ready jobs, including downstream work once its predecessors return "
             "qualifying evidence. Independent readonly investigations can overlap each other, Codegen or Verification. "
             "Use delegate for one ready milestone. Replan only after the current scheduled executions settle. "
             if parallel else "delegate binds and starts exactly one ready assignment. ") +
            "Select explicit profile, goal, source, return_conditions "
            "and context {mode:new} or {mode:resume,assignment_id:<returned Codegen ID>}. "
            "profile codegen allows continuous reading, editing, local experiments and self-checks. readonly allows investigation only. verification independently accepts a candidate; stage_verification checks one explicit stage. Use work_capabilities for tools, public files and observable quantities. "
            "A returned assignment is not a passing technical stage. Independent current-revision acceptance is required for finish, "
            "which must name that revision. handoff records an owner blocker. read uses an issued immutable reference. "
            "Use work_state for strategy, uncertainty and exclusions; do not repeat the whole plan in each command. "
            "Feedback is advisory and never a second planner. Use current task evidence to choose the next action. "
            "Use request_project_review=true only when an independent check of the overall strategy is useful; it runs asynchronously and does not approve work. "
            "If goal_feedback is present, provide feedback_response with its supplied feedback_basis and "
            "your evidence-based disposition. This records your decision, not approval by the reviewer. "
            "When active_work is present, use continue_work to continue the SAME assignment with optional in-scope focus, "
            "read for more issued evidence, return_work to request a safe formal return, or handoff. "
            "A checkpoint is not assignment completion. Do not delegate a replacement until the expert formally returns. "
            "Judge progress and uncertainty from facts, not read counts alone; allow informative temporary regression. "
            "Use active_work.measured_evidence as the shared receipt trend; expert_interpretation and your work_state are unverified author claims. "
            "Do not infer unseen input distributions or passing-case counts. A missing/paged record means unavailable, not absent. "
            "At a work checkpoint decide whether the current question still advances the goal, what uncertainty or evidence should guide it, and whether to continue or recall. "
            "Leave concrete edits, experiment alternatives and tool sequences to the continuous expert; do not replace its technical reasoning with a patch recipe. "
            "Public source/tool capabilities are authoritative. project.check measures the pinned ENTIRE suite; mismatches count elements, "
            "not test cases or one chosen input. Delegate a meaningful technical objective, not a mandatory sequence of micro-actions. Codegen designs its own local experiments and "
            "records predicted observations before measurement. Do not supply an experiment object or invent numeric ranges on its behalf. "
            "Only owner-declared hardware limits are metric milestones. Codegen chooses the concrete intervention; matching a prediction "
            "does not certify a cause. Temporary experiments normally restore their baseline; Codegen can explicitly retain a clean current passing trial within its delegated objective. Independent acceptance remains required. Mark strategy_change only for a substantive technical change, not a wording edit. "
            "Explicit exploration may allow temporary regression with rationale and next_measurement while retaining the best candidate. "
            "Only TodoPlan chooses source branches; source kind working/retained/candidate/branch must use supplied identities. "
            "Resume retains the prior expert summary and complete interactions; new starts fresh conversational assumptions. "
            "Permissions, unknown effects and integrity errors cannot be bypassed by a new assignment."),
            user_prompt=json.dumps(user, ensure_ascii=False), schema=decision_schema, temperature=0.0)
        try:
            validate_json_schema(choice, decision_schema)
        except ValueError as error:
            raise ProposalValidationError(str(error), choice) from error
        return choice

    def decide(self):
        pending = self.board.get('pending_decision')
        if pending:
            if (pending['expected_version'] != self.board['state_version'] or
                    pending['revision'] != self.service.revision() or digest(pending['choice']) != pending['sha256']):
                raise ValueError('Pending main decision identity or evidence changed')
            choice = pending['choice']
        else:
            try:
                choice = self.propose()
            except ProposalValidationError as error:
                self.reject(error.proposal, error)
                return
        sequence = self.board['state_version']
        command_id = digest({'sequence': sequence, 'choice': choice, 'revision': self.service.revision()})
        if not pending:
            self.board['pending_decision'] = {'choice': choice, 'sha256': digest(choice),
                'expected_version': sequence, 'revision': self.service.revision(), 'command_id': command_id}
            self.emit('ProjectCommandProposed', {'command_id': command_id, 'choice': choice})
            self.checkpoint('project_decision_draft')
        elif pending['command_id'] != command_id:
            raise ValueError('Pending main command identity changed')
        try:
            prepared = self.prepare_command(choice, command_id)
            self.apply_command(choice, command_id, prepared=prepared)
        except (CommandRejected, InvalidMilestone, InvalidPredictions, UnavailableObservation, PlannerReadError) as error:
            self.reject(choice, error)

    def direction(self, choice):
        proposal = choice.get('assignment', {})
        # Plan wording alone is not a technical change or progress signal.
        return {k: proposal.get(k) for k in ('profile', 'source', 'milestone', 'metric', 'stage', 'exploration')}

    def prepare_command(self, choice, command_id):
        milestone_dag = bool(self.board.get('milestone_dag'))
        parallel = bool(self.board.get('parallel_dag'))
        validate_json_schema(choice, command_schema(milestone_dag=True, parallel_dag=parallel) if milestone_dag else SCHEMA)
        action = choice['action']
        active = self.board.get('active_todo')
        row = self.board['assignments'].get(active, {})
        if active and (row.get('lifecycle') != 'checkpoint' or action not in {'continue_work', 'return_work', 'read', 'handoff'}):
            raise CommandRejected('Active work needs a committed checkpoint and a continuation/read/return/handoff decision')
        if not active and action in {'continue_work', 'return_work'}:
            raise CommandRejected('No active work checkpoint to control')
        feedback = self.feedback_view()
        response = choice.get('feedback_response')
        if response and response['basis'] != feedback.get('basis'):
            raise CommandRejected('Feedback response refers to a different project state')
        if feedback and not response:
            raise CommandRejected('Disposition is required for the supplied project-level concern')
        if action == 'finish' and (choice['revision'] != self.service.revision() or not self.verified(self.service.accept())):
            raise CommandRejected('Finish needs independent passing evidence for the named current revision')
        for item in choice.get('memory_feedback', []):
            if item['memory_id'] not in {r['id'] for r in self.state.retrieved_memories}:
                raise CommandRejected('Memory feedback refers to an unretrieved experience')
        prepared = {}
        milestone_id, dependencies = None, []
        if milestone_dag:
            prior_plan = self.board.get('plan', {})
            plan = choice.get('plan_update') or prior_plan
            completed, running = project_milestones.outcomes(self.board)
            try:
                nodes = project_milestones.validate_update(plan, prior_plan, completed, running) if plan else {}
            except ValueError as error:
                raise CommandRejected(str(error), category='invalid_milestone_dag') from error
            if parallel:
                self.prepare_schedule(choice, command_id, nodes, completed, prepared)
            if action == 'delegate':
                milestone_id = choice['milestone_id']
                node = nodes.get(milestone_id)
                if not node or milestone_id in completed or set(node['depends_on']) - completed.keys():
                    raise CommandRejected('Delegate must name a ready milestone in the proposed plan')
                if choice['assignment']['goal'] != node['goal']:
                    raise CommandRejected('The assignment goal must match the selected milestone goal')
                dependencies = [completed[dep]['assignment_id'] for dep in node['depends_on']]
            elif action == 'finish' and (not nodes or set(nodes) - completed.keys()):
                raise CommandRejected('Finish requires every milestone in the final plan to be complete')
        if action == 'delegate':
            binding = {'milestone_id': milestone_id, 'dependencies': dependencies} if milestone_dag else {}
            if parallel:
                binding['node_epoch'] = prepared['dag_node_epochs'][milestone_id]
            prepared.update(self.prepare_delegate(choice['assignment'], command_id, bool(choice.get('plan_update')), **binding))
        try:
            if action == 'read':
                prepared['query_result'] = read_planner_source(self.context, choice['query'])
            # Validate all references before accepting authority; these are local immutable reads.
            prepared['reads'] = [read_planner_source(self.context, q) for q in choice.get('evidence_reads', [])]
        except (KeyError, IndexError, TypeError) as error:
            raise PlannerReadError(str(error)) from error
        prepared['feedback_issue_ids'] = [r['id'] for r in feedback.get('issues', [])] if response else []
        prepared['basis_revision'] = self.service.revision()
        prepared['expected_version'] = self.board['state_version']
        return prepared

    def apply_command(self, choice, command_id, prepared=None):
        prepared = self.prepare_command(choice, command_id) if prepared is None else prepared
        if (prepared['basis_revision'] != self.service.revision() or
                prepared['expected_version'] != self.board['state_version']):
            raise ValueError('Decision evidence changed before atomic acceptance')
        record = self.command_log.accept({'version': self.board['state_version'] + 1,
            'expected_version': self.board['state_version'], 'id': command_id,
            'revision': self.service.revision(), 'choice': choice, 'prepared': prepared})
        self.install_command(record)
        self.drain_memory_outbox()

    def validate_task(self, todo):
        """Run the owner's schema check without a model decision."""
        result = self.runtime._call_tool(self.state, "task.validate_schema", {"task": self.state.task})
        if result.get("error") or result.get("status") in {"error", "failed", "invalid"}:
            raise ValueError("Project task schema validation failed")
        self.runtime.todo_manager.mark_completed(todo.id, result)
        return {"status": "completed", "observation": {"summary": "Owner task validated"}}

    def independent(self):
        """Service committed immutable reads during HLS or before the next decision."""
        queued = self.board.get('read_queue', [])
        if queued:
            query = queued[0]
            try:
                answer = read_planner_source(self.context, query)
            except (KeyError, IndexError, TypeError, PlannerReadError) as error:
                answer = {'status': 'error', 'query': deepcopy(query), 'reason': str(error), 'effects': 'none'}
            self.board.setdefault('read_results', []).append(answer)
            queued.pop(0)
            self.emit('ProjectBackgroundReadCompleted', {'query': deepcopy(query), 'status': answer['status'],
                                                        'job_id': (self.board.get('waiting') or {}).get('job_id')})
            self.checkpoint('project_background_read_completed')
            return True
        return False

    def dispatch(self):
        """Run the committed assignment and return its evidence to the planner."""
        active = self.board.get('active_todo')
        todo = next((t for t in self.state.todos if t.id == active), None)
        row = self.board['assignments'].get(active)
        if todo is None or row is None:
            raise ValueError('Dispatch has no explicitly accepted assignment; implicit queue fallback is forbidden')
        validate_binding(row['contract'], todo.inputs, identifier=todo.id,
                         role=todo.assigned_specialist, goal=todo.description)
        if self.board.get('milestone_dag') and todo.assigned_tool != 'task.validate_schema':
            completed, _ = project_milestones.outcomes(self.board)
            node = next((node for node in self.board['plan']['milestones']
                         if node['id'] == todo.inputs.get('plan_milestone_id')), None)
            if (node is None or node['goal'] != todo.description or set(node['depends_on']) - completed.keys()
                    or todo.dependencies != [completed[dep]['assignment_id'] for dep in node['depends_on']]):
                raise ValueError('Accepted assignment no longer matches its milestone and dependency receipts')
        if row['lifecycle'] == 'assigned':
            if not todo.inputs.get('start_revision') and self.service.revision() != todo.inputs['source_revision']:
                raise ValueError('Working candidate changed after assignment acceptance')
            row['lifecycle'] = 'running'
            self.emit('ProjectAssignmentStarted', {'assignment_id': active, 'assignment_sha256': row['contract']['sha256']})
            self.checkpoint('assignment_started')
        def waiting(job):
            """Checkpoint the tool reservation and immutable HLS job before launch."""
            descriptor = {"todo_id": todo.id, "revision": self.service.revision(), **job}
            if self.board.get("waiting") and self.board["waiting"] != descriptor:
                raise ValueError("Pending HLS job identity changed on reconnect")
            self.board["waiting"] = descriptor
            row["lifecycle"] = "waiting"
            self.emit("ProjectHLSWaiting", self.board["waiting"])
            self.checkpoint("waiting_for_hls")
        def ready(job, status):
            """Record completion before the original tool invocation returns its receipt."""
            self.emit("ProjectHLSReady", {**job, "status": status, "todo_id": todo.id})
            self.board.pop("waiting", None)
            row["lifecycle"] = "running"
            if self.board.get('job_progress'):
                self.board['job_progress']['state'] = status
        def progress(job, status):
            if self.board.get('job_progress') != status:
                self.board['job_progress'] = status
                self.emit('ProjectHLSProgress', {**job, **status, 'revision': self.service.revision()})
                self.checkpoint('hls_progress_observed')
        from contextlib import contextmanager
        @contextmanager
        def assignment_context():
            inbox = self.inbox_for(todo)
            if inbox is not None:
                self.context['project_inbox'] = inbox
            try:
                yield
            finally:
                self.context.pop('project_inbox', None)

        def hls_independent():
            return self.service_readers_during_writer() or self.independent()

        with assignment_context(), scheduled_hls(waiting, hls_independent, ready, progress):
            if todo.assigned_tool == "task.validate_schema":
                result = self.validate_task(todo)
            elif todo.assigned_tool in {"project.optimize", "project.accept"}:
                if todo.inputs.get("start_revision"):
                    self.start_branch(todo)
                if todo.assigned_tool == "project.optimize":
                    spec = assignment_spec(todo.inputs, self.service.contract["limits"])
                    if "experiment" in spec:
                        bases = self.board.setdefault("diagnostic_baselines", {})
                        if todo.id not in bases:
                            bases[todo.id] = self.service.diagnostic_baseline(todo.id)
                            stage = spec["experiment"]["stage"]
                            prior = (self.service.root / "revisions").glob(f"*/{stage}.json")
                            self.board.setdefault("prior_diagnostic_checks", {})[todo.id] = sorted(p.parent.name for p in prior)
                            self.checkpoint("diagnostic_baseline_pinned")
                    previous = self.board.get("technical_phase")
                    if previous and previous != spec["milestone"]:
                        self.aux_memory("retain", self.retain_experience)
                    self.board["technical_phase"] = spec["milestone"]
                    self.aux_memory('recall', lambda: self.recall(spec['milestone']))
                returned = row.get("execution_result")
                if returned:
                    if returned["todo"] != todo.id:
                        raise ValueError("Uncommitted diagnostic return belongs to another assignment")
                    result = {"status":returned["status"]}
                else:
                    result = self.runtime.execute_todo_with_react(self.state, todo)
                    row['execution_result'] = {'todo': todo.id, 'status': result['status']}
                    self.checkpoint('expert_result_before_cleanup')
            else:
                raise ValueError("Unknown project task entrypoint")
        specialist = todo.specialist_result or {}
        local = next((row.get("result", {}) for row in specialist.get("observations", [])
                      if row.get("tool")=="project.optimize"), {})
        baseline = self.board.get("diagnostic_baselines", {}).get(todo.id)
        if baseline and not (Path(self.context["run_dir"]) / "project_handoff.json").exists():
            journal = Path(self.context["run_dir"]) / "programs" / (hashlib.sha256(todo.id.encode()).hexdigest()[:24] + ".json")
            saved = json.loads(journal.read_text(encoding="utf-8")) if journal.is_file() else {}
            if saved.get("pending"):
                raise ValueError("Unfinished diagnostic tool group requires owner review before cleanup")
            events = saved.get("experiments", {}).get("events", [])
            records = {r["call_id"]:receipt_digest(r) for r in saved.get("records", [])}
            if any(records.get(e["id"]) != e["receipt_sha256"] for e in events if e["todo_id"] == todo.id):
                raise ValueError("Diagnostic journal and committed receipts disagree")
            self.service.restore_diagnostic(baseline, todo.id, events)
        self.board.pop("waiting", None)
        self.commit_assignment_return(todo, result, self.service.accept())

    def commit_assignment_return(self, todo, result, proof, *, readonly=False):
        """Merge a settled specialist return and release only its DAG node."""
        row = self.board['assignments'][todo.id]
        specialist = todo.specialist_result or {}
        local = next((item.get('result', {}) for item in specialist.get('observations', [])
                      if item.get('tool') == 'project.optimize'), {})
        if not readonly and todo.status == "completed":
            self.runtime._resolve_errors_after_success(self.state, todo)
        last = {"todo": todo.id, "goal": todo.description, "phase": todo.inputs.get("milestone") or todo.assigned_tool,
                "status": result["status"], "summary": str(specialist.get("summary") or result["status"])[:1200],
                "revision": proof["revision"], "functional": proof["csim"].get("passed"),
                "synthesis": proof["csynth"].get("passed"), "metrics": proof["metrics"]}
        verification = specialist.get("metrics") or {}
        if "validation_outcome" in verification:
            last["validation_outcome"] = verification["validation_outcome"]
        if local.get("continuity", {}).get("work_summary"):
            last["expert_work_summary"] = local["continuity"]["work_summary"]
        last['work_summary_missing'] = not bool(local.get('continuity', {}).get('work_summary')) if todo.assigned_tool == 'project.optimize' else False
        if local.get('return_kind'):
            last['return_kind'] = local['return_kind']
        if local.get("recent_check_facts"):
            last["check_facts"] = local["recent_check_facts"]
        if local.get('measured_evidence'):
            last['measured_evidence'] = local['measured_evidence']
        reason = local.get("return_reason")
        if reason:
            last["return_reason"] = reason
            last["read_progress"] = local.get("read_progress", {})
        finding = local.get("finding")
        if finding:
            last["finding"] = finding
        packet = local.get('assignment_result') or verification.get('assignment_result')
        if packet is None:
            # A hard failure may occur before the expert can return. Preserve only
            # existing facts; never generate a paid closing summary or mark success.
            packet = blocked_result(row['contract'], self.context['run_dir'], proof['revision'],
                'expert_failed_before_return', {'specialist_errors': specialist.get('errors', []), 'outputs': todo.outputs})
        validate_result(row['contract'], packet, run_dir=self.context['run_dir'])
        if readonly and packet['revision'] != todo.inputs['source_revision']:
            raise ValueError('Readonly DAG return belongs to another source revision')
        row.update(result=packet, lifecycle=packet['lifecycle'])
        if self.board.get('active_todo') == todo.id:
            self.board.pop('active_todo')
        last.update(assignment_result=packet, goal_evidence_met=packet['goal_evidence_met'])
        if todo.inputs.get('plan_milestone_id'):
            node = todo.inputs['plan_milestone_id']
            last.update(milestone_id=node, dag_node_epoch=todo.inputs.get('dag_node_epoch'),
                        milestone_sha256=digest(self.dag_nodes()[node]))
            entry = self.board.get('scheduled_work', {}).get(node)
            if entry and entry.get('assignment_id') == todo.id:
                entry['status'] = 'completed' if project_milestones.completion_basis(packet) else 'blocked'
                if entry['status'] == 'blocked':
                    entry['reason'] = packet.get('return_reason')
        todo.outputs = {**(todo.outputs or {}), 'assignment_result': packet}
        history = self.board["results"]
        history.append(last)
        self.board['round'] += 1
        if self.board['stage'] == 'dispatch':
            self.board['stage'] = 'schedule' if any(row['status'] == 'queued'
                for row in self.board.get('scheduled_work', {}).values()) else 'decide'
        self.emit("ProjectAssignmentReturned", last)
        errors = specialist.get("errors") or ([todo.error] if todo.error else [])
        if packet["lifecycle"] == "blocked_owner" or (Path(self.context["run_dir"]) / "project_handoff.json").exists() or any(
                e.get("recoverable") is False or e.get("error_type") in {"PermissionDeniedError", "ProjectEvidenceIntegrityError"}
                for e in errors):
            self.handoff("Assignment requires owner review")
            return
        self.checkpoint("project_assignment_returned")
        if self.board.get('parallel_dag'):
            self.deliver_dag_results()

    def run(self):
        """Resume the persisted control state and stop on completion or handoff."""
        if self.runtime.selected_skill is None or self.runtime.selected_skill.name != "project_optimization_flow":
            raise ValueError("Contract-based projects require the approved project skill")
        pinned = skill_digest(self.runtime.selected_skill)
        if self.board.setdefault("skill_digest", pinned) != pinned:
            raise ValueError("The project playbook changed since the previous checkpoint")
        if self.board['capability_coverage']['blocking_requirements']:
            self.handoff('Required acceptance conditions have no supported checker: ' +
                         ', '.join(self.board['capability_coverage']['blocking_requirements']))
            self.close_reviews()
            return self.state
        try:
            self.deliver_dag_results()
            while self.board["stage"] != "closed":
                if self.runtime._interrupt_if_requested(self.state):
                    break
                try:
                    self.service_reviews()
                    if self.board["stage"] == "decide":
                        if self.independent():
                            continue
                        self.decide()
                    elif self.board['stage'] == 'schedule':
                        self.run_scheduled()
                    else:
                        self.dispatch()
                except InterruptedError:
                    if not self.runtime._interrupt_if_requested(self.state):
                        raise
                    break
                except AgentRuntimeError as error:
                    self.state.errors.append(error.error.to_dict())
                    self.handoff(error.error.message, kind="protocol_error" if error.error.source.startswith("llm") else "execution_error")
                except (UnsettledDecision, ValueError) as error:
                    self.handoff(str(error), kind="protocol_error" if isinstance(error, InvalidDecisionResponse) else
                                 "unknown_effect" if isinstance(error, UnsettledDecision) else "integrity_error")
        finally:
            self.close_scheduler()
            self.close_reviews()
            if self.board['stage'] == 'closed' or self.state.status == 'interrupted':
                self.record_scheduler_stop()
        return self.state
