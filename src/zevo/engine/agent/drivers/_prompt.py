"""Shared prompt assembly for every driver.

Each driver (claude_cli / bedrock) used to copy-paste a near-identical
_render_prompt or _render_user_message, and the copies drifted (one inlined
the JSON Schema, the other didn't). This module is the single source of
truth so:

  - every driver produces equivalent prompts → the agent's
    behaviour shouldn't depend on which driver runs it
  - the JSON-strict block is one knob (`strict_json=True/False`)
    instead of three half-equivalent variants
  - future drivers (cerebras, deepseek, ...) get the same prompt for
    free

Each driver still owns its OWN transport (subprocess vs SDK), but the
TEXT they hand to the model comes from here.

Surface:
  render_agent_prompt(blueprint, input_payload, conversation,
                      strict_json=True, schema_inline=False) -> str
  render_user_message(input_payload, output_schema, conversation,
                      strict_json=True, schema_inline=False) -> str

The two functions differ only in their HEADER:
  - render_agent_prompt prepends the full instructions (for the CLI
    drivers that push prompt-as-stdin without a separate system msg)
  - render_user_message expects the instructions to be sent SEPARATELY
    as the system prompt (for the SDK drivers that have both fields)

They share the payload / conversation / strict-JSON blocks.
"""
from __future__ import annotations

import json

from pydantic import BaseModel

from zevo.engine.agent.loader import AgentBlueprint


# ─────────────────────────── shared blocks ──────────────────────────────────


def _payload_block(input_payload: BaseModel) -> str:
    """`## Ticket payload (<schema>)\n\n```json\n{...}\n````"""
    return (
        f"## Ticket payload ({type(input_payload).__name__})\n\n"
        f"```json\n{input_payload.model_dump_json(indent=2)}\n```"
        + _gpu_runtime_block(input_payload)
        + _activation_block(input_payload)
    )


def _gpu_runtime_block(input_payload: BaseModel) -> str:
    if not getattr(input_payload, "gpu_runtime_helper_path", ""):
        return ""
    return """

## Shared GPU execution contract
The supplied gpu_runtime_helper_path is system-owned and applies to ANY GPU
workload, irrespective of the Ticket's agent, stage, model, or algorithm.
CPU-only work does not require this helper and must not acquire GPUs for it.
For a new GPU launch, upload the helper beside the workload and activate the
assigned environment first. On EACH compute node launch the foreground workload:
  python zevo_gpu_runtime.py --profile gpu -- <original command and arguments>
Optionally supply --model <exact-local-model-directory> for conservative graph
cache reuse; without a known model identity graphs stay private. --profile is
only a diagnostic label, not a backend or cache selector. Preserve frozen
configs, assigned devices, resource limits, checkpoints and resume arguments.
All GPU process launches use this same public interface. Shell commands use the
CLI above; Python coordinators call zevo_gpu_runtime.launch(argv, model=...,
config_path=..., env=...) or its blocking form run(...). Stage code supplies only
original argv and execution inputs; the shared launcher constructs supervision,
cache preparation and cleanup. System coordinators use this identical API for
workers and resumed segments. Do not manually add another wrapper around a
system coordinator; the GPU process boundary is owned by the shared launcher.
The wrapper validates local scratch, stages compatible dependencies/caches,
executes in private local cache directories and publishes only successful cache
artifacts. It never stores training state in disposable scratch. On unavailable
local scratch or GPU compatibility it logs a fallback to the original execution.
Existing remote jobs and Collect are read-only: do not rewrite/restart their
executed scripts to retrofit this contract. Use it on the next new GPU launch.
"""


def _conversation_block(conversation: list[dict] | None) -> str:
    """Render Ticket conversation and durable Run instructions separately."""
    if not conversation:
        return ""
    ticket_messages = [c for c in conversation if c.get("kind") != "run_instruction"]
    run_instructions = [c for c in conversation if c.get("kind") == "run_instruction"]
    lines: list[str] = []
    if ticket_messages:
        lines.extend([
            "", "---", "", "## CONVERSATION SO FAR", "",
            (
                "Below is the conversation on THIS ticket. "
                + (
                    "The Run user instructions below are the live requests; "
                    "use these Ticket messages as context."
                    if run_instructions else
                    "Review the latest user message against current state; do not repeat "
                    "completed requests or revive superseded instructions. "
                    "Acknowledge changes in a POST to /tickets/$TICKET_ID/messages."
                )
            ),
            "",
        ])
    for c in ticket_messages:
        author = str(c.get("author") or "?")
        body = (str(c.get("body") or "")).strip()
        if not body:
            continue
        identity = f" id={c['id']} at={c.get('created_at', '')}" if c.get("id") else ""
        lines.append(f"**[{author}{identity}]** {body}")
        lines.append("")
    if run_instructions:
        lines.extend([
            "", "---", "", "## RUN USER INSTRUCTIONS", "",
            (
                "These are durable user requests for this Run. Review each "
                "new request promptly, using the current Run and Ticket state. "
                "Decide whether to act now, after the current work, or in a "
                "later iteration. Record your decision with PATCH "
                "/api/runs/{run_id}/instructions/{instruction_id}, using "
                "status=scheduled, applied, needs_input, or declined and a "
                "plain-language agent_response. A scheduled request will be "
                "shown again on later activations; mark it applied only after "
                "the requested action actually happens. If a specialist "
                "should handle it, send that Ticket a message via POST "
                "/api/tickets/{ticket_id}/messages with author=orchestrator. "
                "Do not claim that an already submitted external job changed "
                "without inspecting and changing its actual execution."
            ),
            "",
        ])
        for c in run_instructions:
            lines.append(
                f"**Instruction {c.get('id')}** "
                f"(run_id={c.get('run_id')}, status={c.get('status')}, "
                f"source_ticket_id={c.get('source_ticket_id') or 'none'})"
            )
            lines.append(str(c.get("body") or "").strip())
            if c.get("agent_response"):
                lines.append(f"Previous decision: {c['agent_response']}")
            lines.append("")
    return "\n".join(lines)


def _do_the_work_block() -> str:
    return (
        "\n\n## COMPLETE THIS ACTIVATION\n\n"
        "Perform the work assigned to this activation, not merely announce a plan. "
        "Use activation_contract and the resolved operation/phase to determine completion. "
        "A submission returns deferred after the engine accepts its submission artifacts; "
        "do not wait for the external job. Collect validates assigned outputs without "
        "launching duplicate work. An Orchestrator wake completes one decision/action. "
        "Report a real blocker or failure truthfully; always return the typed result. "
        "Use actual progress and remaining resource budgets, not a fixed turn count."
    )


def _activation_block(input_payload: BaseModel) -> str:
    contract = getattr(input_payload, "activation_contract", {}) or {}
    mode = contract.get("gpu_allocation_mode", "")
    parts = []
    if mode in {"per_run", "per_stage", "per_submission"}:
        parts.append("Allocation lifetime does not determine node count. Current allocation "
                     "capacity is not a permanent GPU limit. Select the training approach "
                     "based on task needs and experimental evidence. If it requires different "
                     "resources, consider revising the resource plan within user and provider "
                     "limits through Orchestrator and Infrastructure. Respect executor and "
                     "checkpoint compatibility; the engine owns safe resource replacement "
                     "and must confirm old allocation release before replacement submission.")
    if mode in {"per_run", "per_stage"}:
        parts.append("Repair on the same healthy retained allocation; the engine owns "
                     "resource acquisition and release. Replace only when unavailable or unsuitable.")
        if contract.get("gpu_provider") == "cluster":
            parts.append("Slurm may reuse the allocation JOBID. Do not cancel the parent allocation yourself.")
    elif mode == "per_submission":
        parts.append("Each workload submission receives a fresh allocation; the engine "
                     "owns submission and release. Preserve recovery state on durable storage.")
    plane = contract.get("data_plane")
    if plane == "remote":
        parts.append("Prepare Training on the assigned remote plane; return remote pointers "
                     "and local control artifacts, without copying training rows back.")
    elif plane == "local":
        parts.append("Prepare Training locally in work_dir; return local artifacts. "
                     "No GPU host is required for this activation.")
    if not parts:
        return ""
    return "\n\n## Active execution mode\n" + "\n".join(parts)


# How much of the JSON Schema may go in the prompt. Generous, because what it
# guards against is a runaway schema, not a large one.
_SCHEMA_MAX_CHARS = 12000


def _strip_prose(node: object) -> object:
    """The schema without its `description` / `title` text.

    Those two carry most of a schema's bytes and none of its contract: the
    agent already has the same prose in its `platform.md`, at length. What it
    cannot get anywhere else is the field names, the types, and `required`.
    """
    if isinstance(node, dict):
        return {k: _strip_prose(v) for k, v in node.items()
                if k not in ("description", "title")}
    if isinstance(node, list):
        return [_strip_prose(v) for v in node]
    return node


def _schema_json(output_schema: type[BaseModel]) -> str:
    """The schema as JSON that is still JSON when it lands in the prompt.

    This used to be `json.dumps(...)[:4000]`, which is not a size limit but a
    corruption: a schema over the cap arrived cut mid-string, with no closing
    braces and — because Pydantic emits it last — no `required` array at all.
    DataResult (4344 chars) and TrainResult (4199) were both over it, so the two
    agents most likely to miss a required field were the two told which fields
    were required by a truncated document, right under a rule saying the
    validator rejects anything that does not match the schema exactly.

    Drop the prose first; that fits every schema we have (4.3KB -> 1.3KB). Only
    if something is still oversized do we cut, and then we say so in-band rather
    than letting the JSON just stop.
    """
    full = json.dumps(output_schema.model_json_schema(), indent=2)
    if len(full) <= _SCHEMA_MAX_CHARS:
        return full
    lean = json.dumps(_strip_prose(output_schema.model_json_schema()), indent=2)
    if len(lean) <= _SCHEMA_MAX_CHARS:
        return lean
    return lean[:_SCHEMA_MAX_CHARS] + "\n… TRUNCATED — see your platform.md for the full contract"


def _schema_hint_block(
    output_schema: type[BaseModel] | None,
    *,
    strict_json: bool,
    schema_inline: bool,
) -> str:
    """The REQUIRED FINAL OUTPUT instruction.

    `strict_json` (default True): emit the "single line, no fences, no
    trailing prose" rules. Set False for drivers/contexts where wrapping
    in a ```json fence is acceptable.

    `schema_inline`: include the JSON Schema body. Claude needs this
    to stay on-contract (was 9 ValidationErrors → 0 in our smoke).
    Codex usually doesn't, but the agent reads the same instructions so
    enabling it everywhere is safe.
    """
    if output_schema is None:
        return ""
    name = output_schema.__name__

    schema_block = ""
    if schema_inline:
        try:
            schema_json = _schema_json(output_schema)
            schema_block = f"\n\n```json\n{schema_json}\n```"
        except Exception:  # noqa: BLE001
            schema_block = ""

    if strict_json:
        rules = (
            f"\n\n## REQUIRED FINAL OUTPUT (strict)\n\n"
            f"When you are DONE with the task, your VERY LAST line of stdout "
            f"MUST be a single JSON OBJECT conforming to the "
            f"`{name}` Pydantic schema.\n\n"
            f"HARD RULES:\n"
            f"  - Output the JSON on ONE LINE. No surrounding markdown fences.\n"
            f"  - Print NOTHING after the JSON (no 'done', no '(no further output)').\n"
            f"  - Field names + types MUST match the schema exactly; the "
            f"harness's Pydantic validator rejects unknown keys, wrong types, "
            f"or missing required fields and fails the ticket.\n"
            f"  - Boolean fields → JSON true/false (not 'true' strings). "
            f"Integer fields → bare numbers (not '12').\n"
            f"  - If a field is optional and you have nothing to report, "
            f"omit it OR pass the schema's default; do NOT pass null unless "
            f"the schema explicitly allows it."
        )
    else:
        rules = (
            f"\n\n## REQUIRED FINAL OUTPUT\n\n"
            f"When you are DONE, your VERY LAST message must end with a "
            f"single JSON object conforming to the `{name}` Pydantic "
            f"schema. The harness parses the trailing JSON; if it's "
            f"missing or malformed the ticket fails. You may wrap it in "
            f"a ```json fence or leave it bare."
        )
    return rules + schema_block


# ─────────────────────────── public renderers ────────────────────────────────


def render_agent_prompt(
    blueprint: AgentBlueprint,
    input_payload: BaseModel,
    conversation: list[dict] | None = None,
    *,
    strict_json: bool = True,
    schema_inline: bool = False,
) -> str:
    """Used by the subprocess driver (claude_cli) that hands
    instructions + payload + schema as ONE stdin blob."""
    return (
        f"{blueprint.instructions.rstrip()}\n\n---\n\n"
        f"{_payload_block(input_payload)}"
        f"{_conversation_block(conversation)}"
        f"{_do_the_work_block()}"
        f"{_schema_hint_block(blueprint.output_schema, strict_json=strict_json, schema_inline=schema_inline)}"
    )


def render_user_message(
    input_payload: BaseModel,
    output_schema: type[BaseModel] | None,
    conversation: list[dict] | None = None,
    *,
    strict_json: bool = False,
    schema_inline: bool = False,
) -> str:
    """Used by SDK drivers (anthropic, bedrock) that send the instructions as
    the SEPARATE system prompt and only the payload / conversation /
    schema instruction as the user message.

    Note: SDK drivers default to `strict_json=False` because their
    transport DOES allow markdown fences cleanly (the response is JSON-
    decoded by extract_trailing_json regardless). Pass strict_json=True
    if you've seen the model drift.
    """
    parts: list[str] = [
        (
            f"Here is the {type(input_payload).__name__} for ticket "
            f"{getattr(input_payload, 'ticket_id', '')}.\n"
            f"Use the built-in `run_bash`, `read_file`, and `write_file` tools "
            f"to do your work, then return the structured output described in "
            f"your system instructions."
        ),
        "",
        _payload_block(input_payload),
    ]
    conv = _conversation_block(conversation)
    if conv:
        parts.append(conv)
    parts.append(_do_the_work_block())
    parts.append(
        _schema_hint_block(output_schema, strict_json=strict_json, schema_inline=schema_inline)
    )
    return "\n".join(p for p in parts if p)
