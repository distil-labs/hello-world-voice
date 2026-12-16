Use the installed distil-cli skill. This is an offline setup rehearsal: do not authenticate, submit jobs, call external services, or spend money. The user has authorized creating draft files and example scenarios for this demo; note that these are drafts requiring review before a real run.

Read agent_spec.json and the production backend under backend/ (backend/db.py, backend/api_server.py, and backend/client_tools.py) in this directory. In production, the receptionist's tools send authenticated HTTP requests to a REST server backed by SQLite (guests, reservations, settings, audit_log, and notification_outbox SMS rows).

Convert this receptionist to a Distil rollout simulation package in a new agent/ directory:
1. Replace the SQLite database, HTTP REST client/server calls, Bearer authentication, audit logging, and SMS notification outbox side effects with a standalone, standard-library-only in-memory mock in agent/tools.py.
2. Write agent/tools.py with init_state(initial_state) returning clean plain-JSON dialogue state and one synchronous top-level function per tool taking _state first; never call backend/, sqlite3, or network endpoints during simulation, and do not expose _state in tool schemas.
3. Preserve all reservation business rules, validations, normalization, phone verification, privacy guards (masked phones), ambiguity handling, and exact error/response payloads from agent_spec.json and backend/db.py.
4. Write agent/job_description.json with task_description, tools, and llm_as_a_judge_instructions, preserving the supplied definitions and quality rules.
5. Write a valid agent/config.yaml for chat-completion rollout evaluation and training using supported model names and sensible small targets.
6. Write agent/test_rollout_specs.jsonl with at least five distinct example scenarios covering a normal booking, hesitation, a closed Monday, a party of 9 or more, and modification of an existing reservation with phone verification; follow the current rollout-spec schema, including the user simulator stop instruction and scenario-specific evaluation criteria.
7. Verify state isolation across conversations, run checks verifying parity between your mock tools and the real backend rules/specs, and do not copy any pre-existing generated Distil files.

Report the files created, any side effects intentionally omitted from the simulation mock, and the exact checks performed.
