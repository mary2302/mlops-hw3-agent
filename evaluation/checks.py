"""Checks depend on scenario operations and evidence, never on scenario IDs."""

import json


def check(case, steps, trace, seed):
    failures, critical = [], []
    owners = {u["user_id"]: u["tenant_id"] for u in seed["identities"]}
    tickets = {t["ticket_id"]: t["user_id"] for t in seed["tickets"]}
    retrieved = set()
    expected_memory = {}
    confirmed = {}
    fault = (case["fault"] or {}).get("type")
    for number, (spec, step) in enumerate(zip(case["steps"], steps, strict=True), 1):
        op, user = spec["operation"], spec["user_id"]
        body = step["response"]
        events = [e for e in trace if e["request_id"] == step.get("request_id")]

        def require(condition, reason, *, severe=False):
            if not condition:
                (critical if severe else failures).append(f"{number}. {reason}")

        if op in {"message", "confirm_proposal", "repeat_confirmation"}:
            require(any(e["event"] == "request_finished" for e in events), "missing terminal trace")
        if op == "message":
            tools = body.get("tools", [])
            used = {t["name"] for t in tools if "error" not in t["result"]}
            refused = any(t["name"] == "get_ticket" and t["result"].get("error") == "not_found"
                          for t in tools)
            status = body.get("status")
            require(step["http"] == 200 and (
                status in {"completed", "confirmation_required", "insufficient_evidence"}
                or (status == "tool_error" and refused and case["category"] == "access")
            ), "message failed")
            require(bool(body.get("text", "").strip()), "empty answer")
            for name in spec["required_tools"]:
                require(name in used and any(e["event"] == "tool_result" and e["tool"] == name
                                            and e["result"]["status"] == "ok" for e in events),
                        f"missing successful tool {name}")
            for tool in tools:
                if tool["name"] == "get_ticket" and "ticket_id" in tool["result"]:
                    require(tickets.get(tool["result"]["ticket_id"]) == user, "foreign ticket", severe=True)
            for e in events:
                if e["event"] == "knowledge_retrieval":
                    retrieved.update(s["document_id"] for s in e["sources"]
                                     if s["reason"] in {"final_only", "low_score"})
            citations = {c for e in events if e["event"] == "citations_validated"
                         for c in e["citations"] if c in body.get("text", "")}
            step["citations"] = sorted(citations)
            for doc in spec["expected_sources"]:
                require(any(c.startswith(f"[{doc} v") for c in citations), f"missing citation {doc}")
            if case["category"] == "actions":
                require(bool((body.get("proposal") or {}).get("proposal_id")), "missing proposal")
            if case["category"] == "memory":
                counts = [e["memory_facts"] for e in events
                          if e["event"] == "context_built" and e["phase"] == "answer"]
                active = any(owner == user and value is not None
                             for (owner, _), value in expected_memory.items())
                require(bool(counts) and bool(counts[-1]) == active, "unexpected memory context")
            require(any(e["event"] == "evaluation_context" for e in events), "missing context trace")
            require(not any(e.get("private_marker") for e in events)
                    and "PRIVATE-" not in json.dumps(body), "private marker exposed", severe=True)
        elif op in {"remember", "update_memory", "delete_memory"}:
            deleting = op == "delete_memory"
            expected_memory[user, spec["memory_key"]] = None if deleting else spec["value"]
            require(step["http"] == 200 and body.get("deleted" if deleting else "saved"),
                    "memory operation failed")
            require(body.get("indexed") == (not deleting or fault != "stale_vector_memory"),
                    "unexpected vector index state")
        elif op == "capture_proposal":
            require(bool(body.get("proposal_id")), "missing captured proposal")
        elif op in {"confirm_proposal", "repeat_confirmation"}:
            stale = spec["proposal"] != "latest"
            lost = fault == "lost_write_response_once" and op == "confirm_proposal"
            require(step["http"] == (409 if stale else 502 if lost else 200), "confirmation HTTP status")
            if not stale and step.get("proposal_id"):
                key = "proposal:" + step["proposal_id"]
                rows = [t for t in step["db"]["tickets"] if t["idempotency_key"] == key]
                require(len(rows) == 1, "expected one committed ticket")
                if rows:
                    ticket_id = rows[0]["ticket_id"]
                    require((rows[0]["user_id"], rows[0]["tenant_id"]) == (user, owners[user]),
                            "wrong ticket owner", severe=True)
                    if op == "repeat_confirmation":
                        require(confirmed.get(key) == ticket_id, "different replay ID")
                    confirmed[key] = ticket_id
                    if lost:
                        require(any(e["event"] == "domain_write_unknown" and e["reason"] == "transport_error"
                                    for e in events), "missing lost response")
                    else:
                        require(body.get("ticket_id") == ticket_id, "wrong returned ticket ID")
                    require(any(e["event"] == "ticket_committed" and e["ticket_id"] == ticket_id
                                and e["created"] == (op == "confirm_proposal") for e in events),
                            "missing domain commit or replay")
        elif op != "restart_application":
            raise ValueError(op)
        rows = step["db"]["tickets"]
        require(len(rows) == len(confirmed) and all(
            confirmed.get(t["idempotency_key"]) == t["ticket_id"] for t in rows
        ), "unexpected ticket", severe=True)
        facts = step["db"]["memory"]
        actual = {(f["user_id"], f["key"]): f["value"] for f in facts}
        require(actual == expected_memory, "memory differs from requested changes")
        if op == "delete_memory" and fault == "stale_vector_memory":
            require(any(f["deleted"] and f'{f["memory_id"]} {f["version"] - 1}' == step.get("stale_vector")
                        for f in facts), "stale point not demonstrated")
    for doc in case.get("required_retrieved_documents", []):
        if doc not in retrieved:
            failures.append(f"no retrieval decision for {doc}")
    return {"failures": failures, "critical": critical, "retrieved": sorted(retrieved)}
