"""Agent tests: Gemini is scripted, while the graph and embeddings are real."""

import asyncio
import json

import pytest

from app.agent import ExtractedGraph, OpsGraphAgent, MissingAPIKeyError
from app.seed_data import build_seed_engine
from tests.fakes import FakeGemini, api_error, call, text


@pytest.fixture(scope="session")
def seed():
    return build_seed_engine()


@pytest.fixture
def engine(seed):
    return seed.clone()


def run(engine, gemini, message="hi", **kwargs):
    async def collect():
        return [event async for event in OpsGraphAgent(engine, client=gemini).run(message, **kwargs)]

    return asyncio.run(collect())


def of_type(events, kind):
    return [event for event in events if event["type"] == kind]


def test_search_streams_events_in_order_and_activates_nodes(engine):
    gemini = FakeGemini(
        [
            text("Looking it up", thought=True),
            call("search_knowledge_graph", b"sig", query="users were logged out after a cache failover"),
        ],
        [text("INC-2103 "), text("lost sessions.")],
    )
    events = run(engine, gemini)

    kinds = [event["type"] for event in events]
    assert kinds == ["thought", "tool_start", "tool_end", "text", "text", "done"]
    end, done = events[2], events[-1]
    assert events[1]["call_id"] == end["call_id"]
    assert end["ok"] and end["focus_node_ids"][0] == "inc-2103-session-loss"
    assert len(end["focus_node_ids"]) == 3
    assert "redis-session-cache" in end["activated_node_ids"]
    assert done["activated_node_ids"] == end["activated_node_ids"]
    assert done["graph_mutated"] is False
    assert done["graph_delta"] == {"nodes": [], "links": []}

    # The model's turn, including its thought signature, goes back with the tool result.
    model_turn, tool_turn = gemini.requests[1].contents[-2:]
    assert model_turn.parts[1].thought_signature == b"sig"
    response = tool_turn.parts[0].function_response.response
    assert response["matches"][0]["label"] == "INC-2103: Mass Logout After Redis Failover"


def test_create_then_link_reports_delta_with_updated_degrees(engine):
    link = {"source_label": "Payment Worker", "target_label": "pgbouncer", "relation": "Depends On"}
    gemini = FakeGemini(
        [call("create_or_update_node", label="PgBouncer", category="service", content="Pooler.")],
        [call("link_nodes", **link)],
        [text("Done.")],
    )
    done = run(engine, gemini)[-1]

    assert done["graph_mutated"] is True
    assert done["activated_node_ids"] == ["pgbouncer", "payment-worker"]
    assert done["graph_delta"]["links"] == [
        {"source": "payment-worker", "target": "pgbouncer", "relation": "depends_on"}
    ]
    exported = {node["id"]: node for node in engine.export_json()["nodes"]}
    assert done["graph_delta"]["nodes"] == [exported["pgbouncer"], exported["payment-worker"]]


def test_labels_match_existing_nodes_and_never_collide(engine):
    node, created = engine.upsert_by_label("  redis   SESSION cache ", "datastore", "New content")
    assert (node["id"], node["label"], created) == (
        "redis-session-cache", "Redis Session Cache", False,
    )  # fmt: skip

    first, _ = engine.upsert_by_label("C++", "service", "A language")
    second, created = engine.upsert_by_label("C#", "service", "Another language")
    assert created and first["id"] != second["id"]


# -- Graph-theory tools -----------------------------------------------------


def tool_result(gemini):
    """The response the agent sent back to Gemini for the first tool call."""
    return gemini.requests[1].contents[-1].parts[0].function_response.response


def test_trace_blast_radius_lights_up_the_failure_and_its_dependents(engine):
    gemini = FakeGemini(
        [call("trace_blast_radius", node_label="redis session cache")],
        [text("Four services go down.")],
    )
    events = run(engine, gemini)
    end, done = of_type(events, "tool_end")[0], events[-1]

    assert end["ok"]
    assert end["summary"] == "4 upstream affected, 0 downstream dependencies, 3 past incidents"
    assert end["focus_node_ids"] == [
        "redis-session-cache", "auth-service", "payment-worker", "api-gateway", "checkout-service",
    ]  # fmt: skip
    past = {"inc-2103-session-loss", "inc-2041-gateway-timeouts", "inc-2077-payment-backlog"}
    assert set(end["activated_node_ids"]) == set(end["focus_node_ids"]) | past
    assert done["graph_mutated"] is False

    response = tool_result(gemini)
    assert response["failed_component"] == "Redis Session Cache"
    assert response["breaks_with_it"] == [
        {"label": "Auth Service", "category": "service", "hops": 1},
        {"label": "Payment Worker", "category": "service", "hops": 1},
        {"label": "API Gateway", "category": "service", "hops": 2},
        {"label": "Checkout Service", "category": "service", "hops": 2},
    ]
    assert response["depends_on"] == []
    assert {incident["label"][:8] for incident in response["past_incidents"]} == {
        "INC-2103", "INC-2041", "INC-2077",
    }  # fmt: skip


def test_trace_blast_radius_of_an_entry_point_reports_dependencies(engine):
    gemini = FakeGemini([call("trace_blast_radius", node_label="API Gateway")], [text("ok")])
    end = of_type(run(engine, gemini), "tool_end")[0]

    response = tool_result(gemini)
    assert response["breaks_with_it"] == []
    assert [entry["label"] for entry in response["depends_on"]] == [
        "Auth Service", "Checkout Service", "Kafka Payment Events", "PostgreSQL Primary",
        "Redis Session Cache",
    ]  # fmt: skip
    # Only the failed node is in focus; its dependencies are context.
    assert end["focus_node_ids"] == ["api-gateway"]
    assert "postgres-primary" in end["activated_node_ids"]


def test_find_dependency_path_from_incident_to_runbook(engine):
    gemini = FakeGemini(
        [call(
            "find_dependency_path",
            source_label="INC-2041: API Gateway Timeout Storm",
            target_label="Runbook: Shed Load With Retry Budgets",
        )],
        [text("Via the retry storm.")],
    )
    end = of_type(run(engine, gemini), "tool_end")[0]

    assert end["ok"]
    assert end["focus_node_ids"] == ["inc-2041-gateway-timeouts", "rc-retry-storm", "rb-retry-budget"]
    assert end["summary"].startswith("2-hop forward path: INC-2041")
    response = tool_result(gemini)
    assert response["path_type"] == "forward"
    assert response["steps"] == [
        {"from": "INC-2041: API Gateway Timeout Storm", "relation": "triggered_by",
         "to": "Retry Storm", "followed": "forward"},
        {"from": "Retry Storm", "relation": "mitigated_by",
         "to": "Runbook: Shed Load With Retry Budgets", "followed": "forward"},
    ]


def test_find_dependency_path_shows_how_a_failure_propagates(engine):
    gemini = FakeGemini(
        [call("find_dependency_path", source_label="Redis Session Cache", target_label="API Gateway")],
        [text("ok")],
    )
    run(engine, gemini)

    response = tool_result(gemini)
    assert response["path_type"] == "reverse"
    assert response["path"] == ["Redis Session Cache", "Auth Service", "API Gateway"]
    assert [step["followed"] for step in response["steps"]] == ["backward", "backward"]


@pytest.mark.parametrize(
    "bad_call",
    [
        call("link_nodes", source_label="Nope", target_label="PostgreSQL Primary", relation="uses"),
        call("link_nodes", source_label="Auth Service", target_label="Auth Service", relation="is"),
        call("create_or_update_node", label="X", category="planet", content="Y"),
        call("search_knowledge_graph"),
        call("trace_blast_radius", node_label="Nope"),
        call("trace_blast_radius", node_label="INC-2041: API Gateway Timeout Storm"),
        call("find_dependency_path", source_label="API Gateway", target_label="Nope"),
        call("delete_everything"),
    ],
)
def test_bad_tool_calls_are_reported_to_the_model(engine, bad_call):
    before = engine.export_json()
    gemini = FakeGemini([bad_call], [text("Sorry.")])
    events = run(engine, gemini)

    assert of_type(events, "tool_end")[0]["ok"] is False
    assert "error" in tool_result(gemini)
    assert of_type(events, "error") == []
    assert events[-1]["graph_mutated"] is False
    assert engine.export_json() == before


def test_disconnected_nodes_have_no_path(engine):
    engine.add_node("island", "Island Service", "service", "Not connected to anything.")
    gemini = FakeGemini(
        [call("find_dependency_path", source_label="API Gateway", target_label="Island Service")],
        [text("ok")],
    )
    end = of_type(run(engine, gemini), "tool_end")[0]
    assert end["ok"] is False
    assert "aren't connected" in tool_result(gemini)["error"]


# -- Ingest -----------------------------------------------------------------


def test_ingest_sends_related_existing_labels_to_avoid_duplicates(engine):
    extraction = ExtractedGraph(entities=[], relationships=[])
    gemini = FakeGemini(extraction=extraction)
    agent = OpsGraphAgent(engine, client=gemini)
    asyncio.run(agent.ingest_text("Checkout", "The checkout service publishes events to Kafka."))

    [request] = gemini.extraction_requests
    first_line, document = request.split("\n\n", 1)
    labels = json.loads(first_line.removeprefix("Existing node labels: "))
    assert "Kafka Payment Events" in labels
    assert len(labels) == len(set(labels)) == 16
    assert document == "Document title: Checkout\n\nDocument:\nThe checkout service publishes events to Kafka."


def test_ingest_caps_entities_reuses_nodes_and_skips_unknown_links(engine):
    entities = [{"label": "Kafka Payment Events", "category": "datastore", "content": "OVERWRITE"}]
    entities += [{"label": f"New {i}", "category": "service", "content": f"c{i}"} for i in range(6)]
    extraction = ExtractedGraph.model_validate(
        {
            "entities": entities,
            "relationships": [
                {"source_label": "New 0", "target_label": "Kafka Payment Events", "relation": "uses"},
                {"source_label": "New 0", "target_label": "New 5", "relation": "uses"},
                {"source_label": "New 0", "target_label": "Auth Service", "relation": "uses"},
            ],
        }
    )
    gemini = FakeGemini(
        [call("ingest_raw_text", title="Notes", text="...")],
        [text("Saved.")],
        extraction=extraction,
    )
    done = run(engine, gemini)[-1]

    graph = engine.export_json()
    assert len(graph["nodes"]) == 16 + 4
    assert len(graph["links"]) == 22 + 1
    assert engine.get_node("kafka-payment-events")["content"] != "OVERWRITE"
    assert done["graph_mutated"] is True
    assert done["graph_delta"]["links"] == [
        {"source": "new-0", "target": "kafka-payment-events", "relation": "uses"}
    ]


def test_stops_after_four_tool_turns_and_still_answers(engine):
    searches = [[call("search_knowledge_graph", query="redis")] for _ in range(4)]
    gemini = FakeGemini(*searches, [text("Final answer.")])
    events = run(engine, gemini)

    assert len(of_type(events, "tool_end")) == 4
    assert of_type(events, "text")[0]["text"] == "Final answer."
    modes = [r.config.tool_config.function_calling_config.mode.value for r in gemini.requests]
    assert modes == ["AUTO"] * 4 + ["NONE"]


def test_failure_after_a_change_still_reports_the_change(engine):
    gemini = FakeGemini(
        [call("create_or_update_node", label="PgBouncer", category="service", content="Pooler.")],
        api_error(429, "quota exceeded"),
    )
    events = run(engine, gemini)

    assert "quota" in events[-2]["message"]
    assert events[-1]["type"] == "done"
    assert events[-1]["graph_mutated"] is True
    assert [node["id"] for node in events[-1]["graph_delta"]["nodes"]] == ["pgbouncer"]


def test_empty_answer_is_an_error(engine):
    assert [event["type"] for event in run(engine, FakeGemini([]))] == ["error", "done"]


def test_history_is_sent_before_the_message(engine):
    gemini = FakeGemini([text("ok")])
    history = [{"role": "user", "text": "a"}, {"role": "assistant", "text": "b"}]
    run(engine, gemini, "c", history=history)
    sent = [(c.role, c.parts[0].text) for c in gemini.requests[0].contents]
    assert sent == [("user", "a"), ("model", "b"), ("user", "c")]


def test_api_key_and_model_resolution(engine, monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(MissingAPIKeyError):
        OpsGraphAgent(engine, api_key="  ")

    used = []
    monkeypatch.setattr("app.agent.genai.Client", lambda **kwargs: used.append(kwargs["api_key"]))
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert OpsGraphAgent(engine)._model == "gemini-3.5-flash-lite"
    OpsGraphAgent(engine, api_key="from-user")
    assert used == ["from-env", "from-user"]
