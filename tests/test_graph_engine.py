"""Tests run against the real embedding model, which is downloaded on first use."""

import json
from typing import get_args

import numpy as np
import pytest

from app.agent import DEPENDENCY_CATEGORIES, Category
from app.graph_engine import FastEmbedder, KnowledgeGraphEngine, SessionManager
from app.seed_data import build_seed_engine


class CountingEmbedder(FastEmbedder):
    """Real embeddings, plus a count of how many documents were embedded."""

    documents_embedded = 0

    def embed_document(self, text):
        self.documents_embedded += 1
        return super().embed_document(text)


@pytest.fixture(scope="session")
def seed():
    return build_seed_engine()


@pytest.fixture
def engine(seed):
    return seed.clone()


def ids(graph):
    return {node["id"] for node in graph["nodes"]}


# -- Nodes and edges --------------------------------------------------------


def test_add_node_stores_fields_and_normalized_embedding():
    engine = KnowledgeGraphEngine()
    node = engine.add_node("n1", "Redis", "Data", "In-memory store", "2025-01-01T00:00:00+00:00")

    assert node == engine.get_node("n1") == {
        "id": "n1",
        "label": "Redis",
        "category": "Data",
        "content": "In-memory store",
        "created_at": "2025-01-01T00:00:00+00:00",
    }
    vector = engine._embeddings["n1"]
    assert vector.shape == (384,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_update_keeps_timestamp_and_only_reembeds_changed_text():
    embedder = CountingEmbedder()
    engine = KnowledgeGraphEngine(embedder)
    created_at = engine.add_node("n1", "Redis", "Data", "In-memory store")["created_at"]

    engine.add_node("n1", "Redis", "Databases", "In-memory store")
    assert embedder.documents_embedded == 1

    updated = engine.add_node("n1", "Redis", "Databases", "Cache with eviction policies")
    assert embedder.documents_embedded == 2
    assert updated["category"] == "Databases"
    assert updated["created_at"] == created_at
    assert len(engine.export_json()["nodes"]) == 1


def test_updated_content_changes_search_results(engine):
    query = "how to bake sourdough bread"
    assert engine.semantic_search(query, top_k=1)[0]["node"]["id"] != "kafka-payment-events"
    engine.add_node("kafka-payment-events", "Sourdough", "Cooking", "Baking bread with a starter.")
    assert engine.semantic_search(query, top_k=1)[0]["node"]["id"] == "kafka-payment-events"


def test_edge_requires_existing_nodes(engine):
    with pytest.raises(KeyError):
        engine.add_edge("api-gateway", "missing", "depends_on")
    assert "missing" not in ids(engine.export_json())


# -- Semantic search --------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("users were logged out after a cache failover", "inc-2103-session-loss"),
        ("all database connections are checked out and queries time out", "rc-pool-exhaustion"),
        ("how do I recover an exhausted postgres pool", "rb-pool-recovery"),
        ("retries at every layer multiplied the load", "rc-retry-storm"),
        ("consumer lag kept growing and orders were not charged", "inc-2077-payment-backlog"),
        ("which component validates bearer tokens", "auth-service"),
    ],
)
def test_semantic_search_ranks_expected_node_first(seed, query, expected):
    assert seed.semantic_search(query)[0]["node"]["id"] == expected


def test_semantic_search_result_shape(seed):
    results = seed.semantic_search("replica promoted while behind, sessions lost", top_k=3)
    scores = [r["score"] for r in results]

    assert len(results) == 3
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= score <= 1.0 + 1e-5 for score in scores)

    cause = next(r for r in results if r["node"]["id"] == "rc-replication-lag-failover")
    neighbors = {(n["id"], n["relation"], n["direction"]) for n in cause["neighbors"]}
    assert neighbors == {
        ("redis-session-cache", "occurs_in", "outgoing"),
        ("rb-redis-failover", "mitigated_by", "outgoing"),
        ("inc-2103-session-loss", "triggered_by", "incoming"),
    }


def test_semantic_search_edge_cases(seed):
    assert KnowledgeGraphEngine().semantic_search("anything") == []
    assert seed.semantic_search("   ") == []
    assert len(seed.semantic_search("outage", top_k=100)) == 16
    with pytest.raises(ValueError):
        seed.semantic_search("outage", top_k=0)


# -- Subgraph and export ----------------------------------------------------


def test_subgraph_respects_depth_in_both_directions(seed):
    assert ids(seed.get_subgraph("rb-redis-failover", depth=0)) == {"rb-redis-failover"}
    assert ids(seed.get_subgraph("rb-redis-failover", depth=1)) == {
        "rb-redis-failover", "rc-replication-lag-failover",
    }  # fmt: skip

    two_hops = seed.get_subgraph("rb-redis-failover")
    assert ids(two_hops) == {
        "rb-redis-failover", "rc-replication-lag-failover", "inc-2103-session-loss",
        "redis-session-cache",
    }  # fmt: skip
    assert {(link["source"], link["target"]) for link in two_hops["links"]} == {
        ("rc-replication-lag-failover", "rb-redis-failover"),
        ("rc-replication-lag-failover", "redis-session-cache"),
        ("inc-2103-session-loss", "rc-replication-lag-failover"),
        ("inc-2103-session-loss", "redis-session-cache"),
    }
    with pytest.raises(KeyError):
        seed.get_subgraph("missing")


def test_export_of_seed_graph(seed):
    graph = json.loads(json.dumps(seed.export_json()))

    assert len(graph["nodes"]) == 16
    assert len(graph["links"]) == 22
    for node in graph["nodes"]:
        degree = sum(node["id"] in (link["source"], link["target"]) for link in graph["links"])
        assert node["degree"] == degree > 0
        assert node["val"] == 1 + degree
    # Seed nodes use exactly the categories the agent creates.
    assert {node["category"] for node in graph["nodes"]} == set(get_args(Category))
    # Every node is reachable from any other, so there are no stray islands.
    assert len(seed.get_subgraph("api-gateway", depth=16)["nodes"]) == 16


# -- Blast radius -----------------------------------------------------------


def brief(entries):
    return [(entry["id"], entry["hops"]) for entry in entries]


def test_blast_radius_of_a_datastore_reaches_every_dependent(seed):
    result = seed.blast_radius("redis-session-cache", DEPENDENCY_CATEGORIES)

    assert result["node"]["id"] == "redis-session-cache"
    assert brief(result["upstream"]) == [
        ("auth-service", 1), ("payment-worker", 1), ("api-gateway", 2), ("checkout-service", 2),
    ]  # fmt: skip
    assert result["downstream"] == []


def test_blast_radius_of_an_entry_point_lists_its_dependencies(seed):
    result = seed.blast_radius("api-gateway", DEPENDENCY_CATEGORIES)

    assert result["upstream"] == []
    assert brief(result["downstream"]) == [
        ("auth-service", 1), ("checkout-service", 1), ("kafka-payment-events", 2),
        ("postgres-primary", 2), ("redis-session-cache", 2),
    ]  # fmt: skip


def test_blast_radius_ignores_incidents_root_causes_and_runbooks(seed):
    # An incident, a root cause and the retry storm all point at these nodes, but
    # they aren't callers, so they must not count as affected components.
    for node_id in ("postgres-primary", "api-gateway"):
        result = seed.blast_radius(node_id, DEPENDENCY_CATEGORIES)
        found = {entry["category"] for entry in result["upstream"] + result["downstream"]}
        assert found <= {"service", "datastore"}


def test_blast_radius_rejects_non_components_and_unknown_nodes(seed):
    with pytest.raises(ValueError, match="incident"):
        seed.blast_radius("inc-2041-gateway-timeouts", DEPENDENCY_CATEGORIES)
    with pytest.raises(KeyError):
        seed.blast_radius("missing", DEPENDENCY_CATEGORIES)


def test_blast_radius_handles_dependency_cycles(engine):
    engine.add_node("a", "Service A", "service", "Calls B.")
    engine.add_node("b", "Service B", "service", "Calls A.")
    engine.add_edge("a", "b", "depends_on")
    engine.add_edge("b", "a", "depends_on")

    result = engine.blast_radius("a", DEPENDENCY_CATEGORIES)
    assert brief(result["upstream"]) == [("b", 1)]
    assert brief(result["downstream"]) == [("b", 1)]


# -- Dependency path --------------------------------------------------------


def hops(path):
    return [(h["source"], h["relation"], h["target"], h["direction"]) for h in path["hops"]]


def test_path_follows_edges_forward_when_possible(seed):
    path = seed.dependency_path("inc-2041-gateway-timeouts", "rb-retry-budget")

    assert path["mode"] == "forward"
    assert [node["id"] for node in path["nodes"]] == [
        "inc-2041-gateway-timeouts", "rc-retry-storm", "rb-retry-budget",
    ]  # fmt: skip
    assert hops(path) == [
        ("inc-2041-gateway-timeouts", "triggered_by", "rc-retry-storm", "forward"),
        ("rc-retry-storm", "mitigated_by", "rb-retry-budget", "forward"),
    ]


def test_path_from_a_dependency_to_its_dependents_is_reverse(seed):
    # How a Redis failure reaches API Gateway: against the depends_on arrows.
    path = seed.dependency_path("redis-session-cache", "api-gateway")

    assert path["mode"] == "reverse"
    assert [node["id"] for node in path["nodes"]] == [
        "redis-session-cache", "auth-service", "api-gateway",
    ]  # fmt: skip
    assert hops(path) == [
        ("auth-service", "depends_on", "redis-session-cache", "backward"),
        ("api-gateway", "depends_on", "auth-service", "backward"),
    ]


def test_path_falls_back_to_ignoring_direction(seed):
    path = seed.dependency_path("inc-2103-session-loss", "rb-pool-recovery")

    assert path["mode"] == "undirected"
    assert path["nodes"][0]["id"] == "inc-2103-session-loss"
    assert path["nodes"][-1]["id"] == "rb-pool-recovery"
    assert {hop["direction"] for hop in path["hops"]} == {"forward", "backward"}
    for hop in path["hops"]:
        assert seed.export_json()["links"].count(
            {"source": hop["source"], "target": hop["target"], "relation": hop["relation"]}
        ) == 1


def test_path_edge_cases(engine):
    same = engine.dependency_path("api-gateway", "api-gateway")
    assert [node["id"] for node in same["nodes"]] == ["api-gateway"]
    assert same["hops"] == []

    engine.add_node("island", "Island", "service", "Not connected to anything.")
    assert engine.dependency_path("api-gateway", "island") is None
    with pytest.raises(KeyError):
        engine.dependency_path("api-gateway", "missing")


# -- Sessions ---------------------------------------------------------------


def test_sessions_are_isolated(seed):
    sessions = SessionManager(seed)
    alice, bob = sessions.get_engine("alice"), sessions.get_engine("bob")

    alice.add_node("secret", "Sourdough", "Cooking", "Baking bread with a fermented starter.")
    alice.add_edge("secret", "api-gateway", "unrelated_to")
    alice.add_node("redis-session-cache", "Redis", "Edited", "Edited content")

    assert sessions.get_engine("alice") is alice
    assert "secret" in ids(alice.export_json())
    assert alice.semantic_search("baking bread", top_k=1)[0]["node"]["id"] == "secret"

    for other in (bob, sessions.get_engine("carol"), seed):
        assert len(other.export_json()["nodes"]) == 16
        assert len(other.export_json()["links"]) == 22
        assert other.get_node("redis-session-cache")["category"] == "datastore"
        assert other.semantic_search("baking bread", top_k=1)[0]["node"]["id"] != "secret"


def test_idle_sessions_expire_and_active_ones_survive(seed):
    now = 0.0
    sessions = SessionManager(seed, ttl_seconds=60, clock=lambda: now)
    idle, active = sessions.get_engine("idle"), sessions.get_engine("active")

    now = 40.0
    assert sessions.get_engine("active") is active
    now = 70.0
    assert sessions.cleanup_expired() == 1
    assert len(sessions) == 1
    assert sessions.get_engine("active") is active
    assert sessions.get_engine("idle") is not idle


def test_reset_gives_the_session_a_fresh_copy(seed):
    sessions = SessionManager(seed)
    engine = sessions.get_engine("alice")
    engine.add_node("secret", "Sourdough", "Cooking", "Baking bread.")

    fresh = sessions.reset("alice")
    assert fresh is not engine
    assert sessions.get_engine("alice") is fresh
    assert "secret" not in ids(fresh.export_json())


def test_least_recently_used_session_is_evicted_at_the_cap(seed):
    sessions = SessionManager(seed, max_sessions=2)
    first, second = sessions.get_engine("first"), sessions.get_engine("second")

    sessions.get_engine("first")  # Now "second" is the least recently used.
    sessions.get_engine("third")
    assert len(sessions) == 2
    assert sessions.get_engine("first") is first
    assert sessions.get_engine("second") is not second
