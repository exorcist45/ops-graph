"""Default OpsGraph vault: a checkout platform with its past incidents.

Dependency edges between services and datastores always point from the
dependent component to the one it relies on, so a failure propagates against
the arrows: if Redis Session Cache fails, everything with a path to it breaks.
"""

from app.graph_engine import Embedder, KnowledgeGraphEngine

SEED_NODES: list[dict[str, str]] = [
    # -- Services ---------------------------------------------------------------
    {
        "id": "api-gateway",
        "label": "API Gateway",
        "category": "service",
        "content": (
            "Edge entry point for all client traffic. Terminates TLS, authenticates every "
            "request through Auth Service and routes checkout calls to Checkout Service. "
            "Upstream timeout is 3 s with 2 automatic retries."
        ),
        "created_at": "2025-02-04T09:00:00+00:00",
    },
    {
        "id": "auth-service",
        "label": "Auth Service",
        "category": "service",
        "content": (
            "Validates bearer tokens and resolves user sessions. Each request reads the session "
            "from Redis Session Cache; a cache miss forces the user to log in again."
        ),
        "created_at": "2025-02-04T09:10:00+00:00",
    },
    {
        "id": "checkout-service",
        "label": "Checkout Service",
        "category": "service",
        "content": (
            "Builds carts into orders, reads prices and stock from PostgreSQL Primary and "
            "publishes a PaymentRequested event to Kafka Payment Events for each order."
        ),
        "created_at": "2025-02-11T14:30:00+00:00",
    },
    {
        "id": "payment-worker",
        "label": "Payment Worker",
        "category": "service",
        "content": (
            "Consumes PaymentRequested events, charges the card provider and writes the result "
            "to PostgreSQL Primary. Stores idempotency keys in Redis Session Cache so retried "
            "events never double-charge. Runs 12 pods with a pool of 20 connections each."
        ),
        "created_at": "2025-02-18T11:15:00+00:00",
    },
    # -- Datastores ---------------------------------------------------------------
    {
        "id": "redis-session-cache",
        "label": "Redis Session Cache",
        "category": "datastore",
        "content": (
            "Redis cluster with one primary and two replicas holding user sessions and payment "
            "idempotency keys, with asynchronous replication and a 30-minute session TTL."
        ),
        "created_at": "2025-01-28T10:00:00+00:00",
    },
    {
        "id": "postgres-primary",
        "label": "PostgreSQL Primary",
        "category": "datastore",
        "content": (
            "System of record for orders and payments. Configured for max_connections = 300 "
            "behind PgBouncer in transaction mode. Single primary with one synchronous replica."
        ),
        "created_at": "2025-01-28T10:20:00+00:00",
    },
    {
        "id": "kafka-payment-events",
        "label": "Kafka Payment Events",
        "category": "datastore",
        "content": (
            "Kafka topic with 24 partitions carrying PaymentRequested and PaymentSettled events "
            "between Checkout Service and Payment Worker. Retention is 7 days."
        ),
        "created_at": "2025-02-11T15:00:00+00:00",
    },
    # -- Incidents ------------------------------------------------------------------
    {
        "id": "inc-2041-gateway-timeouts",
        "label": "INC-2041: API Gateway Timeout Storm",
        "category": "incident",
        "content": (
            "SEV-1, 47 minutes. p99 latency at API Gateway rose from 180 ms to 9 s during a "
            "flash sale and 31% of checkout requests failed. Gateway and client retries tripled "
            "the load on Checkout Service and the databases behind it."
        ),
        "created_at": "2026-03-14T18:42:00+00:00",
    },
    {
        "id": "inc-2077-payment-backlog",
        "label": "INC-2077: Payment Processing Backlog",
        "category": "incident",
        "content": (
            "SEV-2, 2 h 10 min. Consumer lag on Kafka Payment Events reached 410,000 messages "
            "while Payment Worker pods waited on database connections. Orders were accepted but "
            "not charged until the backlog drained."
        ),
        "created_at": "2026-06-02T07:15:00+00:00",
    },
    {
        "id": "inc-2103-session-loss",
        "label": "INC-2103: Mass Logout After Redis Failover",
        "category": "incident",
        "content": (
            "SEV-2, 25 minutes. A Redis primary failover promoted a replica that was 40 seconds "
            "behind. About 180,000 users were logged out, and the login surge then overloaded "
            "Auth Service."
        ),
        "created_at": "2026-09-21T13:05:00+00:00",
    },
    # -- Root causes ------------------------------------------------------------------
    {
        "id": "rc-retry-storm",
        "label": "Retry Storm",
        "category": "root_cause",
        "content": (
            "Retries layered at several hops (client, gateway, service) multiply load on a "
            "struggling dependency. Without retry budgets, jitter or circuit breakers, a brief "
            "slowdown becomes a sustained overload."
        ),
        "created_at": "2026-03-16T10:00:00+00:00",
    },
    {
        "id": "rc-pool-exhaustion",
        "label": "Connection Pool Exhaustion",
        "category": "root_cause",
        "content": (
            "Every database connection is checked out, so new queries queue until they time "
            "out. Payment Worker's 12 pods × 20 connections plus Checkout Service exceeded the "
            "300 connections PostgreSQL Primary allows."
        ),
        "created_at": "2026-06-03T09:30:00+00:00",
    },
    {
        "id": "rc-replication-lag-failover",
        "label": "Failover With Replication Lag",
        "category": "root_cause",
        "content": (
            "Asynchronous replication let the promoted Redis replica fall behind the primary, so "
            "writes from the last 40 seconds, including fresh sessions, were lost on failover."
        ),
        "created_at": "2026-09-22T11:45:00+00:00",
    },
    # -- Runbooks -------------------------------------------------------------------------
    {
        "id": "rb-retry-budget",
        "label": "Runbook: Shed Load With Retry Budgets",
        "category": "runbook",
        "content": (
            "1. Enable the gateway retry budget (max 10% extra requests). 2. Turn on adaptive "
            "load shedding for non-checkout routes. 3. Confirm p99 latency recovers below 500 ms "
            "before restoring retries."
        ),
        "created_at": "2026-03-20T16:00:00+00:00",
    },
    {
        "id": "rb-pool-recovery",
        "label": "Runbook: Recover an Exhausted Postgres Pool",
        "category": "runbook",
        "content": (
            "1. Scale Payment Worker down to 6 pods. 2. Terminate idle-in-transaction sessions "
            "older than 60 s. 3. Lower the per-pod pool to 10 and raise PgBouncer's "
            "default_pool_size. 4. Scale back up while watching active connections."
        ),
        "created_at": "2026-06-05T12:00:00+00:00",
    },
    {
        "id": "rb-redis-failover",
        "label": "Runbook: Safe Redis Failover",
        "category": "runbook",
        "content": (
            "1. Check replica offsets and promote only a replica with lag under 1 s. 2. Enable "
            "the session grace mode in Auth Service so missing sessions refresh instead of "
            "logging users out. 3. Rate-limit the login endpoint during recovery."
        ),
        "created_at": "2026-09-25T09:00:00+00:00",
    },
]

# (source, target, relation)
SEED_EDGES: list[tuple[str, str, str]] = [
    # Dependencies: source relies on target.
    ("api-gateway", "auth-service", "depends_on"),
    ("api-gateway", "checkout-service", "routes_to"),
    ("auth-service", "redis-session-cache", "depends_on"),
    ("checkout-service", "auth-service", "depends_on"),
    ("checkout-service", "postgres-primary", "reads_from"),
    ("checkout-service", "kafka-payment-events", "publishes_to"),
    ("payment-worker", "kafka-payment-events", "consumes_from"),
    ("payment-worker", "redis-session-cache", "depends_on"),
    ("payment-worker", "postgres-primary", "writes_to"),
    # Incidents: what they hit and what caused them.
    ("inc-2041-gateway-timeouts", "api-gateway", "impacts"),
    ("inc-2041-gateway-timeouts", "rc-retry-storm", "triggered_by"),
    ("inc-2077-payment-backlog", "payment-worker", "impacts"),
    ("inc-2077-payment-backlog", "rc-pool-exhaustion", "triggered_by"),
    ("inc-2103-session-loss", "redis-session-cache", "impacts"),
    ("inc-2103-session-loss", "rc-replication-lag-failover", "triggered_by"),
    # Root causes: where they occur, how they interact and how to fix them.
    ("rc-retry-storm", "rc-pool-exhaustion", "amplifies"),
    ("rc-retry-storm", "api-gateway", "originates_at"),
    ("rc-pool-exhaustion", "postgres-primary", "occurs_in"),
    ("rc-replication-lag-failover", "redis-session-cache", "occurs_in"),
    ("rc-retry-storm", "rb-retry-budget", "mitigated_by"),
    ("rc-pool-exhaustion", "rb-pool-recovery", "mitigated_by"),
    ("rc-replication-lag-failover", "rb-redis-failover", "mitigated_by"),
]


def build_seed_engine(embedder: Embedder | None = None) -> KnowledgeGraphEngine:
    """Build a new engine populated with the default vault."""
    engine = KnowledgeGraphEngine(embedder)
    for node in SEED_NODES:
        engine.add_node(**node)
    for source, target, relation in SEED_EDGES:
        engine.add_edge(source, target, relation)
    return engine
