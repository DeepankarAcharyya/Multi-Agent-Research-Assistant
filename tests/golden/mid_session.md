# Build a URL shortener

## Summary

_Generated when the session is finalized._

## Open Questions

- **Rollout and migration** — how it ships (deferred: user ended the session early)

## Decisions

### Data model and storage

**Decision:** Postgres with a unique index on the short code

**Rationale:** The team already runs Postgres and needs transactional writes.

**Alternatives considered:**
- **Redis**
  - Pro: fast reads
  - Con: durability config is subtle
  - Pick when: read-dominated with tolerable loss

**Sources:**
- [web] Postgres docs — `https://example.com/pg`

### Failure modes

**Decision:** SQLite instead, single writer

**Rationale:** Keeping the deployment to one box for now.

**Alternatives considered:**
_None recorded._

**Sources:**
_No sources retrieved for this topic._

## Accepted Risks

- **Failure modes** — chose *SQLite instead, single writer* over the recommended *Postgres*. Flagged: SQLite serializes writes; with 8 workers this becomes writer lock contention before 200 writes/sec. — Accepted because: Keeping the deployment to one box for now.

## Build Steps

_Generated when the session is finalized._

## Session Metadata

- Topics resolved: 2
- Topics deferred: 1
- Sources consulted: 1
- Finalized: no
