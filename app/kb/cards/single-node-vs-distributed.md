---
id: single-node-vs-distributed
triggers: [sqlite, single box, scale out, horizontal, replica, cluster]
spawns_topics: [failover-behavior, data-migration-path]
---
# Single node versus distributed

## Axes
Peak throughput, tolerable downtime, operational headcount.

## Pick a single node when
Peak load fits comfortably on one machine with room to spare, and minutes of
downtime during a restart are acceptable.

## Pick distributed when
The load will not fit on one machine, or the availability target is stricter
than a single machine can meet.

## Consequences people miss
Single-writer stores serialize writes: SQLite with a pool of concurrent
workers hits writer lock contention long before it hits a CPU or disk limit.
Compute the write rate per worker before assuming one box is enough. Going
distributed later is a data migration, not a config change — decide where the
partition key would come from now, even if partitioning is deferred.
