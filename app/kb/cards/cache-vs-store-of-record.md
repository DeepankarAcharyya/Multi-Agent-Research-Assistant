---
id: cache-vs-store-of-record
triggers: [cache, redis, memcached, read heavy, hot path, invalidation]
spawns_topics: [cache-invalidation, cold-start-behavior]
---
# Cache versus store of record

## Axes
Durability, staleness tolerance, failure behavior when the cache is empty.

## Pick a cache when
The data can be recomputed or refetched, and serving a slightly stale value
is better than serving slowly.

## Pick a store of record when
Losing the value loses information, or the value is the answer rather than a
copy of the answer.

## Consequences people miss
A cache that the system cannot run without is a database with no backups.
Ask what happens on a cold start with a full traffic load: if the origin
cannot survive that, the cache is load-bearing and needs the durability
guarantees of a store.
