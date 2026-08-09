---
id: sync-vs-async-processing
triggers: [background job, webhook, long-running, batch, worker, queue]
spawns_topics: [retry-semantics, dead-letter-handling, idempotency]
---
# Synchronous vs asynchronous processing

## Axes
Latency budget, failure isolation, operational surface.

## Pick synchronous when
The caller needs the result to proceed, the work finishes well inside the
request timeout, and a failure is best surfaced directly to the caller.

## Pick asynchronous when
The work can outlive the request, the caller only needs an acknowledgement,
or the work must survive the caller going away.

## Consequences people miss
Async turns one failure mode into four: the job never starts, starts twice,
starts but never finishes, or finishes after its result stopped mattering.
Each needs an answer before the first job runs. Async also means every
consumer must be idempotent, because at-least-once delivery is the norm.
