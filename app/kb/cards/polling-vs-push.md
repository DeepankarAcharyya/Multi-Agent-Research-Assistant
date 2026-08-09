---
id: polling-vs-push
triggers: [webhook, poll, notification, real time, subscribe, websocket]
spawns_topics: [delivery-guarantees, backpressure]
---
# Polling versus push

## Axes
Freshness requirement, load predictability, who owns the failure.

## Pick polling when
Consumers are numerous or untrusted, load must stay predictable, and seconds
or minutes of staleness are fine.

## Pick push when
Freshness is the product, or the polling rate needed to achieve it would cost
more than maintaining a delivery path.

## Consequences people miss
Push moves retry responsibility to the producer: a consumer that is down now
owns a queue on your side, with the growth and expiry policy that implies.
Polling degrades gracefully under partial failure; push degrades into a
backlog nobody is watching.
