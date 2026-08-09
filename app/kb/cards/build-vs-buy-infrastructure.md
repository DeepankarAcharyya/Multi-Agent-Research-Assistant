---
id: build-vs-buy-infrastructure
triggers: [managed service, self host, vendor, saas, cost, third party]
spawns_topics: [vendor-lock-in, cost-at-scale, data-residency]
---
# Building versus buying infrastructure

## Axes
Team capacity, cost curve, exit cost.

## Pick managed when
The component is not the product, the team is small, and the failure modes
are well understood by the vendor and poorly understood by the team.

## Pick self-hosted when
Cost at the expected scale dominates, the requirements are unusual enough
that no managed option fits, or the data cannot leave the environment.

## Consequences people miss
Managed pricing curves rarely match load curves. Compute the bill at ten
times current volume before committing, and note what a migration away would
cost — the exit price is part of the purchase price.
