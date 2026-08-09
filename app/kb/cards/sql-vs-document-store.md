---
id: sql-vs-document-store
triggers: [database, postgres, mysql, mongodb, schema, relational, document]
spawns_topics: [migration-strategy, connection-pooling, indexing-strategy]
---
# Relational versus document storage

## Axes
Query shape, schema volatility, transactional scope.

## Pick relational when
Queries cross entities, invariants span rows, or the data will be reported on
by people who did not write the application.

## Pick a document store when
The access pattern is fetch-by-key of a self-contained aggregate and the
shape genuinely varies between records.

## Consequences people miss
Schema-less does not mean schema-free — it means the schema moves into every
reader, undocumented and unenforced. The question is not whether there is a
schema but whether it is checked in one place or many.
