// Programs and declared variables
MATCH (p:Entity {type: 'POU'})-[:HAS_VARIABLE]->(v:Entity {type: 'Variable'})
RETURN p.name AS program, v.name AS variable LIMIT 100;

// Function block instances (including unresolved calls remain represented as CallTarget)
MATCH (p:Entity)-[r:INVOKES_FUNCTION_BLOCK]->(fb:Entity)
RETURN p, r, fb LIMIT 100;

// Entities directly connected to a variable selected by its exact id
MATCH (v:Entity {id: $entity_id})-[r]-(n:Entity)
RETURN v, r, n LIMIT 100;

// Bounded multi-hop dependency neighborhood around a selected entity
MATCH path=(start:Entity {id: $entity_id})-[*1..4]-(connected:Entity)
RETURN path LIMIT 100;

// Program-level dependency flow; direction follows recorded READS/WRITES/CALLS edges
MATCH (p:Entity {type: 'POU'})-[r:READS|WRITES|CALLS]->(target:Entity)
RETURN p, r, target LIMIT 100;

// One recorded path between two selected entities
MATCH path=shortestPath((a:Entity {id: $from_id})-[*..6]-(b:Entity {id: $to_id}))
RETURN path;
