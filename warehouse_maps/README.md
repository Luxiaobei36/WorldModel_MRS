# Warehouse Map Files

`flow_warehouse.json` leaves wider aisles and is intended for completion-focused runs.

`dense_warehouse.json` has tighter corridors and is intended for safety stress tests.

`production_warehouse.json` uses horizontal rack rows, a center cross aisle, inbound/outbound buffers, PACK, and QC service islands. It is intentionally different from the vertical-aisle baseline so the live demo can show warehouse-specific checkpoint switching.

Each map stores axis-aligned rectangular obstacles as `{name, x1, y1, x2, y2}`. The runtime loads these rectangles into the environment, world model, LLM prompts, and DAG waypoint safety correction.
