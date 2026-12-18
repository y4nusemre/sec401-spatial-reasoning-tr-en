"""Deterministic fixed-rule 2D spatial reasoning solver and dataset verifier.

Reconstructs relative integer (x, y) coordinates purely from structured
relation edges and enforces strict axis or exact 45-degree diagonal alignment
so every ground-truth compass label has zero geometric ambiguity.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any

DIRECTIONS: tuple[str, ...] = ("N", "S", "E", "W", "NE", "NW", "SE", "SW")

DIRECTION_VECTORS: dict[str, tuple[int, int]] = {
    "N": (0, 1),
    "S": (0, -1),
    "E": (1, 0),
    "W": (-1, 0),
    "NE": (1, 1),
    "NW": (-1, 1),
    "SE": (1, -1),
    "SW": (-1, -1),
}

VECTOR_TO_DIRECTION: dict[tuple[int, int], str] = {
    vec: code for code, vec in DIRECTION_VECTORS.items()
}

INVERSE_DIRECTION: dict[str, str] = {
    "N": "S",
    "S": "N",
    "E": "W",
    "W": "E",
    "NE": "SW",
    "SW": "NE",
    "NW": "SE",
    "SE": "NW",
}

DIRECTION_EN: dict[str, str] = {
    "N": "north",
    "S": "south",
    "E": "east",
    "W": "west",
    "NE": "northeast",
    "NW": "northwest",
    "SE": "southeast",
    "SW": "southwest",
}

DIRECTION_TR: dict[str, str] = {
    "N": "kuzey",
    "S": "güney",
    "E": "doğu",
    "W": "batı",
    "NE": "kuzeydoğu",
    "NW": "kuzeybatı",
    "SE": "güneydoğu",
    "SW": "güneybatı",
}


def compute_direction(dx: int, dy: int) -> str:
    """Map an integer displacement (dx, dy) to one of 8 compass codes.

    Enforces strict alignment: (dx, dy) must be non-zero and lie exactly on a
    cardinal axis (dx == 0 or dy == 0) or an exact 45-degree diagonal
    (abs(dx) == abs(dy)). Raises ValueError otherwise.
    """
    if isinstance(dx, bool) or isinstance(dy, bool) or not isinstance(dx, int) or not isinstance(dy, int):
        raise ValueError(f"Displacement must be integers, got ({dx!r}, {dy!r}).")
    if dx == 0 and dy == 0:
        raise ValueError("Zero displacement (0, 0) has no compass direction.")

    is_cardinal = dx == 0 or dy == 0
    is_diagonal = abs(dx) == abs(dy)
    if not (is_cardinal or is_diagonal):
        raise ValueError(
            f"Ambiguous non-45-degree displacement ({dx}, {dy}): "
            "must satisfy dx == 0, dy == 0, or abs(dx) == abs(dy)."
        )

    ux = 0 if dx == 0 else (1 if dx > 0 else -1)
    uy = 0 if dy == 0 else (1 if dy > 0 else -1)
    return VECTOR_TO_DIRECTION[(ux, uy)]


def _validate_edge(edge: dict[str, Any]) -> tuple[str, str, str, int]:
    """Validate and unpack a single relation edge."""
    for field in ("subject", "reference", "direction", "distance"):
        if field not in edge:
            raise ValueError(f"Relation edge missing required field {field!r}: {edge!r}")

    subject = str(edge["subject"])
    reference = str(edge["reference"])
    direction = str(edge["direction"]).upper()
    distance = edge["distance"]

    if not subject or not reference:
        raise ValueError(f"Empty entity name in relation edge: {edge!r}")
    if subject == reference:
        raise ValueError(f"Self-referential edge is not allowed: {edge!r}")
    if direction not in DIRECTION_VECTORS:
        raise ValueError(f"Unknown direction {direction!r} in edge: {edge!r}")
    if isinstance(distance, bool) or not isinstance(distance, int) or distance <= 0:
        raise ValueError(f"Distance must be a positive integer, got {distance!r}")

    return subject, reference, direction, distance


def reconstruct_coordinates(
    relation_chain: list[dict[str, Any]],
    root_entity: str | None = None,
    require_connected: bool = True,
) -> dict[str, tuple[int, int]]:
    """Reconstruct relative (x, y) coordinates purely from relation edges.

    Each edge specifies: `subject` is `distance` units `direction` of `reference`,
    meaning `pos[subject] = pos[reference] + distance * DIRECTION_VECTORS[direction]`.
    """
    if not relation_chain:
        raise ValueError("relation_chain must not be empty.")

    adj: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    entities: set[str] = set()
    first_ref: str | None = None

    for edge in relation_chain:
        subject, reference, direction, distance = _validate_edge(edge)
        vx, vy = DIRECTION_VECTORS[direction]
        dx, dy = vx * distance, vy * distance
        adj[reference].append((subject, dx, dy))
        adj[subject].append((reference, -dx, -dy))
        entities.add(subject)
        entities.add(reference)
        if first_ref is None:
            first_ref = reference

    start = root_entity if root_entity is not None else first_ref
    if start not in entities:
        raise ValueError(f"root_entity {start!r} not found in relation edges.")

    coords: dict[str, tuple[int, int]] = {start: (0, 0)}
    queue: deque[str] = deque([start])

    while queue:
        curr = queue.popleft()
        cx, cy = coords[curr]
        for nxt, dx, dy in adj[curr]:
            candidate = (cx + dx, cy + dy)
            if nxt in coords:
                if coords[nxt] != candidate:
                    raise ValueError(
                        f"Geometric contradiction at entity {nxt!r}: "
                        f"existing {coords[nxt]} vs computed {candidate}."
                    )
            else:
                coords[nxt] = candidate
                queue.append(nxt)

    if require_connected and len(coords) != len(entities):
        missing = sorted(entities - set(coords.keys()))
        raise ValueError(f"Disconnected entities in relation_chain: {missing}")

    return coords


def _extract_chain_entities(edges: list[dict[str, Any]]) -> set[str]:
    """Return all entity names appearing as subject or reference in edges."""
    entities: set[str] = set()
    for edge in edges:
        subject, reference, _, _ = _validate_edge(edge)
        entities.add(subject)
        entities.add(reference)
    return entities


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    """Solve a single base case deterministically from its relation_chain.

    Verifies:
      1. Coordinates reconstructed solely from `relation_chain` are consistent
         and connected.
      2. If `coordinates` is stored on the case, it matches the reconstructed
         coordinates up to a global translation offset.
      3. If `distractors` are present, their entities are completely disjoint
         from the main `relation_chain` (and `entities`), and solving
         `relation_chain + distractors` yields the exact same `(dx, dy)` and
         ground-truth direction for `query_pair`.
    """
    relation_chain = case.get("relation_chain")
    if not isinstance(relation_chain, list) or not relation_chain:
        raise ValueError("Case must contain a non-empty 'relation_chain' list.")

    query_pair = case.get("query_pair")
    if not isinstance(query_pair, (list, tuple)) or len(query_pair) != 2:
        raise ValueError(f"Invalid query_pair: {query_pair!r}")
    target, reference = str(query_pair[0]), str(query_pair[1])
    if target == reference:
        raise ValueError(f"query_pair target and reference must differ: {query_pair!r}")

    coords = reconstruct_coordinates(relation_chain, root_entity=reference, require_connected=True)
    if target not in coords or reference not in coords:
        raise ValueError(f"query_pair {query_pair!r} not fully present in relation_chain.")

    if "entities" in case:
        declared_entities = set(case["entities"])
        if declared_entities != set(coords.keys()):
            raise ValueError(
                f"Declared entities {sorted(declared_entities)} do not match "
                f"relation_chain entities {sorted(coords.keys())}."
            )

    if "coordinates" in case and case["coordinates"] is not None:
        stored = {str(k): (int(v[0]), int(v[1])) for k, v in case["coordinates"].items()}
        if set(stored.keys()) != set(coords.keys()):
            raise ValueError(
                f"Stored coordinate keys {sorted(stored.keys())} do not match "
                f"reconstructed keys {sorted(coords.keys())}."
            )
        offset_x = stored[reference][0] - coords[reference][0]
        offset_y = stored[reference][1] - coords[reference][1]
        for entity, (rx, ry) in coords.items():
            expected_xy = (rx + offset_x, ry + offset_y)
            if stored[entity] != expected_xy:
                raise ValueError(
                    f"Stored coordinate mismatch for {entity!r}: "
                    f"stored={stored[entity]}, expected={expected_xy}."
                )

    dx = coords[target][0] - coords[reference][0]
    dy = coords[target][1] - coords[reference][1]
    code = compute_direction(dx, dy)

    distractors = case.get("distractors") or []
    if distractors:
        main_entities = set(coords.keys())
        distractor_entities = _extract_chain_entities(distractors)
        overlap = main_entities & distractor_entities
        if overlap:
            raise ValueError(
                f"Distractor entities must be disjoint from main chain entities; overlap={sorted(overlap)}"
            )

        # Verify distractors are internally consistent within their own component(s)
        remaining = list(distractors)
        seen_distractor_nodes: set[str] = set()
        for edge in remaining:
            subj = str(edge["subject"])
            if subj not in seen_distractor_nodes:
                comp = reconstruct_coordinates(remaining, root_entity=subj, require_connected=False)
                seen_distractor_nodes.update(comp.keys())

        # Verify combined graph yields identical answer for query_pair
        combined_coords = reconstruct_coordinates(
            relation_chain + distractors,
            root_entity=reference,
            require_connected=False,
        )
        combined_dx = combined_coords[target][0] - combined_coords[reference][0]
        combined_dy = combined_coords[target][1] - combined_coords[reference][1]
        combined_code = compute_direction(combined_dx, combined_dy)
        if (combined_dx, combined_dy, combined_code) != (dx, dy, code):
            raise ValueError("Distractors altered the reconstructed query displacement or direction.")

    return {
        "code": code,
        "en": DIRECTION_EN[code],
        "tr": DIRECTION_TR[code],
        "dx": dx,
        "dy": dy,
        "reconstructed_coords": coords,
    }


def verify_dataset(
    cases: list[dict[str, Any]],
    expected_per_direction: int | None = None,
) -> dict[str, Any]:
    """Verify all cases in a dataset split and return summary diagnostics."""
    if not cases:
        raise ValueError("Dataset contains no cases.")

    seen_ids: set[str] = set()
    label_counts: Counter[str] = Counter()
    hop_counts: Counter[int] = Counter()

    for case in cases:
        case_id = str(case.get("case_id", ""))
        if not case_id:
            raise ValueError("Case missing 'case_id'.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate case_id found: {case_id!r}")
        seen_ids.add(case_id)

        solved = solve_case(case)
        if "ground_truth" in case:
            gt = case["ground_truth"]
            if (
                gt.get("code") != solved["code"]
                or gt.get("en") != solved["en"]
                or gt.get("tr") != solved["tr"]
                or gt.get("dx") != solved["dx"]
                or gt.get("dy") != solved["dy"]
            ):
                raise ValueError(
                    f"Stored ground_truth mismatch on {case_id}: stored={gt!r}, solved={solved!r}"
                )

        label_counts[solved["code"]] += 1
        hop_counts[len(case["relation_chain"])] += 1

    if expected_per_direction is not None:
        for direction in DIRECTIONS:
            if label_counts[direction] != expected_per_direction:
                raise ValueError(
                    f"Direction {direction} count mismatch: "
                    f"expected {expected_per_direction}, got {label_counts[direction]}."
                )

    return {
        "total_cases": len(cases),
        "label_counts": {d: label_counts[d] for d in DIRECTIONS},
        "hop_counts": {str(k): hop_counts[k] for k in sorted(hop_counts.keys())},
        "verified": True,
    }
