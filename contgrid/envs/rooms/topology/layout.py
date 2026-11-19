"""Room topology and path segment utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from contgrid.core import Grid
from contgrid.core.typing import Position

from .const import (
    FOUR_ROOMS_PRESET,
    NINE_ROOMS_PRESET,
    SIX_ROOMS_PRESET,
    TopologyPreset,
)


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class LineSegment:
    """A straight line segment in 2D continuous space."""

    start: NDArray[np.float64]
    end: NDArray[np.float64]

    def sample_point(self, t: float) -> NDArray[np.float64]:
        """Sample a point at parameter t in [0, 1] along the segment."""
        return self.start + t * (self.end - self.start)

    def length(self) -> float:
        """Return the Euclidean length of the line segment."""
        return float(np.linalg.norm(self.end - self.start))


def _resolve_preset(env_name: str) -> TopologyPreset:
    """Resolve the topology preset for a registered room environment ID."""
    match env_name:
        case "contgrid/Rooms-v0":
            return FOUR_ROOMS_PRESET
        case "contgrid/SixRooms-v0":
            return SIX_ROOMS_PRESET
        case "contgrid/NineRooms-v0":
            return NINE_ROOMS_PRESET
        case _:
            raise ValueError(f"Unknown room environment name: {env_name}")


class RoomTopology:
    """Room structure and doorway connectivity for multi-room grids."""

    def __init__(
        self,
        doorways: Mapping[str, Position],
        env_name: str = "contgrid/Rooms-v0",
        *,
        neighbor_map: Mapping[str, Sequence[str]] | None = None,
        room_boundaries: Mapping[str, Mapping[str, float]] | None = None,
        room_centers: Mapping[str, NDArray[np.float64]] | None = None,
        room_doorways_map: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.doorways: dict[str, Position] = dict(doorways)
        self.env_name = env_name
        preset = _resolve_preset(env_name)

        self.neighbor_map: dict[str, list[str]] = (
            {k: list(v) for k, v in neighbor_map.items()}
            if neighbor_map is not None
            else preset.neighbor_map
        )
        self.room_boundaries: dict[str, dict[str, float]] = (
            {k: dict(v) for k, v in room_boundaries.items()}
            if room_boundaries is not None
            else preset.room_boundaries
        )
        self._room_centers: dict[str, NDArray[np.float64]] = (
            dict(room_centers)
            if room_centers is not None
            else preset.room_centers
        )
        self.room_doorways_map: dict[str, list[str]] = (
            {k: list(v) for k, v in room_doorways_map.items()}
            if room_doorways_map is not None
            else preset.room_doorways_map
        )

    @classmethod
    def from_four_rooms(cls, doorways: Mapping[str, Position]) -> RoomTopology:
        """Create a topology for the standard 4-room layout."""
        return cls(doorways, env_name="contgrid/Rooms-v0")

    @classmethod
    def from_six_rooms(cls, doorways: Mapping[str, Position]) -> RoomTopology:
        """Create a topology for the 6-room (2x3) layout."""
        return cls(doorways, env_name="contgrid/SixRooms-v0")

    @classmethod
    def from_nine_rooms(cls, doorways: Mapping[str, Position]) -> RoomTopology:
        """Create a topology for the 9-room (3x3) layout."""
        return cls(doorways, env_name="contgrid/NineRooms-v0")

    four_rooms = from_four_rooms
    six_rooms = from_six_rooms
    nine_rooms = from_nine_rooms

    def get_room(self, position: Position | NDArray[np.float64]) -> str:
        """Determine which room a position belongs to based on boundaries."""
        pos = np.array(position, dtype=np.float64)
        x, y = float(pos[0]), float(pos[1])

        # Check each room's boundaries.
        for room_name, bounds in self.room_boundaries.items():
            if (
                bounds["min_x"] <= x <= bounds["max_x"]
                and bounds["min_y"] <= y <= bounds["max_y"]
            ):
                return room_name

        # Fallback: find closest room center when outside room bounds.
        min_dist = float("inf")
        closest_room = next(iter(self._room_centers))
        for room_name, center in self._room_centers.items():
            dist = float(np.linalg.norm(pos - center))
            if dist < min_dist:
                min_dist = dist
                closest_room = room_name

        return closest_room

    def get_neighbor_doorways(self, doorway_name: str) -> list[str]:
        """Get names of doorways that are neighbors to the given doorway."""
        return self.neighbor_map.get(doorway_name, [])

    def get_neighbor_pairs(self) -> list[tuple[str, str]]:
        """Get all unique neighbor doorway pairs from the neighbor map."""
        pairs: set[tuple[str, str]] = set()
        for doorway, neighbors in self.neighbor_map.items():
            for neighbor in neighbors:
                a, b = sorted((doorway, neighbor))
                pairs.add((a, b))
        return list(pairs)

    def get_doorways_in_room(
        self, position: Position, grid: Grid | None = None
    ) -> list[str]:
        """Determine which doorways belong to the room containing position."""
        del grid
        if self.room_doorways_map:
            room = self.get_room(position)
            if room in self.room_doorways_map:
                doorways = [
                    d
                    for d in self.room_doorways_map[room]
                    if d in self.doorways
                ]
                if doorways:
                    return doorways

        dist_by_name = {
            name: float(np.linalg.norm(np.array(position) - np.array(pos)))
            for name, pos in self.doorways.items()
        }
        sorted_doorways = sorted(dist_by_name.items(), key=lambda item: item[1])
        closest_two = [name for name, _ in sorted_doorways[:2]]

        if (
            len(closest_two) == 2
            and closest_two[1] in self.neighbor_map.get(closest_two[0], [])
        ):
            return closest_two

        closest = closest_two[0]
        return [closest, *self.neighbor_map.get(closest, [])[:1]]


def _is_excluded_pair(
    d1: str,
    d2: str,
    excluded_groups: Sequence[frozenset[str]],
) -> bool:
    """Return whether both doorways share an excluded room group."""
    pair = {d1, d2}
    return any(pair <= group for group in excluded_groups)


def _add_neighbor_doorway_segments(
    doorways: Mapping[str, NDArray[np.float64]],
    topology: RoomTopology,
    excluded_groups: Sequence[frozenset[str]],
) -> list[LineSegment]:
    """Build segments connecting non-excluded neighboring doorway pairs."""
    segments: list[LineSegment] = []
    for d1, d2 in topology.get_neighbor_pairs():
        if d1 not in doorways or d2 not in doorways:
            continue
        if _is_excluded_pair(d1, d2, excluded_groups):
            continue
        segments.append(
            LineSegment(doorways[d1].copy(), doorways[d2].copy())
        )
    return segments


def get_relevant_path_segments(
    agent_pos: NDArray[np.float64],
    goal_pos: NDArray[np.float64],
    doorways: Mapping[str, NDArray[np.float64]],
    topology: RoomTopology,
    grid: Grid,
) -> list[LineSegment]:
    """Build path segments connecting agent, doorways, and goal."""
    segments: list[LineSegment] = []

    # 1. Connect agent to its room's doorways.
    agent_room_doorways = topology.get_doorways_in_room(
        (float(agent_pos[0]), float(agent_pos[1])), grid
    )
    for doorway_name in agent_room_doorways:
        if doorway_name in doorways:
            segments.append(
                LineSegment(agent_pos.copy(), doorways[doorway_name].copy())
            )

    # 2. Connect goal to its room's doorways.
    goal_room_doorways = topology.get_doorways_in_room(
        (float(goal_pos[0]), float(goal_pos[1])), grid
    )
    for doorway_name in goal_room_doorways:
        if doorway_name in doorways:
            segments.append(
                LineSegment(doorways[doorway_name].copy(), goal_pos.copy())
            )

    # 3. Connect neighboring doorways outside the agent and goal rooms.
    excluded_groups = [
        frozenset(agent_room_doorways),
        frozenset(goal_room_doorways),
    ]
    segments.extend(
        _add_neighbor_doorway_segments(doorways, topology, excluded_groups)
    )

    return segments
