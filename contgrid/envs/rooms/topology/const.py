"""Structured room-topology presets and bounds for multi-room Grids."""

from __future__ import annotations

from collections.abc import MutableMapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from contgrid.core.typing import Position

RoomLayoutKind = Literal["four", "six", "nine"]


class RoomBounds(BaseModel):
    """Axis-aligned continuous spatial boundaries of a single room."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float

    def to_dict(self) -> dict[str, float]:
        """Convert room bounds to a coordinate mapping."""
        return {
            "min_x": self.min_x,
            "max_x": self.max_x,
            "min_y": self.min_y,
            "max_y": self.max_y,
        }


class RoomSpec(BaseModel):
    """Spatial specification and doorway connections for a room."""

    bounds: RoomBounds
    center: Position
    doorways: tuple[str, ...]


def _register_room_neighbors(
    doorways: Sequence[str],
    neighbors_by_doorway: MutableMapping[str, list[str]],
) -> None:
    """Register pairwise neighbor links for doorways in the same room."""
    for doorway in doorways:
        neighbor_list = neighbors_by_doorway.setdefault(doorway, [])
        for other in doorways:
            if other != doorway and other not in neighbor_list:
                neighbor_list.append(other)


class TopologyPreset(BaseModel):
    """Structured room-topology preset with derived doorway adjacency."""

    kind: RoomLayoutKind
    rooms_by_name: dict[str, RoomSpec]

    @property
    def room_boundaries(self) -> dict[str, dict[str, float]]:
        """Coordinate bounds mapped by room name."""
        return {
            name: spec.bounds.to_dict()
            for name, spec in self.rooms_by_name.items()
        }

    @property
    def room_centers(self) -> dict[str, NDArray[np.float64]]:
        """Center coordinate arrays mapped by room name."""
        return {
            name: np.array(spec.center, dtype=np.float64)
            for name, spec in self.rooms_by_name.items()
        }

    @property
    def room_doorways_map(self) -> dict[str, list[str]]:
        """Incident doorway names mapped by room name."""
        return {
            name: list(spec.doorways)
            for name, spec in self.rooms_by_name.items()
        }

    @property
    def neighbor_map(self) -> dict[str, list[str]]:
        """Doorway adjacency lists derived from shared room membership."""
        neighbors_by_doorway: dict[str, list[str]] = {}
        for spec in self.rooms_by_name.values():
            _register_room_neighbors(spec.doorways, neighbors_by_doorway)
        return neighbors_by_doorway


FOUR_ROOMS_PRESET = TopologyPreset(
    kind="four",
    rooms_by_name={
        "top_left": RoomSpec(
            bounds=RoomBounds(min_x=1.0, max_x=5.0, min_y=7.0, max_y=11.0),
            center=(3.5, 9.0),
            doorways=("ld", "td"),
        ),
        "top_right": RoomSpec(
            bounds=RoomBounds(min_x=7.0, max_x=11.5, min_y=6.0, max_y=11.0),
            center=(9.0, 9.0),
            doorways=("td", "rd"),
        ),
        "bottom_left": RoomSpec(
            bounds=RoomBounds(min_x=1.0, max_x=5.0, min_y=1.0, max_y=5.0),
            center=(3.5, 4.0),
            doorways=("ld", "bd"),
        ),
        "bottom_right": RoomSpec(
            bounds=RoomBounds(min_x=7.0, max_x=11.5, min_y=1.0, max_y=4.0),
            center=(9.0, 3.5),
            doorways=("rd", "bd"),
        ),
    },
)

SIX_ROOMS_PRESET = TopologyPreset(
    kind="six",
    rooms_by_name={
        "top_left": RoomSpec(
            bounds=RoomBounds(min_x=1.0, max_x=5.0, min_y=7.0, max_y=11.0),
            center=(3.0, 9.0),
            doorways=("tl_tc", "tl_bl"),
        ),
        "top_center": RoomSpec(
            bounds=RoomBounds(min_x=7.0, max_x=11.0, min_y=7.0, max_y=11.0),
            center=(9.0, 9.0),
            doorways=("tl_tc", "tc_tr", "tc_bc"),
        ),
        "top_right": RoomSpec(
            bounds=RoomBounds(min_x=13.0, max_x=17.0, min_y=7.0, max_y=11.0),
            center=(15.0, 9.0),
            doorways=("tc_tr", "tr_br"),
        ),
        "bottom_left": RoomSpec(
            bounds=RoomBounds(min_x=1.0, max_x=5.0, min_y=1.0, max_y=5.0),
            center=(3.0, 3.0),
            doorways=("tl_bl", "bl_bc"),
        ),
        "bottom_center": RoomSpec(
            bounds=RoomBounds(min_x=7.0, max_x=11.0, min_y=1.0, max_y=5.0),
            center=(9.0, 3.0),
            doorways=("tc_bc", "bl_bc", "bc_br"),
        ),
        "bottom_right": RoomSpec(
            bounds=RoomBounds(min_x=13.0, max_x=17.0, min_y=1.0, max_y=5.0),
            center=(15.0, 3.0),
            doorways=("tr_br", "bc_br"),
        ),
    },
)

NINE_ROOMS_PRESET = TopologyPreset(
    kind="nine",
    rooms_by_name={
        "top_left": RoomSpec(
            bounds=RoomBounds(min_x=1.0, max_x=5.0, min_y=13.0, max_y=17.0),
            center=(3.0, 15.0),
            doorways=("tl_tc", "tl_ml"),
        ),
        "top_center": RoomSpec(
            bounds=RoomBounds(min_x=7.0, max_x=11.0, min_y=13.0, max_y=17.0),
            center=(9.0, 15.0),
            doorways=("tl_tc", "tc_tr", "tc_mc"),
        ),
        "top_right": RoomSpec(
            bounds=RoomBounds(min_x=13.0, max_x=17.0, min_y=13.0, max_y=17.0),
            center=(15.0, 15.0),
            doorways=("tc_tr", "tr_mr"),
        ),
        "middle_left": RoomSpec(
            bounds=RoomBounds(min_x=1.0, max_x=5.0, min_y=7.0, max_y=11.0),
            center=(3.0, 9.0),
            doorways=("tl_ml", "ml_mc", "ml_bl"),
        ),
        "middle_center": RoomSpec(
            bounds=RoomBounds(min_x=7.0, max_x=11.0, min_y=7.0, max_y=11.0),
            center=(9.0, 9.0),
            doorways=("tc_mc", "ml_mc", "mc_mr", "mc_bc"),
        ),
        "middle_right": RoomSpec(
            bounds=RoomBounds(min_x=13.0, max_x=17.0, min_y=7.0, max_y=11.0),
            center=(15.0, 9.0),
            doorways=("tr_mr", "mc_mr", "mr_br"),
        ),
        "bottom_left": RoomSpec(
            bounds=RoomBounds(min_x=1.0, max_x=5.0, min_y=1.0, max_y=5.0),
            center=(3.0, 3.0),
            doorways=("ml_bl", "bl_bc"),
        ),
        "bottom_center": RoomSpec(
            bounds=RoomBounds(min_x=7.0, max_x=11.0, min_y=1.0, max_y=5.0),
            center=(9.0, 3.0),
            doorways=("mc_bc", "bl_bc", "bc_br"),
        ),
        "bottom_right": RoomSpec(
            bounds=RoomBounds(min_x=13.0, max_x=17.0, min_y=1.0, max_y=5.0),
            center=(15.0, 3.0),
            doorways=("mr_br", "bc_br"),
        ),
    },
)
