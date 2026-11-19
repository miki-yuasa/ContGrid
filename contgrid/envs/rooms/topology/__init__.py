"""Room topology models, presets, and path segment helpers."""

from .const import (
    FOUR_ROOMS_PRESET,
    NINE_ROOMS_PRESET,
    SIX_ROOMS_PRESET,
    RoomBounds,
    RoomLayoutKind,
    RoomSpec,
    TopologyPreset,
)
from .layout import LineSegment, RoomTopology, get_relevant_path_segments

__all__ = [
    "FOUR_ROOMS_PRESET",
    "NINE_ROOMS_PRESET",
    "SIX_ROOMS_PRESET",
    "LineSegment",
    "RoomBounds",
    "RoomLayoutKind",
    "RoomSpec",
    "RoomTopology",
    "TopologyPreset",
    "get_relevant_path_segments",
]
