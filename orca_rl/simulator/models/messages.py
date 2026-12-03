from dataclasses import dataclass
from typing import List, Tuple
from typing import Optional


@dataclass
class BaseMessage:
    """
    Base class for all messages sent through the Observer pattern.
    """
    step: int


@dataclass
class SimulationInitializedMessage(BaseMessage):
    message: str = "simulation_initialized"
    agent_initialization_data: Optional[List[dict]] = None


@dataclass
class AgentPositionsUpdateMessage(BaseMessage):
    agent_positions: List[Tuple[int, float, float,
                                Tuple[float, float], Tuple[float, float], float]]


@dataclass
class ObstaclesProcessedMessage(BaseMessage):
    obstacles: List[List[Tuple[float, float]]]


@dataclass
class GoalsProcessedMessage(BaseMessage):
    goals: dict


@dataclass
class GoalPositionUpdatedMessage(BaseMessage):
    goal_id: int
    new_position: Tuple[float, float]


@dataclass
class NewObstacleAddedMessage(BaseMessage):
    obstacle: List[Tuple[float, float]]

@dataclass
class RayCastingUpdateMessage(BaseMessage):
    intersections: List[Tuple[Optional[float], Optional[float], Optional[float]]]


@dataclass
class DecorationsProcessedMessage(BaseMessage):
    """Drawing-only primitives (no collision): dicts with 'kind' in
    {'polygon', 'line', 'arrow', 'text'}, 'points' in world metres and 'color'."""
    decorations: List[dict]


@dataclass
class AgentAppearanceMessage(BaseMessage):
    """Per-agent drawing state that can change during an episode."""
    inactive: set
    behaviours: Optional[dict] = None
    radii: Optional[dict] = None
