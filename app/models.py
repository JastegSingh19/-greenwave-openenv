"""
GreenWave: Emergency Vehicle Priority Intersection Environment
Typed Pydantic models for the OpenEnv spec.
"""

from __future__ import annotations
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class SignalState(str, Enum):
    RED = "RED"
    GREEN = "GREEN"
    YELLOW = "YELLOW"


class LaneId(str, Enum):
    NORTH = "NORTH"
    SOUTH = "SOUTH"
    EAST = "EAST"
    WEST = "WEST"


class VehicleType(str, Enum):
    STANDARD = "STANDARD"
    AMBULANCE = "AMBULANCE"
    FIRE_TRUCK = "FIRE_TRUCK"


class LaneState(BaseModel):
    lane_id: LaneId
    signal: SignalState
    queue_length: int = Field(ge=0, description="Number of vehicles queued")
    ev_detected: bool = Field(default=False, description="EV within 200m of intersection")
    ev_distance_m: Optional[float] = Field(default=None, description="EV distance in meters, None if no EV")
    ev_type: Optional[VehicleType] = Field(default=None)
    avg_wait_time_s: float = Field(default=0.0, description="Average wait time of queued vehicles in seconds")
    ev_wait_time_s: float = Field(default=0.0, description="Total seconds EV has been stopped")


class Observation(BaseModel):
    """Full observation returned by step() and reset()"""
    lanes: Dict[str, LaneState]
    current_green_lane: Optional[str] = Field(default=None)
    time_step: int = Field(default=0)
    episode_time_s: float = Field(default=0.0, description="Elapsed simulated seconds")
    total_ev_crossings: int = Field(default=0)
    total_ev_stops: int = Field(default=0)
    active_ev_count: int = Field(default=0)
    global_avg_wait_s: float = Field(default=0.0)
    task_id: str = Field(default="task_1")
    task_description: str = Field(default="")


class Action(BaseModel):
    """Actions the agent can take at each step"""
    action_type: str = Field(description="'switch_signal' or 'hold_green'")
    lane_id: Optional[str] = Field(default=None, description="Target lane for switch_signal")
    duration: Optional[int] = Field(default=None, ge=1, le=60, description="Seconds to hold green (1-60)")

    class Config:
        json_schema_extra = {
            "examples": [
                {"action_type": "switch_signal", "lane_id": "NORTH"},
                {"action_type": "hold_green", "duration": 15},
            ]
        }


class Reward(BaseModel):
    """Structured reward breakdown"""
    total: float
    ev_moving_bonus: float = Field(default=0.0, description="+10 per second EV is moving")
    ev_stopped_penalty: float = Field(default=0.0, description="-50 when EV forced to stop")
    standard_wait_penalty: float = Field(default=0.0, description="-1 per 10s standard car waits")
    ev_crossing_bonus: float = Field(default=0.0, description="+100 when EV successfully crosses")
    gridlock_penalty: float = Field(default=0.0, description="-200 if total gridlock detected")
    breakdown: Dict[str, float] = Field(default_factory=dict)


class TaskResult(BaseModel):
    task_id: str
    score: float = Field(ge=0.0, le=1.0)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    passed: bool = False
