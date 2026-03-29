"""
GreenWave Intersection Simulator
Core environment logic: state machine, vehicle spawning, reward computation.
"""

from __future__ import annotations
import random
import math
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
from copy import deepcopy

from app.models import (
    Action, Observation, Reward, LaneState, LaneId, SignalState,
    VehicleType, TaskResult
)


# ── Simulation constants ────────────────────────────────────────────────────

LANES = [LaneId.NORTH, LaneId.SOUTH, LaneId.EAST, LaneId.WEST]
SIM_STEP_S = 5          # each step = 5 simulated seconds
MAX_STEPS = 120         # 10 simulated minutes per episode
YELLOW_STEPS = 1        # 1 step of yellow between transitions
EV_CROSSING_BONUS = 100.0
GRIDLOCK_QUEUE = 20     # queue length that triggers gridlock detection
EV_DETECTION_RANGE_M = 200.0
EV_SPEED_MPS = 14.0     # ~50 km/h when moving
EV_CROSSING_DISTANCE_M = 30.0  # distance to cross intersection


class Vehicle:
    def __init__(self, vtype: VehicleType, lane: LaneId, step_spawned: int):
        self.vtype = vtype
        self.lane = lane
        self.step_spawned = step_spawned
        self.wait_steps = 0        # steps spent waiting at red
        self.distance_m = EV_DETECTION_RANGE_M + random.uniform(0, 100)
        self.crossed = False
        self.stopped_count = 0     # how many times EV was forced to stop


class IntersectionEnv:
    """
    4-way signalized intersection with EV priority logic.
    Implements the OpenEnv step/reset/state API.
    """

    def __init__(self, task_id: str = "task_1", seed: Optional[int] = None):
        self.task_id = task_id
        self.rng = random.Random(seed)
        self._step_count = 0
        self._done = False
        self._lanes: Dict[str, List[Vehicle]] = {l.value: [] for l in LANES}
        self._signals: Dict[str, SignalState] = {l.value: SignalState.RED for l in LANES}
        self._current_green: Optional[str] = None
        self._yellow_countdown: int = 0
        self._pending_green: Optional[str] = None
        self._hold_steps: int = 0       # remaining forced-hold steps
        self._ev_crossings: int = 0
        self._ev_stops: int = 0
        self._total_wait_steps: int = 0
        self._standard_vehicles_served: int = 0
        self._cumulative_reward: float = 0.0
        self._ev_in_episode: bool = False
        self._ev_times_to_cross: List[float] = []   # seconds each EV took
        self._spawn_schedule: List[Dict] = []
        self._task_config = self._make_task_config(task_id)
        self._history: List[Dict] = []

    # ── Task configurations ─────────────────────────────────────────────────

    def _make_task_config(self, task_id: str) -> Dict:
        configs = {
            "task_1": {
                "description": "Single ambulance approaching from NORTH. Keep wait times low.",
                "max_steps": 60,
                "ev_spawn": [{"step": 5, "lane": "NORTH", "vtype": VehicleType.AMBULANCE}],
                "std_spawn_rate": 0.30,
                "max_queue": 8,
                "ev_stop_threshold": 1,
                "avg_wait_threshold_s": 50,
            },
            "task_2": {
                "description": "Two EVs from opposite directions with heavy traffic.",
                "max_steps": 100,
                "ev_spawn": [
                    {"step": 2, "lane": "NORTH", "vtype": VehicleType.AMBULANCE},
                    {"step": 14, "lane": "EAST",  "vtype": VehicleType.FIRE_TRUCK},
                ],
                "std_spawn_rate": 0.65,
                "max_queue": 15,
                "ev_stop_threshold": 1,
                "avg_wait_threshold_s": 60,
            },
            "task_3": {
                "description": "Rush hour — 3 EVs, all directions, cascading arrivals. Do not gridlock.",
                "max_steps": 120,
                "ev_spawn": [
                    {"step": 2,  "lane": "NORTH", "vtype": VehicleType.AMBULANCE},
                    {"step": 8,  "lane": "WEST",  "vtype": VehicleType.FIRE_TRUCK},
                    {"step": 20, "lane": "SOUTH", "vtype": VehicleType.AMBULANCE},
                ],
                "std_spawn_rate": 0.80,
                "max_queue": 20,
                "ev_stop_threshold": 1,
                "avg_wait_threshold_s": 50,
            },
        }
        return configs.get(task_id, configs["task_1"])

    # ── Public API ───────────────────────────────────────────────────────────

    def reset(self) -> Observation:
        self.__init__(task_id=self.task_id, seed=self.rng.randint(0, 2**31))
        # start NORTH green
        self._signals["NORTH"] = SignalState.GREEN
        self._current_green = "NORTH"
        return self._make_observation()

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict]:
        if self._done:
            raise RuntimeError("Episode done — call reset() first")

        reward_components = {
            "ev_moving_bonus": 0.0,
            "ev_stopped_penalty": 0.0,
            "standard_wait_penalty": 0.0,
            "ev_crossing_bonus": 0.0,
            "gridlock_penalty": 0.0,
        }

        # 1. Apply action
        self._apply_action(action)

        # 2. Spawn vehicles
        self._spawn_vehicles()

        # 3. Move vehicles / update queues
        ev_moving_s, ev_stopped_this_step = self._advance_simulation()

        # 4. Compute reward
        reward_components["ev_moving_bonus"] = ev_moving_s * 10.0
        if ev_stopped_this_step > 0:
            reward_components["ev_stopped_penalty"] = -50.0 * ev_stopped_this_step
            self._ev_stops += ev_stopped_this_step

        # Standard wait penalty: -1 per 10 seconds per car waiting
        total_std_wait = sum(
            v.wait_steps * SIM_STEP_S
            for lane_vehicles in self._lanes.values()
            for v in lane_vehicles
            if v.vtype == VehicleType.STANDARD
        )
        reward_components["standard_wait_penalty"] = -(total_std_wait / 10.0) * 0.1

        # Gridlock check
        if all(len(q) >= GRIDLOCK_QUEUE for q in self._lanes.values()):
            reward_components["gridlock_penalty"] = -200.0

        # EV crossing bonus (accumulated from advance_simulation)
        reward_components["ev_crossing_bonus"] = self._ev_crossing_bonus_this_step
        self._ev_crossing_bonus_this_step = 0.0

        total_reward = sum(reward_components.values())
        self._cumulative_reward += total_reward

        self._step_count += 1
        max_steps = self._task_config["max_steps"]
        if self._step_count >= max_steps:
            self._done = True

        obs = self._make_observation()
        reward = Reward(
            total=total_reward,
            ev_moving_bonus=reward_components["ev_moving_bonus"],
            ev_stopped_penalty=reward_components["ev_stopped_penalty"],
            standard_wait_penalty=reward_components["standard_wait_penalty"],
            ev_crossing_bonus=reward_components["ev_crossing_bonus"],
            gridlock_penalty=reward_components["gridlock_penalty"],
            breakdown=reward_components,
        )

        info = {
            "step": self._step_count,
            "cumulative_reward": self._cumulative_reward,
            "ev_crossings": self._ev_crossings,
            "ev_stops": self._ev_stops,
        }

        self._history.append({
            "step": self._step_count,
            "action": action.model_dump(),
            "reward": total_reward,
            "obs": obs.model_dump(),
        })

        return obs, reward, self._done, info

    def state(self) -> Dict:
        return {
            "task_id": self.task_id,
            "step": self._step_count,
            "done": self._done,
            "signals": {k: v.value for k, v in self._signals.items()},
            "current_green": self._current_green,
            "queues": {k: len(v) for k, v in self._lanes.items()},
            "ev_crossings": self._ev_crossings,
            "ev_stops": self._ev_stops,
            "cumulative_reward": self._cumulative_reward,
            "hold_steps_remaining": self._hold_steps,
        }

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _apply_action(self, action: Action):
        if self._hold_steps > 0:
            self._hold_steps -= 1
            return  # agent cannot change signal during forced hold

        if action.action_type == "switch_signal":
            target = (action.lane_id or "NORTH").upper()
            if target not in [l.value for l in LANES]:
                return
            if target != self._current_green:
                # transition: current → YELLOW → target → GREEN
                if self._current_green:
                    self._signals[self._current_green] = SignalState.YELLOW
                self._pending_green = target
                self._yellow_countdown = YELLOW_STEPS
            # else: already green, no-op

        elif action.action_type == "hold_green":
            duration_s = action.duration or 10
            self._hold_steps = max(0, duration_s // SIM_STEP_S - 1)

        # Resolve yellow → green transition
        if self._yellow_countdown > 0:
            self._yellow_countdown -= 1
            if self._yellow_countdown == 0 and self._pending_green:
                # All lanes RED first
                for l in LANES:
                    self._signals[l.value] = SignalState.RED
                self._signals[self._pending_green] = SignalState.GREEN
                self._current_green = self._pending_green
                self._pending_green = None

    def _spawn_vehicles(self):
        step = self._step_count
        # Scheduled EV spawns
        for ev_spec in self._task_config["ev_spawn"]:
            if ev_spec["step"] == step:
                lane = ev_spec["lane"]
                v = Vehicle(ev_spec["vtype"], LaneId(lane), step)
                v.distance_m = EV_DETECTION_RANGE_M + self.rng.uniform(10, 80)
                self._lanes[lane].insert(0, v)
                self._ev_in_episode = True

        # Random standard vehicles
        rate = self._task_config["std_spawn_rate"]
        for lane in LANES:
            max_q = self._task_config["max_queue"]
            if len(self._lanes[lane.value]) < max_q and self.rng.random() < rate:
                v = Vehicle(VehicleType.STANDARD, lane, step)
                self._lanes[lane.value].append(v)

    def _advance_simulation(self) -> Tuple[float, int]:
        """Move vehicles forward, process crossings. Returns (ev_moving_s, ev_stops)."""
        ev_moving_s = 0.0
        ev_stopped_this_step = 0
        self._ev_crossing_bonus_this_step = 0.0

        for lane_id, vehicles in self._lanes.items():
            signal = self._signals[lane_id]
            is_green = signal == SignalState.GREEN

            # Bubble EVs to front of queue so they aren't blocked by standard cars
            ev_indices = [i for i, v in enumerate(vehicles)
                          if v.vtype in (VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK)]
            for idx in ev_indices:
                if idx > 0:
                    vehicles.insert(0, vehicles.pop(idx))

            new_vehicles = []
            green_slot_taken = False  # only one standard car exits per green step

            for v in vehicles:
                if v.vtype in (VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK):
                    if is_green:
                        # EV moves at full speed regardless of initial distance
                        v.distance_m -= EV_SPEED_MPS * SIM_STEP_S
                        ev_moving_s += SIM_STEP_S
                    else:
                        # Outside intersection zone: slow creep toward it
                        if v.distance_m > 0:
                            v.distance_m -= (EV_SPEED_MPS * 0.2) * SIM_STEP_S
                        # At intersection (≤ 0m): fully stopped, incur penalty
                        if v.distance_m <= 0:
                            ev_stopped_this_step += 1
                            v.stopped_count += 1
                            v.wait_steps += 1

                    if v.distance_m <= -EV_CROSSING_DISTANCE_M:
                        # EV has fully crossed
                        v.crossed = True
                        self._ev_crossings += 1
                        crossing_time_s = (self._step_count - v.step_spawned) * SIM_STEP_S
                        self._ev_times_to_cross.append(crossing_time_s)
                        self._ev_crossing_bonus_this_step += EV_CROSSING_BONUS
                        continue  # remove from queue

                else:
                    # Standard vehicle
                    if is_green and not green_slot_taken:
                        # One standard car exits per green step
                        self._standard_vehicles_served += 1
                        self._total_wait_steps += v.wait_steps
                        green_slot_taken = True
                        continue  # remove from queue
                    else:
                        v.wait_steps += 1

                new_vehicles.append(v)

            self._lanes[lane_id] = new_vehicles

        return ev_moving_s, ev_stopped_this_step

    def _make_observation(self) -> Observation:
        lane_states = {}
        for lane_id in LANES:
            vehicles = self._lanes[lane_id.value]
            signal = self._signals[lane_id.value]

            ev_vehicle = next(
                (v for v in vehicles if v.vtype in (VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK)),
                None
            )
            ev_detected = ev_vehicle is not None and ev_vehicle.distance_m <= EV_DETECTION_RANGE_M + 50
            ev_dist = ev_vehicle.distance_m if ev_vehicle else None
            ev_type = ev_vehicle.vtype if ev_vehicle else None
            ev_wait = (ev_vehicle.wait_steps * SIM_STEP_S) if ev_vehicle else 0.0

            std_vehicles = [v for v in vehicles if v.vtype == VehicleType.STANDARD]
            avg_wait = (
                sum(v.wait_steps * SIM_STEP_S for v in std_vehicles) / len(std_vehicles)
                if std_vehicles else 0.0
            )

            lane_states[lane_id.value] = LaneState(
                lane_id=lane_id,
                signal=signal,
                queue_length=len(vehicles),
                ev_detected=ev_detected,
                ev_distance_m=ev_dist,
                ev_type=ev_type,
                avg_wait_time_s=avg_wait,
                ev_wait_time_s=ev_wait,
            )

        global_avg = (
            self._total_wait_steps * SIM_STEP_S / max(1, self._standard_vehicles_served)
        )
        active_ev = sum(
            1 for lane_v in self._lanes.values()
            for v in lane_v
            if v.vtype in (VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK)
        )

        return Observation(
            lanes=lane_states,
            current_green_lane=self._current_green,
            time_step=self._step_count,
            episode_time_s=self._step_count * SIM_STEP_S,
            total_ev_crossings=self._ev_crossings,
            total_ev_stops=self._ev_stops,
            active_ev_count=active_ev,
            global_avg_wait_s=global_avg,
            task_id=self.task_id,
            task_description=self._task_config["description"],
        )

    # ── Grader ───────────────────────────────────────────────────────────────

    def grade(self) -> TaskResult:
        cfg = self._task_config
        expected_evs = len(cfg["ev_spawn"])
        crossing_rate = self._ev_crossings / max(1, expected_evs)

        # Sub-score 1: EV crossings (0–0.4)
        crossing_score = min(1.0, crossing_rate) * 0.4

        # Sub-score 2: EV stop penalty (0–0.3)
        max_ok_stops = cfg["ev_stop_threshold"]
        stop_score = max(0.0, 1.0 - (self._ev_stops / max(1, max_ok_stops + 1))) * 0.3

        # Sub-score 3: Average wait time (0–0.2)
        thresh = cfg["avg_wait_threshold_s"]
        global_avg = (
            self._total_wait_steps * SIM_STEP_S / max(1, self._standard_vehicles_served)
        )
        wait_score = max(0.0, 1.0 - (global_avg / thresh)) * 0.2

        # Sub-score 4: EV time-to-cross efficiency (0–0.1)
        if self._ev_times_to_cross:
            ideal_ttc = (EV_DETECTION_RANGE_M + EV_CROSSING_DISTANCE_M) / EV_SPEED_MPS
            avg_ttc = sum(self._ev_times_to_cross) / len(self._ev_times_to_cross)
            ttc_ratio = ideal_ttc / max(ideal_ttc, avg_ttc)
            ttc_score = ttc_ratio * 0.1
        else:
            ttc_score = 0.0

        total_score = crossing_score + stop_score + wait_score + ttc_score

        return TaskResult(
            task_id=self.task_id,
            score=round(min(1.0, max(0.0, total_score)), 4),
            metrics={
                "ev_crossings": self._ev_crossings,
                "expected_evs": expected_evs,
                "ev_stops": self._ev_stops,
                "global_avg_wait_s": round(global_avg, 2),
                "avg_ev_ttc_s": round(sum(self._ev_times_to_cross) / max(1, len(self._ev_times_to_cross)), 2),
                "crossing_score": round(crossing_score, 4),
                "stop_score": round(stop_score, 4),
                "wait_score": round(wait_score, 4),
                "ttc_score": round(ttc_score, 4),
                "cumulative_reward": round(self._cumulative_reward, 2),
            },
            passed=total_score >= 0.5,
        )
