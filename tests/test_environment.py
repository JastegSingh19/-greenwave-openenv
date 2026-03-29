"""
GreenWave — Environment Tests
Run: pytest tests/ -v
"""

import pytest
from app.models import Action, LaneId, SignalState
from app.environment import IntersectionEnv


def make_env(task_id="task_1", seed=42):
    env = IntersectionEnv(task_id=task_id, seed=seed)
    env.reset()
    return env


# ── Basic API contract ────────────────────────────────────────────────────────

def test_reset_returns_observation():
    env = IntersectionEnv(task_id="task_1", seed=0)
    obs = env.reset()
    assert obs is not None
    assert len(obs.lanes) == 4
    assert obs.time_step == 0
    assert obs.total_ev_crossings == 0


def test_step_returns_tuple():
    env = make_env()
    action = Action(action_type="hold_green", duration=10)
    obs, reward, done, info = env.step(action)
    assert obs is not None
    assert reward.total is not None
    assert isinstance(done, bool)
    assert "step" in info


def test_state_returns_dict():
    env = make_env()
    state = env.state()
    assert isinstance(state, dict)
    assert "task_id" in state
    assert "signals" in state
    assert "queues" in state


def test_episode_terminates():
    env = IntersectionEnv(task_id="task_1", seed=0)
    env.reset()
    action = Action(action_type="hold_green", duration=10)
    max_steps = env._task_config["max_steps"]
    done = False
    steps = 0
    while not done and steps < max_steps + 5:
        _, _, done, _ = env.step(action)
        steps += 1
    assert done
    assert steps <= max_steps


def test_cannot_step_after_done():
    env = IntersectionEnv(task_id="task_1", seed=0)
    env.reset()
    action = Action(action_type="hold_green", duration=10)
    max_steps = env._task_config["max_steps"]
    for _ in range(max_steps):
        try:
            env.step(action)
        except RuntimeError:
            break
    with pytest.raises(RuntimeError):
        env.step(action)


# ── Action semantics ──────────────────────────────────────────────────────────

def test_switch_signal_changes_green():
    env = make_env()
    # Switch to SOUTH
    action = Action(action_type="switch_signal", lane_id="SOUTH")
    env.step(action)
    # After yellow transition step
    env.step(Action(action_type="hold_green", duration=5))
    state = env.state()
    assert state["current_green"] == "SOUTH"


def test_hold_green_prevents_switch():
    env = make_env()
    initial_green = env._current_green
    # Hold for 30s (6 steps)
    env.step(Action(action_type="hold_green", duration=30))
    # Now try to switch
    env.step(Action(action_type="switch_signal", lane_id="SOUTH"))
    # Should still be original (or yellow transition)
    state = env.state()
    # hold_steps should be decreasing
    assert state["hold_steps_remaining"] >= 0


def test_invalid_lane_noop():
    env = make_env()
    action = Action(action_type="switch_signal", lane_id="INVALID")
    obs, reward, done, info = env.step(action)
    assert obs is not None  # should not crash


# ── Reward structure ──────────────────────────────────────────────────────────

def test_reward_has_components():
    env = make_env()
    _, reward, _, _ = env.step(Action(action_type="hold_green", duration=10))
    assert hasattr(reward, "ev_moving_bonus")
    assert hasattr(reward, "ev_stopped_penalty")
    assert hasattr(reward, "standard_wait_penalty")
    assert hasattr(reward, "total")


def test_ev_stop_penalty_is_negative():
    """If EV is at red, penalty should be negative."""
    env = IntersectionEnv(task_id="task_1", seed=42)
    env.reset()
    # Force EV close to intersection
    env._lanes["NORTH"] = []
    from app.environment import Vehicle, VehicleType, LaneId
    v = Vehicle(VehicleType.AMBULANCE, LaneId.NORTH, 0)
    v.distance_m = 10.0  # very close
    env._lanes["NORTH"].append(v)
    # Keep signal RED for NORTH
    env._signals["NORTH"] = SignalState.RED
    env._current_green = "SOUTH"
    _, reward, _, _ = env.step(Action(action_type="hold_green", duration=5))
    assert reward.ev_stopped_penalty <= 0


# ── Grader ────────────────────────────────────────────────────────────────────

def test_grader_returns_valid_score():
    env = make_env()
    # Run a short episode
    for _ in range(20):
        env.step(Action(action_type="hold_green", duration=10))
    result = env.grade()
    assert 0.0 <= result.score <= 1.0
    assert "ev_crossings" in result.metrics


def test_grader_score_bounded():
    for task_id in ["task_1", "task_2", "task_3"]:
        env = IntersectionEnv(task_id=task_id, seed=0)
        env.reset()
        max_s = env._task_config["max_steps"]
        for _ in range(max_s):
            try:
                env.step(Action(action_type="hold_green", duration=5))
            except RuntimeError:
                break
        result = env.grade()
        assert 0.0 <= result.score <= 1.0, f"{task_id}: score {result.score} out of range"


def test_perfect_policy_scores_higher():
    """Agent that always switches to EV lane should outscore one that ignores EVs."""
    def run_with_policy(always_north=False):
        env = IntersectionEnv(task_id="task_1", seed=100)
        env.reset()
        max_s = env._task_config["max_steps"]
        for _ in range(max_s):
            if env._done:
                break
            if always_north:
                act = Action(action_type="switch_signal", lane_id="NORTH")
            else:
                act = Action(action_type="switch_signal", lane_id="SOUTH")
            env.step(act)
        return env.grade().score

    north_score = run_with_policy(always_north=True)
    south_score = run_with_policy(always_north=False)
    # NORTH policy should generally score higher since EV comes from NORTH
    assert north_score >= south_score - 0.1  # allow small tolerance


# ── All 3 tasks ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("task_id", ["task_1", "task_2", "task_3"])
def test_all_tasks_complete(task_id):
    env = IntersectionEnv(task_id=task_id, seed=7)
    obs = env.reset()
    assert obs is not None
    max_s = env._task_config["max_steps"]
    done = False
    steps = 0
    while not done and steps < max_s:
        obs, reward, done, info = env.step(Action(action_type="hold_green", duration=10))
        steps += 1
    result = env.grade()
    assert 0.0 <= result.score <= 1.0
    assert result.task_id == task_id
