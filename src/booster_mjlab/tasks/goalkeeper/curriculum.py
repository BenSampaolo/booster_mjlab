"""Overlapping schedules in policy steps (24 steps per nominal PPO iteration)."""

WINDOWS = {
    "reset": (0, 3000),
    "spawn": (500, 5000),
    "incoming": (1000, 6500),
    "kick_speed": (1500, 7500),
    "direction": (2000, 8500),
    "airborne": (2500, 8000),
    "precision": (3500, 10000),
    "positioning": (0, 10000),
    "penalties": (0, 10000),
    "opponent": (4000, 9500),
    "fall": (2000, 7000),
}


def progress(env, name):
    start, end = WINDOWS[name]
    t = min(max((env.common_step_counter / 24 - start) / (end - start), 0.0), 1.0)
    return t * t * (3 - 2 * t)
