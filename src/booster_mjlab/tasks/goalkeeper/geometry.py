"""Small-goal geometry in asset axes: X lateral, +Y toward the field."""

# Inner surfaces of the primitive colliders in environment/goal/xmls/goal.xml.
HALF_WIDTH = 0.847056 - 0.052941
HEIGHT = 1.147059 - 0.052941
AREA_HALF_WIDTH = 1.5
DEPTH = 1.5


def outside_area(x, y):
    return (abs(x) > AREA_HALF_WIDTH) | (y < 0.0) | (y > DEPTH)


def crossed_goal(previous, current, radius):
    """Interpolate the whole-ball crossing; fast shots must not tunnel past scoring."""
    fraction = (-radius - previous[..., 1]) / (
        current[..., 1] - previous[..., 1]
    ).clamp(max=-1e-8)
    crossing = previous + fraction[..., None] * (current - previous)
    return (
        (previous[..., 1] >= -radius)
        & (current[..., 1] < -radius)
        & (abs(crossing[..., 0]) + radius <= HALF_WIDTH)
        & (crossing[..., 2] + radius <= HEIGHT)
        & (crossing[..., 2] >= radius * 0.5)
    )


def clearance_event(
    contact, previous_forward_speed, forward_speed, eligible, paid, age
):
    eligible = eligible | (contact & (previous_forward_speed <= 0.01))
    cleared = eligible & ~paid & (age <= 0.3) & (forward_speed > 0.01)
    return eligible, cleared


def termination_probability(dt, mean_seconds):
    """Geometric waiting time including the terminating step has mean mean_seconds."""
    return min(dt / mean_seconds, 1.0)
