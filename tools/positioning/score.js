/* Goal geometry matches tasks/goalkeeper/geometry.py. Distances are metres. */
const Positioning = (() => {
  const settings = { halfWidth: 0.794115, areaHalfWidth: 1.5, depth: 1.5,
    maxDistance: 0.8, transitionDistance: 1.2, radius: 0.2 };

  function target(ball) {
    // Smooth radial cap, not a clamp at the keeper-area boundary. The largest
    // movement gain is maxDistance / transitionDistance (2/3 with these values).
    const factor = settings.maxDistance / Math.hypot(settings.transitionDistance, ball.x, ball.y);
    return {x: factor * ball.x, y: factor * ball.y};
  }

  function evaluate(position, desired) {
    return -((position.x - desired.x) ** 2 + (position.y - desired.y) ** 2);
  }

  function solve(ball) {
    const best = {...target(ball), score: 0};
    const candidates = [];
    // Only the heatmap needs a grid; the recommended position is computed directly.
    for (let iy = 0; iy <= 20; iy++) {
      for (let ix = 0; ix <= 40; ix++) {
        const candidate = {x: (ix - 20) * 0.075, y: iy * 0.075};
        candidate.score = evaluate(candidate, best);
        candidates.push(candidate);
      }
    }
    return {best, candidates};
  }
  return {settings, target, evaluate, solve};
})();
if (typeof module !== 'undefined') module.exports = Positioning;
