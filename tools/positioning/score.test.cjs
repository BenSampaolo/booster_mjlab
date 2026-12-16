// Run: node tools/positioning/score.test.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const Positioning = require('./score.js');
const {settings, target, evaluate, solve} = Positioning;
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const gain = settings.maxDistance / settings.transitionDistance;
assert.deepEqual(target({x: 0, y: 0}), {x: 0, y: 0});
for (let ix = -50; ix <= 50; ix++) {
  for (let iy = 0; iy <= 90; iy++) {
    const ball = {x: ix * 0.05, y: iy * 0.05};
    const p = target(ball), mirror = target({x: -ball.x, y: ball.y});
    assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y));
    assert.ok(Math.hypot(p.x, p.y) < settings.maxDistance);
    assert.ok(Math.abs(p.x) <= settings.areaHalfWidth && p.y >= 0 && p.y <= settings.depth);
    assert.ok(Math.abs(p.x * ball.y - p.y * ball.x) < 1e-12, 'Target stays on the goal-centre/ball line');
    assert.ok(Math.hypot(p.x, p.y) <= Math.hypot(ball.x, ball.y), 'Target stays behind ball');
    assert.ok(Math.abs(p.x + mirror.x) < 1e-12 && Math.abs(p.y - mirror.y) < 1e-12);
    assert.ok(evaluate(p, p) === 0);
    for (const delta of [{x: 0.02, y: 0}, {x: 0, y: 0.02}, {x: -0.02, y: 0.02}]) {
      const next = target({x: ball.x + delta.x, y: ball.y + delta.y});
      assert.ok(distance(p, next) <= gain * Math.hypot(delta.x, delta.y) + 1e-12,
        'Small ball movements must not be amplified, including at the area boundary');
    }
  }
}
const before = target({x: 0.5, y: 2}), after = target({x: 0.5, y: 1.8});
assert.ok(distance(before, after) < 0.03, 'Regress the former 59 cm forward transition');
const {best, candidates} = solve({x: 0.5, y: 1.8});
assert.equal(candidates.length, 861);
assert.ok(candidates.every(p => p.score <= best.score && p.score === evaluate(p, best)));
assert.ok(evaluate({x: best.x + 0.2, y: best.y}, best) > evaluate({x: best.x + 0.4, y: best.y}, best));

// Exercise the actual inline browser script and cursor handler without a browser dependency.
const context = new Proxy({}, {get: () => (...args) => {
  assert.ok(args.filter(value => typeof value === 'number').every(Number.isFinite));
}});
let move;
const canvas = {width: 730, height: 690, getContext: () => context,
  getBoundingClientRect: () => ({left: 0, top: 0, width: 730, height: 690}),
  addEventListener: (name, handler) => { if (name === 'pointermove') move = handler; }};
const elements = {field: canvas, position: {}, distance: {}};
const html = fs.readFileSync(`${__dirname}/index.html`, 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInNewContext(script, {Positioning, document: {getElementById: id => elements[id]},
  requestAnimationFrame: callback => callback()});
assert.ok(elements.position.textContent.includes('X '));
const oldPosition = elements.position.textContent;
move({clientX: 365, clientY: 217});
assert.notEqual(elements.position.textContent, oldPosition);
assert.equal(elements.distance.textContent, '0.74 m');
console.log(`Geometric positioning and browser-handler checks passed. Former 59 cm transition: ${(distance(before, after) * 100).toFixed(1)} cm.`);
