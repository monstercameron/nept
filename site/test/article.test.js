import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { inferLight, example } from '../static/predict.js';

const { light } = JSON.parse(
  readFileSync(new URL('../../demo/public/models/networks.json', import.meta.url)),
);
test('research page reproduces the exported PyTorch lighting predictions', () => {
  for (const [i, input] of light.inputs.entries()) {
    const actual = inferLight(light.weights, input);
    actual.forEach((v, j) => assert.ok(Math.abs(v - light.outputs[i][j]) < 1e-5));
  }
  assert.equal(example(light.weights, 0).value, 0.4);
  for (let i = 1; i <= 11; i++) {
    const { value } = example(light.weights, i);
    assert.ok(value > 0.4 && value <= 0.46);
  }
});
