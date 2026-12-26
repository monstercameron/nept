import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {testMasks,trainingMasks,transferShader} from '../tools/quality/transfer.mjs';

test('training states exclude the evaluation masks and their complements',()=>{
  const masks=trainingMasks();
  assert.equal(new Set(masks).size,48);
  assert.deepEqual(masks,trainingMasks());
  for(const m of masks){
    assert.ok(masks.includes(m^4095));
    assert.ok(!testMasks.includes(m));
  }
  for(let i=0;i<12;i++) assert.ok(masks.includes(4095^(1<<i)));
  assert.ok(masks.includes(0) && masks.includes(4095));
  assert.equal(new Set(testMasks).size,testMasks.length);
});
test('native response tables leave direct lighting and weapon transport live',()=>{
  const src=readFileSync(new URL('../src/range/transport.wgsl',import.meta.url),'utf8');
  for(const count of [13,19]){
    const code=transferShader(src,count);
    assert.ok(code.includes('if id==0u&&f.transportMode.x>0.'));
    assert.ok(code.includes('if mesh[i].p.w>0.'));
    assert.equal(code.includes('row+13u'),count===19);
    assert.equal(code.slice(code.indexOf('fn estimate(')),src.slice(src.indexOf('fn estimate(')));
    assert.equal(code.slice(0,code.indexOf('fn gather(')),src.slice(0,src.indexOf('fn gather(')));
  }
  assert.throws(()=>transferShader(src,17),/coefficients/);
  assert.throws(()=>transferShader(src.replace('let reset=','let modified='),19),/layout/);
});
