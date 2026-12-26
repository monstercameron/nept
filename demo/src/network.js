// Emit explicit dot products for these tiny networks. Zero-pad the last input
// vector and keep the row-major weight order from torch.nn.Linear.
const scalar = (n) => Number(n).toExponential(9);
export function emit(name, model) {
  const a = model.inputs[0].length,
    b = model.outputs[0].length;
  const hidden = model.hidden ?? [16, 8];
  if (
    hidden.length !== 2 ||
    hidden.some((n) => !Number.isInteger(n) || n <= 0 || n > 64) ||
    a < 1 ||
    a > 12 ||
    ![2, 4].includes(b)
  )
    throw Error('Unexpected checkpoint shape');
  const sizes = [a, ...hidden, b];
  const args = ['v0_0:vec4f', 'v0_1:vec4f', 'v0_2:vec4f'];
  let text = 'fn ' + name + '(' + args.join(',') + ') -> vec' + b + 'f {\n',
    offset = 0;
  for (let k = 1; k < 4; k++) {
    const n = sizes[k - 1],
      m = sizes[k];
    for (let j = 0; j < m; j += 4) {
      const width = Math.min(4, m - j),
        values = [];
      for (let y = j; y < j + width; y++) {
        let line = scalar(model.weights[offset + n * m + y]);
        for (let x = 0; x < n; x += 4) {
          const w = [0, 1, 2, 3].map((d) =>
            x + d < n ? scalar(model.weights[offset + y * n + x + d]) : '0.0',
          );
          line += '+dot(v' + (k - 1) + '_' + x / 4 + ',vec4f(' + w.join(',') + '))';
        }
        values.push(line);
      }
      // Keep the vec4 ABI for dot products without evaluating pruned lanes.
      if (k < 3) while (values.length < 4) values.push('0.0');
      const value = 'vec' + values.length + 'f(' + values.join(',') + ')';
      text += 'let v' + k + '_' + j / 4 + ' = ' + (k === 3 ? value : 'max(' + value + ',vec4f(0.0))') + ';\n';
    }
    offset += (n + 1) * m;
  }
  if (offset !== model.weights.length) throw Error('Unexpected checkpoint shape');
  return (
    text +
    (b === 2 || model.gates
      ? 'return 1.0/(1.0+exp(-v3_0));}'
      : 'let z=v3_0; let w=exp(z-max(max(z.x,z.y),max(z.z,z.w))); return w/dot(w,vec4f(1));}')
  );
}

export async function validate(device, models) {
  const stats = {};
  for (const [key, model] of Object.entries(models)) {
    const count = model.inputs.length;
    const src =
      emit('infer', model) +
      `
    @group(0) @binding(0) var<storage,read> x:array<vec4f>;
    @group(0) @binding(1) var<storage,read_write> y:array<vec4f>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
      let i=id.x*3u;
      let o=infer(x[i],x[i+1],x[i+2]);
      y[id.x]=${model.outputs[0].length === 2 ? 'vec4f(o,0,0)' : 'o'};
    }`;
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: src }) },
    });
    const size = count * 16;
    const a = device.createBuffer({
      size: 3 * size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(
      a,
      0,
      new Float32Array(model.inputs.flatMap((v) => v.concat(Array(12 - v.length).fill(0)))),
    );
    const enc = device.createCommandEncoder(),
      pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [a, b].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    );
    pass.dispatchWorkgroups(count);
    pass.end();
    enc.copyBufferToBuffer(b, 0, read, 0, size);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    const error = Math.max(
      ...model.outputs.flatMap((row, i) => row.map((v, j) => Math.abs(v - data[i * 4 + j]))),
    );
    read.unmap();
    for (const buf of [a, b, read]) buf.destroy();
    if (!(error < 0.0001)) throw Error(key + ' checkpoint parity failed: ' + error);
    stats[key] = error;
  }
  return stats;
}
