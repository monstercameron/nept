// A CPU mirror for the article. Run in layer order, each bias vector
// immediately following its row-major matrix in the exported checkpoint.
export function inferLight(weights, features) {
  if (features.length !== 9 || weights.length !== 314) throw Error('Unexpected lighting model');
  let offset = 0;
  for (const width of [16,8,2]) {
    const input = features;
    const bias = offset + input.length * width;
    features = Array.from({ length: width }, (_, row) => {
      let value = weights[bias + row];
      for (const x of input) value += x * weights[offset++];
      return width === 2 ? 1 / (1 + Math.exp(-value)) : Math.max(0, value);
    });
    offset += width;
  }
  return features;
}

export function example(weights, age) {
  const [own, nearby] = inferLight(weights, [1.2, 0.6, 0.2, 0.6, 0.4, 0.65, 6, age * 0.1, 0]);
  const change = age * (0.006 * own + 0.003 * nearby);
  return { own, nearby, value: 0.4 + Math.min(0.06, change) };
}
