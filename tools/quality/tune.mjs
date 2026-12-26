// Only native calibration swaps constants for uniforms. Browser code uses
// the named WGSL constants directly and keeps the normal frame buffer size.
export function tune(coefficients) {
  return (source) => {
    const names = Object.keys(coefficients);
    if (names.length % 4) throw Error('Lighting uniforms require groups of four');
    for (const name of names) {
      const declaration = new RegExp('^const ' + name + '=[^;]+;', 'm');
      if (!declaration.test(source)) throw Error('Missing lighting variable ' + name);
      source = source.replace(declaration, '');
    }
    const changed = source.replace(/\b[A-Za-z_]\w*\b/g, (name) => coefficients[name] ?? name);
    return changed.replace(
      /(transportMode:vec4f,|beamRight:vec4f,(?!\s*transportMode)|lastAnim:vec4f,reactive:vec4f,(?!\s*beamOrigin))/,
      '$1 look:array<vec4f,' + names.length / 4 + '>,',
    );
  };
}
