// Non-neural controls. The same shader consumes these weights and applies
// the same motion validation, history bounds, masks and rejection rules.
// Disable one model or all four without changing the ray schedule.
const fixed = {
  light: 'fn patchNet(a:vec4f,b:vec4f,c:vec4f)->vec2f{return vec2f(0);}',
  room: `fn roomNet(a:vec4f,b:vec4f,c:vec4f)->vec4f{
    let history=.8*b.x*(1.-smoothstep(.05,1.2,a.w));
    return vec4f(vec3f(.25,.5,.25)*(1.-history),history);
  }`,
  shadow: `fn shadowNet(a:vec4f,b:vec4f,c:vec4f)->vec2f{
    return vec2f(0.,.8-.55*smoothstep(.35,.95,b.w));
  }`,
  resolve: 'fn resolveNet(a:vec4f,b:vec4f,c:vec4f)->vec2f{return vec2f(.25,.8);}',
};

export function fixedRules(mode = 'learned') {
  if (mode === 'learned') return {};
  if (mode === 'fixed') return fixed;
  if (!Object.hasOwn(fixed, mode)) throw Error('Unknown fixed estimator ' + mode);
  return { [mode]: fixed[mode] };
}

// Same analytic control as the paired 1080p tour. Keep all geometry,
// transport, dynamic shadow checks and classical cloth constraints.
export function analyticPreset() {
  return {
    controls: fixedRules('fixed'),
    disableResolve: true,
    shadowCrossings: true,
    nedoIterations: 0,
  };
}
