// Classify the immutable mesh once. The solver's private copy has an unused
// fourth normal component, enough for one exactly representable vertex ID.
// Keep a stable permutation so dense and sparse gathers share the same phases.
export function gatherSchedule(mesh, count, groups, periods = [4, 3, 12]) {
  if (count > 2 ** 24 || periods.length !== 3 || periods.some((v) => !Number.isInteger(v) || v < 1 || v > 64))
    throw Error('Invalid surface update schedule');
  const byType = groups.map(({ kind }, id) => (!id ? 0 : kind >= 14 && kind <= 22 ? 1 : 2));
  const lists = periods.map(() => []);
  const values = new Float32Array(mesh, 0, count * 12);
  for (let index = 0; index < count; index++) {
    const id = values[12 * index + 3];
    if (id < groups.length) lists[byType[id]].push(index);
  }
  const bands = [];
  let jobs = 0,
    total = 0;
  for (let k = 0; k < lists.length; k++) {
    const list = lists[k],
      period = periods[k];
    if (!list.length) continue;
    for (let i = 0; i < list.length; i++) values[12 * (total + i) + 7] = list[i];
    bands.push({ start: total, base: jobs, size: list.length, period });
    jobs += Math.ceil(list.length / period);
    total += list.length;
  }
  const code = ['fn gatherJob(t:u32,step:u32,compact:bool)->vec3u{'];
  for (const { start, base, size, period } of bands) {
    code.push(`  if t<select(${start + size}u,${base + Math.ceil(size / period)}u,compact){
    let slot=select(t-${start}u,(t-${base}u)*${period}u+step%${period}u,compact);
    if slot<${size}u {
      return vec3u(u32(mesh[slot+${start}u].n.w),${period}u,slot%${period}u);
    }
    return vec3u(${count}u,1u,0u);
  }`);
  }
  code.push(`  return vec3u(${count}u,1u,0u);\n}`);
  return { jobs, total, bands, shader: code.join('\n') };
}
