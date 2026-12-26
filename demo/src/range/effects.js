// Screen space feedback only. World effects render into the HDR scene.
export function drawEffects(ctx, game, points) {
  const { width: w, height: h } = ctx.canvas,
    cx = w / 2,
    cy = h / 2,
    scale = w / innerWidth;
  ctx.clearRect(0, 0, w, h);
  const hit = game.clock - game.hitTime;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.shadowColor = '#000';
  ctx.shadowBlur = 3;
  ctx.lineWidth = 1.4;
  if (game.reloading) {
    ctx.strokeStyle = '#ffc04d';
    ctx.beginPath();
    ctx.arc(0, 0, 15, -Math.PI / 2, (game.reloadProgress * 2 - 0.5) * Math.PI);
    ctx.stroke();
  } else {
    if (hit < 0.22) ctx.rotate(Math.PI / 4);
    ctx.strokeStyle = hit < 0.22 ? '#ffbe40' : '#fff';
    ctx.globalAlpha = hit < 0.22 ? 1 - hit / 0.22 : (1 - game.zoom) * (1 - game.sprint) * 0.92;
    const gap = 1.5 + game.spread * 468;
    for (let i = 0; i < 4; i++) {
      ctx.rotate(Math.PI / 2);
      ctx.beginPath();
      ctx.moveTo(gap, 0);
      ctx.lineTo(gap + 8, 0);
      ctx.stroke();
    }
  }
  ctx.restore();
  if (hit < 0.68 && game.awardTime === game.hitTime && points) {
    ctx.save();
    ctx.textAlign = 'center';
    ctx.fillStyle = '#ffe3a1';
    ctx.shadowColor = '#000';
    ctx.shadowBlur = 4;
    ctx.font = 'bold ' + 15 * scale + 'px Segoe UI';
    ctx.globalAlpha = Math.min(1, (0.68 - hit) * 4);
    ctx.fillText(points, cx, cy - (32 + hit * 30) * scale);
    ctx.restore();
  }
}
