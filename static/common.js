function drawDetections(ctx, dets, w, h) {
  for (const d of dets) {
    const color = d.type === "pothole" ? "#ff5a1f" : "#ffd400";
    ctx.beginPath();
    d.polygon.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](x * w, y * h));
    ctx.closePath();
    ctx.fillStyle = color + "66"; ctx.fill();
    ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.stroke();
    ctx.fillStyle = color; ctx.font = "bold 18px sans-serif";
    ctx.fillText(`${d.type} ${(d.confidence * 100).toFixed(0)}% ${d.severity}`, d.polygon[0][0] * w, Math.max(18, d.polygon[0][1] * h - 6));
  }
}
