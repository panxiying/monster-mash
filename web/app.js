const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");

const state = {
  mode: "draw",
  behind: false,
  drawing: false,
  points: [],
  strokes: [],
  mesh: null,
  pins: [],
  dragPin: null,
  yaw: -0.7,
  pitch: 0.45,
};

function setStatus(text) {
  statusEl.textContent = text;
}

function setMode(mode) {
  state.mode = mode;
  document.getElementById("drawBtn").classList.toggle("active", mode === "draw" && !state.behind);
  document.getElementById("behindBtn").classList.toggle("active", mode === "draw" && state.behind);
  document.getElementById("animateBtn").classList.toggle("active", mode === "animate");
}

async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "request failed");
  return data;
}

function canvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) * canvas.width) / rect.width,
    y: ((event.clientY - rect.top) * canvas.height) / rect.height,
  };
}

function project(v) {
  const cx = 400;
  const cy = 300;
  const x = v[0] - 400;
  const y = v[1] - 300;
  const z = v[2];
  const cyaw = Math.cos(state.yaw);
  const syaw = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch);
  const sp = Math.sin(state.pitch);
  const x1 = cyaw * x + syaw * z;
  const z1 = -syaw * x + cyaw * z;
  const y1 = cp * y - sp * z1;
  const z2 = sp * y + cp * z1;
  const scale = 0.92;
  return { x: cx + x1 * scale, y: cy + y1 * scale, z: z2 };
}

function drawMesh() {
  const mesh = state.mesh;
  if (!mesh) return;
  const projected = mesh.vertices.map(project);
  const faces = mesh.faces.map((f, i) => {
    const z = (projected[f[0]].z + projected[f[1]].z + projected[f[2]].z) / 3;
    return { f, z, i };
  });
  faces.sort((a, b) => a.z - b.z);
  for (const item of faces) {
    const [a, b, c] = item.f;
    const color = mesh.colors[a] || [0.8, 0.45, 0.3];
    const shade = Math.max(0.35, Math.min(1, 0.55 + item.z / 280));
    ctx.beginPath();
    ctx.moveTo(projected[a].x, projected[a].y);
    ctx.lineTo(projected[b].x, projected[b].y);
    ctx.lineTo(projected[c].x, projected[c].y);
    ctx.closePath();
    ctx.fillStyle = `rgb(${Math.round(color[0] * 255 * shade)}, ${Math.round(color[1] * 255 * shade)}, ${Math.round(color[2] * 255 * shade)})`;
    ctx.fill();
  }
  for (const pin of state.pins) {
    const v = mesh.vertices[pin.vertex];
    if (!v) continue;
    const p = project(v);
    ctx.beginPath();
    ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#1d2a33";
    ctx.fill();
  }
}

function redraw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#fffdf8";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (state.mesh && state.mode === "animate") {
    drawMesh();
  } else {
    for (const stroke of state.strokes) {
      ctx.beginPath();
      stroke.points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.strokeStyle = stroke.behind ? "#457b9d" : "#1d2a33";
      ctx.lineWidth = 3;
      ctx.stroke();
    }
    if (state.points.length) {
      ctx.beginPath();
      state.points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.strokeStyle = state.behind ? "#457b9d" : "#c4512c";
      ctx.lineWidth = 3;
      ctx.stroke();
    }
    if (state.mesh) drawMesh();
  }
}

canvas.addEventListener("pointerdown", async (event) => {
  const p = canvasPoint(event);
  try {
    canvas.setPointerCapture(event.pointerId);
  } catch (err) {
    // Synthetic or already-released pointers can reject capture; drawing still works.
  }
  if (state.mode === "draw") {
    state.drawing = true;
    state.points = [p];
    redraw();
    return;
  }
  if (state.mode === "animate" && state.mesh) {
    try {
      const pin = await api("/api/pin", p);
      state.dragPin = pin.vertex;
      state.pins = state.pins.filter((item) => item.vertex !== pin.vertex).concat([{ vertex: pin.vertex }]);
      setStatus(`已添加控制点 ${pin.vertex}`);
      redraw();
    } catch (err) {
      setStatus(err.message);
    }
  }
});

canvas.addEventListener("pointermove", async (event) => {
  const p = canvasPoint(event);
  if (state.drawing) {
    state.points.push(p);
    redraw();
    return;
  }
  if (state.dragPin != null) {
    try {
      const mesh = await api("/api/drag", { vertex: state.dragPin, x: p.x, y: p.y });
      state.mesh = mesh;
      state.pins = mesh.pins;
      redraw();
    } catch (err) {
      setStatus(err.message);
    }
  }
});

canvas.addEventListener("pointerup", async () => {
  if (state.drawing) {
    state.drawing = false;
    if (state.points.length > 2) {
      const stroke = { points: state.points.slice(), behind: state.behind };
      state.strokes.push(stroke);
      try {
        await api("/api/stroke", stroke);
        setStatus(`已记录 ${state.strokes.length} 个部件`);
      } catch (err) {
        setStatus(err.message);
      }
    }
    state.points = [];
    redraw();
  }
  state.dragPin = null;
});

document.getElementById("drawBtn").onclick = () => {
  state.behind = false;
  setMode("draw");
};
document.getElementById("behindBtn").onclick = () => {
  state.behind = true;
  setMode("draw");
};
document.getElementById("animateBtn").onclick = () => {
  if (!state.mesh) {
    setStatus("请先膨胀。");
    return;
  }
  setMode("animate");
  setStatus("单击网格添加控制点，然后拖动。");
  redraw();
};
document.getElementById("inflateBtn").onclick = async () => {
  setStatus("正在膨胀…");
  try {
    const mesh = await api("/api/inflate", {});
    state.mesh = mesh;
    state.pins = mesh.pins || [];
    setMode("animate");
    setStatus(`膨胀完成：${mesh.vertices.length} 个顶点，${mesh.faces.length} 个三角形`);
    redraw();
  } catch (err) {
    setStatus(err.message);
  }
};
document.getElementById("recordBtn").onclick = async () => {
  const on = !document.getElementById("recordBtn").classList.contains("active");
  document.getElementById("recordBtn").classList.toggle("active", on);
  const data = await api("/api/record", { on });
  setStatus(on ? "正在录制动画" : `录制结束，共 ${data.frames} 帧`);
};
document.getElementById("exportObjBtn").onclick = async () => {
  const data = await api("/api/export", { kind: "obj" });
  setStatus(`已导出 ${data.path}`);
};
document.getElementById("exportGlbBtn").onclick = async () => {
  const data = await api("/api/export", { kind: "glb" });
  setStatus(`已导出 ${data.path}`);
};
document.getElementById("clearBtn").onclick = async () => {
  await api("/api/clear", {});
  state.strokes = [];
  state.mesh = null;
  state.pins = [];
  state.points = [];
  setMode("draw");
  setStatus("画布已清空");
  redraw();
};

redraw();
