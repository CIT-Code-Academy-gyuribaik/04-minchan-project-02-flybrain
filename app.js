/* FlyBrain 신호 확산 시각화
 *
 * 데이터: data/graph.js (tools/prepare_graph.py 가 fly-brain 레포에서 생성)
 * 모델: 단순화한 leaky integrate-and-fire 뉴런 + 시냅스 지연을 이벤트 기반으로 계산.
 *   - 자극 = 선택한 그룹의 뉴런들이 짧은 시간 차이를 두고 발화
 *   - 발화한 뉴런은 연결된 다음 뉴런에 가중치(시냅스 수 기반, 억제성은 음수)를 전달
 *   - 전달에는 시냅스 지연이 있으며, 그 동안 펄스가 간선 위를 이동하는 모습을 그림
 * 주의: 교육/시각화용 단순화 모델이며 fly-brain 레포의 Brian2 시뮬레이션과 동일하지 않습니다.
 */
(function () {
  "use strict";

  const G = window.FLYBRAIN_GRAPH;
  if (!G) {
    document.getElementById("hint").textContent =
      "data/graph.js 를 찾지 못했습니다. tools/prepare_graph.py 를 먼저 실행하세요.";
    return;
  }

  // ---- 모델 파라미터 (시뮬레이션 시간 단위: ms) ----
  const TAU = 20;          // 막전위 누수 시간상수
  const THETA = 1.0;       // 발화 임계값
  const REFRAC = 6;        // 불응기
  const STIM_JITTER = 4;   // 자극 뉴런 발화 시각의 무작위 분산
  const BASE_RATE = 0.1;   // 실시간 1ms 당 시뮬레이션 ms (느리게 보이도록)
  const GLOW_TAU = 35;     // 발화 후 빛이 사라지는 시간

  const N = G.nodes.length;
  const E = G.edges.length;
  const groups = G.groups;

  // ---- 사전 계산 ----
  const nodeX = new Float64Array(N), nodeY = new Float64Array(N);
  G.nodes.forEach((n, i) => { nodeX[i] = n.x; nodeY[i] = n.y; });

  const outEdges = Array.from({ length: N }, () => []);
  const edgeW = new Float64Array(E);
  const edgeDelay = new Float64Array(E);
  const edgeSign = new Int8Array(E);
  G.edges.forEach((e, k) => {
    outEdges[e.s].push(k);
    edgeSign[k] = e.sign;
    edgeW[k] = e.sign * Math.min(1.2, 0.35 + 0.15 * e.syn);
    edgeDelay[k] = 3 + Math.random() * 2;
  });

  const groupNodes = groups.map(() => []);
  G.nodes.forEach((n, i) => n.groups.forEach((g) => groupNodes[g].push(i)));

  // ---- 상태 ----
  const V = new Float64Array(N);
  const lastT = new Float64Array(N);
  const lastFire = new Float64Array(N).fill(-1e9);
  const everFired = new Uint8Array(N);
  let activeCount = 0;
  let simT = 0;
  let pulses = [];        // {e, s, end}
  let heap = [];          // 이벤트 최소 힙 {t, type, idx}
  let running = false;
  let stimNodes = new Set();
  let speed = 1;

  // ---- 최소 힙 ----
  function push(ev) {
    heap.push(ev);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p].t <= heap[i].t) break;
      [heap[p], heap[i]] = [heap[i], heap[p]];
      i = p;
    }
  }
  function pop() {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < heap.length && heap[l].t < heap[m].t) m = l;
        if (r < heap.length && heap[r].t < heap[m].t) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]];
        i = m;
      }
    }
    return top;
  }

  // ---- 뉴런 동작 ----
  function fire(i, t) {
    if (!everFired[i]) { everFired[i] = 1; activeCount++; }
    lastFire[i] = t;
    V[i] = 0;
    for (const k of outEdges[i]) {
      const end = t + edgeDelay[k];
      pulses.push({ e: k, s: t, end });
      push({ t: end, type: 1, idx: k }); // type 1: 시냅스 도착
    }
  }

  function arrive(k, t) {
    const j = G.edges[k].t;
    V[j] = V[j] * Math.exp(-(t - lastT[j]) / TAU) + edgeW[k];
    lastT[j] = t;
    if (V[j] >= THETA && t - lastFire[j] >= REFRAC) fire(j, t);
  }

  function advance(dt) {
    const target = simT + dt;
    while (heap.length && heap[0].t <= target) {
      const ev = pop();
      simT = ev.t;
      if (ev.type === 0) fire(ev.idx, ev.t);
      else arrive(ev.idx, ev.t);
    }
    simT = target;
    pulses = pulses.filter((p) => p.end > simT);
    if (!heap.length && !pulses.length) running = false;
  }

  function stimulate() {
    reset(true);
    const sel = selectedGroups();
    stimNodes = new Set();
    sel.forEach((g) => groupNodes[g].forEach((i) => stimNodes.add(i)));
    if (!stimNodes.size) return;
    stimNodes.forEach((i) => push({ t: simT + Math.random() * STIM_JITTER, type: 0, idx: i }));
    running = true;
  }

  function reset(keepSel) {
    V.fill(0); lastT.fill(0); lastFire.fill(-1e9); everFired.fill(0);
    activeCount = 0; simT = 0; pulses = []; heap = []; running = false;
    if (!keepSel) stimNodes = new Set();
  }

  // ---- 그룹 UI ----
  const groupsEl = document.getElementById("groups");
  const filterEl = document.getElementById("filter");
  const selStatsEl = document.getElementById("selStats");
  const checks = [];

  groups.forEach((g, gi) => {
    const row = document.createElement("label");
    row.className = "group";
    row.dataset.name = g.name.toLowerCase();
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.addEventListener("change", updateStats);
    const name = document.createElement("span");
    name.textContent = g.name;
    const n = document.createElement("span");
    n.className = "n";
    n.textContent = groupNodes[gi].length + " / " + g.size;
    n.title = "그래프에 포함된 뉴런 / 그룹 전체 뉴런";
    row.append(cb, name, n);
    groupsEl.appendChild(row);
    checks.push({ cb, row, gi });
  });

  // 기본 선택: 그래프에 뉴런이 있는 첫 그룹
  const first = checks.find((c) => groupNodes[c.gi].length > 0);
  if (first) first.cb.checked = true;

  function selectedGroups() {
    return checks.filter((c) => c.cb.checked).map((c) => c.gi);
  }

  function updateStats() {
    const sel = selectedGroups();
    const uniq = new Set();
    sel.forEach((g) => groupNodes[g].forEach((i) => uniq.add(i)));
    selStatsEl.innerHTML =
      "선택 그룹 <b>" + sel.length + "</b> · 자극 뉴런 <b>" + uniq.size + "</b>";
    document.getElementById("stim").disabled = uniq.size === 0;
  }

  filterEl.addEventListener("input", () => {
    const q = filterEl.value.trim().toLowerCase();
    checks.forEach((c) => { c.row.style.display = c.row.dataset.name.includes(q) ? "" : "none"; });
  });
  document.getElementById("all").onclick = () => {
    checks.forEach((c) => { if (c.row.style.display !== "none") c.cb.checked = true; });
    updateStats();
  };
  document.getElementById("none").onclick = () => { checks.forEach((c) => (c.cb.checked = false)); updateStats(); };
  document.getElementById("stim").onclick = stimulate;
  document.getElementById("reset").onclick = () => { reset(false); };

  const speedEl = document.getElementById("speed");
  speedEl.addEventListener("input", () => {
    speed = parseFloat(speedEl.value);
    document.getElementById("speedVal").textContent = speed.toFixed(1) + "x";
  });

  // ---- 캔버스 ----
  const canvas = document.getElementById("c");
  const ctx = canvas.getContext("2d");
  const tip = document.getElementById("tip");
  const timeEl = document.getElementById("time");
  let W = 0, H = 0, DPR = 1, cx = 0, cy = 0, scale = 1;

  function resize() {
    DPR = window.devicePixelRatio || 1;
    W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = W * DPR; canvas.height = H * DPR;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    cx = W / 2; cy = H / 2;
    scale = Math.min(W, H) * 0.46;
  }
  window.addEventListener("resize", resize);
  resize();

  const sx = (i) => cx + nodeX[i] * scale;
  const sy = (i) => cy + nodeY[i] * scale;

  let lastStamp = performance.now();
  function frame(now) {
    const realDt = Math.max(0, Math.min(100, now - lastStamp));
    lastStamp = now;
    if (running) advance(realDt * BASE_RATE * speed);
    draw();
    requestAnimationFrame(frame);
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    const t = simT;

    // 간선 (기본)
    ctx.lineWidth = 0.6;
    ctx.strokeStyle = "rgba(120,150,190,0.08)";
    ctx.beginPath();
    for (let k = 0; k < E; k++) {
      const e = G.edges[k];
      ctx.moveTo(sx(e.s), sy(e.s));
      ctx.lineTo(sx(e.t), sy(e.t));
    }
    ctx.stroke();

    // 펄스 (신호 이동)
    for (const p of pulses) {
      if (t < p.s) continue;
      const k = p.e, e = G.edges[k];
      const prog = Math.min(1, Math.max(0, (t - p.s) / (p.end - p.s)));
      const x0 = sx(e.s), y0 = sy(e.s), x1 = sx(e.t), y1 = sy(e.t);
      const color = edgeSign[k] > 0 ? "124,255,178" : "255,107,122";
      // 꼬리
      ctx.strokeStyle = "rgba(" + color + ",0.35)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x0 + (x1 - x0) * Math.max(0, prog - 0.25), y0 + (y1 - y0) * Math.max(0, prog - 0.25));
      ctx.lineTo(x0 + (x1 - x0) * prog, y0 + (y1 - y0) * prog);
      ctx.stroke();
      // 머리
      ctx.fillStyle = "rgba(" + color + ",1)";
      ctx.beginPath();
      ctx.arc(x0 + (x1 - x0) * prog, y0 + (y1 - y0) * prog, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 뉴런
    const selected = new Set(stimNodes);
    for (let i = 0; i < N; i++) {
      const dt = t - lastFire[i];
      const glow = dt >= 0 ? Math.exp(-dt / GLOW_TAU) : 0;
      const isStim = selected.has(i);
      if (glow > 0.02) {
        ctx.fillStyle = "rgba(255,210,120," + (0.25 * glow).toFixed(3) + ")";
        ctx.beginPath();
        ctx.arc(sx(i), sy(i), 2 + 7 * glow, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = glow > 0.02 ? "rgba(255,225,150,1)" : everFired[i] ? "rgba(160,190,230,0.7)" : "rgba(100,120,150,0.45)";
      ctx.beginPath();
      ctx.arc(sx(i), sy(i), (isStim ? 2.6 : 1.6) + 1.5 * glow, 0, Math.PI * 2);
      ctx.fill();
      if (isStim) {
        ctx.strokeStyle = "rgba(90,209,255,0.9)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(sx(i), sy(i), 4.2, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    const status = running ? "" : (activeCount ? " · 완료" : "");
    timeEl.textContent = "t = " + t.toFixed(1) + " ms · 활성 " + activeCount + status;
  }

  // ---- 마우스 툴팁 ----
  canvas.addEventListener("mousemove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    let best = -1, bd = 64;
    for (let i = 0; i < N; i++) {
      const dx = sx(i) - mx, dy = sy(i) - my;
      const d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = i; }
    }
    if (best < 0) { tip.style.display = "none"; return; }
    const n = G.nodes[best];
    const fired = everFired[best] ? "발화 " + lastFire[best].toFixed(1) + " ms" : "발화 없음";
    tip.innerHTML =
      "<b>뉴런 " + n.id + "</b><br>" +
      n.desc.split(" · ").join("<br>") + "<br>" + fired;
    tip.style.display = "block";
    tip.style.left = Math.min(mx + 14, W - 360) + "px";
    tip.style.top = Math.min(my + 14, H - 90) + "px";
  });
  canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; });

  updateStats();
  requestAnimationFrame((t) => { lastStamp = t; frame(t); });
})();
