/* The 3D review of one reception. Pitch coordinates everywhere: metres from the centre spot, z up.
   DATA comes from make_data.py, BODY from make_body.py and each clip from make_clips.py. */
const RECEPTIONS = DATA.receptions;
const raw = async (b64) => new Uint8Array(await new Response(new Blob([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))]).stream()
  .pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
async function unpack(b64, frames) {                                           // packed() in make_clips.py
  const b = await raw(b64), n = b.length / 2 / frames, out = new Int16Array(frames * n), half = b.length / 2;
  for (let v = 0; v < n; v++) for (let f = 0, last = 0; f < frames; f++)
    out[f * n + v] = last = (last + (b[v * frames + f] | b[half + v * frames + f] << 8)) << 16 >> 16;
  return out;
}

/* clips are scripts, so the page also works opened from disk */
const CLIPS = new Map();
function clip(id, data) { CLIPS.get(id).ready(data); }                          // each file in data/clips calls this
function fetchClip(id) {
  if (!CLIPS.has(id)) {
    const c = {}; c.data = new Promise((ok, no) => { c.ready = ok; c.fail = no; }); CLIPS.set(id, c);
    const tag = document.createElement("script"); tag.src = `data/clips/${id}.js`; tag.onload = () => tag.remove();
    tag.onerror = () => { CLIPS.delete(id); c.fail(new Error(`No clip for ${id}`)); }; document.head.append(tag);
  }
  return CLIPS.get(id).data;
}
async function openClip(id) {
  const c = await fetchClip(id), F = c.frames, N = c.players.length, K = BODY.joints.length;
  if (!c.path) {
    const [at, joints, ball, measured] = await Promise.all([c.at, c.joints, c.ball, c.measured].map((b) => unpack(b, F)));
    c.path = new Float32Array(F * N * K * 3);
    for (let i = 0; i < F * N; i++) for (let k = 0; k < K; k++) {
      const q = (i * K + k) * 3;
      c.path[q] = joints[q] * c.unit + at[i * 2] / 100; c.path[q + 1] = joints[q + 1] * c.unit + at[i * 2 + 1] / 100;
      c.path[q + 2] = joints[q + 2] * c.unit + BODY.floor;                      // a boot has a sole under its joints
    }
    c.flight = Float32Array.from(ball, (v) => v / 100); c.seen = measured;
  }
  return c;
}

/* ── a body from its joints: segments() and place() of rig.py ── */
const SEGMENTS = ["pelvis", "chest", "head", ...["l", "r"].flatMap((s) => ["Collar", "Upper", "Fore", "Wrist", "Thigh", "Shin", "Foot", "Sole"].map((n) => s + n))];
function makeRig() {
  const V = THREE.Vector3, J = Object.fromEntries(BODY.joints.map((n) => [n, new V()])), order = BODY.joints.map((n) => J[n]);
  const seg = Object.fromEntries(SEGMENTS.map((n) => [n, { o: new V(), q: new THREE.Quaternion() }]));
  const x = new V(), y = new V(), z = new V(), m = new THREE.Matrix4(), t1 = new V(), t2 = new V(), t3 = new V(), t4 = new V(), ahead = new V(), across = new V(), up = new V(), ears = new V(), toes = new V(), foot = new V(), shin = new V(), upper = new V(), fore = new V(), bend = new V();
  const axes = (name, o, along, side) => { y.copy(along).normalize(); z.crossVectors(side, y).normalize(); x.crossVectors(y, z); seg[name].o.copy(o); seg[name].q.setFromRotationMatrix(m.makeBasis(x, y, z)); };
  const bones = BODY.rig.map((b, k) => ({ a: seg[b.a], b: seg[b.b], u: b.u, turn: new THREE.Quaternion(...b.turn), on: seg[b.on], off: new V(...b.off), bind: new V(...BODY.bind[k]) }));
  const q = new THREE.Quaternion(), at = new V(), one = new V(1, 1, 1), bone = new THREE.Matrix4();
  return { joints: order, J, bones, write(matrices, each) {
    up.subVectors(J.neck, J.midHip); across.subVectors(J.lHip, J.rHip); ears.addVectors(J.lEar, J.rEar).multiplyScalar(0.5);
    axes("pelvis", J.midHip, up, across); axes("chest", J.neck, up, t1.subVectors(J.lShoulder, J.rShoulder)); ahead.copy(z);
    axes("head", ears, t1.subVectors(J.nose, ears), t2.subVectors(J.lEar, J.rEar));
    for (const s of ["l", "r"]) {
      const j = (n) => J[s + n];
      upper.subVectors(j("Elbow"), j("Shoulder")); fore.subVectors(j("Wrist"), j("Elbow")); shin.subVectors(j("Ankle"), j("Knee"));
      toes.addVectors(j("BigToe"), j("SmallToe")).multiplyScalar(0.5); foot.subVectors(toes, j("Heel"));
      t1.copy(upper).normalize(); t2.copy(fore).normalize(); bend.crossVectors(t1, t2);
      axes(s + "Collar", J.neck, t3.subVectors(j("Shoulder"), J.neck), up);
      axes(s + "Upper", j("Shoulder"), upper, t3.crossVectors(t1, ahead).multiplyScalar(0.15).add(bend));
      axes(s + "Fore", j("Elbow"), fore, t3.crossVectors(t2, ahead).multiplyScalar(0.15).add(bend));
      seg[s + "Wrist"].o.copy(j("Wrist")); seg[s + "Wrist"].q.copy(seg[s + "Fore"].q);
      axes(s + "Thigh", j("Hip"), t3.subVectors(j("Knee"), j("Hip")), across);
      t4.crossVectors(foot, shin); axes(s + "Shin", j("Knee"), shin, t4); axes(s + "Foot", j("Ankle"), foot, t4);
      axes(s + "Sole", toes, foot, t3.subVectors(j("BigToe"), j("SmallToe")).multiplyScalar(s === "l" ? -1 : 1));
    }
    bones.forEach((b, k) => {
      at.copy(b.off).applyQuaternion(b.on.q).add(b.on.o);
      q.copy(b.a.q).slerp(b.b.q, b.u).multiply(b.turn);
      at.sub(t1.copy(b.bind).applyQuaternion(q)); bone.compose(at, q, one).toArray(matrices, k * 16);
      if (each) each(k, bone, q);
    });
  } };
}

/* ── the scene ── */
async function makePitch(changed) {
  const M = BODY.mesh, B = BODY.names.length, K = BODY.joints.length, MOST = 22;
  const [position, normal, uv, index, weight, faces] = await Promise.all([M.position, M.normal, M.uv, M.index, M.weight, M.faces].map(raw));
  const f32 = (a) => new Float32Array(a.buffer), still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const stage = $("stage"), renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 1.05;
  stage.prepend(renderer.domElement);
  const scene = new THREE.Scene(), sky = new THREE.Color("#DDE7E1");
  scene.background = sky; scene.fog = new THREE.Fog(sky, 45, 110);
  const pitch = new THREE.Group(); pitch.rotation.x = -Math.PI / 2; scene.add(pitch);
  const world = (x, y, z = 0) => new THREE.Vector3(x, z, -y);
  scene.add(new THREE.HemisphereLight("#FFFFFF", "#9DB3A5", 1.7));
  const sun = new THREE.DirectionalLight("#FFF3E0", 2.6);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02; sun.shadow.radius = 2.5;
  Object.assign(sun.shadow.camera, { left: -26, right: 26, top: 26, bottom: -26, near: 1, far: 90 });
  scene.add(sun, sun.target);

  const [L, W] = DATA.matches[RECEPTIONS[0].match].pitch;
  {
    const c = document.createElement("canvas"), k = 34, m = 6; c.width = (L + 2 * m) * k; c.height = (W + 2 * m) * k;
    const g = c.getContext("2d"); g.fillStyle = "#A9C1B0"; g.fillRect(0, 0, c.width, c.height);
    g.setTransform(k, 0, 0, -k, c.width / 2, c.height / 2);
    for (let i = 0; i < 20; i++) { g.fillStyle = i % 2 ? "#A3BCAA" : "#AEC5B4"; g.fillRect(-L / 2 + i * L / 20, -W / 2, L / 20, W); }
    g.strokeStyle = "#F7FAF8"; g.lineWidth = 0.12; const box = (x, y, w, h) => g.strokeRect(x, y, w, h), arc = (...a) => { g.beginPath(); g.arc(...a); g.stroke(); };
    box(-L / 2, -W / 2, L, W); g.beginPath(); g.moveTo(0, -W / 2); g.lineTo(0, W / 2); g.stroke(); arc(0, 0, 9.15, 0, 7);
    const cut = Math.acos(5.5 / 9.15);
    for (const s of [-1, 1]) {
      box(s * L / 2, -20.16, -s * 16.5, 40.32); box(s * L / 2, -9.16, -s * 5.5, 18.32);
      arc(s * (L / 2 - 11), 0, 9.15, s > 0 ? Math.PI - cut : -cut, s > 0 ? Math.PI + cut : cut);
      g.fillStyle = "#F7FAF8"; g.beginPath(); g.arc(s * (L / 2 - 11), 0, 0.15, 0, 7); g.fill();
      const goal = new THREE.Group(), white = new THREE.MeshStandardMaterial({ color: "#FFFFFF", roughness: 0.5 });
      for (const [x, y, z, h, turn] of [[0, -3.66, 1.22, 2.44, 1], [0, 3.66, 1.22, 2.44, 1], [0, 0, 2.44, 7.32, 0]]) {
        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, h, 12), white);
        post.position.set(x, y, z); if (turn) post.rotation.x = Math.PI / 2; post.castShadow = true; goal.add(post);
      }
      goal.position.x = s * L / 2; pitch.add(goal);
    }
    const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
    const turf = new THREE.Mesh(new THREE.PlaneGeometry(L + 2 * m, W + 2 * m), new THREE.MeshStandardMaterial({ map, roughness: 1 }));
    const t = document.createElement("canvas"); t.width = t.height = 256; const h = t.getContext("2d"); h.fillStyle = "#808080"; h.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 9000; i++) { const v = 90 + Math.random() * 120 | 0; h.strokeStyle = `rgba(${v},${v},${v},.5)`; const x = Math.random() * 256, y = Math.random() * 256; h.beginPath(); h.moveTo(x, y); h.lineTo(x + Math.random() * 4 - 2, y - 3 - Math.random() * 5); h.stroke(); }
    const blades = new THREE.CanvasTexture(t); blades.wrapS = blades.wrapT = THREE.RepeatWrapping; blades.repeat.set((L + 2 * m) / 1.6, (W + 2 * m) / 1.6); blades.anisotropy = 8;
    turf.material.bumpMap = blades; turf.material.bumpScale = 2.2; turf.receiveShadow = true; pitch.add(turf);
    const out = new THREE.Mesh(new THREE.PlaneGeometry(600, 600), new THREE.MeshStandardMaterial({ color: "#A9C1B0", roughness: 1 }));
    out.position.z = -0.02; pitch.add(out);
  }

  /* ── the bodies: one mesh, dressed once per player and handed round ── */
  const body = new THREE.BufferGeometry();
  body.setAttribute("position", new THREE.BufferAttribute(f32(position), 3));
  body.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(normal.buffer), 3, true));
  body.setAttribute("uv", new THREE.BufferAttribute(new Uint16Array(uv.buffer), 2, true));
  body.setAttribute("skinIndex", new THREE.BufferAttribute(index, 4));
  body.setAttribute("skinWeight", new THREE.BufferAttribute(weight, 4, true));
  body.setIndex(new THREE.BufferAttribute(new Uint32Array(faces.buffer), 1));
  const regions = await createImageBitmap(await (await fetch("data:image/png;base64," + BODY.regions)).blob(), { colorSpaceConversion: "none" });
  const kits = new Map(), outfits = new Map();
  function kit(match, p) {
    const keeper = p.role === "GK", key = match + p.side + keeper;
    if (kits.has(key)) return kits.get(key);
    const c = document.createElement("canvas"), g = c.getContext("2d", { willReadFrequently: true }), t = DATA.matches[match][p.side];
    c.width = regions.width; c.height = regions.height; g.drawImage(regions, 0, 0);
    const px = g.getImageData(0, 0, c.width, c.height), shirt = keeper ? "#6B7A73" : t.shirt, skin = "#C9B7A4";
    const paint = { skin, shirt, shorts: shirt, socks: shirt, boots: "#2A2F2D", trim: keeper ? "#3E4A45" : t.number, gloves: keeper ? "#E9EDEB" : skin, palm: keeper ? "#E9EDEB" : skin, strap: keeper ? "#E9EDEB" : skin };
    const rgb = BODY.region_names.map((r) => new THREE.Color(paint[r]).getHex(THREE.SRGBColorSpace));
    for (let i = 0; i < px.data.length; i += 4) { const v = rgb[px.data[i]] ?? 0; px.data[i] = v >> 16; px.data[i + 1] = v >> 8 & 255; px.data[i + 2] = v & 255; px.data[i + 3] = 255; }
    g.putImageData(px, 0, 0);
    const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 4; kits.set(key, map);
    return map;
  }
  /* the shirt number and the hair, painted on the body at rest: it stands facing -y, z up */
  function dress(match, p) {
    const material = new THREE.MeshStandardMaterial({ map: kit(match, p), roughness: 0.72 });
    const c = document.createElement("canvas"); c.width = c.height = 256; const g = c.getContext("2d");
    g.font = "800 230px Anybody, sans-serif"; g.textAlign = "center"; g.textBaseline = "alphabetic"; g.fillStyle = "#fff"; g.fillText(p.number, 128, 210, 250);
    const digits = new THREE.CanvasTexture(c), box = (b) => ({ value: new THREE.Vector3(...b) }), E = BODY.eyes; digits.anisotropy = 8;
    material.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, { uDigits: { value: digits }, uBack: box(BODY.numbers.back), uChest: box(BODY.numbers.chest), uEyes: box(E),
        uNumber: { value: new THREE.Color(p.role === "GK" ? "#FFFFFF" : DATA.matches[match][p.side].number) }, uHair: { value: new THREE.Color("#3A2E27") } });
      sh.vertexShader = "varying vec3 vRest; varying vec3 vRestN;\n" + sh.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvRest = position; vRestN = normal;");
      sh.fragmentShader = `varying vec3 vRest; varying vec3 vRestN; uniform sampler2D uDigits; uniform vec3 uBack, uChest, uEyes, uNumber, uHair;
        float digit(vec3 b, float s) { vec2 q = vec2(0.5 + s * (vRest.x - b.x) / b.z, 0.5 + (vRest.z - b.y) / b.z); return q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0 ? 0.0 : texture2D(uDigits, q).a; }
        ` + sh.fragmentShader.replace("#include <map_fragment>", `#include <map_fragment>
        diffuseColor.rgb = mix(diffuseColor.rgb, uNumber, vRestN.y > 0.1 ? digit(uBack, -1.0) : vRestN.y < -0.1 ? digit(uChest, 1.0) : 0.0);
        float line = uEyes.z + 0.062 - 0.95 * clamp(vRest.y - uEyes.y - 0.075, 0.0, 0.16);
        diffuseColor.rgb = mix(diffuseColor.rgb, uHair, smoothstep(line - 0.003, line + 0.004, vRest.z));`);
    };
    return material;
  }
  const outfit = (match, id) => { const key = match + "-" + id; if (!outfits.has(key)) outfits.set(key, dress(match, DATA.matches[match].players[id])); return outfits.get(key); };
  /* a soft dark patch where each boot meets the turf */
  const SOLES = ["lBigToe", "lHeel", "rBigToe", "rHeel"].map((n) => BODY.joints.indexOf(n));
  const patch = (() => { const c = document.createElement("canvas"); c.width = c.height = 64; const g = c.getContext("2d"), f = g.createRadialGradient(32, 32, 2, 32, 32, 31); f.addColorStop(0, "rgba(15,30,22,.55)"); f.addColorStop(1, "rgba(15,30,22,0)"); g.fillStyle = f; g.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c); })();
  const soles = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.42, 0.42), new THREE.MeshBasicMaterial({ map: patch, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1 }), MOST * SOLES.length);
  soles.frustumCulled = false; pitch.add(soles);
  const men = Array.from({ length: MOST }, () => {
    const skeleton = new THREE.Skeleton(Array.from({ length: B }, () => new THREE.Bone()));
    skeleton.computeBoneTexture(); skeleton.update = () => {};                  // its matrices are written in posed()
    const mesh = new THREE.SkinnedMesh(body, new THREE.MeshStandardMaterial());
    mesh.bindMode = THREE.DetachedBindMode; mesh.bind(skeleton, new THREE.Matrix4());
    mesh.frustumCulled = false; mesh.visible = false; mesh.castShadow = mesh.receiveShadow = true; pitch.add(mesh);
    return { mesh, skeleton };
  });
  const rig = makeRig(), mat = new THREE.Matrix4(), HEAD = { at: new THREE.Vector3(), to: new THREE.Vector3() };
  /* ── what is loaded ── */
  let r = null, C = null, N = 0, focus = [0, 0], TOUCH = 0, LOST = 0, END = 0, ME = 0, HIM = 0, order = [];
  const state = { t: 0, yaw: 0, playing: false, cam: "play", pov: 0, dirty: false, held: false };
  /* a value of the clip at time t: a smooth curve through the stored frames */
  function along(data, stride, offset, t) {
    const f = clamp(t * C.fps, 0, C.frames - 1), i = Math.min(Math.floor(f), C.frames - 2), u = f - i, g = (k) => data[clamp(k, 0, C.frames - 1) * stride + offset];
    const a = g(i - 1), b = g(i), c = g(i + 1), d = g(i + 2);
    return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)));
  }
  const HIP = BODY.joints.indexOf("midHip"), placeAt = (n, t) => [0, 1].map((k) => along(C.path, N * K * 3, (n * K + HIP) * 3 + k, t));
  const seenAt = (n, t) => { const f = clamp(t * C.fps, 0, C.frames - 1), i = Math.floor(f); return lerp(C.seen[i * N + n], C.seen[Math.min(i + 1, C.frames - 1) * N + n], f - i); };
  function posed(t, yaw) {
    const cos = Math.cos(yaw * RAD), sin = Math.sin(yaw * RAD), hip = placeAt(ME, t);
    for (let n = 0; n < N; n++) {
      rig.joints.forEach((v, k) => {
        const q = (n * K + k) * 3; v.set(along(C.path, N * K * 3, q, t), along(C.path, N * K * 3, q + 1, t), along(C.path, N * K * 3, q + 2, t));
        if (n === ME && yaw) { const [x, y] = [v.x - hip[0], v.y - hip[1]]; v.x = hip[0] + cos * x - sin * y; v.y = hip[1] + sin * x + cos * y; }
        const sole = SOLES.indexOf(k);
        if (sole >= 0) { const s = clamp(1.25 - (v.z - BODY.floor) * 3.2, 0, 1); soles.setMatrixAt(n * SOLES.length + sole, mat.makeScale(s, s, 1).setPosition(v.x, v.y, 0.008)); }
      });
      rig.write(men[n].skeleton.boneMatrices, n === state.pov && ((k, m, q) => { if (k === BODY.head) { HEAD.at.set(...BODY.eyes).applyMatrix4(m); HEAD.to.set(0, -1, 0).applyQuaternion(q); } }));
      men[n].skeleton.boneTexture.needsUpdate = true;
      const seen = seenAt(n, t), { material } = men[n].mesh;                    // a borrowed movement is a paler body
      material.transparent = seen < 0.99; material.opacity = 0.42 + 0.58 * seen;
    }
    for (let i = N * SOLES.length; i < MOST * SOLES.length; i++) soles.setMatrixAt(i, mat.makeScale(0, 0, 0));
    soles.instanceMatrix.needsUpdate = true;
  }
  const football = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 16), new THREE.MeshStandardMaterial({ color: "#FFFFFF", roughness: 0.4 }));
  football.material.onBeforeCompile = (sh) => {                                  // twelve dark patches, where an icosahedron has its corners
    sh.vertexShader = "varying vec3 vBall;\n" + sh.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvBall = normalize(position);");
    sh.fragmentShader = "varying vec3 vBall;\n" + sh.fragmentShader.replace("#include <map_fragment>", `vec3 b = abs(vBall); const vec2 g = vec2(0.5257, 0.8507);
      float d = max(max(dot(b, vec3(0.0, g)), dot(b, vec3(g, 0.0))), dot(b, vec3(g.y, 0.0, g.x))); diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.03), smoothstep(0.925, 0.935, d));`);
  };
  football.castShadow = true; pitch.add(football);

  /* ── what is drawn on the grass at the first touch ── */
  const ON = new THREE.Color(css("--on")), SHUT = new THREE.Color(css("--shut")), INK = new THREE.Color(css("--ink")), WHITE = new THREE.Color("#FFFFFF");
  const marks = new THREE.Group(); pitch.add(marks);
  const flat = (color, opacity, z) => new THREE.MeshBasicMaterial({ color, opacity, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false, fog: false, polygonOffset: true, polygonOffsetFactor: -z });
  const sector = (r0, r1, a0, a1) => new THREE.RingGeometry(r0, r1, Math.max(8, Math.ceil((a1 - a0) / 3)), 1, a0 * RAD, (a1 - a0) * RAD);
  let cone, chest, dial = [], lanes = [], tags = [];
  const lane = (from, to, w0, w1) => {
    const [dx, dy] = [to[0] - from[0], to[1] - from[1]], d = Math.hypot(dx, dy), g = new THREE.BufferGeometry(), pos = [], a0 = 1.3, a1 = d - 0.75, head = 1.1;
    const p = (s, w) => [from[0] + dx / d * s - dy / d * w, from[1] + dy / d * s + dx / d * w, 0], quad = (s0, s1, wa, wb) => pos.push(...p(s0, -wa), ...p(s1, -wb), ...p(s1, wb), ...p(s0, -wa), ...p(s1, wb), ...p(s0, wa));
    const bars = Math.round((a1 - head - a0) / 0.55), solid = [], broken = [];
    for (let i = 0; i < bars; i++) { const s0 = lerp(a0, a1 - head, i / bars), s1 = lerp(a0, a1 - head, (i + 1) / bars), wa = lerp(w0, w1, i / bars), wb = lerp(w0, w1, (i + 1) / bars); quad(s0, s1, wa, wb); solid.push(i * 6); if (i % 2) broken.push(i * 6); }
    const tip = pos.length / 3; pos.push(...p(a1 - head, -w1 * 2.4), ...p(a1, 0), ...p(a1 - head, w1 * 2.4));
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    const list = (set) => [...set.flatMap((k) => [0, 1, 2, 3, 4, 5].map((q) => k + q)), tip, tip + 1, tip + 2];
    return { g, solid: list(solid), broken: list(broken) };
  };
  const tag = (kind) => { const d = document.createElement("div"); d.className = "tag " + kind; $("tags").append(d); return d; };
  function mark() {
    for (const m of [...marks.children]) { marks.remove(m); m.geometry.dispose(); m.material.dispose(); }
    $("tags").replaceChildren();
    const put = (geometry, material, z, first) => { const m = new THREE.Mesh(geometry, material); m.position.set(focus[0], focus[1], z); m.renderOrder = first; marks.add(m); return m; };
    cone = put(sector(0.9, 4.6, -CURVE.cone, CURVE.cone), flat(ON, 0.16, 1), 0.012, 1);
    chest = put(sector(1.25, 2.4, -3, 3), flat(INK, 0.9, 3), 0.02, 3);
    dial = [cone, chest];                                                       // the ring: how many passes each way of standing leaves on
    for (let a = -180, from = -180, n = null; a <= 180; a++) {
      const now = a === 180 ? -1 : r.passes.length - tooLate(r, wrap(a - r.chest)).length;
      if (n !== null && now !== n) { dial.push(put(sector(0.98, 1.2, from, a), flat(n ? ON : WHITE, n ? 0.25 + 0.75 * (n / r.passes.length) ** 2 : 0.75, 2), 0.016, 2)); from = a; }
      n = now;
    }
    const slot = (id) => C.players.indexOf(id);
    lanes = r.passes.filter((o) => slot(o.id) >= 0).map((o) => {
      const to = placeAt(slot(o.id), TOUCH), l = lane(focus, to, 0.1, 0.24), m = new THREE.Mesh(l.g, flat(ON, 0.92, 4)); m.position.z = 0.024; m.renderOrder = 4; marks.add(m);
      return { ...l, m, o, to, n: slot(o.id) };
    });
    const l = lane(placeAt(HIM, TOUCH), focus, 0.05, 0.09), m = new THREE.Mesh(l.g, flat(INK, 0.85, 4)); l.g.setIndex(l.broken); m.position.z = 0.022; m.renderOrder = 4; marks.add(m);
    tags = [...lanes.map((l) => ({ el: tag(""), n: l.n, at: () => [...l.to, 2.25], lane: l })), { el: tag("self"), n: ME, at: () => [...placeAt(ME, state.t), 2.2] }, { el: tag(""), n: HIM, at: () => [...placeAt(HIM, state.t), 2.2] }];
  }
  const eye = new THREE.Vector3();
  function project(x, y, z) { eye.copy(world(x, y, z)).project(camera); return eye.z > 1 ? null : [(eye.x + 1) / 2 * stage.clientWidth, (1 - eye.y) / 2 * stage.clientHeight]; }

  /* ── cameras ── */
  const camera = new THREE.PerspectiveCamera(40, 1, 0.08, 400), controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.maxPolarAngle = 1.5; controls.minDistance = 3; controls.maxDistance = 90;
  renderer.domElement.style.touchAction = "pan-y";                              // a finger still scrolls the page
  /* framed on the receiver, his passes and the opponent, looking the way his team attacks */
  function frame(name) {
    const p = [focus, placeAt(HIM, TOUCH), ...lanes.map((l) => l.to)], box = [0, 1].map((k) => [Math.min(...p.map((q) => q[k])), Math.max(...p.map((q) => q[k]))]);
    const mid = box.map(([a, b]) => (a + b) / 2), way = name === "above" ? [0, 0, 1] : [-0.72 * r.attack, -0.42 * r.attack, 0.62], fov = 38, up = name === "above" ? [r.attack, 0, 0] : [0, 0, 1];
    const f = new THREE.Vector3(...way).normalize().negate(), side = new THREE.Vector3().crossVectors(f, new THREE.Vector3(...up)).normalize(), high = new THREE.Vector3().crossVectors(side, f), tan = Math.tan(fov / 2 * RAD), wide = tan * camera.aspect;
    let far = 13;                                                               // far enough for everyone, with room for the names
    for (const q of p) for (const z of [0, 2.4]) { const v = new THREE.Vector3(q[0] - mid[0], q[1] - mid[1], z - 0.6), d = -v.dot(f); far = Math.max(far, d + (Math.abs(v.dot(side)) + 1.8) / (wide * 0.94), d + (Math.abs(v.dot(high)) + 0.7) / (tan * 0.88)); }
    return [world(mid[0] - f.x * far, mid[1] - f.y * far, 0.6 - f.z * far), world(mid[0], mid[1], 0.6), fov, name === "above" ? world(r.attack, 0) : world(0, 0, 1)];
  }
  function look(name) {
    state.cam = name; controls.enabled = name !== "eyes"; state.dirty = true;
    men.forEach(({ mesh }, n) => { mesh.visible = n < N && (name !== "eyes" || n !== state.pov); }); $("pov").hidden = name !== "eyes";
    document.querySelectorAll("[data-cam]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.cam === name));
    if (name === "eyes") return;
    const [from, to, fov, up] = frame(name); camera.up.set(0, 1, 0); if (name === "above") from.addScaledVector(up, -0.01 * from.y);
    camera.position.copy(from); controls.target.copy(to); camera.fov = fov; camera.updateProjectionMatrix(); controls.update();
  }
  /* through a player's eyes: the receiver first, then the opponent, the options and the rest by distance */
  function through(n) { state.pov = n; look("eyes"); }
  const other = (step) => through(order[(order.indexOf(state.pov) + step + order.length) % order.length]);
  $("prev").onclick = () => other(-1); $("next").onclick = () => other(1);
  let press = null;
  renderer.domElement.addEventListener("pointerdown", (e) => { press = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", (e) => {                    // a tap on a player, not a drag
    if (!r || !press || Math.hypot(e.clientX - press[0], e.clientY - press[1]) > 6) return;
    const b = stage.getBoundingClientRect(), hits = order.map((n) => { const q = placeAt(n, state.t), s = n === state.pov && state.cam === "eyes" ? null : project(q[0], q[1], 1.1); return [n, s ? Math.hypot(s[0] - e.clientX + b.left, s[1] - e.clientY + b.top) : 1e9]; }).sort((a, c) => a[1] - c[1]);
    if (hits[0][1] < 34) through(hits[0][0]);
  });
  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight; renderer.setPixelRatio(Math.min(devicePixelRatio, w < 700 ? 1.75 : 2)); renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix(); if (r && state.cam !== "eyes") look(state.cam); state.dirty = !!r;
  }

  /* ── drawing ── */
  const atTouch = () => Math.abs(state.t - TOUCH) < 0.021;
  function draw() {
    const shown = atTouch(), yaw = shown ? state.yaw : 0;
    posed(state.t, yaw);
    football.rotation.set(state.t * 5, state.t * 3, 0); football.position.set(...[0, 1, 2].map((k) => along(C.flight, 3, k, state.t)));
    marks.visible = shown; for (const m of dial) m.visible = state.cam !== "eyes";
    cone.rotation.z = chest.rotation.z = (r.chest + yaw) * RAD;
    for (const l of lanes) { const on = isOn(r, l.o, yaw); l.g.setIndex(on ? l.solid : l.broken); l.m.material.color.copy(on ? ON : SHUT); }
    if (state.cam === "eyes") {
      const p = player(r, C.players[state.pov]);
      $("who").textContent = `${p.name}, ${DATA.matches[r.match][p.side].name}${seenAt(state.pov, state.t) > 0.5 ? "" : " (head estimated)"}`;
      camera.fov = clamp(2 * Math.atan(Math.tan(44 * RAD) / camera.aspect) / RAD, 52, 90); camera.updateProjectionMatrix(); camera.up.set(0, 1, 0); camera.position.copy(world(...HEAD.at.toArray()));
      camera.lookAt(world(HEAD.at.x + HEAD.to.x, HEAD.at.y + HEAD.to.y, HEAD.at.z + clamp(HEAD.to.z, -0.2, 0.2)));
    }
    camera.updateMatrixWorld();
    const placed = [], cams = $("cams"), corner = { x: cams.offsetLeft, y: cams.offsetTop, h: cams.offsetHeight }, lift = state.cam === "above" ? 20 : 0;
    for (const g of tags) {
      const s = project(...g.at()), hide = !s || (g.lane && !shown) || (state.cam === "eyes" && g.n === state.pov);
      g.el.hidden = hide; if (hide) continue;
      const name = surname(r, C.players[g.n]);
      if (g.lane) { const on = isOn(r, g.lane.o, yaw), s = secondsTo(r, g.lane.o, yaw); g.el.className = "tag " + (on ? "on" : "shut"); g.el.textContent = name + (s ? ` ${sec(s)}` : ""); }
      else g.el.textContent = name + (g.n === HIM && shown ? ` ${sec(r.arrival)}` : "");
      const w = g.el.offsetWidth, h = g.el.offsetHeight; let x = s[0] - w / 2, y = s[1] - h - lift;
      if (x + w < 0 || x > stage.clientWidth || y < -h || y > stage.clientHeight) { g.el.hidden = true; continue; }
      x = clamp(x, 4, stage.clientWidth - w - 4);
      for (const q of placed) if (x < q.x + q.w + 3 && q.x < x + w + 3 && y < q.y + q.h + 3 && q.y < y + h + 3) y = q.y - h - 4;
      if (y < corner.y + corner.h + 4 && x + w > corner.x - 4) y = corner.y + corner.h + 4;
      placed.push({ x, y, w, h }); g.el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`;
    }
    const a = (r.chest + yaw) * RAD, g = shown && state.cam !== "eyes" && project(focus[0] + 2.75 * Math.cos(a), focus[1] + 2.75 * Math.sin(a), 0);
    $("grip").hidden = !g; if (g) $("grip").style.transform = `translate(${g[0].toFixed(1)}px,${g[1].toFixed(1)}px)`;
    renderer.render(scene, camera);
  }

  /* ── turning him, and time ── */
  let ease = 0;
  function turn(yaw, slow) {
    cancelAnimationFrame(ease); state.playing = false; state.t = TOUCH; const from = state.yaw, by = wrap(yaw - from); let t0 = null;
    const step = (now) => { t0 ??= now; const u = slow && !still ? clamp((now - t0) / 450, 0, 1) : 1; state.yaw = Math.round(wrap(from + by * (1 - (1 - u) ** 3))); state.dirty = true; changed(); if (u < 1) ease = requestAnimationFrame(step); };
    slow ? ease = requestAnimationFrame(step) : step(0);
  }
  function pause() { state.playing = false; changed(); }
  function play() { cancelAnimationFrame(ease); if (state.t >= END) state.t = 0; if (atTouch()) state.t = TOUCH + 0.03; state.yaw = 0; state.playing = true; changed(); }
  function seek(t) { cancelAnimationFrame(ease); state.playing = false; state.t = Math.abs(t - TOUCH) < 0.08 ? TOUCH : t; if (!atTouch()) state.yaw = 0; state.dirty = true; changed(); }
  const ray = new THREE.Raycaster(), ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), hit = new THREE.Vector3(), grip = $("grip");
  grip.onpointerdown = (e) => { grip.setPointerCapture(e.pointerId); state.held = true; e.preventDefault(); grip.focus({ preventScroll: true }); };
  grip.onpointerup = grip.onpointercancel = () => { state.held = false; };
  grip.onpointermove = (e) => {
    if (!state.held) return;
    const b = stage.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2), camera);
    if (ray.ray.intersectPlane(ground, hit)) turn(Math.round(wrap(Math.atan2(-hit.z - focus[1], hit.x - focus[0]) / RAD - r.chest)));
  };
  grip.onkeydown = (e) => { const d = { ArrowLeft: 5, ArrowUp: 5, ArrowRight: -5, ArrowDown: -5 }[e.key]; if (d) { e.preventDefault(); turn(wrap(state.yaw + d)); } };
  controls.addEventListener("change", () => { state.dirty = !!r; });
  let last = null;
  renderer.setAnimationLoop((now) => {
    const dt = last === null ? 0 : Math.min((now - last) / 1000, 0.1); last = now;
    if (!r) return;
    if (state.playing) {
      const next = state.t + dt; if (state.t < TOUCH && next >= TOUCH) { state.t = TOUCH; pause(); } else { state.t = Math.min(next, END); if (state.t >= END) pause(); }
      state.dirty = true; changed();
    }
    if (state.cam !== "eyes") controls.update();
    if (state.dirty) { state.dirty = false; draw(); }
  });

  /* ── a reception comes in ── */
  let asked = null;
  async function load(next, run = true) {
    asked = next.id; const c = await openClip(next.id); if (asked !== next.id) return;
    cancelAnimationFrame(ease); r = next; C = c; N = c.players.length;
    const slot = (id) => c.players.indexOf(id); ME = slot(r.player); HIM = slot(r.rival); state.pov = ME;
    TOUCH = c.touch / c.fps; END = (c.frames - 1) / c.fps; LOST = TOUCH + (r.end - r.touch) / 10; focus = placeAt(ME, TOUCH);
    men.forEach(({ mesh }, n) => { mesh.visible = n < N; if (n < N) mesh.material = outfit(r.match, c.players[n]); });
    sun.position.copy(world(focus[0] - 14, focus[1] + 20, 30)); sun.target.position.copy(world(focus[0] + 4 * r.attack, focus[1]));
    const near = (n) => { const q = placeAt(n, TOUCH); return Math.hypot(q[0] - focus[0], q[1] - focus[1]); }, first = [...new Set([ME, HIM, ...r.passes.map((o) => slot(o.id)).filter((n) => n >= 0)])];
    order = [...first, ...c.players.map((_, n) => n).filter((n) => !first.includes(n)).sort((a, b) => near(a) - near(b))];
    mark(); Object.assign(state, { yaw: 0, t: TOUCH, playing: false }); look(state.cam === "eyes" ? "play" : state.cam);
    if (run && !still) { state.t = 0; play(); } else changed();
  }
  new ResizeObserver(resize).observe(stage); resize();
  document.fonts.ready.then(() => { state.dirty = !!r; });
  document.querySelectorAll("[data-cam]").forEach((b) => b.onclick = () => b.dataset.cam === "eyes" ? through(ME) : look(b.dataset.cam));
  return { state, load, look, through, turn, play, pause, seek, atTouch, get touch() { return TOUCH; }, get lost() { return LOST; }, get end() { return END; }, get me() { return ME; }, get now() { return r; }, stage, camera, controls, world, placeAt };
}
