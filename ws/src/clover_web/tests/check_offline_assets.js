const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.join(__dirname, "../www");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
const urls = [...html.matchAll(/<script[^>]+src="([^"]+)"/g)].map((match) => match[1]);
assert.equal(urls.length, 5);
assert.equal(urls[2], "/vendor/GLTFLoader.js");
assert.match(html, /<a class="nav-item" data-page="terminal" href="#terminal">/);
const glb = fs.readFileSync(path.join(root, "assets/clover4.glb"));
assert.equal(glb.toString("ascii", 0, 4), "glTF");
assert.equal(glb.readUInt32LE(4), 2);
assert.equal(glb.readUInt32LE(8), glb.length);
assert(glb.length <= 1024 * 1024, "Clover 4 must fit within 1 MiB");
const browser = vm.createContext({ console, self: { URL }, Blob, TextDecoder });
for (const url of urls) {
  assert.match(url, /^\/(vendor|assets)\//);
  const source = fs.readFileSync(path.join(root, url.split("?")[0]), "utf8");
  if (url.startsWith("/vendor/") || url.includes("scene-telemetry.js")) {
    vm.runInContext(source, browser, { filename: url });
  }
}
assert.equal(typeof browser.THREE.WebGLRenderer, "function");
assert.equal(browser.THREE.REVISION, "128", "Keep both classic loaders aligned with Three.js");
assert.equal(typeof browser.THREE.OrbitControls, "function");
assert.equal(typeof browser.THREE.GLTFLoader, "function");

// Run the pose handlers and the actual scene geometry with bundled Three.js.
let activePage = "page-visualization";
const elements = new Map();
let poseSocket;
const noop = () => {};
class TestWebSocket {
  static OPEN = 1;
  readyState = TestWebSocket.OPEN;
  listeners = new Map();
  sent = [];

  constructor() { poseSocket = this; }
  addEventListener(name, callback) { this.listeners.set(name, callback); }
  emit(name, event) { this.listeners.get(name)?.(event); }
  send(ack) { this.sent.push(ack); }
  close() { this.readyState = 3; this.emit("close"); }
}
Object.assign(browser, {
  window: { THREE: browser.THREE, addEventListener: noop },
  document: {
    hidden: false,
    documentElement: { dataset: {} },
    querySelector: () => ({}),
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, {
        classList: { contains: () => id === activePage, add: noop, remove: noop, toggle: noop },
        append: noop, setAttribute: noop,
        getBoundingClientRect: () => ({ width: 800, height: 600 }),
      });
      return elements.get(id);
    },
    createElement: () => ({ getContext: () => ({
      clearRect: noop, strokeText: noop, fillText: noop, fillRect: noop,
      createRadialGradient: () => ({ addColorStop: noop }),
    }) }),
  },
  getComputedStyle: () => ({ getPropertyValue: () => "#333333" }),
  location: { protocol: "http:", host: "clover" },
  WebSocket: TestWebSocket,
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: noop,
  clearTimeout: noop,
  setTimeout: () => 1,
});
const { THREE } = browser;
THREE.WebGLRenderer = class {
  domElement = { addEventListener: noop };
  setPixelRatio = noop;
  setSize = noop;
  render(scene) { scene.updateMatrixWorld(true); }
};
const app = fs.readFileSync(path.join(root, "assets/app.js"), "utf8");
assert.doesNotMatch(app, /terminal\.removeAttribute\("src"\)/);
// Expose the private handlers before unrelated page initialization.
const poseTestApp = app.replace("  themeToggle.addEventListener", `
  globalThis.poseTest = { state, rosSceneRoot, initScene, initCalibrationScene,
    renderMap3d, connectPoseSocket, drawPoseView, syncPoseView, applyTheme,
    get ready() { return droneLoad; } };
  return;
  themeToggle.addEventListener`);
vm.runInContext(poseTestApp, browser, { filename: "assets/app.js" });
const { state, rosSceneRoot, initScene, initCalibrationScene,
  renderMap3d, connectPoseSocket, drawPoseView, syncPoseView } = browser.poseTest;
initScene();
initCalibrationScene();
const { drone, velocityArrow, rangeRay, markerGroup } = state.three;
const vector = (value) => new THREE.Vector3(...value);
function assertVector(actual, expected, message) {
  assert(actual.distanceTo(vector(expected)) < 1e-6, `${message}: got ${actual.toArray()}, expected ${expected}`);
}

const rootTransform = rosSceneRoot(new THREE.Scene());
rootTransform.updateMatrixWorld(true);
const [xAxis, yAxis, zAxis] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((axis) => rootTransform.localToWorld(vector(axis)));
assertVector(xAxis, [1, 0, 0], "ROS +X maps to Three.js +X");
assertVector(yAxis, [0, 0, -1], "ROS +Y maps to Three.js -Z");
assertVector(zAxis, [0, 1, 0], "ROS +Z maps to Three.js +Y");
assertVector(xAxis.clone().cross(yAxis), [0, 1, 0], "The conversion preserves handedness");

connectPoseSocket();
const identity = [0, 0, 0, 1];
const half = Math.SQRT1_2;

function receivePose(sequence, extra = {}) {
  poseSocket.emit("message", { data: JSON.stringify({
    sequence, interval_ms: 80, sample_time: 100, aruco_enabled: false, tf: [],
    pose: { position: [0, 0, 1], frame_id: "map", quaternion: identity, received_at: 100 },
    rangefinder: { range_m: 1, valid: true, enabled: true, last_received: 100, frame_id: "rangefinder" },
    range_timeout: 3, velocity: null, target: null, led: { active: false },
    ...extra,
  }) });
}

let time = 1000;
function draw(frames = 1) {
  for (let i = 0; i < frames; i++) drawPoseView(time += 60);
}
const velocity = (x, y, z) => ({ vx: x, vy: y, vz: z, received_at: 100, frame_id: "map" });
receivePose(1, { velocity: velocity(0, 1, 0.5) });
assert.deepEqual(poseSocket.sent, [], "The delayed frame is acknowledged after drawing");
draw();
assert.deepEqual(poseSocket.sent, ["1"]);
assert.equal(elements.get("scene-mode").textContent, "Optical Flow (XY зафиксирован)");
assert.equal(elements.get("scene-position").textContent, "0.00 / 0.00 / 1.00");
assert.equal(elements.get("scene-range").textContent, "1.00 м");
assert.equal(elements.get("scene-velocity").textContent, "0.00 / 1.00");
assert.equal(markerGroup.visible, false);
assert.equal(rangeRay.visible, false);
assertVector(velocityArrow.getWorldPosition(vector([0, 0, 0])), [0, 1, 0], "Velocity arrow starts at the body");
assertVector(vector([0, 1, 0]).applyQuaternion(velocityArrow.getWorldQuaternion(new THREE.Quaternion())),
  [0, 0.5 / Math.hypot(1, 0.5), -1 / Math.hypot(1, 0.5)], "The arrow uses all three velocity components");

const nose = drone.getObjectByName("nose");
function noseDirection() {
  return vector([0, 1, 0]).applyQuaternion(nose.getWorldQuaternion(new THREE.Quaternion()));
}
assertVector(noseDirection(), [1, 0, 0], "The nose points along body X");
for (const [index, rotation, expectedNose, expectedLeft, motion] of [
  [2, [half, 0, 0, half], [1, 0, 0], [0, 1, 0], "+roll"],
  [3, [0, half, 0, half], [0, -1, 0], [0, 0, -1], "+pitch"],
  [4, [0, 0, half, half], [0, 0, -1], [-1, 0, 0], "+yaw"],
]) {
  receivePose(index, { imu: { quaternion: rotation, received_at: 100 }, velocity: velocity(0.01, 0.02, 0) });
  draw(40);
  assertVector(noseDirection(), expectedNose, `${motion}: nose direction`);
  assertVector(vector([0, 1, 0]).applyQuaternion(drone.getWorldQuaternion(new THREE.Quaternion())),
    expectedLeft, `${motion}: body +Y direction`);
  assert.equal(velocityArrow.visible, false, "The velocity arrow has a deadband");
}

const floorMap = { enabled: true, filename: "map.txt", markers: [
  { id: 1, x: 4, y: -5, z: 0, length: 2, roll: 0, pitch: 0, yaw: Math.PI / 4 },
] };
renderMap3d(floorMap);
assert.equal(state.mapBounds.center_x, 4);
assert.equal(state.mapBounds.center_y, -5);
assert(Math.abs(state.mapBounds.world_width - 2 * Math.SQRT2 * 2000 / 1600) < 1e-6);

state.status = { aruco_map: { image_revision: "rectangular" } };
state.three.renderer.capabilities = { getMaxAnisotropy: () => 1 };
THREE.TextureLoader.prototype.load = (_url, ready) => ready(new THREE.Texture());
renderMap3d({
  ...floorMap, parameters: { markers_parent_frame: "floor" },
  image_bounds: { center_x: 4, center_y: -5, world_width: 6, world_height: 4, world_size: 6 },
});
const [plane] = state.three.floorMapGroup.children;
assert.equal(state.markerFrame, "floor");
assertVector(plane.position, [4, -5, -0.004], "Floor texture is centered in marker coordinates");
assert.equal(plane.geometry.parameters.width, 6);
assert.equal(plane.geometry.parameters.height, 4);
state.status = null;

renderMap3d({ enabled: true, filename: "map.txt", markers: [
  { id: 7, x: 1, y: 2, z: 3, length: 0.4, roll: 0, pitch: Math.PI / 2, yaw: 0, quaternion: [0, half, 0, half] },
] });
const mapped = {
  aruco_enabled: true,
  pose: { position: [3, 1, 3], frame_id: "map", quaternion: identity, received_at: 100 },
  tf: [
    ["map", "aruco_map", [2, -1, 0], identity, null],
    ["base_link", "rangefinder", [0, 0, -0.05], [0, half, 0, half], null],
  ],
  rangefinder: { range_m: 0.6, valid: true, enabled: true, last_received: 100, frame_id: "rangefinder" },
  target: { active: true, marker_id: 7, position_in_map: { x: 3, y: 1, z: 3 } },
};
receivePose(5, mapped);
draw();
assert.equal(elements.get("scene-mode").textContent, "ArUco Map");
assert.equal(elements.get("scene-position").textContent, "1.00 / 2.00 / 3.00");
assert.equal(markerGroup.visible, true);
const [marker] = markerGroup.children;
assertVector(marker.getWorldPosition(vector([0, 0, 0])), [1, 3, -2], "Marker center is exact");
assert.equal(marker.children[0].material.color.getHex(), 0xef4444);
assertVector(state.three.targetDot.getWorldPosition(vector([0, 0, 0])), [1, 3, -2], "The target is in marker coordinates");
assertVector(vector([1, 0, 0]).applyQuaternion(marker.getWorldQuaternion(new THREE.Quaternion())),
  [0, -1, 0], "Live marker quaternion uses the same basis as the drone");
assert.equal(rangeRay.visible, true);
const rayEnd = vector([0, 0, 0]).fromBufferAttribute(rangeRay.geometry.getAttribute("position"), 1);
assertVector(rangeRay.localToWorld(rayEnd), [1, 2.35, -2], "Laser ray endpoint uses the ROS-to-scene mapping");

receivePose(6, { ...mapped, rangefinder: null });
draw();
assert.equal(rangeRay.visible, false);
assert.equal(elements.get("scene-position").textContent, "1.00 / 2.00 / 3.00", "Missing range cannot change map Z");

activePage = "page-calibration";
receivePose(7, { imu: { quaternion: [0.5, 0, 0, Math.sqrt(0.75)], received_at: 100 } });
draw();
assert.equal(elements.get("calibration-roll").textContent, "60.0°");
assert.deepEqual(poseSocket.sent, ["1", "2", "3", "4", "5", "6", "7"]);

receivePose(6);
assert.notEqual(poseSocket.readyState, TestWebSocket.OPEN, "Out-of-order frames close the socket");
assert.equal(poseSocket.sent.length, 7);

activePage = "page-visualization";
connectPoseSocket();
receivePose(1);
draw();
assert.deepEqual(poseSocket.sent, ["1"]);
assert.equal(markerGroup.visible, false);
browser.document.hidden = true;
syncPoseView();
assert.notEqual(poseSocket.readyState, TestWebSocket.OPEN, "Hiding the tab stops telemetry and rendering");

function checkDroneGeometry(model, scale) {
  model.scene.updateMatrixWorld(true);
  const { drone } = model;
  const base = drone.getObjectByName("base_link");
  assert(base, "The GLB replaced the placeholder");
  assert.equal(drone.getObjectByName("nose").parent, drone);
  assert(drone.children.some((node) => node instanceof THREE.AxesHelper));
  const bodyPoint = (point) => drone.worldToLocal(base.localToWorld(vector(point)));
  assertVector(bodyPoint([0, 0, 0]), [0, 0, 0], "base_link pivot");
  assertVector(bodyPoint([0, 0, -1]), [scale, 0, 0], "glTF nose maps to ROS forward");
  assertVector(bodyPoint([0, 1, 0]), [0, 0, scale], "glTF up maps to ROS up");
  assertVector(bodyPoint([1, 0, 0]), [0, -scale, 0], "glTF right maps to ROS right");
  const guards = base.getObjectByName("guards").geometry.boundingBox;
  assert(Math.abs(guards.max.x - guards.min.x - 0.355) < 0.001);
}

function checkLed(model, led) {
  const strip = model.drone.getObjectByName("led_strip");
  const { material } = strip;
  const { glow, ledLight } = model;
  assert(material.isMeshStandardMaterial);
  assert(glow.isSprite && glow.parent === strip);
  assert.equal(glow.material.blending, THREE.AdditiveBlending);
  assert.equal(glow.material.depthWrite, false);
  assert.equal(glow.visible, led.active);
  assert(ledLight.isPointLight && ledLight.distance === 0.7 && ledLight.decay === 2);
  assert.equal(material.emissiveIntensity, led.active ? 2.4 : 0);
  if (led.active) {
    const color = new THREE.Color(led.r / 255, led.g / 255, led.b / 255);
    for (const actual of [material.color, material.emissive, glow.material.color, ledLight.color]) {
      assert(actual.equals(color));
    }
    assert(ledLight.intensity > 0);
  } else {
    assert.equal(material.color.getHex(), 0x6b7280);
    assert.equal(material.emissive.getHex(), 0);
    assert.equal(ledLight.intensity, 0);
  }
}

async function checkDroneModels() {
  // Use the real loader and embedded geometry. Only network I/O and JPEG decoding are stubbed.
  const requests = [];
  THREE.FileLoader.prototype.load = (url, ready) => {
    requests.push(url);
    ready(glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.length));
  };
  const { three, calibrationThree } = state;
  const placeholders = [three.placeholder, calibrationThree.placeholder];
  const green = { active: true, r: 0, g: 255, b: 84 };
  const off = { active: false };
  browser.document.hidden = false;
  syncPoseView();
  receivePose(1, { led: green });
  draw();
  assert(placeholders.every((node) => node.parent), "Show the fallback while loading");
  await browser.poseTest.ready;
  assert(placeholders.every((node) => !node.parent));
  checkDroneGeometry(three, 1);
  checkDroneGeometry(calibrationThree, 1.85);
  assert.notEqual(three.ledMaterial, calibrationThree.ledMaterial);
  assert.notEqual(three.blurMaterial, calibrationThree.blurMaterial);
  assert.equal(three.blurMaterial.map, calibrationThree.blurMaterial.map);
  checkLed(three, green);
  assert.equal(three.floorGlow.visible, false, "The light cannot reach the floor at 1 m");
  checkLed(calibrationThree, off);
  browser.poseTest.applyTheme("dark");
  const darkOpacity = three.glow.material.opacity;
  browser.poseTest.applyTheme("light");
  assert(three.glow.material.opacity > 0 && three.glow.material.opacity < darkOpacity);
  assert.equal(calibrationThree.glow.material.opacity, three.glow.material.opacity);

  for (const model of [three, calibrationThree]) {
    const calibration = model === calibrationThree;
    activePage = calibration ? "page-calibration" : "page-visualization";
    syncPoseView();
    const rotors = [0, 1, 2, 3].map((i) => model.drone.getObjectByName(`rotor_${i}`));
    const discs = rotors.map((rotor) => rotor.children.find((child) => child.geometry?.type === "CircleGeometry"));
    for (const disc of discs) {
      assert.equal(disc.material.opacity, 0);
      assert.equal(disc.material.depthWrite, false);
      assert.equal(disc.material.map, discs[0].material.map);
    }
    const sample = calibration ? { tf: undefined, rangefinder: undefined } : {
      rangefinder: { range_m: 0.1, valid: true, enabled: true, last_received: 100 },
    };
    const orange = { active: true, r: 255, g: 100, b: 0 };
    receivePose(2, { ...sample, armed: true, led: orange });
    time += 5000;
    draw();
    assert(model.rotorSpeed > 0 && model.rotorSpeed < 35, "Clamp dt after a long pause");
    assert(discs[0].material.opacity > 0 && discs[0].material.opacity < 0.28);
    draw(15);
    checkLed(model, orange);
    checkLed(calibration ? three : calibrationThree, off);
    if (!calibration) {
      assert.equal(elements.get("scene-motors").textContent, "Вкл");
      assert(three.floorGlow.visible && three.floorGlow.material.opacity > 0);
    }
    assert.equal(model.rotorSpeed, 35);
    for (const [i, rotor] of rotors.entries()) {
      assert.equal(Math.sign(rotor.rotation.y), i < 2 ? 1 : -1, rotor.name);
      assert(discs[i].visible && Math.abs(discs[i].material.opacity - 0.28) < 1e-6);
    }
    state.status = { fcu: { armed: true } };
    receivePose(3, { ...sample, armed: false, led: off });
    draw();
    assert(model.rotorSpeed > 0 && model.rotorSpeed < 35);
    draw(15);
    checkLed(model, off);
    assert.equal(three.floorGlow.visible, false);
    if (!calibration) assert.equal(elements.get("scene-motors").textContent, "Выкл");
    assert.equal(model.rotorSpeed, 0);
    assert(discs.every((disc) => !disc.visible && disc.material.opacity === 0));
    const angles = rotors.map((rotor) => rotor.rotation.y);
    draw(5);
    assert.deepEqual(rotors.map((rotor) => rotor.rotation.y), angles);
  }
  receivePose(4, { tf: undefined });
  draw();
  assert(calibrationThree.armed, "Use FCU status when an old sample omits armed");
  assert.deepEqual(requests, ["/assets/clover4.glb"]);
}

checkDroneModels().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});

// Verify new ROS 2 offline docs assets & search index
const docsRoot = path.join(root, "docs-new");
const docsPages = fs.readdirSync(docsRoot).filter((name) => name.endsWith(".html"));
assert(docsPages.length >= 10, "Expected at least 10 ROS 2 documentation pages");
const docsCtx = vm.createContext({ window: {} });
vm.runInContext(fs.readFileSync(path.join(docsRoot, "docs-search.js"), "utf8"), docsCtx, { filename: "docs-search.js" });
assert(Array.isArray(docsCtx.window.CLOVER_DOCS_INDEX), "Missing CLOVER_DOCS_INDEX");
assert.equal(docsCtx.window.CLOVER_DOCS_INDEX.length, docsPages.length);

for (const page of docsPages) {
  const pageHtml = fs.readFileSync(path.join(docsRoot, page), "utf8");
  for (const [, src] of pageHtml.matchAll(/<(?:script|img)[^>]+src="([^"]+)"/g)) {
    assert(!/^(?:https?:)?\/\//.test(src), `${page}: external asset ${src}`);
    assert(fs.existsSync(path.join(docsRoot, src)), `${page}: missing asset ${src}`);
  }
  for (const [, href] of pageHtml.matchAll(/<link[^>]+href="([^"]+)"/g)) {
    assert(!/^(?:https?:)?\/\//.test(href), `${page}: external stylesheet ${href}`);
    assert(fs.existsSync(path.join(docsRoot, href)), `${page}: missing stylesheet ${href}`);
  }
}
